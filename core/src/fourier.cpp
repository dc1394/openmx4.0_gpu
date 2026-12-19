// Fourier transforms of the atomic tables. Based on the OpenMX FT_PAO,
// FT_NLP, FT_ProExpn_VNA, FT_VNA and FT_ProductPAO drivers by T. Ozaki.
#include <openmx/core/reciprocal_archive.hpp>
#include <openmx/core/overwrite_tensor.hpp>
#include <openmx/io/staged_output.hpp>
#include "openmx_core_atomic.h"
#include "openmx_core_neutral.h"
#include "openmx_core_quadrature.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace openmx::core {
namespace {
struct Table {
  const char *label, *suffix, *description;
};

Table table(int kind)
{
  switch (kind) {
    case OPENMX_ARCHIVE_PAO: return {"<FT_PAO>",".ftpao","pseudo atomic orbitals"};
    case OPENMX_ARCHIVE_NONLOCAL: return {"<FT_NLP>",".ftnlp","non-local projectors"};
    case OPENMX_ARCHIVE_NEUTRAL_PROJECTOR: return {"<FT_ProExpn_VNA>",".ftPEvna","VNA separable projectors"};
    case OPENMX_ARCHIVE_NEUTRAL_POTENTIAL: return {"<FT_VNA>",".ftCvna","VNA potentials"};
    case OPENMX_ARCHIVE_PRODUCT: return {"<FT_ProductPAO>",".ftProPAO","product of PAOs"};
    default: throw std::invalid_argument("unknown reciprocal table");
  }
}

// Extra species go to the first ranks. When there are more ranks than
// species the empty ranks still participate in all collectives.
int first(int species,int ranks,int rank)
{
  return rank*(species/ranks)+std::min(rank,species%ranks);
}

bool all_ready(const OpenMXReciprocalTeam& team,int ready)
{
  if (team.ranks>1 && !team.minimum(team.user,&ready))
    throw std::runtime_error("reciprocal table agreement failed");
  return ready!=0;
}

void validate(const OpenMXReciprocalRun& run)
{
  const auto& team=run.team;
  if (team.ranks<1 || team.rank<0 || team.rank>=team.ranks || team.host<0 || team.host>=team.ranks ||
      (team.ranks>1 && (!team.minimum || !team.allgather)) ||
      !run.directory || !run.name || !*run.name || (run.restart_name && !*run.restart_name))
    throw std::invalid_argument("invalid reciprocal table run");
}

// Each archive has one logical row length. Native storage may have padding,
// unused channels or spin-major storage. Pack only the active values, also
// handling a window boundary that falls inside a single row.
class Exchange {
  const OpenMXReciprocalRows rows_;
  const OpenMXReciprocalTeam& team_;
  const std::size_t width_, total_;
  OverwriteTensor<double,1> packet_;
  std::vector<int> counts_, offsets_;

  std::size_t begin(int rank) const
  {
    const int start=first(static_cast<int>(rows_.species),team_.ranks,rank);
    return rows_.species_offsets[start]*width_;
  }

  void copy(std::size_t start,std::size_t count,double* buffer,bool pack) const
  {
    while (count) {
      const auto col=start%width_;
      const auto n=std::min(count,width_-col);
      auto* values=rows_.row[start/width_].values+col;
      if (pack) std::copy_n(values,n,buffer);
      else std::copy_n(buffer,n,values);
      start+=n;
      buffer+=n;
      count-=n;
    }
  }

 public:
  Exchange(OpenMXReciprocalRows rows,const OpenMXReciprocalTeam& team)
    : rows_(rows),team_(team),width_(rows.rows ? rows.row[0].count : 0),
      total_(team.ranks==1 ? 0 : rows.rows*width_),
      packet_({std::min(total_,4*1024*1024/sizeof(double))}),
      counts_(total_ ? team.ranks : 0),offsets_(counts_.size()) {}

  void distribute()
  {
    for (std::size_t start=0;start<total_;) {
      const auto length=std::min(packet_.size(),total_-start);
      auto boundary=[&](int rank) {
        return static_cast<int>(std::clamp(begin(rank),start,start+length)-start);
      };
      int offset=0;
      for (int r=0;r<team_.ranks;++r) {
        const int end=boundary(r+1);
        offsets_[r]=offset;
        counts_[r]=end-offset;
        offset=end;
      }
      auto *buffer=packet_.data();
      const int local=offsets_[team_.rank], count=counts_[team_.rank];
      copy(start+local,count,buffer+local,true);
      if (!team_.allgather(team_.user,buffer,counts_.data(),offsets_.data()))
        throw std::runtime_error("reciprocal table exchange failed");
      // Local rows already contain the computed values.
      copy(start,local,buffer,false);
      copy(start+local+count,length-local-count,buffer+local+count,false);
      start+=length;
    }
  }
};
} // namespace

void ReciprocalArchive::prepare(const OpenMXReciprocalRun& run,
                                OpenMXReciprocalGenerator& generate,void *user)
{
  validate(run);
  const auto& team=run.team;
  const auto info=table(kind_);
  auto folder=[&](const char* name) { return std::string(run.directory)+name+"_rst"; };
  auto path=[&](const char* name) { return folder(name)+"/"+name+info.suffix; };
  if (run.restart_name) {
    int loaded=0;
    try {
      read(path(run.restart_name).c_str());
      loaded=1;
    } catch (const std::exception& e) {
      std::fprintf(stderr,"%s %s%s_rst/%s%s: %s\n",info.label,run.directory,run.restart_name,
                   run.restart_name,info.suffix,e.what());
    }
    if (all_ready(team,loaded)) return;
  }

  const int species=static_cast<int>(offsets_.size()-1);
  bool computed=false;
  try {
    Exchange exchange(rows(),team);
    const int end=first(species,team.ranks,team.rank+1);
    for (int s=first(species,team.ranks,team.rank);s<end;++s) {
      char error[256]{};
      if (!generate(user,s,error,sizeof(error)))
        throw std::runtime_error(std::string(info.label)+" species "+std::to_string(s)+": "+error);
    }
    computed=true;
    if (!all_ready(team,1))
      throw std::runtime_error(std::string(info.label)+" failed on another rank");
    exchange.distribute();
  } catch (...) {
    // Match the successful ranks' readiness check exactly once even if
    // allocating the exchange buffer or generating a local table failed.
    if (!computed) all_ready(team,0);
    throw;
  }

  if (team.rank==team.host) {
    try {
      std::filesystem::create_directory(folder(run.name));
      io::write_staged(path(run.name),[&](std::FILE* out){ write_rows(out); });
    } catch (const std::exception& e) {
      std::fprintf(stderr,"%s cannot cache %s%s_rst/%s%s: %s\n",info.label,run.directory,
                   run.name,run.name,info.suffix,e.what());
    }
  }
}

namespace {
struct Transforms {
  OpenMXCoreContext* context;
  const OpenMXFourierSettings& settings;
  OpenMXAtomicViews atomic{};
  OpenMXReciprocalViews radial{};
  OpenMXGaussRuleData rule{};
  int kind{};

  void initialize()
  {
    char error[256]{};
    if (!openmx_core_atomic_get(context,&atomic,error,sizeof(error)) ||
        !openmx_core_reciprocal_get(context,&radial,error,sizeof(error)) ||
        (settings.neutral && !openmx_core_radial_quadrature_get(context,&rule,error,sizeof(error))))
      throw std::invalid_argument(error);
    const auto& meta=atomic.species;
    const auto n=meta.species;
    const auto points=radial.pao_transform.extent[3];
    if (!n || n>INT_MAX || settings.intervals<1 || settings.wavevectors<1 ||
        points<static_cast<std::size_t>(settings.wavevectors) || points>INT_MAX ||
        points!=radial.nonlocal_transform.extent[3] ||
        n>atomic.pao_radii.extent[0] || n>atomic.vps_radii.extent[0] ||
        (settings.neutral && (!rule.nodes || !rule.weights || rule.count<1 ||
         !radial.neutral_projectors.values || !radial.product_transform.layout)))
      throw std::invalid_argument("incomplete Fourier table dimensions");

    for (std::size_t s=0;s<n;++s) {
      if (meta.pao_mesh[s]<1 || static_cast<std::size_t>(meta.pao_mesh[s])>atomic.pao_radii.extent[1] ||
          meta.vps_mesh[s]<1 || static_cast<std::size_t>(meta.vps_mesh[s])>atomic.vps_radii.extent[1] ||
          meta.basis_lmax[s]<0 || static_cast<std::size_t>(meta.basis_lmax[s])>=meta.angular_channels ||
          meta.relativistic[s]<0 || meta.relativistic[s]>1 || meta.radial_projectors[s]<0 ||
          static_cast<std::size_t>(meta.radial_projectors[s])>=atomic.projector_angular_stride)
        throw std::invalid_argument("invalid Fourier species dimensions");
    }
  }

  int compute(int s,char* error,std::size_t capacity) const
  {
    const auto& meta=atomic.species;
    const double* pao=openmx_radial_row2(&atomic.pao_radii,s);
    const double* vps=openmx_radial_row2(&atomic.vps_radii,s);
    const double end=meta.cutoff[s]+0.5;
    const int device=settings.device;
    if (kind==OPENMX_ARCHIVE_PAO || kind==OPENMX_ARCHIVE_NONLOCAL) {
      const double start=(kind==OPENMX_ARCHIVE_PAO ? pao : vps)[0];
      const OpenMXUniformRadialGrid grid{settings.intervals,settings.wavevectors,start,
          (end-start)/settings.intervals,settings.kmax/settings.wavevectors};
      if (kind==OPENMX_ARCHIVE_PAO) {
        const OpenMXPaoTable input{meta.basis_lmax[s],meta.basis_rows[s],meta.pao_mesh[s],pao,
            radial.pao.orbitals[s],radial.pao.transforms[s]};
        return openmx_core_transform_pao(context,device,&input,&grid,error,capacity);
      }
      OpenMXProjectorTable input{};
      input.projector_count=meta.radial_projectors[s];
      input.angular=openmx_atomic_projector_angular(&atomic,s)+1;
      input.spin_count=meta.relativistic[s]+1;
      input.mesh_count=meta.vps_mesh[s];
      input.radii=vps;
      for (int spin=0;spin<input.spin_count;++spin) {
        input.values[spin]=radial.vps.projectors[spin][s];
        input.output[spin]=radial.vps.transforms[spin][s]+1;
      }
      return openmx_core_transform_projectors(context,device,&input,&grid,error,capacity);
    }
    if (kind==OPENMX_ARCHIVE_NEUTRAL_POTENTIAL) {
      const OpenMXNeutralTable input{meta.vps_mesh[s],vps,openmx_radial_row2(&atomic.neutral_potential,s),
          meta.cutoff[s],radial.vps.potential_transform[s]};
      const OpenMXSquaredRadialGrid grid{settings.intervals,rule.count,pao[0],end,
          settings.kmin,settings.kmax,rule.nodes};
      return openmx_core_transform_neutral_potential(context,device,&input,&grid,error,capacity);
    }
    const OpenMXGaussRadialGrid grid{rule.count,rule.count,vps[0],end,settings.kmin,settings.kmax,
        rule.nodes,rule.weights,rule.nodes};
    if (kind==OPENMX_ARCHIVE_NEUTRAL_PROJECTOR) {
      const auto* extent=radial.neutral_projectors.extent;
      const OpenMXNeutralProjectorTable input{static_cast<int>(extent[1])-1,static_cast<int>(extent[2]),
          meta.vps_mesh[s],vps,radial.vps.neutral_projectors[s],radial.vps.neutral_transforms[s]};
      return openmx_core_transform_neutral_projectors(context,device,&input,&grid,error,capacity);
    }
    const OpenMXProductTable input{meta.basis_lmax[s],meta.pao_mesh[s],meta.basis_rows[s],
        pao,radial.pao.orbitals[s],radial.products.rows[s]};
    return openmx_core_transform_products(context,device,&input,&grid,error,capacity);
  }

  static int generate(void* user,int s,char* error,std::size_t capacity)
  {
    return static_cast<Transforms*>(user)->compute(s,error,capacity);
  }

  void prepare(const OpenMXReciprocalRun& run)
  {
    validate(run);
    initialize();
    const auto& meta=atomic.species;
    if (settings.verbose>=2 && run.team.rank==run.team.host) {
      const int n=static_cast<int>(meta.species);
      for (int r=0;r<std::min(n,run.team.ranks);++r)
        std::printf("proc=%4d  Species_Top=%4d  Species_End=%4d\n",
                    r,first(n,run.team.ranks,r),first(n,run.team.ranks,r+1)-1);
      const int r=run.team.rank;
      std::printf("myid=%i  MSpeciesNum=%i\n",r,first(n,run.team.ranks,r+1)-first(n,run.team.ranks,r));
    }
    const int last=settings.neutral ? OPENMX_ARCHIVE_PRODUCT : OPENMX_ARCHIVE_NONLOCAL;
    for (kind=OPENMX_ARCHIVE_PAO;kind<=last;++kind) {
      if (settings.verbose && run.team.rank==run.team.host) {
        const auto info=table(kind);
        std::printf("%-18sFourier transform of %s\n",info.label,info.description);
      }
      const OpenMXReciprocalArchiveInput input{kind,static_cast<int>(meta.species),
          static_cast<int>(radial.pao_transform.extent[3]),rule.count,meta.basis_lmax,
          meta.basis_rows,meta.radial_projectors,meta.relativistic};
      ReciprocalArchive archive(radial,input);
      archive.prepare(run,generate,this);
    }
  }
};
} // namespace
} // namespace openmx::core

extern "C" int openmx_core_fourier(OpenMXCoreContext *context,const OpenMXFourierSettings *settings,
    const OpenMXReciprocalRun *run,char *error,std::size_t capacity)
{
  if (error && capacity) *error=0;
  try {
    if (!settings || !run) throw std::invalid_argument("missing Fourier table inputs");
    openmx::core::Transforms{context,*settings}.prepare(*run);
    return 1;
  } catch (const std::exception& e) {
    if (error && capacity) std::snprintf(error,capacity,"%s",e.what());
  } catch (...) {
    if (error && capacity) std::snprintf(error,capacity,"unexpected Fourier transform error");
  }
  return 0;
}
