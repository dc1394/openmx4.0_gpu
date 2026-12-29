#include <openmx_core_mixing.h>
#include <openmx/scf/mixing.hpp>
#include "calculation_context.hpp"
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

extern "C" OpenMXAdaptiveScf* openmx_core_adaptive_scf(OpenMXCoreContext* context)
{
  return context ? &context->adaptive_scf : nullptr;
}

extern "C" OpenMXNCInput* openmx_core_nc_input(OpenMXCoreContext* context)
{
  return context ? &context->nc_input : nullptr;
}

extern "C" OpenMXScfControl* openmx_core_scf_control(OpenMXCoreContext* context)
{
  return context ? &context->scf_control : nullptr;
}

extern "C" int openmx_core_mixing_history(OpenMXCoreContext* context,
    OpenMXMixingHistory** out,char* error,size_t capacity)
{
  if(!context || !out) {
    if(error && capacity)std::snprintf(error,capacity,"missing mixing history calculation/output");
    return 0;
  }
  if(error && capacity)*error='\0';
  *out=&context->mixing_history;
  return 1;
}

namespace {
struct ReciprocalLayout {
  size_t depth,spins,stride,width,values,plane;

  // Count both complex components and any FFT scratch rows before
  // forming products. A zero-point MPI partition still needs a base.
  const char* prepare(int slots,int mode,int pitch,int points,size_t scratch_rows) noexcept {
    spins=mode==0 ? 1 : mode==1 ? 2 : mode==3 ? 3 : 0;
    if((slots && (slots<3 || !spins)) || points<0 || pitch<points)
      return "invalid reciprocal mixing dimensions";
    stride=pitch ? size_t(pitch) : 1;
    width=points;
    depth=slots;
    constexpr size_t limit=std::numeric_limits<std::ptrdiff_t>::max()/sizeof(double);
    if((scratch_rows && stride>limit/scratch_rows) ||
       (depth && stride+width>(limit-stride*scratch_rows)/2/spins/depth))
      return "reciprocal mixing extent overflow";
    values=stride*spins*depth;
    plane=values+width*spins*depth;
    return nullptr;
  }

  OpenMXReciprocalHistory view(double* data,OpenMXResidualGram& gram) const noexcept {
    if(!depth)return {};
    const auto component=[&](double* base) {
      return OpenMXReciprocalPlane{base,base+values,depth,spins,stride,width,0};
    };
    return {component(data),component(data+plane),&gram};
  }
};
void diagnostic(char* error,size_t capacity,const char* message) {
  if(error && capacity)std::snprintf(error,capacity,"%s",message);
}
}

extern "C" int openmx_core_mixing_prepare(OpenMXMixingHistory* history,int method,char* error,size_t capacity)
{
  if(!history) {
    diagnostic(error,capacity,"missing mixing history");
    return 0;
  }
  auto& settings=history->settings;
  try {
    const auto layout=openmx::scf::mixing_layout(static_cast<openmx::scf::MixingMethod>(method),
        settings.history_length,settings.pulay_start,settings.pulay_interval);
    history->density_slots=layout.density;
    history->reciprocal_slots=layout.reciprocal;
    history->hamiltonian_slots=layout.hamiltonian;
    settings.method=method;
    settings.configured_start=settings.pulay_start;
    if(error && capacity)*error='\0';
    return 1;
  } catch(const std::exception& e) {
    diagnostic(error,capacity,e.what());
    return 0;
  }
}

extern "C" void openmx_core_mixing_restart(OpenMXMixingHistory* history,int iteration,int limit)
{
  if(!history)return;
  auto& s=history->settings;
  s.pulay_start=openmx::scf::restart_pulay_start(s.pulay_start,s.configured_start,
                                               iteration,limit,history->norm[0]);
}

extern "C" int openmx_core_prepare_potential_history(OpenMXCoreContext* context,
    int slots,int spin_mode,int pitch,int points,char* error,size_t capacity)
{
  ReciprocalLayout layout{};
  if(!context || !slots) {
    diagnostic(error,capacity,"missing calculation or potential history");
    return 0;
  }
  if(auto reason=layout.prepare(slots,spin_mode,pitch,points,0)) {
    diagnostic(error,capacity,reason);
    return 0;
  }
  try {
    auto data=std::make_unique<double[]>(2*layout.plane);
    context->potential_gram={};
    context->potential_history=layout.view(data.get(),context->potential_gram);
    context->potential_storage=std::move(data);
    if(error && capacity)*error='\0';
    return 1;
  } catch(...) {
    diagnostic(error,capacity,"cannot allocate reciprocal mixing history");
    return 0;
  }
}

extern "C" OpenMXDFTGrid* openmx_core_prepare_dft_grid(OpenMXCoreContext* context,
    int slots,int spin_mode,int pitch,int points,char* error,size_t capacity)
{
  if(!context) {
    diagnostic(error,capacity,"missing DFT grid calculation");
    return nullptr;
  }
  const size_t scratch_rows=slots ? 4 : 2;
  ReciprocalLayout layout{};
  if(auto reason=layout.prepare(slots,spin_mode,pitch,points,scratch_rows)) {
    diagnostic(error,capacity,reason);
    return nullptr;
  }
  try {
    const size_t n=layout.stride;
    auto data=std::make_unique<double[]>(scratch_rows*n+2*layout.plane);
    double* base=data.get();
    context->density_gram={};
#ifdef OPENMX_TEST_SCF_HISTORY
    if (slots && (spin_mode==0 || spin_mode==1))
      context->density_gram.trial=openmx::test::DifferenceTrial::create(layout.depth,layout.spins,layout.width);
#endif
    context->dft_grid={base,base+n,slots ? base+2*n : nullptr,slots ? base+3*n : nullptr,
                       layout.view(base+scratch_rows*n,context->density_gram),!context->dft_grid_used};
    context->dft_grid_storage=std::move(data);
    context->dft_grid_used=true;
    if(error && capacity)*error='\0';
    return &context->dft_grid;
  } catch(...) {
    diagnostic(error,capacity,"cannot allocate DFT grid");
    return nullptr;
  }
}

extern "C" void openmx_core_release_dft_grid(OpenMXCoreContext* context)
{
  if(!context)return;
  context->dft_grid={};
  context->density_gram={};
  context->dft_grid_storage.reset();
}

extern "C" OpenMXReciprocalHistory* openmx_core_potential_history(OpenMXCoreContext* context)
{
  return context ? &context->potential_history : nullptr;
}

extern "C" void openmx_core_release_potential_history(OpenMXCoreContext* context)
{
  if(!context)return;
  context->potential_history={};
  context->potential_gram={};
  context->potential_storage.reset();
}

extern "C" int openmx_core_reciprocal_gram(const OpenMXReciprocalHistory* history,
    int iteration,int active,int fast,double* matrix,size_t slots,
    const OpenMXGramOperations* ops,char* error,size_t capacity)
{
  if(!history || !history->gram || !matrix || !ops || !ops->product || !ops->sum) {
    diagnostic(error,capacity,"missing reciprocal Gram history, matrix or operations");
    return 0;
  }
  const auto& re=history->real;
  const auto& im=history->imag;
  constexpr size_t limit=std::numeric_limits<int>::max();
  if(slots<3 || slots>limit/slots || slots!=re.slots || slots!=im.slots ||
     re.spins<1 || re.spins>3 || re.spins!=im.spins || re.points!=im.points ||
     re.points>limit || re.points>std::numeric_limits<size_t>::max()/slots/re.spins ||
     !re.residuals || !im.residuals) {
    diagnostic(error,capacity,"inconsistent reciprocal Gram planes");
    return 0;
  }
  try {
    const auto count=slots*re.spins*re.points;
#ifdef OPENMX_TEST_SCF_HISTORY
    auto* trial=history->gram->trial.get();
    if (trial) {
      trial->prepare(*history,iteration,active);
      // Changed past rows require a fresh Gram product. The control uses
      // this same route so a cache difference cannot change the comparison.
      fast=0;
    }
#endif
    const openmx::scf::ResidualColumns columns{slots,re.spins,re.points,
        {re.residuals,count},{im.residuals,count}};
    history->gram->matrix.compute(columns,iteration,active,fast!=0,{matrix,slots*slots},
        [&](bool row,int points,int width,const double* x,double* out) {
          ops->product(ops->context,row,points,width,x,out);
        },
        [&](const double* local,double* reduced,int length) {
          if(!ops->sum(ops->context,local,reduced,length))
            throw std::runtime_error("reciprocal Gram reduction failed");
        });
#ifdef OPENMX_TEST_SCF_HISTORY
    if (trial) trial->record(matrix,slots);
#endif
    if(error && capacity)*error='\0';
    return 1;
  } catch(const std::exception& e) {
    diagnostic(error,capacity,e.what());
  } catch(...) {
    diagnostic(error,capacity,"reciprocal Gram operation failed");
  }
  return 0;
}

extern "C" void openmx_core_shift_reciprocal_history(OpenMXReciprocalHistory* history,int rotate)
{
  if(!history)return;
  for(auto* plane:{&history->real,&history->imag}) {
    if(plane->slots<2 || !plane->points)continue;
    const size_t last=plane->slots-1,bytes=plane->points*sizeof(double);
    // Slot zero is read again by the inverse FFT. After a rotation it
    // resides at slot one, so restore just the active part of that row.
    if(rotate)plane->first=plane->first ? plane->first-1 : last;
    for(size_t spin=0;spin<plane->spins;++spin) {
      if(rotate) {
        std::memcpy(openmx_mix_row(plane,0,spin),openmx_mix_row(plane,1,spin),bytes);
      } else {
        for(size_t slot=last;slot>0;--slot)
          std::memcpy(openmx_mix_row(plane,slot,spin),openmx_mix_row(plane,slot-1,spin),bytes);
      }
      std::memmove(openmx_mix_residual(plane,1,spin),openmx_mix_residual(plane,0,spin),last*bytes);
    }
  }
}
