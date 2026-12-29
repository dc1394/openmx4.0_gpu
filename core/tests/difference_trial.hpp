#pragma once

// Test build only. Keep the original full working arrays so the BLAS,
// adaptive mixer and native ABI consume reconstructed doubles unchanged.
#include <openmx_core_mixing.h>
#include <openmx/scf/difference_history.hpp>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <string_view>

namespace openmx::test {

class DifferenceTrial {
  template<class T> using Buffers = std::vector<scf::DifferenceHistory<T>>;

 public:
  static std::unique_ptr<DifferenceTrial> create(std::size_t slots, std::size_t spins,
                                                  std::size_t points) {
    const char* env=std::getenv("SCF_TEST_V13_HISTORY");
    if (!env || !*env) return {};
    const std::string_view mode(env);
    if (mode!="raw" && mode!="fp64" && mode!="fp32")
      throw std::invalid_argument("invalid DIISK history trial");
    const char* rank=std::getenv("OMPI_COMM_WORLD_RANK");
    if (!rank) rank=std::getenv("PMI_RANK");
    if (!rank || !*rank || std::string_view(rank).find_first_not_of("0123456789")!=std::string_view::npos)
      throw std::invalid_argument("DIISK trial requires an MPI rank");
    return std::make_unique<DifferenceTrial>(slots,spins,points,mode,rank);
  }

  DifferenceTrial(std::size_t slots,std::size_t spins,std::size_t points,
                  std::string_view mode,const std::string& rank)
      : capacity_(slots-2), spins_(spins), points_(points), root_(rank=="0"),
        samples_("history."+rank+".log",std::ios::app) {
    samples_.exceptions(std::ios::badbit | std::ios::failbit);
    samples_ << std::setprecision(17);
    if (mode=="fp32") allocate(single_);
    if (mode=="fp64") allocate(dual_);
    if (mode=="raw") bytes_=4*spins*capacity_*points*sizeof(double);
  }

  void prepare(const OpenMXReciprocalHistory& h,int iteration,int active) {
    if (iteration<1 || active<1 || std::size_t(active)>capacity_)
      throw std::invalid_argument("invalid history trial dimensions");
    const bool reset=last_ && (last_+1!=iteration || active>active_+1);
    reset_ = reset;
    active_=active;
    last_=iteration;
    error_=norm_=peak_=0.;
    if (!single_.empty()) restore(h,single_);
    if (!dual_.empty()) restore(h,dual_);
  }

  void record(const double* g,std::size_t slots) {
    samples_ << last_ << ' ' << active_ << ' ' << points_ << ' ' << spins_ << ' '
             << bytes_ << ' ' << reset_ << ' ' << error_ << ' ' << norm_ << ' ' << peak_;
    if (root_) {
      for (int i=0;i<active_;++i)
        for (int j=0;j<active_;++j) samples_ << ' ' << g[i*slots+j];
    }
    samples_ << '\n';
  }

 private:
  template<class T> void allocate(Buffers<T>& buffers) {
    scratch_.resize(points_);
    for (std::size_t i=0;i<4*spins_;++i) {
      buffers.emplace_back(capacity_,points_);
      bytes_+=buffers.back().payload_bytes();
    }
  }

  template<class T> void restore(const OpenMXReciprocalHistory& h,Buffers<T>& buffers) {
    if (!points_) return;
    std::size_t i=0;
    for (const auto* p : {&h.real,&h.imag}) {
      for (std::size_t s=0;s<spins_;++s) {
        for (bool residual : {false,true}) {
          auto row=[&](std::size_t j) {
            return residual ? openmx_mix_residual(p,j,s) : openmx_mix_row(p,j,s);
          };
          auto& b=buffers[i++];
          if (reset_) b.clear();
          // The first DIISK call may already have a Kerker prefix.
          if (!b.size())
            for (int j=active_;j>1;--j) b.push({row(j),points_});
          b.push({row(1),points_});
          if (b.size()<std::size_t(active_)) throw std::logic_error("incomplete history");
          b.restore(scratch_,[&](std::size_t age,std::span<const double> values) {
            if (!age || age>=std::size_t(active_)) return;
            double* dst=row(age+1);
            for (std::size_t j=0;j<points_;++j) {
              const double d=dst[j]-values[j];
              peak_=std::max(peak_,std::abs(d));
              error_+=d*d;
              norm_+=dst[j]*dst[j];
              dst[j]=values[j];
            }
          });
        }
      }
    }
  }

  std::size_t capacity_,spins_,points_,bytes_=0;
  bool root_,reset_=false;
  int active_=0,last_=0;
  double error_=0.,norm_=0.,peak_=0.;
  std::ofstream samples_;
  std::vector<double> scratch_;
  Buffers<float> single_;
  Buffers<double> dual_;
};

} // namespace openmx::test
