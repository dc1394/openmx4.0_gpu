#include "openmx_core_optical.h"
#include "openmx_core_solver_workspace.h"
#include <openmx/io/optical_output.hpp>
#include <array>
#include <exception>
#include <string>
#include <cstdio>
#include <openmx/core/tensor.hpp>
#include <algorithm>
#include <climits>
#include <cmath>
#include <span>

namespace {
using openmx::core::Tensor;
using openmx::core::element;

bool valid(const OpenMXOpticalSpinor *b, int index, int spins) noexcept
{
  if (!b || !b->transform || !b->matrix || !b->work || b->matrix == b->work ||
      b->orbitals <= 0 || b->orbitals > (INT_MAX-1)/2 ||
      index < 1 || index > spins*b->orbitals) return false;
  const std::size_t n = b->orbitals;
  return b->transform_size/(n+1) >= n+1 && b->matrix_size/(2*n+1) >= 2*n+1 &&
         b->work_size/(2*n+1) >= 2*n+1;
}

struct Views {
  explicit Views(const OpenMXOpticalSpinor &b) noexcept
      : n(b.orbitals), x(b.transform,n+1,n+1), h(b.matrix,2*n+1,2*n+1),
        work(b.work,2*n+1,2*n+1) {}
  const int n;
  Tensor<double,2>::const_view_type x;
  Tensor<dcomplex,2>::view_type h, work;
};

inline void add_product(dcomplex &sum, dcomplex z, double factor) noexcept
{
  sum.r += z.r*factor;
  sum.i += z.i*factor;
}
} // namespace

extern "C" int openmx_optical_spinor_right(const OpenMXOpticalSpinor *buffers, int j)
{
  if (!valid(buffers,j,1)) return 0;
  const Views v(*buffers);
  for (int i = 1; i <= 2*v.n; ++i) {
    dcomplex up{}, down{};
    for (int k = 1; k <= v.n; ++k) {
      const double x = element(v.x,j,k);
      add_product(up,element(v.h,i,k),x);
      add_product(down,element(v.h,i,k+v.n),x);
    }
    element(v.work,2*j-1,i) = up;
    element(v.work,2*j,i) = down;
  }
  return 1;
}

extern "C" int openmx_optical_spinor_left(const OpenMXOpticalSpinor *buffers, int j)
{
  if (!valid(buffers,j,1)) return 0;
  const Views v(*buffers);
  for (int i = 1; i <= v.n; ++i) {
    dcomplex uu{}, du{}, ud{}, dd{};
    for (int k = 1; k <= v.n; ++k) {
      const double x = element(v.x,i,k);
      add_product(uu,element(v.work,2*j-1,k),x);
      add_product(du,element(v.work,2*j-1,k+v.n),x);
      add_product(ud,element(v.work,2*j,k),x);
      add_product(dd,element(v.work,2*j,k+v.n),x);
    }
    element(v.h,2*j-1,2*i-1) = uu;
    element(v.h,2*j-1,2*i) = du;
    element(v.h,2*j,2*i-1) = ud;
    element(v.h,2*j,2*i) = dd;
  }
  return 1;
}

extern "C" int openmx_optical_spinor_back(const OpenMXOpticalSpinor *buffers, int state)
{
  if (!valid(buffers,state,2)) return 0;
  const Views v(*buffers);
  for (int i = 1; i <= v.n; ++i) {
    dcomplex up{}, down{};
    for (int k = 1; k <= v.n; ++k) {
      const double x = element(v.x,i,k);
      add_product(up,element(v.h,state,2*k-1),x);
      add_product(down,element(v.h,state,2*k),x);
    }
    element(v.work,state,i) = up;
    element(v.work,state,i+v.n) = down;
  }
  return 1;
}

extern "C" int openmx_optical_active_states(const double *energies, int states, double mu,
                                             double beta, double window)
{
  if (states < 0 || (states && !energies) || !std::isfinite(mu) ||
      !std::isfinite(beta) || !std::isfinite(window)) return -1;
  if (!states) return 0;
  const std::span<const double> e(energies,static_cast<std::size_t>(states));
  for (double value : e) if (!std::isfinite(value)) return -1;
  if (window < 0.0) return 0;
  const auto occupation = [=](double energy) {
    const double x = (energy-mu)*beta;
    return x < -30.0 ? 1.0 : x > 30.0 ? 0.0 : 1.0/(1.0+std::exp(x));
  };

  // The eigensolver normally sorts its output. In each energy window the
  // extreme occupations suffice, even across a plateau of equal occupations.
  if (std::is_sorted(e.begin(),e.end())) {
    int count = 0;
    for (int i=0, j=1; j<states; ++j) {
      while (i < j && e[j]-e[i] > window) ++i;
      if (i < j && occupation(e[i]) != occupation(e[j])) count = j+1;
    }
    return count;
  }

  // Keep the original state numbering if levels arrive out of order.
  for (int j=states-1; j>0; --j) {
    const double f = occupation(e[j]);
    for (int i=0; i<j; ++i)
      if (std::abs(e[j]-e[i]) <= window && f != occupation(e[i])) return j+1;
  }
  return 0;
}

extern "C" int openmx_optical_pairs(int states, int rank, int ranks, OpenMXOpticalPairs *range)
{
  if (states < 0 || rank < 0 || rank >= ranks || !range) return 0;
  const uint64_t pairs = uint64_t(states)*states;
  const uint64_t block = pairs/ranks, extra = pairs%ranks;
  range->states = states;
  range->first = rank*block + std::min(uint64_t(rank),extra);
  range->end = range->first + block + (uint64_t(rank)<extra);
  return 1;
}

namespace {
using Spectrum = Tensor<dcomplex,4>::view_type;

// MPI reduces the real and imaginary parts as contiguous pairs of doubles.
static_assert(sizeof(dcomplex) == 2*sizeof(double) && offsetof(dcomplex,i) == sizeof(double));

bool positive(double value) noexcept
{
  return std::isfinite(value) && value > 0.0;
}

bool valid(const OpenMXOpticalResponse *r) noexcept
{
  return r && r->values && (r->channels == 1 || r->channels == 2) &&
         r->points > 0 && r->stride == std::size_t(std::max(2,r->points))+1 &&
         r->stride <= SIZE_MAX/(18*r->channels*sizeof(dcomplex)) &&
         r->size == 18*r->channels*r->stride && positive(r->step) && positive(r->width);
}

Spectrum spectrum(const OpenMXOpticalResponse &r) noexcept
{
  return Spectrum(r.values,2,r.channels,9,r.stride);
}
} // namespace

extern "C" int openmx_optical_response_init(OpenMXSolverInvocation *owner, int spin_mode,
    int points, double range, double width, OpenMXOpticalResponse *response,
    char *error, size_t capacity)
{
  const auto fail = [&](const char *message) {
    if (error && capacity) std::snprintf(error,capacity,"%s",message);
    return 0;
  };
  if (!owner || !response || (spin_mode != 0 && spin_mode != 1 && spin_mode != 3))
    return fail("invalid optical invocation or spin mode");
  if (points <= 0 || !positive(range) || !positive(range/points))
    return fail("CDDF requires a positive frequency grid and energy range");
  if (!positive(width) || !positive(width*width))
    return fail("CDDF.FWHM must give a finite positive squared width");

  // Each bin is independent. No broadening halo is needed; only the dc
  // extrapolation can require a bin beyond the requested output range.
  const int channels = spin_mode == 0 ? 1 : 2;
  const std::size_t stride = std::size_t(std::max(2,points))+1;
  const std::size_t shape[4] = {2,static_cast<std::size_t>(channels),9,stride};
  if (stride > SIZE_MAX/(18*channels*sizeof(dcomplex))) return fail("optical grid too large");
  OpenMXSolverComplexTensor buffer;
  if (!openmx_core_solver_complex_overwrite(owner,0,"opt:response",shape,&buffer,error,capacity))
    return 0;
  const auto size = 18*channels*stride;
  std::fill_n(buffer.values,size,dcomplex{});
  *response = {buffer.values,size,stride,channels,points,range/points,width};
  return 1;
}

extern "C" int openmx_optical_add(const OpenMXOpticalResponse *r, int channel,
    const double momentum[6], double gap, double occupation_difference,
    double energy_minus_mu, double beta, int same_state)
{
  if (!valid(r) || !momentum || channel < 0 || channel >= r->channels) return 0;
  const auto data = spectrum(*r);
  const bool derivative = same_state || std::abs(gap) < 1.e-6;
  if (!derivative && occupation_difference == 0.0) return 1;
  double numerator = occupation_difference;
  if (derivative) {
    const double e = std::exp(std::min(100.0,energy_minus_mu*beta));
    const double df = -e*beta/((1+e)*(1+e));
    numerator = same_state ? -df : df;
  }

  // Form p_i conj(p_j) once. Use the conjugate for the other triangle so
  // each pair has exactly opposite imaginary parts.
  std::array<dcomplex,9> product;
  for (int i=0; i<3; ++i) {
    const double x=momentum[i], y=momentum[i+3];
    product[4*i] = {x*x+y*y,0.0};
    for (int j=i+1; j<3; ++j) {
      const double re = x*momentum[j]+y*momentum[j+3];
      const double im = y*momentum[j]-x*momentum[j+3];
      product[3*i+j] = {re,im};
      product[3*j+i] = {re,-im};
    }
  }

  // Reuse the two frequency factors for all nine components without
  // allocating per-transition buffers proportional to the grid size.
  constexpr std::size_t block = 64;
  std::array<double,block> shift, conductivity, dielectric;
  const double eta2 = r->width*r->width;
  for (std::size_t start=1; start<r->stride; start+=block) {
    const auto count = std::min(block,r->stride-start);
    for (std::size_t p=0; p<count; ++p) {
      const double omega = (start+p)*r->step;
      shift[p] = gap+omega;
      if (derivative) {
        conductivity[p] = numerator/(omega*omega+eta2);
        dielectric[p] = conductivity[p]/omega;
      } else {
        conductivity[p] = numerator/(gap*(shift[p]*shift[p]+eta2));
        dielectric[p] = conductivity[p]/gap;
      }
    }
    for (int ij=0; ij<9; ++ij) {
      const auto z = product[ij];
      auto *cd = &element(data,0,channel,ij,start);
      auto *df = &element(data,1,channel,ij,start);
      for (std::size_t p=0; p<count; ++p) {
        const double a = z.r*r->width-z.i*shift[p];
        const double b = z.r*shift[p]+z.i*r->width;
        cd[p].r += conductivity[p]*a;
        cd[p].i += conductivity[p]*b;
        df[p].r += dielectric[p]*b;
        df[p].i -= dielectric[p]*a;
      }
    }
  }
  return 1;
}

extern "C" int openmx_optical_scale(const OpenMXOpticalResponse *r, double volume,
                                     double sum_weights)
{
  if (!valid(r) || !positive(volume) || !positive(sum_weights) ||
      !positive(volume*sum_weights)) return 0;
  constexpr double siemens_per_meter = 4599847.9907856912;
  constexpr double dielectric_unit = 366044.28814557;
  const double factor = siemens_per_meter/(volume*sum_weights);
  if (!positive(factor)) return 0;
  const auto half = r->size/2;
  for (int kind=0; kind<2; ++kind) {
    const double unit = kind == 0 ? factor : factor/dielectric_unit;
    for (auto &value : std::span<dcomplex>(r->values+kind*half,half)) {
      value.r *= unit;
      value.i *= unit;
    }
  }
  return 1;
}

extern "C" int openmx_optical_extrapolate(const OpenMXOpticalResponse *r)
{
  if (!valid(r)) return 0;
  for (std::size_t i=0; i<r->size; i+=r->stride) {
    auto *row = r->values+i;
    row[0] = {2.0*row[1].r-row[2].r, 2.0*row[1].i-row[2].i};
  }
  return 1;
}

namespace {
openmx::io::OpticalTensor output_tensor(const Spectrum &values, int channels,
                                         int quantity, bool imag, std::size_t k)
{
  openmx::io::OpticalTensor tensor{};
  const bool dielectric_real = quantity == 1 && !imag;
  for (int i=0; i<9; ++i) {
    for (int s=0; s<channels; ++s) {
      const auto z = element(values,quantity,s,i,k);
      tensor.spin[s][i] = imag ? z.i : z.r;
    }
    double sum = tensor.spin[0][i];
    if (channels == 2) sum += tensor.spin[1][i];
    // The vacuum term belongs to the total, including at zero frequency.
    if (dielectric_real && i%4 == 0) sum += 1.0;
    tensor.total[i] = sum;
  }

  // Keep the original summation order for the printed diagonal average.
  const bool identity_first = dielectric_real && channels == 2 && k == 0;
  double trace = tensor.spin[0][0];
  if (identity_first) trace += 3.0;
  trace += tensor.spin[0][4];
  trace += tensor.spin[0][8];
  if (channels == 2) {
    trace += tensor.spin[1][0];
    trace += tensor.spin[1][4];
    trace += tensor.spin[1][8];
  }
  if (dielectric_real && !identity_first) trace += 3.0;
  tensor.mean = trace/3.0;
  return tensor;
}

openmx::io::OpticalRow output_row(const Spectrum &values, const OpenMXOpticalResponse &r,
                                   std::size_t k, double hartree_ev)
{
  openmx::io::OpticalRow row{};
  row.energy_ev = k*r.step*hartree_ev;
  row.conductivity_real = output_tensor(values,r.channels,0,false,k);
  row.conductivity_imag = output_tensor(values,r.channels,0,true,k);
  row.dielectric_real = output_tensor(values,r.channels,1,false,k);
  row.dielectric_imag = output_tensor(values,r.channels,1,true,k);

  // E/(hbar*c) in units of 10^6 / m for a photon energy in eV.
  constexpr double inverse_hbar = 1.e9/0.65821195144;
  constexpr double speed_of_light = 299792458.;
  for (int i=0; i<9; ++i) {
    const double re = row.dielectric_real.total[i], im = row.dielectric_imag.total[i];
    const double squared = re*re+im*im;
    const double magnitude = std::isnormal(squared)
        ? std::sqrt(squared) : std::hypot(re,im);
    const double n = std::sqrt((magnitude+re)*0.5);
    const double extinction = std::sqrt((magnitude-re)*0.5);
    row.refractive_index[i] = n;
    row.extinction[i] = extinction;
    row.absorption[i] = 2.0*row.energy_ev*extinction*inverse_hbar/speed_of_light;
    const double e2 = extinction*extinction;
    row.reflection[i] = 100.0*((n-1.0)*(n-1.0)+e2)/((n+1.0)*(n+1.0)+e2);
    row.transmission[i] = 100.0-row.reflection[i];
  }
  return row;
}
} // namespace

extern "C" int openmx_optical_write(const OpenMXOpticalResponse *r, double hartree_ev,
    const char *directory, const char *name, char *error, size_t capacity)
{
  const auto fail = [&](const char *message) {
    if (error && capacity) std::snprintf(error,capacity,"%s",message);
    return 0;
  };
  if (!valid(r) || !positive(hartree_ev) || !directory || !name || !*name)
    return fail("invalid optical output path, spectrum or energy conversion");
  try {
    const auto values = spectrum(*r);
    openmx::io::write_optical_spectrum(std::string(directory)+name,r->channels,
        std::size_t(r->points)+1, [&](std::size_t k) { return output_row(values,*r,k,hartree_ev); });
    return 1;
  } catch (const std::exception &e) {
    return fail(e.what());
  } catch (...) {
    return fail("cannot write optical spectrum");
  }
}
