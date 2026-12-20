#include <openmx/scf/adaptive.h>
#include <openmx/scf/mixing.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>

namespace {
using Complex = std::complex<double>;
constexpr double four_pi = 4.0 * std::numbers::pi;
constexpr double tau_max = 4.e-5;
constexpr double safety = 2.0;

bool continuous(const OpenMXAdaptiveScf& a, int history) noexcept
{
  return a.last_mix && a.step == a.last_mix + 1 && history == a.last_history + 1;
}

double prior_error(const OpenMXAdaptiveScf& a, int row) noexcept
{
  const int solve = a.step - (a.method != OPENMX_SCF_MIX_DIIS_K) - row;
  return solve > 0 ? a.errors[solve % OPENMX_RESPONSE_ERRORS] : 0.0;
}

double predicted_norm(const double* t, double alpha) noexcept
{
  const double q2 = t[OPENMX_U2] + alpha * (alpha * t[OPENMX_V2] - 2 * t[OPENMX_UV]);
  return std::sqrt(std::max(q2, 0.0));
}

Complex read(const OpenMXScfComplexRow& x, std::size_t k)
{
  return {x.real[k], x.imag[k]};
}

// Diagonal regularized secant model. A zero charge mode has no Hartree
// response. The spin modes remain free, including uniform magnetization.
void mode_sums(const OpenMXAdaptiveScf& a, const OpenMXScfResponseGrid& h,
               std::size_t k, int mode, double* t)
{
  const double g2 = h.g2[k], w = h.weight[k];
  if (mode == 0 && g2 == 0.0) return;
  const double kernel = h.potential ? 1.0 :
      four_pi / (mode == 0 ? g2 : std::max(g2, h.minimum_g2));
  const double scale = kernel / h.grid_size;
  const double d0 = mode == 0 ? 1.0 + four_pi * a.derivative / (h.volume * g2) : 1.0;
  auto value = [&](auto member) {
    // Charge is the trace of the spin density. The conjugate potential is
    // the mean of the two spin potentials. Transverse spin is complex.
    if (mode == 2) return 2.0 * read(member(h.channel[2]), k);
    auto up = read(member(h.channel[0]), k);
    if (h.channels == 1) return (h.potential ? 1.0 : 2.0) * up;
    auto dn = read(member(h.channel[1]), k);
    return (h.potential ? 0.5 : 1.0) * (mode == 0 ? up + dn : up - dn);
  };
  auto x = [&](int j) {return value([j](const auto& c){return c.x[j];});};
  auto r = [&](int j) {return value([j](const auto& c){return c.r[j];}) / w;};
  const Complex xk = x(0), rk = r(0);
  Complex last_x = xk, last_r = rk;
  double xy = 0, xx = 0;
  for (int j=1; j<h.rows; ++j) {
    const auto next_x = x(j), next_r = r(j);
    const auto dx = last_x - next_x, dr = last_r - next_r;
    const double noise = 5.0 * (prior_error(a, j-1) + prior_error(a, j));
    if (scale * scale * std::norm(dr) > noise * noise) {
      const double omega = 1.0 / j;
      xy += omega * std::real(std::conj(dx) * dr);
      xx += omega * std::norm(dx);
    }
    last_x = next_x;
    last_r = next_r;
  }
  // Scale the regularizer with the observed signal, in FFT units.
  const double lambda = 0.01 * xx + 1.e-24 * (1.0 + std::norm(xk));
  const double response = std::clamp((lambda*d0 - xy)/(lambda + xx), 0.25*d0, 4.0*d0);
  const auto xbar = value([](const auto& c){return c.xbar;});
  const auto rbar = value([](const auto& c){return c.rbar;}) / w;
  const auto u = scale * (rk - response * (xbar - xk));
  const auto v = (scale * response / (h.precondition ? w : 1.0)) * rbar;
  t[OPENMX_R2] += std::norm(scale * rk);
  t[OPENMX_U2] += std::norm(u);
  t[OPENMX_UV] += std::real(std::conj(v) * u);
  t[OPENMX_V2] += std::norm(v);
  if (h.perturbed && g2 <= 4*h.minimum_g2) {
    Complex dx{},dr{};
    for (int j=1; j<h.perturbed; ++j) {
      dx+=h.delta[j]*(x(j)-xk);
      dr+=h.delta[j]*(r(j)-rk);
    }
    dx*=scale;
    dr*=scale/(h.precondition ? w : 1.0);
    t[OPENMX_SHIFT_XX]+=std::norm(dx);
    t[OPENMX_SHIFT_XR]+=std::real(std::conj(dx)*dr);
    t[OPENMX_SHIFT_RR]+=std::norm(dr);
  }
}
} // namespace

extern "C" void openmx_scf_adaptive_begin(OpenMXAdaptiveScf* a, int method, int eligible, double criterion)
{
  const int requested = a->requested, verbose = a->verbose;
  const int mixing_only = a->mixing_only;
  const double kernel = a->kernel;
  const double release_ratio = a->release_ratio;
  *a = {};
  a->verbose = verbose;
  a->kernel = kernel;
  a->release_ratio = release_ratio;
  a->requested = requested;
  a->mixing_only = mixing_only;
  a->method = method;
  a->criterion = criterion;
  if (!eligible || requested <= OPENMX_ADAPTIVE_OFF || requested > OPENMX_ADAPTIVE_SEQUENTIAL)
    return;
  if (method != OPENMX_SCF_MIX_DIIS_K && method != OPENMX_SCF_MIX_DIIS_V &&
      method != OPENMX_SCF_MIX_DIIS_H) return;
  a->mode = requested;
  // The Hartree proxy does not cover Hubbard or nonlocal matrix errors.
  if (mixing_only || method==OPENMX_SCF_MIX_DIIS_H) {
    if (requested==OPENMX_ADAPTIVE_OA) a->mode=OPENMX_ADAPTIVE_OFF;
    if (requested==OPENMX_ADAPTIVE_SEQUENTIAL) a->mode=OPENMX_ADAPTIVE_MIXING;
  }
}

extern "C" void openmx_scf_adaptive_step(OpenMXAdaptiveScf* a, int step, int method, double criterion, double beta)
{
  if (!a->mode) return;
  // Reset before dispatch, so that changing temperature never clears
  // the local observations between the GPU check and the MPI decision.
  if (a->method != method || a->step + 1 != step || a->criterion != criterion ||
      (a->step && a->beta != beta))
    openmx_scf_adaptive_begin(a, method, 1, criterion);
  a->beta = beta;
  a->step = step;
  if (a->plan.solve != step) a->plan = {};
  a->errors[step % OPENMX_RESPONSE_ERRORS] = 0;
  std::fill_n(a->local, OPENMX_OA_SUMS, 0.0);
  a->force_fp64 = openmx_scf_controls_oa(a) && (step == 1 || a->plan.fp64 ||
      !(a->derivative > 1.e-10) || !(a->tail<=1.e-9) || !(std::abs(a->electron_error)<=1.e-8));
}

extern "C" void openmx_scf_adaptive_spectrum(OpenMXAdaptiveScf* a,
    double derivative, double electron_error, double tail, double mu)
{
  a->mu = mu;
  a->derivative = derivative;
  a->electron_error = electron_error;
  a->tail = tail;
}

extern "C" int openmx_scf_adaptive_depth(const OpenMXAdaptiveScf* a, int history, int rows)
{
  const int depth = continuous(*a,history) ? a->depth+1 : 2;
  return std::min({std::max(0,rows),depth,int(OPENMX_RESPONSE_ROWS)});
}

extern "C" void openmx_scf_perturb_history(const OpenMXAdaptiveScf* a, OpenMXScfResponseGrid* h,
    int rows, const double* coefficients, const double* inverse, std::size_t stride, double kerker)
{
  h->perturbed=0;
  if (!a || rows<2 || rows>OPENMX_RESPONSE_HISTORY || !coefficients || !inverse ||
      stride<=std::size_t(rows) || !(h->minimum_g2>0)) return;
  // Choose worst aligned signs for the coefficient-weighted sum. One
  // additional orthogonal residual component adds d d^T to the KKT block.
  // This probes sensitivity, it is not a bound on the unknown grid error.
  const double w=std::sqrt((1+kerker*kerker)/(1+0.01*kerker*kerker));
  const double scale=h->potential ? 1.0 : four_pi/h->minimum_g2*(h->channels==1 ? 2 : 1);
  double d[OPENMX_RESPONSE_HISTORY], rhs=0;
  for (int i=0; i<rows; ++i) {
    d[i]=std::copysign(prior_error(*a,i)*w*h->grid_size/scale,coefficients[i]);
    rhs+=d[i]*coefficients[i];
  }
  if (rhs==0) return;
  // Sherman-Morrison gives exactly the perturbed solution without
  // mutating A or publishing another set of DIIS coefficients.
  double denominator=1;
  for (int i=0; i<rows; ++i) {
    h->delta[i]=0;
    for (int j=0; j<rows; ++j) h->delta[i]+=inverse[i*stride+j]*d[j];
    denominator+=d[i]*h->delta[i];
  }
  if (!(denominator>0 && std::isfinite(denominator+rhs))) {
    h->perturbed=-1;
    return;
  }
  for (int i=0; i<rows; ++i) h->delta[i]*=-rhs/denominator;
  h->perturbed=rows;
}

extern "C" void openmx_scf_response_sums(const OpenMXAdaptiveScf* a, const OpenMXScfResponseGrid* h,
    std::size_t first, std::size_t end, double* t)
{
  std::fill_n(t, OPENMX_RESPONSE_SUMS, 0.0);
  if (!h || !a || first > end || end > h->points || h->channels < 1 || h->channels > 3 ||
      h->rows < 1 || h->rows > OPENMX_RESPONSE_ROWS || !h->g2 || !h->weight ||
      h->perturbed < 0 || h->perturbed > OPENMX_RESPONSE_HISTORY ||
      !(h->grid_size > 0 && h->volume > 0 && h->minimum_g2 > 0) ||
      !(a->derivative >= 0 && std::isfinite(a->derivative))) {
    t[OPENMX_BAD_RESPONSE] = 1;
    return;
  }
  for (std::size_t k=first; k<end; ++k) {
    if (!(h->weight[k] > 0 && h->g2[k] >= 0 && std::isfinite(h->weight[k]+h->g2[k]))) { t[OPENMX_BAD_RESPONSE]=1; return; }
    for (int mode=0; mode<h->channels; ++mode) mode_sums(*a,*h,k,mode,t);
  }
  for (int i=0; i<OPENMX_RESPONSE_SUMS; ++i)
    if (!std::isfinite(t[i])) t[OPENMX_BAD_RESPONSE] = 1;
}

extern "C" OpenMXScfPrediction openmx_scf_predict(OpenMXAdaptiveScf* a, int history, int rows,
    const double* coefficients, double nominal, int keep_nominal, const double* t)
{
  OpenMXScfPrediction p{};
  p.alpha = p.candidate = nominal;
  if (!a || !a->mode || !a->step || a->last_mix == a->step) return p;
  const bool valid_history = continuous(*a,history);
  p.depth = openmx_scf_adaptive_depth(a,history,rows);
  p.previous_prediction = valid_history ? a->previous_prediction : 0;
  a->plan = {};
  a->last_mix = a->step;
  a->last_history = history;
  if (!valid_history) a->previous = 0;
  a->depth = 1;
  a->previous_prediction = 0;
  p.fallback = 1;
  if (!t || !coefficients || rows < 2 || rows > OPENMX_RESPONSE_HISTORY || t[OPENMX_BAD_RESPONSE] ||
      !(nominal>0 && std::isfinite(nominal)) ||
      !(t[OPENMX_R2] > 0.0 && t[OPENMX_U2] >= 0.0 && t[OPENMX_V2] > 1.e-30) ||
      !std::isfinite(t[OPENMX_R2]+t[OPENMX_U2]+std::abs(t[OPENMX_UV])+t[OPENMX_V2])) return p;
  p.residual = std::sqrt(t[OPENMX_R2]);
  for (int j=0; j<rows; ++j) {
    p.amplification += std::abs(coefficients[j]);
    p.uncertainty += std::abs(coefficients[j]) * prior_error(*a,j);
  }
  if (!std::isfinite(p.amplification) || !std::isfinite(p.uncertainty)) return p;
  p.nominal_prediction = predicted_norm(t,nominal);
  p.candidate = std::clamp(t[OPENMX_UV]/t[OPENMX_V2],0.05,1.0);
  const bool poor = p.previous_prediction > 0.0 && p.residual > 2*p.previous_prediction &&
                    p.residual > a->previous;
  // At small residuals the approximate diagonal model can slow down
  // Pulay convergence. A zero ratio retains the full-range experiment.
  p.released = keep_nominal ||
      (a->method != OPENMX_SCF_MIX_DIIS_H && p.residual <= a->release_ratio*a->initial);
  const bool adjust = !p.released &&
      (a->mode == OPENMX_ADAPTIVE_MIXING || a->mode == OPENMX_ADAPTIVE_SEQUENTIAL);
  const double trial_alpha = adjust ? p.candidate : nominal;
  p.sensitivity = std::sqrt(std::max(0.0,t[OPENMX_SHIFT_XX]+trial_alpha*
      (2*t[OPENMX_SHIFT_XR]+trial_alpha*t[OPENMX_SHIFT_RR])));
  const bool noisy = safety*(p.uncertainty+p.sensitivity) > 0.1*p.residual ||
                     !(std::abs(a->electron_error)<=1.e-8);
  if (poor || noisy || p.amplification > 100.0 || predicted_norm(t,p.candidate) >= p.residual) {
    // Shorten only the response model. Do not mutate the committed DIIS history.
    ++a->rejected;
    if (poor) ++a->poor_predictions;
    p.candidate = poor && !noisy ? std::clamp(0.5*nominal,0.05,1.0) : nominal;
  } else {
    p.fallback = 0;
    a->depth = p.depth;
  }
  if (adjust) {
    // The AO model fits a few directions only. Permit damping of the
    // native step, never an extrapolation outside its trust interval.
    p.alpha = a->method == OPENMX_SCF_MIX_DIIS_H
        ? std::clamp(p.candidate,0.5*nominal,nominal) : p.candidate;
  }
  p.prediction = predicted_norm(t,p.alpha);
  if (a->initial == 0) a->initial = p.residual;
  p.eta = std::clamp(0.1*std::sqrt(p.residual/a->initial),1.e-3,0.1);
  a->previous = p.residual;
  a->previous_prediction = p.prediction;
  ++a->predictions;
  auto& plan = a->plan;
  plan.solve = a->step + (a->method == OPENMX_SCF_MIX_DIIS_K);
  plan.warm = a->last_warm;
  plan.predicted = p.prediction;
  plan.alpha = p.alpha;
  plan.tolerance = std::min(tau_max,p.eta/(1+p.eta)*std::max(a->criterion,p.prediction));
  plan.corrections = (!p.fallback && plan.warm>=0 && a->samples[0] &&
                      safety*a->bound[0] <= plan.tolerance) ? 1 : 2;
  plan.fp64 = plan.corrections == 2 && a->samples[1] && safety*a->bound[1] > plan.tolerance;
  if (plan.solve == a->step && openmx_scf_controls_oa(a) && plan.fp64) a->force_fp64 = 1;
  return p;
}

extern "C" void openmx_scf_observe_error(OpenMXAdaptiveScf* a, int corrections, double error)
{
  if (corrections < 1 || corrections > 2 || error < 0 || !std::isfinite(error)) return;
  const int j = corrections-1;
  a->bound[j] = std::max(error,0.85*a->bound[j]);
  ++a->samples[j];
}
