#include <openmx/scf/adaptive.h>
#include <openmx/scf/mixing.h>
#include "prediction.hpp"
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

double predicted_squared(const double* t, double alpha) noexcept
{
  const double q2 = t[OPENMX_U2] + alpha * (alpha * t[OPENMX_V2] - 2 * t[OPENMX_UV]);
  return std::max(q2, 0.0);
}

double displacement_squared(const double* t, double alpha) noexcept
{
  return std::max(0.0,t[OPENMX_SHIFT_XX]+alpha*(2*t[OPENMX_SHIFT_XR]+alpha*t[OPENMX_SHIFT_RR]));
}

Complex read(const OpenMXScfComplexRow& x, std::size_t k)
{
  return {x.real[k], x.imag[k]};
}

// Diagonal regularized secant model. A zero charge mode has no Hartree
// response. The spin modes remain free, including uniform magnetization.
void mode_sums(const OpenMXAdaptiveScf& a, const OpenMXScfResponseGrid& h,
               std::size_t k, int mode, double screening_squared, double* t)
{
  const double g2 = h.g2[k], w = h.weight[k];
  if (mode == 0 && g2 == 0.0) return;
  double* const report=t;
  const bool magnetic=mode==1 && openmx_scf_split_spin(&a,&h);
  if (magnetic) t+=OPENMX_MAGNETIC;
  const double kernel = h.potential || (magnetic && a.experiment.constant_metric) ? 1.0 :
      four_pi / (mode == 0 ? g2 : std::max(g2, h.minimum_g2));
  const double scale = kernel / h.grid_size;
  const double d0 = mode == 0 ? 1.0 + four_pi * a.derivative / (h.volume * g2) :
      magnetic && a.experiment.magnetic_prior>0 ? a.experiment.magnetic_prior : 1.0;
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
  const double range = magnetic && a.experiment.fixed_range ? 1.0 : d0;
  const double response = std::clamp((lambda*d0 - xy)/(lambda + xx), 0.25*range, 4.0*range);
  if (a.experiment.trace) {
    // Unweighted RMS in density (K) or potential (V) units. Separate
    // pure in-plane and surface-normal waves for orthogonal slab cells.
    const double r2=std::norm(rk/h.grid_size);
    if (g2<=4*h.minimum_g2) report[mode==0 ? OPENMX_LOW_N : OPENMX_LOW_M]+=r2;
    if (mode==1 && g2==0) report[OPENMX_M_ZERO]+=rk.real()/h.grid_size;
    if (h.channels==1 && !h.potential && a.autopath.minimum_g2>0) {
      // Preserve the unregularized sufficient statistics. Using the
      // clipped response to test its own thermal prior would bias this
      // comparison, particularly for sparsely sampled metallic cells.
      const double scale2=1.0/(h.grid_size*h.grid_size);
      const auto add=[&](int bin) {
        auto* sums=report+OPENMX_SECANT_BEGIN+bin*OPENMX_SECANT_STRIDE;
        sums[OPENMX_SECANT_XX]+=xx*scale2;
        sums[OPENMX_SECANT_MINUS_XR]-=xy*scale2;
        sums[OPENMX_SECANT_PRIOR_XX]+=d0*xx*scale2;
        sums[OPENMX_SECANT_RESIDUAL]+=r2;
      };
      const double gmin=a.autopath.minimum_g2*(1+64*std::numeric_limits<double>::epsilon());
      if (g2<=2*gmin) add(OPENMX_SECANT_LONG);
      else if (g2<=4*gmin) add(OPENMX_SECANT_MIDDLE);
      else if (g2<=16*gmin) add(OPENMX_SECANT_SHORT);
      if (h.plane_size) {
        const auto global=h.offset+k;
        if (global<h.plane_size && g2<=4*h.plane_g2) add(OPENMX_SECANT_PLANE);
        else if (global%h.plane_size==0 && g2<=4*h.normal_g2) add(OPENMX_SECANT_AXIS);
      }
    }
    if (mode==0 && h.plane_size) {
      const auto global=h.offset+k;
      if (global<h.plane_size && g2<=4*h.plane_g2) {
        report[OPENMX_PLANE_R2]+=r2;
        report[OPENMX_PLANE_DR2]+=response*r2;
      } else if (global%h.plane_size==0 && g2<=4*h.normal_g2) {
        report[OPENMX_NORMAL_R2]+=r2;
        report[OPENMX_NORMAL_DR2]+=response*r2;
      }
    }
  }
  const auto xbar = value([](const auto& c){return c.xbar;});
  const auto rbar = value([](const auto& c){return c.rbar;}) / w;
  if (a.experiment.trace && mode==0 && !h.potential) {
    // The additional screen acts on the correction, not the extrapolant.
    // Evaluate 1-P directly to retain small changes in weakly screened cells.
    const double d2=std::norm(rbar)/(h.precondition ? w*w : 1.0);
    const double fraction=std::min(screening_squared/(g2+screening_squared),
                                   1-a.experiment.screening.floor);
    report[OPENMX_DIRECTION_R2]+=d2;
    report[OPENMX_SUPPRESSED_R2]+=d2*fraction*fraction;
  }
  const auto u = scale * (rk - response * (xbar - xk));
  const double divisor = h.precondition ? w :
      (mode==0 ? openmx_scf_bounded_divisor(g2,screening_squared,a.experiment.screening.floor) : 1.0);
  const auto v = (scale * response / divisor) * rbar;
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
    dr*=scale/divisor;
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
  const auto experiment = a->experiment;
  *a = {};
  a->experiment = experiment;
  a->prior_r2 = -1;
  a->verbose = verbose;
  a->kernel = kernel;
  a->release_ratio = release_ratio;
  a->requested = requested;
  a->mixing_only = mixing_only;
  a->method = method;
  a->criterion = criterion;
  if (!eligible || requested < OPENMX_ADAPTIVE_OFF || requested > OPENMX_ADAPTIVE_SEQUENTIAL)
    return;
  if (method != OPENMX_SCF_MIX_DIIS_K && method != OPENMX_SCF_MIX_DIIS_V &&
      method != OPENMX_SCF_MIX_DIIS_H) return;
  a->mode = requested;
  if (!requested && experiment.trace) {
    a->mode = OPENMX_ADAPTIVE_DIAGNOSTIC;
    a->mixing_only = 1;
  }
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
      (a->step && a->beta != beta)) {
    const int reference=a->reference_from, trim=a->trim_from;
    const auto autopath=a->autopath;
    const auto screening=a->screening;
    openmx_scf_adaptive_begin(a, method, 1, criterion);
    // Preserve the per-calculation totals and cell cache only. There is
    // no valid observation history across a method or temperature change.
    a->autopath=autopath;
    a->autopath.window={};
    // The single-shot rule is fixed for this SCF cycle. A restart of
    // the predictor does not turn it back into an online selector.
    a->screening=screening;
    a->reference_from=reference;
    a->trim_from=trim;
  }
  a->beta = beta;
  a->step = step;
  if (a->plan.solve != step) a->plan = {};
  a->errors[step % OPENMX_RESPONSE_ERRORS] = 0;
  a->projection_derivative=0;
  a->projection_l2=-1;
  a->thermal={};
  a->spectrum_step=0;
  a->autopath.reductions=0;
  std::fill_n(a->autopath.seconds, OPENMX_AUTOPATH_TIMES, 0.0);
  std::fill_n(a->refine_counts, OPENMX_SCF_REFINE_COUNTS, 0);
  std::fill_n(a->local, OPENMX_OA_SUMS, 0.0);
  a->force_fp64 = openmx_scf_controls_oa(a) && (step == 1 || a->plan.fp64 ||
      !(a->derivative > 1.e-10) || !(a->tail<=1.e-9) || !(std::abs(a->electron_error)<=1.e-8));
}

extern "C" void openmx_scf_adaptive_spectrum(OpenMXAdaptiveScf* a,
    double derivative, double electron_error, double tail, double mu)
{
  // A second solve at the same SCF number invalidates the first T/2T
  // diagnostic too. Only the solver with the adopted spectrum can refill it.
  a->thermal={};
  a->spectrum_step=a->step;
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

extern "C" int openmx_scf_screening_valid(const OpenMXScfScreeningOptions* p)
{
  return p && p->scale>0 && p->fixed>=0 && p->cap>=0 && p->electrons>=0 &&
      std::isfinite(p->scale) && std::isfinite(p->fixed) && std::isfinite(p->cap) &&
      std::isfinite(p->electrons) && !(p->free_electron && p->fixed>0) &&
      (!p->electrons || p->free_electron || p->rule) &&
      p->floor>=0 && p->floor<=1 && (!p->floor || p->free_electron) &&
      (p->scope==OPENMX_SCOPE_LEGACY ||
       (p->scope>=OPENMX_SCOPE_BULK_METAL && p->scope<=OPENMX_SCOPE_UNKNOWN &&
        p->rule && p->free_electron));
}

extern "C" int openmx_scf_scope_permits(const OpenMXScfScreeningOptions* p, int spin)
{
  // The domain is an explicit declaration, never inferred from the SCF gap.
  return p && (p->scope==OPENMX_SCOPE_LEGACY ||
    (p->scope==OPENMX_SCOPE_BULK_METAL && !spin && p->rule && p->free_electron &&
     p->electrons>0 && std::isfinite(p->electrons)));
}

extern "C" double openmx_scf_free_k2(double electrons, double volume)
{
  if (!(electrons>0 && volume>0)) return 0;
  constexpr double pi=std::numbers::pi;
  const double k2=(4/pi)*std::cbrt(3*pi*pi*(electrons/volume));
  return std::isfinite(k2) ? k2 : 0;
}

extern "C" int openmx_scf_screen_only(const OpenMXAdaptiveScf* a)
{
  // Explicit trace still supports the older secant control. The single-shot
  // rule never estimates a width, even in a diagnostic run.
  return a && a->mode==OPENMX_ADAPTIVE_MIXING && a->method==OPENMX_SCF_MIX_DIIS_K &&
      a->autopath.enabled && !a->autopath.mode && a->experiment.charge_screening &&
      a->experiment.autopath.width==OPENMX_WIDTH_NONE &&
      (!a->experiment.trace || a->experiment.screening.rule);
}

extern "C" int openmx_scf_needs_spectrum(const OpenMXAdaptiveScf* a)
{
  if (!a || !a->mode) return 0;
  if (a->autopath.mode==OPENMX_AUTOPATH_ON && a->autopath.window.locked &&
      a->autopath.window.path==OPENMX_PATH_A && !a->experiment.trace) return 0;
  if (!openmx_scf_screen_only(a)) return 1;
  if (a->autopath.iteration<a->autopath.pulay_start) return 0;
  const auto& e=a->experiment.screening;
  return !e.rule || !a->screening.decided ||
         (a->screening.selected && !e.free_electron && !e.fixed);
}

extern "C" void openmx_scf_select_screening(OpenMXAdaptiveScf* a, double volume, double min_g2)
{
  auto& s=a->screening;
  if (s.decided) return;
  s.decided=1;
  const auto& e=a->experiment.screening;
  s.free_k2=openmx_scf_free_k2(e.electrons>0 ? e.electrons : s.electrons, volume);
  if (min_g2>0 && std::isfinite(min_g2+s.free_k2))
    s.suppression=s.free_k2/(min_g2+s.free_k2);
  if (a->step<=0 || a->step!=a->spectrum_step || a->experiment.non_fermi ||
      !(s.free_k2>0 && a->derivative>=0 && std::abs(a->electron_error)<=1.e-8 &&
        a->tail>=0 && a->tail<=1.e-9)) return;
  const double thermal=four_pi*a->derivative/volume;
  if (!std::isfinite(thermal)) return;
  s.thermal=thermal;
  s.selected=thermal>=0.1*s.free_k2 && s.suppression>=0.80;
}

extern "C" double openmx_scf_screening_squared(const OpenMXAdaptiveScf* a,
                                                const OpenMXScfResponseGrid* h)
{
  // Leave the native large-residual safeguard, Pulay coefficients and
  // magnetic residual alone. Both the predictor and update call this routine.
  if (h->disable_screening || !a->experiment.charge_screening || h->channels<1 || h->channels>2 ||
      a->method!=OPENMX_SCF_MIX_DIIS_K || h->potential || h->precondition ||
      (a->mode!=OPENMX_ADAPTIVE_MIXING && a->mode!=OPENMX_ADAPTIVE_SEQUENTIAL) ||
      !(h->volume>0 && std::isfinite(h->volume))) return 0;
  const auto& e=a->experiment.screening;
  const auto& s=a->screening;
  if (e.rule && (!s.decided || !s.selected)) return 0;
  if (!(e.rule && (e.free_electron || e.fixed>0)) &&
      (a->spectrum_step!=a->step || !(std::abs(a->electron_error)<=1.e-8))) return 0;
  double k2=e.fixed;
  if (e.free_electron) k2=e.rule ? s.free_k2 :
      openmx_scf_free_k2(e.electrons>0 ? e.electrons : s.electrons,h->volume);
  else if (!e.fixed) k2=four_pi*a->derivative/h->volume;
  k2*=e.scale==0 ? 1.0 : e.scale;
  if (!(k2>0 && std::isfinite(k2))) return 0;
  return e.cap>0 ? std::min(k2,e.cap) : k2;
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
  if (openmx_scf_split_spin(a,h)) t[OPENMX_SPLIT]=double(end-first);
  const double screening_squared=openmx_scf_screening_squared(a,h);
  for (std::size_t k=first; k<end; ++k) {
    if (!(h->weight[k] > 0 && h->g2[k] >= 0 && std::isfinite(h->weight[k]+h->g2[k]))) { t[OPENMX_BAD_RESPONSE]=1; return; }
    for (int mode=0; mode<h->channels; ++mode) mode_sums(*a,*h,k,mode,screening_squared,t);
  }
  for (int i=0; i<OPENMX_RESPONSE_MODEL; ++i)
    if (!std::isfinite(t[i])) t[OPENMX_BAD_RESPONSE] = 1;
}

extern "C" OpenMXScfPrediction openmx_scf_predict(OpenMXAdaptiveScf* a, int history, int rows,
    const double* coefficients, double nominal, int keep_nominal, const double* t)
{
  return openmx::scf::predict(a,history,rows,coefficients,nominal,keep_nominal,t,0);
}

OpenMXScfPrediction openmx::scf::predict(OpenMXAdaptiveScf* a, int history, int rows,
    const double* coefficients, double nominal, int keep_nominal, const double* t, double lower)
{
  OpenMXScfPrediction p{};
  p.reasons=OPENMX_REJECT_INVALID;
  p.trial=p.trial_m=p.trial_prediction=-1;
  p.alpha = p.alpha_m = p.candidate = p.candidate_m = nominal;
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
      !(nominal>0 && std::isfinite(nominal)) || !(lower>=0 && lower<=nominal)) return p;
  const bool split=t[OPENMX_SPLIT]>0 && a->method==OPENMX_SCF_MIX_DIIS_K && a->experiment.spin_mix;
  const double* m=t+OPENMX_MAGNETIC;
  const auto valid=[](const double* block) {
    for (int j=0;j<OPENMX_RESPONSE_BLOCK;++j) if (!std::isfinite(block[j])) return false;
    return block[OPENMX_R2]>=0 && block[OPENMX_U2]>=0 && block[OPENMX_V2]>=0;
  };
  if (!valid(t) || (split && !valid(m))) return p;
  const double r2=t[OPENMX_R2]+(split ? m[OPENMX_R2] : 0);
  if (!(r2>0 && std::isfinite(r2)) ||
      !(t[OPENMX_V2]>1.e-30 || (split && m[OPENMX_V2]>1.e-30))) return p;
  p.residual = std::sqrt(r2);
  if (split) p.residual_m=std::sqrt(m[OPENMX_R2]);
  const auto q=[&](double n, double spin) {
    return std::sqrt(predicted_squared(t,n)+(split ? predicted_squared(m,spin) : 0));
  };
  for (int j=0; j<rows; ++j) {
    p.amplification += std::abs(coefficients[j]);
    p.uncertainty += std::abs(coefficients[j]) * prior_error(*a,j);
  }
  if (!std::isfinite(p.amplification) || !std::isfinite(p.uncertainty)) return p;
  p.nominal_prediction = q(nominal,nominal);
  if (t[OPENMX_V2]>1.e-30)
    p.candidate = std::clamp(t[OPENMX_UV]/t[OPENMX_V2],lower>0 ? lower : 0.05,lower>0 ? nominal : 1.0);
  if (split && m[OPENMX_V2]>1.e-30)
    p.candidate_m = std::clamp(m[OPENMX_UV]/m[OPENMX_V2],0.05,
        a->experiment.spin_mix==OPENMX_SPIN_EXTENDED ? 1.6 : 1.0);
  if (!split) p.candidate_m=p.candidate;
  // Fixed controls replace only the proposed widths. Keep release, noise,
  // prediction, coefficient and component safeguards on the actual proposal.
  if (split && a->experiment.fixed_width[0]>0 && a->experiment.fixed_width[1]>0) {
    p.candidate=std::clamp(a->experiment.fixed_width[0],0.05,1.0);
    p.candidate_m=std::clamp(a->experiment.fixed_width[1],0.05,
                             a->experiment.spin_mix==OPENMX_SPIN_EXTENDED ? 1.6 : 1.0);
  }
  p.trial=p.candidate;
  p.trial_m=p.candidate_m;
  p.trial_prediction=q(p.trial,p.trial_m);
  const bool poor = p.previous_prediction > 0.0 && p.residual > 2*p.previous_prediction &&
                    p.residual > a->previous;
  // At small residuals the approximate diagonal model can slow down
  // Pulay convergence. A zero ratio retains the full-range experiment.
  const bool control=a->autopath.enabled && a->method==OPENMX_SCF_MIX_DIIS_K && !split;
  const auto& options=a->experiment.autopath;
  p.natural=a->method!=OPENMX_SCF_MIX_DIIS_H && p.residual<=a->release_ratio*a->initial;
  p.forced=keep_nominal || (control && (options.width==OPENMX_WIDTH_NONE ||
      (options.width==OPENMX_WIDTH_FIRST && a->initial>0) ||
      (options.width==OPENMX_WIDTH_LATER && !a->initial)));
  p.released=p.forced || p.natural;
  const bool adjust = !p.released &&
      (a->mode == OPENMX_ADAPTIVE_MIXING || a->mode == OPENMX_ADAPTIVE_SEQUENTIAL);
  const double trial_alpha = adjust ? p.candidate : nominal;
  p.sensitivity = std::sqrt(displacement_squared(t,trial_alpha) +
      (split ? displacement_squared(m,adjust ? p.candidate_m : nominal) : 0));
  const bool noisy = safety*(p.uncertainty+p.sensitivity) > 0.1*p.residual ||
                     !(std::abs(a->electron_error)<=1.e-8);
  p.reasons=(poor ? OPENMX_REJECT_POOR : 0) | (noisy ? OPENMX_REJECT_NOISE : 0) |
      (p.amplification>100.0 ? OPENMX_REJECT_AMPLIFICATION : 0) |
      (!(p.trial_prediction<p.residual) ? OPENMX_REJECT_RESIDUAL : 0);
  if (!p.reasons && control && options.gain>0 &&
      !(p.trial_prediction<(1-options.gain)*p.nominal_prediction))
    p.reasons=OPENMX_REJECT_GAIN;
  if (p.reasons) {
    // Shorten only the response model. Do not mutate the committed DIIS history.
    ++a->rejected;
    if (poor) ++a->poor_predictions;
    p.candidate = poor && !noisy && !split ? std::clamp(0.5*nominal,0.05,1.0) : nominal;
    p.candidate_m=p.candidate;
  } else {
    p.fallback = 0;
    a->depth = p.depth;
  }
  if (adjust) {
    // The AO model fits a few directions only. Permit damping of the
    // native step, never an extrapolation outside its trust interval.
    p.alpha = a->method == OPENMX_SCF_MIX_DIIS_H
        ? std::clamp(p.candidate,std::max(0.5*nominal,lower),nominal) : p.candidate;
    p.alpha_m = split ? p.candidate_m : p.alpha;
  }
  p.prediction = q(p.alpha,p.alpha_m);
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
  plan.corrections = (a->experiment.selection==OPENMX_OA_LEGACY && !p.fallback && plan.warm>=0 && a->samples[0] &&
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

/* Predict the ordinary *two-part* stopping condition. This function only
   requests an earlier change of precision. It cannot authorize a stop. */
extern "C" int openmx_scf_confirm_forecast(OpenMXScfTrend *t, int horizon, int step,
    double delta, double norm, double criterion, double beta, int interrupted)
{
  if (horizon<1 || horizon>3 || step<2 || interrupted ||
      !(delta>0 && norm>0 && criterion>0 && beta>0) ||
      !std::isfinite(delta+norm+criterion+beta)) {
    *t={};
    return 0;
  }
  if (t->last+1!=step || t->beta!=beta || t->criterion!=criterion || t->horizon!=horizon)
    *t={};
  t->last=step;
  t->beta=beta;
  t->criterion=criterion;
  t->horizon=horizon;
  // Differences of logs avoid overflow in ratios of small positive values.
  const double values[2]={std::log(delta)-std::log(criterion),
                          std::log(norm)-std::log(criterion)-std::log(10.)};
  bool possible=t->count>=3;
  for (int j=0;j<2;++j) {
    auto *x=t->series[j];
    for (int i=0;i<3;++i) x[i]=x[i+1];
    x[3]=values[j];
    if (t->count<3) continue;
    double rates[3]={x[1]-x[0],x[2]-x[1],x[3]-x[2]};
    std::sort(rates,rates+3);
    // With two negative slopes the far endpoint determines whether
    // both conditions pass at a common point inside the horizon.
    if (!(rates[1]<0 && x[3]+horizon*rates[1]<0)) possible=false;
  }
  if (t->count<4) ++t->count;
  const int request=possible && t->previous;
  t->previous=possible;
  return request;
}
