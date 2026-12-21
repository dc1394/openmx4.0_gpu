#include <openmx/scf/adaptive.h>
#include <openmx/scf/mixing.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace {
double cross_norm2(const double* x, const double* y, double* v)
{
  for (int i=0; i<3; ++i) v[i]=x[(i+1)%3]*y[(i+2)%3]-x[(i+2)%3]*y[(i+1)%3];
  return v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
}

void add_moments(double* sums, const double* v, const OpenMXScfTrial& t)
{
  for (int i=0; i<OPENMX_OA_MOMENTS; ++i) {
    // Weight the quadratic, but keep the derivatives and trace in electrons.
    const double factor = i<=OPENMX_OA_L2 ? t.scale*t.scale : 1.0;
    sums[i] += t.weight*factor*v[i];
  }
}

OpenMXScfInspection inspect_moments(const double* s, double derivative, double l2)
{
  OpenMXScfInspection out{};
  out.error=std::numeric_limits<double>::infinity();
  for (int i=0; i<OPENMX_OA_MOMENTS; ++i)
    if (!std::isfinite(s[i])) return out;
  // A local FP64 solve has D=0, not L=0. It contributes both to the
  // denominator of delta_mu and to the squared norm of delta_mu L.
  if (!(derivative>1.e-10 && std::isfinite(derivative) && l2>=0 && std::isfinite(l2)) ||
      s[OPENMX_OA_TAIL]>1.e-9)
    return out;
  const double mu=-s[OPENMX_OA_LE]/derivative;
  out.delta_mu=mu;
  out.charge_error=s[OPENMX_OA_TRACE]+mu*derivative;
  const double q2=s[OPENMX_OA_P2]+mu*(mu*l2-2*s[OPENMX_OA_PL]);
  if (std::isfinite(q2) && std::isfinite(out.charge_error)) {
    // Sum of normalized spin/k weights is two in the collinear solver.
    // This is a first-order proxy, not a certified error bound.
    out.error=std::sqrt(2*std::max(0.0,q2));
  }
  return out;
}
}

extern "C" double openmx_scf_cell_kernel(const double* x, const double* y, const double* z)
{
  // 4 pi / (Omega |G_min|^2), with the same shortest primitive reciprocal
  // vector as the Kerker mixer. The input vectors are in bohr.
  double cross[3];
  const double a=cross_norm2(y,z,cross);
  const double vol=std::abs(x[0]*cross[0]+x[1]*cross[1]+x[2]*cross[2]);
  const double b=cross_norm2(z,x,cross);
  const double c=cross_norm2(x,y,cross);
  const double least=std::min({a,b,c});
  return least>0 ? vol/(std::numbers::pi*least) : 0;
}

extern "C" int openmx_scf_controls_oa(const OpenMXAdaptiveScf* a)
{
  return a && (a->mode==OPENMX_ADAPTIVE_OA || a->mode==OPENMX_ADAPTIVE_SEQUENTIAL);
}

extern "C" int openmx_scf_audits_oa(const OpenMXAdaptiveScf* a)
{
  return a && !a->mixing_only && a->method!=OPENMX_SCF_MIX_DIIS_H &&
         (openmx_scf_controls_oa(a) || a->mode==OPENMX_ADAPTIVE_DIAGNOSTIC);
}

extern "C" int openmx_scf_trial_start(const OpenMXAdaptiveScf* a, OpenMXScfTrial* t, double weight,
                                      int n, double beta, double mu, int warm, int two_pass)
{
  *t={};
  if (!openmx_scf_audits_oa(a) || !(weight>0 && n>0 && a->kernel>0 && beta>0) ||
      !std::isfinite(weight+beta+mu+a->kernel)) return 0;
  const bool planned=a->plan.solve==a->step;
  t->enforce=openmx_scf_controls_oa(a);
  t->selection=a->experiment.selection;
  t->forecast=-1;
  if (t->selection==OPENMX_OA_PROJECTED)
    std::copy_n(a->experiment.model[warm!=0],OPENMX_MODEL_SIZE,t->model);
  t->requested=(t->enforce && t->selection==OPENMX_OA_LEGACY && planned && a->plan.warm==warm && a->plan.corrections==1) ? 1 : 2;
  t->warm=warm;
  t->two_pass=two_pass;
  t->weight=weight;
  t->beta=beta;
  t->mu=mu;
  t->tolerance=planned ? a->plan.tolerance : 4.e-5;
  t->scale=a->kernel*std::sqrt(double(n));
  return 1;
}

extern "C" void openmx_scf_trial_record(OpenMXAdaptiveScf* a, const OpenMXScfTrial* t, int success)
{
  auto* s=a->local;
  ++s[OPENMX_OA_CALLS];
  s[OPENMX_OA_TIME]+=t->seconds;
  s[OPENMX_OA_PROJECTED_COUNT]+=t->projected;
  s[OPENMX_OA_PROJECTION_TIME]+=t->projection_seconds;
  s[OPENMX_OA_ATTEMPTS]+=t->attempted;
  s[OPENMX_OA_IN_DOMAIN]+=t->forecast>0;
  s[OPENMX_OA_ADDED]+=t->retry;
  s[OPENMX_OA_WARM]+=t->warm;
  if (t->checked) add_moments(s+OPENMX_OA_FIRST,t->first,*t);
  if (!success || !t->checked) {
    ++s[OPENMX_OA_FAILED];
    if (t->two_pass) ++s[OPENMX_OA_DENSE_FAILED];
    return;
  }
  ++s[t->completed==1 ? OPENMX_OA_ONCE : OPENMX_OA_TWICE];
  s[OPENMX_OA_WEIGHT]+=t->weight;
  s[OPENMX_OA_MU]+=t->weight*t->mu;
  add_moments(s+OPENMX_OA_LAST,t->final,*t);
}

extern "C" OpenMXScfInspection openmx_scf_inspect(OpenMXAdaptiveScf* a, const double* s)
{
  if (!s[OPENMX_OA_CALLS] || !openmx_scf_audits_oa(a)) return {};
  const bool incomplete=s[OPENMX_OA_FAILED]>0 || std::abs(s[OPENMX_OA_WEIGHT]-2)>1.e-10;
  const auto* final=s+OPENMX_OA_LAST;
  const auto* initial=s+OPENMX_OA_FIRST;
  const double derivative=incomplete ? a->projection_derivative : -final[OPENMX_OA_L];
  const double l2=incomplete ? a->projection_l2 : final[OPENMX_OA_L2];
  auto result=inspect_moments(final,derivative,l2);
  const auto first=inspect_moments(initial,-initial[OPENMX_OA_L],initial[OPENMX_OA_L2]);
  result.first_error=first.error;
  const double tau=a->plan.solve==a->step ? a->plan.tolerance : 4.e-5;
  // Resident and staged solves use one preliminary chemical potential.
  // A shift larger than 1% of kBT can invalidate the Fermi derivatives
  // evaluated there. The density uses the final common Fermi level.
  if (s[OPENMX_OA_WEIGHT]>0) {
    const double mu=s[OPENMX_OA_MU]/s[OPENMX_OA_WEIGHT];
    result.thermal_shift=std::abs(a->beta*(a->mu-mu));
    if (incomplete && !(std::abs(a->beta*(a->projection_mu-mu))<=1.e-8 &&
         l2>=final[OPENMX_OA_L2]*(1.-1.e-10)))
      result.error=std::numeric_limits<double>::infinity();
  }
  const bool failed=!(2*result.error<=tau && std::abs(result.charge_error)<=1.e-8 &&
      result.thermal_shift<=0.01 && a->derivative>1.e-10 && std::abs(a->electron_error)<=1.e-8 && a->tail<=1.e-9);
  // With multiple passes, replacing a local vector does not replace the
  // eigenvalues used for the global occupations. Repeat both passes.
  result.retry=openmx_scf_controls_oa(a) && (s[OPENMX_OA_DENSE_FAILED]>0 ||
      (s[OPENMX_OA_WEIGHT]>0 && failed));
  // Do not apply the error of a reused basis to a fresh FP32 solve.
  // Different start types within one batch require a two-step calibration.
  const int warm=s[OPENMX_OA_WARM]==0 ? 0 : s[OPENMX_OA_WARM]==s[OPENMX_OA_CALLS] ? 1 : -1;
  if (warm!=a->last_warm) {
    a->samples[0]=a->samples[1]=0;
    a->bound[0]=a->bound[1]=0;
    a->last_warm=warm;
  }
  if (!incomplete && !result.retry && std::isfinite(first.error))
    openmx_scf_observe_error(a,1,first.error);
  else
    a->samples[0]=0;
  if (!incomplete && !s[OPENMX_OA_ONCE] && std::isfinite(result.error))
    openmx_scf_observe_error(a,2,result.error);
  if (!result.retry && !failed && s[OPENMX_OA_WEIGHT]>0 && std::isfinite(result.error))
    a->errors[a->step%OPENMX_RESPONSE_ERRORS]=result.error;
  return result;
}
