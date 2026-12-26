#include <openmx/scf/adaptive.h>
#include <cmath>
#include <limits>
#include <numbers>

namespace {
// Decision threshold and the absolute resolution of the diagnostic.
// The uncertainty interval must also be wholly on one side of the gate.
constexpr double rho_limit = 1.4;
constexpr double rho_resolution = 1.e-4;
}

extern "C" int openmx_scf_autopath_valid(const OpenMXAutoPathOptions* p)
{
  if (!p || p->mode<OPENMX_AUTOPATH_OFF || p->mode>OPENMX_AUTOPATH_ON ||
      p->width<OPENMX_WIDTH_ALL || p->width>OPENMX_WIDTH_LATER ||
      !(0<=p->gain && p->gain<1) || (p->single!=0 && p->single!=1)) return 0;
  if (p->mode && (p->width!=OPENMX_WIDTH_ALL || p->gain!=0)) return 0;
  if (!p->mode && !p->s1 && !p->s2) return !p->single;
  return 0<p->s1 && p->s1<p->s2 && p->s2<1 && (p->mode || !p->single);
}

extern "C" void openmx_scf_thermal_add(OpenMXScfThermal* t, const double* energies,
    int bands, int basis, double mu, double beta, double weight)
{
  if (!t || !weight) return;
  if (!energies || bands<=0 || bands>basis || !(beta>0 && weight>0) ||
      !std::isfinite(mu) || !std::isfinite(beta) || !std::isfinite(weight) ||
      (t->bands && (bands!=t->bands || basis!=t->basis))) {
    t->invalid=1;
    return;
  }
  t->bands=bands;
  t->basis=basis;
  double dt=0, d2t=0, edge=0;
  for (int i=0; i<bands; ++i) {
    if (!std::isfinite(energies[i])) { t->invalid=1; return; }
    // Before FermiFunc clipping. exp(-|x|) avoids cancellation below mu.
    const double e=std::exp(-0.5*beta*std::abs(energies[i]-mu));
    const double ee=e*e;
    dt+=ee/((1+ee)*(1+ee));
    edge=e/((1+e)*(1+e));
    d2t+=edge;
  }
  const double prefactor=beta*weight;
  t->dt+=prefactor*dt;
  t->d2t+=0.5*prefactor*d2t;
  t->scale+=prefactor*basis;
  // Ascending spectrum. Above mu the slope is monotone, so this
  // bounds the entire omitted tail even for a degenerate band edge.
  if (bands<basis) {
    if (!(energies[bands-1]>mu)) t->invalid=1;
    t->omitted+=0.5*prefactor*(basis-bands)*edge;
  }
}

extern "C" double openmx_scf_thermal_ratio(const OpenMXScfThermal* t)
{
  constexpr double eps=std::numeric_limits<double>::epsilon();
  if (!t || t->invalid || t->bands<=0 || !(t->dt>=0 && t->scale>0 && t->d2t>64*eps*t->scale &&
      t->omitted>=0 && std::isfinite(t->omitted) && std::isfinite(t->d2t))) return -1;
  const double rho=t->dt/t->d2t;
  if (!(rho>=0 && rho<=2)) return -1;
  if (t->omitted>0) {
    // For each omitted level 0 <= d(T) <= 2*d(2T). If e bounds
    // sum_missing d(2T) / sum_known d(2T), the complete ratio lies
    // between rho/(1+e) and (rho+2e)/(1+e), even with degeneracies.
    // Judge the resolution of the ratio, not the denominator in isolation.
    const double e=t->omitted/t->d2t;
    if (!std::isfinite(e) || 2*e/(1+e)>rho_resolution) return -1;
    if (rho/(1+e)<=rho_limit && (rho+2*e)/(1+e)>rho_limit) return -1;
  }
  return rho;
}

extern "C" OpenMXAutoPathSignal openmx_scf_autopath_signal(const OpenMXAdaptiveScf* a,
                                                            double volume, double min_g2)
{
  OpenMXAutoPathSignal signal{0,-1,-1,-1};
  if (!a || a->step<=0 || a->step!=a->spectrum_step ||
      !(a->derivative>=0 && volume>0 && std::isfinite(volume))) return signal;
  signal.rho=openmx_scf_thermal_ratio(&a->thermal);
  const double raw=4.0*std::numbers::pi*a->derivative/volume;
  if (!std::isfinite(raw)) return signal;
  signal.raw_k2=raw;
  if (!(min_g2>0 && std::isfinite(min_g2+raw))) return signal;
  signal.suppression=raw/(min_g2+raw);
  signal.valid=raw>0 && std::abs(a->electron_error)<=1.e-8 && a->tail>=0 && a->tail<=1.e-9;
  return signal;
}

extern "C" const char* openmx_scf_autopath_reason(int reason)
{
  static constexpr const char* names[]={"fixed","waiting","first","missing","temperature",
      "ratio","pending","selected","timeout","held","retired","disagreement","gap","residual"};
  return reason>=0 && reason<int(sizeof names/sizeof names[0]) ? names[reason] : "unknown";
}

extern "C" OpenMXAutoPathDecision openmx_scf_autopath_observe(OpenMXAutoPathWindow* w,
    const OpenMXAutoPathOptions* p, OpenMXAutoPathSignal signal, int screening,
    int step, int history, int rows, double norm, double derivative)
{
  OpenMXAutoPathDecision d{OPENMX_PATH_A,OPENMX_PATH_WAIT,0,0,-1};
  const bool gap=w->step && (step!=w->step+1 || history!=w->history+1);
  const bool eligible=step>0 && history>0 && rows>=2 && norm>=0 && norm<=1;
  const bool available=eligible && signal.valid && signal.suppression>=0 && signal.suppression<=1
      && derivative>0 && std::isfinite(derivative);
  if (!w->opportunities && !eligible) return d;
  if (!w->locked) ++w->opportunities;
  if (w->derivative>0 && available && !gap) d.ratio=derivative/w->derivative;
  w->step=step;
  w->history=history;
  w->derivative=available ? derivative : 0;

  if (gap) d.reason=OPENMX_PATH_GAP;
  else if (!eligible) d.reason=OPENMX_PATH_RESIDUAL;
  else if (!available || !openmx_scf_autopath_valid(p)) d.reason=OPENMX_PATH_INVALID;
  else if (!(signal.rho>=0 && signal.rho<=rho_limit)) d.reason=OPENMX_PATH_TEMPERATURE;
  else if (d.ratio<0) d.reason=OPENMX_PATH_FIRST;
  else if (!(d.ratio>=0.8 && d.ratio<=1.25)) d.reason=OPENMX_PATH_RATIO;
  else {
    d.valid=1;
    d.candidate=signal.suppression<p->s1 ? OPENMX_PATH_A :
                screening && signal.suppression>=p->s2 ? OPENMX_PATH_K0S : OPENMX_PATH_K0;
    d.reason=OPENMX_PATH_PENDING;
  }

  if (w->locked) {
    if (w->path!=OPENMX_PATH_A && !d.valid) {
      w->path=OPENMX_PATH_A;
      d.reset=1;
    } else d.reason=w->path==OPENMX_PATH_A ? OPENMX_PATH_RETIRED : OPENMX_PATH_HOLD;
    return d;
  }
  w->streak=d.valid ? (w->previous_candidate==d.candidate ? w->streak+1 : 1) : 0;
  w->previous_candidate=d.candidate;
  if (w->streak>=(p->single ? 1 : 2)) {
    w->locked=1;
    w->path=d.candidate;
    d.reason=OPENMX_PATH_CHOSEN;
    d.reset=1;
  } else if (w->opportunities>=4) {
    w->locked=1;
    w->path=OPENMX_PATH_A;
    d.reason=OPENMX_PATH_TIMEOUT;
    d.reset=1;
  }
  return d;
}

extern "C" void openmx_scf_reset_response(OpenMXAdaptiveScf* a)
{
  // No changes to the DIIS history, precision plan or spectrum.
  a->last_mix=a->last_history=a->depth=0;
  a->initial=a->previous=a->previous_prediction=0;
  a->plan={};
}
