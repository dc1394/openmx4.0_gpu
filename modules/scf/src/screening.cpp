#include <openmx/scf/screening.h>
#include <cmath>
#include <numbers>

extern "C" void openmx_scf_screening_begin(OpenMXScfScreening* s, int band, int spin, int method)
{
  if (!s) return;
  const int requested=s->requested, trace=s->trace, non_fermi=s->non_fermi;
  *s={};
  s->requested=requested;
  s->trace=trace;
  s->non_fermi=non_fermi;
  s->active=requested && band && (spin==0 || spin==1) && method==OPENMX_SCF_MIX_DIIS_K;
}

extern "C" void openmx_scf_screening_step(OpenMXScfScreening* s, int step)
{
  if (!s || !s->active) return;
  s->step=step;
  s->response={};
}

extern "C" void openmx_scf_screening_spectrum(OpenMXScfScreening* s, int step, double beta,
    double mu, double normalization, double electrons, double count, double slope, double tail)
{
  if (!s || !s->active) return;
  // A second solve replaces the first spectrum even on an invalid result.
  s->response={};
  if (step!=s->step || step<=0) return;
  if (!(beta>0 && normalization>0 && electrons>0 && count>=0 && slope>=0 &&
        std::isfinite(beta) && std::isfinite(normalization) && std::isfinite(electrons))) {
    s->response={step,-1.0,0.0,tail,mu};
    return;
  }
  s->response={step,beta*normalization*slope,normalization*count-electrons,tail,mu};
}

extern "C" double openmx_scf_volume_from_reciprocal(const double* a, const double* b, const double* c)
{
  const double det=a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])
                  +a[2]*(b[0]*c[1]-b[1]*c[0]);
  constexpr double two_pi=2.0*std::numbers::pi;
  return std::isfinite(det) && det!=0 ? two_pi*two_pi*two_pi/std::abs(det) : 0.0;
}

extern "C" OpenMXScreenDecision openmx_scf_screening_update(OpenMXScfScreening* s,
    int channels, double norm, double volume)
{
  if (!s || !s->active) return {0,OPENMX_SCREEN_STALE};
  const auto record=[&](OpenMXScreenResult reason, double k2=0.0) {
    ++s->counts[reason];
    return OpenMXScreenDecision{k2,reason};
  };
  if (s->step>0 && s->last_update==s->step) return record(OPENMX_SCREEN_DUPLICATE);
  s->last_update=s->step;
  if (s->non_fermi) return record(OPENMX_SCREEN_NON_FERMI);
  const auto& r=s->response;
  if (s->step<=0 || r.step!=s->step) return record(OPENMX_SCREEN_STALE);
  if (channels<1 || channels>2 || !std::isfinite(norm) || norm<0 ||
      !std::isfinite(r.mu) || !std::isfinite(r.derivative) || r.derivative<0 ||
      !std::isfinite(r.electron_error) || !std::isfinite(r.tail) || r.tail<0 || r.tail>1)
    return record(OPENMX_SCREEN_INVALID_SPECTRUM);
  if (std::abs(r.electron_error)>1.e-8) return record(OPENMX_SCREEN_ELECTRON_ERROR);
  if (r.tail>1.e-9) return record(OPENMX_SCREEN_PARTIAL_TAIL);
  if (norm>1.0) return record(OPENMX_SCREEN_LARGE_RESIDUAL);
  if (!(volume>0 && std::isfinite(volume))) return record(OPENMX_SCREEN_INVALID_VOLUME);
  const double k2=4.0*std::numbers::pi*r.derivative/volume;
  if (!(k2>0 && std::isfinite(k2))) return record(OPENMX_SCREEN_NO_RESPONSE);
  return record(OPENMX_SCREEN_APPLIED,k2);
}

extern "C" const char* openmx_scf_screening_reason(OpenMXScreenResult reason)
{
  switch (reason) {
    case OPENMX_SCREEN_APPLIED: return "applied";
    case OPENMX_SCREEN_NON_FERMI: return "non_fermi";
    case OPENMX_SCREEN_STALE: return "missing_or_stale";
    case OPENMX_SCREEN_DUPLICATE: return "duplicate";
    case OPENMX_SCREEN_LARGE_RESIDUAL: return "large_residual";
    case OPENMX_SCREEN_INVALID_SPECTRUM: return "invalid_spectrum";
    case OPENMX_SCREEN_ELECTRON_ERROR: return "electron_error";
    case OPENMX_SCREEN_PARTIAL_TAIL: return "partial_tail";
    case OPENMX_SCREEN_INVALID_VOLUME: return "invalid_volume";
    case OPENMX_SCREEN_NO_RESPONSE: return "no_response";
    default: return "unknown";
  }
}
