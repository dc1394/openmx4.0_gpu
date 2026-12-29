#include <openmx/scf/nc_prediction.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <array>
#include <memory>
#include <vector>

namespace {
bool sorted_finite(const double *a, int n) {
  if (!a) return false;
  for (int i=0; i<n; ++i)
    if (!std::isfinite(a[i]) || (i && a[i]<a[i-1])) return false;
  return true;
}
}  // namespace

extern "C" int openmx_scf_nc_integrate(size_t count, double dv, const double *up,
                                        const double *dn, const double *re, const double *im,
                                        OpenMXNCIntegral *out) {
  if (!out || !(dv>0.) || !std::isfinite(dv) || (count && (!up || !dn || !re || !im))) return 0;
  OpenMXNCIntegral s{};
  for (size_t i=0; i<count; ++i) {
    const double z = up[i]-dn[i];
    const double transverse = 2.*std::hypot(re[i],im[i]);
    s.transverse += transverse;
    s.magnitude += std::hypot(transverse,z);
    s.z += z;
  }
  s.transverse *= dv;
  s.magnitude *= dv;
  s.z *= dv;
  if (!std::isfinite(s.transverse) || !std::isfinite(s.magnitude) || !std::isfinite(s.z)) return 0;
  *out = s;
  return 1;
}

extern "C" const char *openmx_scf_nc_reason(int reason) {
  switch (reason) {
    case OPENMX_NC_PREDICT: return "eligible";
    case OPENMX_NC_UNSUPPORTED: return "unsupported";
    case OPENMX_NC_INVALID: return "invalid";
    case OPENMX_NC_REVERSED: return "reversed";
    case OPENMX_NC_ZERO_SPIN: return "small_moment";
    case OPENMX_NC_TRANSVERSE: return "transverse";
    case OPENMX_NC_OCCUPIED_TAIL: return "occupied_tail";
    case OPENMX_NC_STATE_COUNT: return "insufficient_states";
    case OPENMX_NC_ITERATION_LIMIT: return "iteration_limit";
    case OPENMX_NC_GROWTH: return "residual_growth";
    case OPENMX_NC_READY: return "return_to_nc";
    default: return "unknown";
  }
}

extern "C" int openmx_scf_nc_gate(const OpenMXNCIntegral *s, int supported, int reversed,
                                  double *eta) {
  if (!eta) return OPENMX_NC_INVALID;
  *eta = std::numeric_limits<double>::quiet_NaN();
  if (!s || !(s->magnitude>0.) || !std::isfinite(s->magnitude) || !std::isfinite(s->z) ||
      !(s->transverse>=0. && s->transverse<=s->magnitude)) return OPENMX_NC_INVALID;
  *eta = s->transverse/s->magnitude;
  if (!supported) return OPENMX_NC_UNSUPPORTED;
  if (reversed) return OPENMX_NC_REVERSED;
  if (s->z<=1.e-3) return OPENMX_NC_ZERO_SPIN;
  return *eta<=.05 ? OPENMX_NC_PREDICT : OPENMX_NC_TRANSVERSE;
}

extern "C" int openmx_scf_nc_merge(int n, int requested, int capacity, const double *up,
                                   const double *dn, double tolerance, OpenMXNCColumn *out) {
  if (n<1 || n>INT_MAX/2 || requested<1 || requested>2*n || capacity<requested || !out ||
      tolerance<0. || !std::isfinite(tolerance) || !sorted_finite(up,n) || !sorted_finite(dn,n))
    return 0;
  int i=0, j=0, count=0;
  while (i<n || j<n) {
    const bool take_up = j==n || (i<n && up[i]<=dn[j]);
    const double e = take_up ? up[i] : dn[j];
    if (count>=requested) {
      const double last = out[count-1].value;
      const double scale = std::max({1.,std::abs(last),std::abs(e)});
      if (e-last>tolerance*scale) break;
    }
    if (count==capacity) return 0;
    out[count++] = take_up ? OpenMXNCColumn{e,0,i++} : OpenMXNCColumn{e,1,j++};
  }
  return count;
}

extern "C" int openmx_scf_nc_edges(OpenMXNCBandTrial *p, int kept, const OpenMXNCColumn *cols) {
  if (!p || !cols || kept<4) return 0;
  int counts[2]={};
  double tails[2][2]={};
  for (int j=0;j<kept;++j) {
    const int s=cols[j].spin;
    if (s<0 || s>1 || cols[j].column!=counts[s] || !std::isfinite(cols[j].value)) return 0;
    ++counts[s];
    tails[s][0]=tails[s][1];
    tails[s][1]=cols[j].value;
  }
  if (counts[0]<2 || counts[1]<2) return 0;
  for (int s=0;s<2;++s) {
    p->counts[s]=counts[s];
    for (int j=0;j<2;++j) p->edge[s][j]=tails[s][j];
  }
  return 1;
}

struct OpenMXNCBackup {
  std::array<std::vector<double>,4> values;
};

extern "C" OpenMXNCBackup *openmx_scf_nc_backup(size_t n, double *const *v) {
  try {
    auto saved=std::make_unique<OpenMXNCBackup>();
    if (n==0) return saved.release();
    for (int s=0;s<4;++s) {
      if (!v || !v[s]) return nullptr;
      auto& a=saved->values[s];
      a.resize(n);
      for (size_t i=0;i<n;++i) {
        if (!std::isfinite(v[s][i])) return nullptr;
        a[i]=v[s][i];
      }
    }
    return saved.release();
  } catch (...) { return nullptr; }
}

extern "C" int openmx_scf_nc_rewind(const OpenMXNCBackup *saved, size_t n, double *const *dest) {
  if (!saved || saved->values[0].size()!=n) return 0;
  if (!n) return 1;
  for (int s=0;s<4;++s) if (!dest || !dest[s]) return 0;
  for (int s=0;s<4;++s)
    std::copy(saved->values[s].begin(),saved->values[s].end(),dest[s]);
  return 1;
}

extern "C" void openmx_scf_nc_discard(OpenMXNCBackup *saved) { delete saved; }

extern "C" int openmx_scf_nc_advance(OpenMXNCProgress *p, double r, double top,
                                      int enough, int remaining) {
  if (!p || p->steps<0 || p->steps>=40 || remaining<0 || !(r>=0.) || !std::isfinite(r) ||
      !(top>=0. && top<=1.) || p->small<0 || p->small>p->steps ||
      p->growing<0 || p->growing>p->steps ||
      (p->steps && (!std::isfinite(p->previous) || p->previous<0.))) return OPENMX_NC_INVALID;
  if (!enough) return OPENMX_NC_STATE_COUNT;
  if (top>1.e-3) return OPENMX_NC_OCCUPIED_TAIL;
  p->small = r<=1.e-4 ? p->small+1 : 0;
  p->growing = p->steps && r>2.*p->previous ? p->growing+1 : 0;
  p->previous = r;
  ++p->steps;
  if (p->growing>=2) return OPENMX_NC_GROWTH;
  if (p->steps>=3 && p->small>=2) return OPENMX_NC_READY;
  if (p->steps>=40 || remaining<=2) return OPENMX_NC_ITERATION_LIMIT;
  return OPENMX_NC_PREDICT;
}
