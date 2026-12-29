#include <openmx/scf/nc_density.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace {
struct Geometry {
  unsigned long long generation;
  int rank, ranks, elements;
  std::array<int,3> grid;
  std::array<double,12> cell;
  std::vector<int> which;
  std::vector<double> positions;
  std::vector<std::string> species;
  bool operator==(const Geometry&) const = default;
};

bool describe(const OpenMXNCLayout* l, Geometry& g) {
  if (!l || !l->generation || l->rank<0 || l->rank>=l->ranks ||
      l->atoms<=0 || l->species<=0 || l->elements<0 || !l->cell ||
      !l->origin || !l->which || !l->positions || !l->names ||
      !l->basis || !l->potentials || !l->data_path) return false;
  g.generation=l->generation;
  g.rank=l->rank;
  g.ranks=l->ranks;
  g.elements=l->elements;
  for (int i=0;i<3;i++) {
    if (l->grid[i]<1) return false;
    g.grid[i]=l->grid[i];
    if (!std::isfinite(l->origin[i+1])) return false;
    g.cell[i]=l->origin[i+1];
    for (int j=0;j<3;j++) {
      if (!std::isfinite(l->cell[i+1][j+1])) return false;
      g.cell[3+i*3+j]=l->cell[i+1][j+1];
    }
  }
  // Match truncation.c's contiguous, whole-line B partition without int products.
  const std::int64_t lines=std::int64_t(g.grid[0])*g.grid[1];
  const auto start=[&](int r) {
    return (lines/g.ranks)*r+((lines%g.ranks)*r+g.ranks-1)/g.ranks;
  };
  if (g.elements%g.grid[2] || start(g.rank+1)-start(g.rank)!=g.elements/g.grid[2]) return false;
  g.species.emplace_back(l->data_path);
  for (int i=0;i<l->species;i++) {
    if (!l->names[i] || !l->basis[i] || !l->potentials[i]) return false;
    g.species.emplace_back(l->names[i]);
    g.species.emplace_back(l->basis[i]);
    g.species.emplace_back(l->potentials[i]);
  }
  for (int i=1;i<=l->atoms;i++) {
    if (l->which[i]<0 || l->which[i]>=l->species || !l->positions[i]) return false;
    g.which.push_back(l->which[i]);
    for (int j=1;j<=3;j++) {
      if (!std::isfinite(l->positions[i][j])) return false;
      g.positions.push_back(l->positions[i][j]);
    }
  }
  return true;
}

std::uint64_t append(std::uint64_t sum, double value) {
  return (sum^std::bit_cast<std::uint64_t>(value))*1099511628211ULL;
}
constexpr std::uint64_t initial=14695981039346656037ULL;
} // namespace

struct OpenMXNCDensity {
  Geometry layout;
  bool memory;
  std::array<std::uint64_t,2> checksums;
  std::array<std::vector<double>,2> differences;
};

extern "C" OpenMXNCDensity* openmx_scf_nc_capture(const OpenMXNCLayout* layout, int converged,
    int memory, const double* atomic, const double* up, const double* down) {
  try {
    auto snapshot=std::make_unique<OpenMXNCDensity>();
    if (!converged || !describe(layout,snapshot->layout)) return nullptr;
    snapshot->memory=memory!=0;
    const int n=layout->elements;
    if (n && (!atomic || !up || !down)) return nullptr;
    for (int s=0;s<2;s++) {
      const double* spin=s?down:up;
      auto& values=snapshot->differences[s];
      if (memory) values.resize(n);
      auto sum=initial;
      for (int i=0;i<n;i++) {
        const double delta=spin[i]-atomic[i];
        if (!std::isfinite(delta)) return nullptr;
        if (memory) values[i]=delta;
        sum=append(sum,delta);
      }
      snapshot->checksums[s]=sum;
    }
    return snapshot.release();
  } catch (...) { return nullptr; }
}

extern "C" void openmx_scf_nc_free(OpenMXNCDensity* density) { delete density; }

extern "C" int openmx_scf_nc_signature(size_t n, const double* values, unsigned long long* out) {
  if (!out || (n && !values)) return 0;
  auto sum=initial;
  for (size_t i=0;i<n;++i) {
    // Some optimized host builds fold x == 0 ? 0 : x to x, preserving
    // the sign bit. Compare the FP64 encoding so the two zeroes always
    // contribute the same word. File integrity checks stay bit-exact.
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double)==8);
    const auto word=std::bit_cast<std::uint64_t>(values[i]);
    const auto magnitude=word & 0x7fffffffffffffffULL;
    if (magnitude>=0x7ff0000000000000ULL) return 0;
    sum=(sum^(magnitude ? word : 0ULL))*1099511628211ULL;
  }
  *out=sum;
  return 1;
}

extern "C" int openmx_scf_nc_matches(const OpenMXNCDensity* density, const OpenMXNCLayout* layout) {
  try {
    Geometry current;
    return density && describe(layout,current) && current==density->layout;
  } catch (...) { return 0; }
}

extern "C" int openmx_scf_nc_verify(const OpenMXNCDensity* d, int spin, const double* data, size_t n) {
  if (!d || (n && !data) || spin<0 || spin>1 || n!=size_t(d->layout.elements)) return 0;
  auto sum=initial;
  for (size_t i=0;i<n;i++) {
    if (!std::isfinite(data[i])) return 0;
    sum=append(sum,data[i]);
  }
  return sum==d->checksums[spin];
}

extern "C" int openmx_scf_nc_ready(const OpenMXNCDensity* d, const OpenMXNCLayout* l,
                                     const double* atomic, double theta, double phi) {
  if (!openmx_scf_nc_matches(d,l) || !d->memory || !std::isfinite(theta) || !std::isfinite(phi)
      || (l->elements && !atomic)) return 0;
  for (int s=0;s<2;s++) {
    const auto& v=d->differences[s];
    if (!openmx_scf_nc_verify(d,s,v.data(),v.size())) return 0;
    for (int i=0;i<l->elements;i++)
      if (!std::isfinite(atomic[i]+v[i])) return 0;
  }
  return 1;
}

extern "C" void openmx_scf_nc_restore(const OpenMXNCDensity* d, const double* atomic,
                                       double theta, double phi, double* const* output) {
  // U^dagger diag(n_up,n_down) U, with OpenMX's sign convention for Im rho12.
  const double t=theta*(std::numbers::pi/360.), p=phi*(std::numbers::pi/180.);
  const double c=std::cos(t), s=std::sin(t);
  const double cr=c*s*std::cos(p), ci=-c*s*std::sin(p);
  for (int i=0;i<d->layout.elements;i++) {
    const double up=atomic[i]+d->differences[0][i], down=atomic[i]+d->differences[1][i];
    output[0][i]=c*c*up+s*s*down;
    output[1][i]=s*s*up+c*c*down;
    output[2][i]=cr*up-cr*down;
    output[3][i]=ci*up-ci*down;
  }
}
