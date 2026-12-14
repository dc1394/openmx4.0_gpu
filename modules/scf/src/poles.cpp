// Continued-fraction expansion derived from T. Ozaki's zero_cfrac.c
// (C) Taisuke Ozaki (AIST-RICS), and the contours in OpenMX 4.0 init.c.
#include <openmx/scf/poles.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
constexpr int int_max = std::numeric_limits<int>::max();

void append_fraction(std::vector<OpenMXScfPole>& poles, int count, bool continuation,
                     OpenMXScfEigenSolve solve, void* user)
{
  const int n = 2 * count;
  const auto order = static_cast<std::size_t>(n);
  // Native LP64 solvers may also compute column offsets in signed int.
  if (n > int_max / n || order > std::vector<double>().max_size() / order)
    throw std::invalid_argument("continued-fraction matrix is too large");

  std::vector<double> a(order * order), b(order * order), w(order), work(3 * order);
  for (std::size_t i = 0; i < order; ++i) {
    const auto diagonal = i * (order + 1);
    b[diagonal] = 2.0 * i + 1.0;
    if (i) a[diagonal - 1] = a[diagonal - order] = -0.5;
  }
  const int info = solve(n, a.data(), b.data(), w.data(), work.data(), user);
  if (info != 0)
    throw std::runtime_error("continued-fraction eigensolver info=" + std::to_string(info));

  if (continuation) {
    // scf.AC.flag.EGAC: replace the nearest pole, preserving the native
    // constants and order (these residues involve large cancellations).
    constexpr double positions[] = {
      9.424777960769380, 1.021017612416683e+1, 1.099557428756428e+1,
      1.178097245096172e+1, 1.256637061435917e+1, 1.335176877775662e+1};
    constexpr double residues[] = {
      -1.074824303405573e+4, 5.935274767801858e+4, -1.316724520123839e+5,
       1.464274922600619e+5, -8.152328173374613e+4, 1.816273684210526e+4};
    for (int i = 0; i < 6; ++i)
      poles.push_back({{0, positions[i]}, {residues[i], 0}, OPENMX_SCF_THERMAL});
  }
  for (int i = 0; i < count; ++i) {
    const double first = a[i * order];
    if (!(w[i] < 0) || !std::isfinite(w[i]) || (i && w[i] <= w[i-1]))
      throw std::runtime_error("invalid continued-fraction eigenvalue");
    const double z = -1.0 / w[i];
    const double r = -first * first * z * z * 0.250;
    if (!std::isfinite(r) || !(r < 0))
      throw std::runtime_error("invalid continued-fraction residue");
    if (i || !continuation) poles.push_back({{0, z}, {r, 0}, OPENMX_SCF_THERMAL});
  }
}

OpenMXScfTable table(std::span<const OpenMXScfPole> poles)
{
  return {poles.data(), static_cast<int>(poles.size())};
}
}  // namespace

namespace openmx::scf {
PoleExpansion::PoleExpansion(OpenMXScfContour contour, int count, double beta,
                             OpenMXScfEigenSolve solve, void* user)
{
  if (!solve || count <= 0 || count > int_max / 6 ||
      contour < OPENMX_SCF_FERMI || contour > OPENMX_SCF_EGAC_AC)
    throw std::invalid_argument("invalid continued-fraction count, contour or solver");
  if (contour == OPENMX_SCF_CLUSTER2 && (!(beta > 0) || !std::isfinite(beta)))
    throw std::invalid_argument("Cluster2 requires positive finite inverse temperature");

  append_fraction(density_, count, contour == OPENMX_SCF_EGAC_AC, solve, user);
  if (contour == OPENMX_SCF_FERMI) return;

  if (contour == OPENMX_SCF_CLUSTER2) {
    energy_ = density_;
    double kappa = 0;
    for (const auto& pole : density_) kappa += pole.residue.r;
    kappa = 4.0 * kappa / beta;
    constexpr double r = 1.0e7;
    energy_.push_back({{0, r*r}, {0.5*r*r*r*r/(r-1), 0.5*r*r*r*kappa/(r-1)}, OPENMX_SCF_MOMENT});
    energy_.push_back({{0, r}, {-0.5*r*r*r/(r-1), -0.5*r*kappa/(r-1)}, OPENMX_SCF_MOMENT});
    if (!std::isfinite(energy_[count].residue.i))
      throw std::runtime_error("nonfinite Cluster2 energy moment");
  }
  const double radius = contour == OPENMX_SCF_CLUSTER2 ? 1.0e10 : 1.0e18;
  density_.push_back({{0, radius}, {0, 0.5 * radius}, OPENMX_SCF_MOMENT});
}
}  // namespace openmx::scf

struct OpenMXScfPoles { openmx::scf::PoleExpansion expansion; };

extern "C" OpenMXScfPoles* openmx_scf_poles_create(OpenMXScfContour contour, int count, double beta,
    OpenMXScfEigenSolve solve, void* user, char* error, size_t capacity)
{
  if (error && capacity) *error = '\0';
  try {
    return new OpenMXScfPoles{{contour, count, beta, solve, user}};
  } catch (const std::exception& ex) {
    if (error && capacity) std::snprintf(error, capacity, "%s", ex.what());
  } catch (...) {
    if (error && capacity) std::snprintf(error, capacity, "continued-fraction construction failed");
  }
  return nullptr;
}

extern "C" OpenMXScfView openmx_scf_poles_view(const OpenMXScfPoles* owner)
{
  if (!owner) return {};
  return {table(owner->expansion.density()), table(owner->expansion.energy())};
}

extern "C" void openmx_scf_poles_destroy(OpenMXScfPoles* owner) { delete owner; }

extern "C" OpenMXScfPoint openmx_scf_point(OpenMXScfPole pole, double mu, double beta, int energy_density)
{
  if (pole.method == OPENMX_SCF_MOMENT) return {pole.z, pole.residue};
  const OpenMXScfComplex alpha{mu + pole.z.r / beta, pole.z.i / beta};
  const double scale = -2.0 * pole.residue.r / beta;
  if (energy_density) return {alpha, {scale * alpha.r, scale * alpha.i}};
  return {alpha, {scale, -2.0 * pole.residue.i / beta}};
}

extern "C" int openmx_scf_jobs_init(OpenMXScfJobs* out, int atoms, int spins, int poles,
                                      int ranks, int rank)
{
  if (!out || atoms <= 0 || spins <= 0 || poles <= 0 || ranks <= 0 || rank < 0 || rank >= ranks ||
      atoms > int_max / spins || atoms * spins > int_max / poles) return 0;
  const int total = atoms * spins * poles;
  const int base = total / ranks, extra = total % ranks;
  *out = {spins, poles, total, rank * base + std::min(rank, extra),
          base + (rank < extra), base, extra};
  return 1;
}
