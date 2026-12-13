// Tests of the short-range omega-PBE exchange of the xc package against
// multi-precision references stored as text fixtures (tools/wpbeh_*.py).
#include <openmx/xc/functionals.hpp>
#include <openmx/xc/kernels.h>
#include <openmx/xc/xc.h>

#include "special_functions.hpp"
#include "wpbeh_kernel.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace openmx::xc;

const double pi = 3.14159265358979323846;

void require(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }
bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }
double relative_difference(double value, double reference) {
  if (value == reference) return 0.0;
  return std::fabs(value - reference) / std::fabs(reference);
}

// A fixture is a text file of rows of numbers.  Lines that do not start with
// a number are headers and comments; "npoints" and "ncolumns" are checked.
struct Table {
  std::vector<std::vector<double>> rows;
};

Table read_table(const std::string& path, std::size_t columns) {
  std::ifstream in(path);
  require(in.good(), "cannot open the fixture " + path);
  Table table;
  long declared_points = -1, declared_columns = -1;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream words(line);
    std::string first;
    if (!(words >> first)) continue;
    if (first == "npoints") { words >> declared_points; continue; }
    if (first == "ncolumns") { words >> declared_columns; continue; }
    if (std::string("+-0123456789").find(first[0]) == std::string::npos) continue;
    std::vector<double> row;
    std::istringstream numbers(line);
    std::string word;
    while (numbers >> word) {
      char* end = nullptr;
      const double value = std::strtod(word.c_str(), &end);
      require(end && *end == '\0', "malformed number in " + path + ": " + word);
      row.push_back(value);
    }
    require(row.size() == columns, "unexpected number of columns in " + path);
    table.rows.push_back(row);
  }
  require(declared_columns == static_cast<long>(columns), "ncolumns of " + path + " does not match");
  require(declared_points == static_cast<long>(table.rows.size()), "npoints of " + path + " does not match");
  return table;
}

// exp(x) E1(x) and erfcx(x): values within 1e-14 of the 50-digit references
// between 1e-30 and 1e8 (the requirement), derivatives within 1e-13.
void special(const std::string& path) {
  const Table table = read_table(path, 5);
  require(table.rows.size() >= 700, "the special-function fixture is too small");
  const double value_tolerance = 1e-14, derivative_tolerance = 1e-13;
  double worst[4] = {0.0, 0.0, 0.0, 0.0}, lowest = 1.0, highest = 1.0;
  for (const std::vector<double>& row : table.rows) {
    const double x = row[0];
    lowest = std::fmin(lowest, x);
    highest = std::fmax(highest, x);
    const detail::ValueAndDerivative e = detail::e1_scaled(x), c = detail::erfcx(x);
    require(same_bits(e1_scaled(x), e.value) && same_bits(erfcx(x), c.value), "public and internal values differ");
    const double found[4] = {e.value, e.derivative, c.value, c.derivative};
    for (int i = 0; i < 4; ++i) {
      const double difference = relative_difference(found[i], row[1 + i]);
      worst[i] = std::fmax(worst[i], difference);
      if (!(difference <= (i % 2 ? derivative_tolerance : value_tolerance))) {
        std::fprintf(stderr, "column %d at x = %.17g: %.17g vs %.17g (relative %.3g)\n", 1 + i, x, found[i], row[1 + i], difference);
        throw std::runtime_error("special function outside the tolerance");
      }
    }
  }
  require(lowest <= 1e-30 && highest >= 1e8, "the fixture does not cover 1e-30 to 1e8");

  // outside the fixture: limits, the reflection of erfcx and the invalid arguments
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  require(e1_scaled(0.0) == inf && std::isnan(e1_scaled(-1.0)) && std::isnan(e1_scaled(nan)), "exp(x) E1(x) at invalid arguments");
  require(e1_scaled(inf) == 0.0 && erfcx(inf) == 0.0, "limits at infinity");
  require(erfcx(0.0) == 1.0 && std::isnan(erfcx(nan)), "erfcx at 0 and NaN");
  for (double x : {1e-20, 0.3, 1.0, 1.9, 2.0, 2.7, 5.0}) {
    require(relative_difference(erfcx(-x) + erfcx(x), 2.0 * std::exp(x * x)) <= 4e-15, "erfcx(-x) + erfcx(x) = 2 exp(x^2)");
  }
  // large arguments: exp(x) E1(x) -> 1/x - 1/x^2, erfcx(x) -> 1/(x sqrt(pi)); the derivatives keep their accuracy
  const detail::ValueAndDerivative e = detail::e1_scaled(1e12), c = detail::erfcx(1e12);
  require(relative_difference(e.value, 1e-12) <= 2e-12 && relative_difference(e.derivative, -1e-24) <= 3e-12, "exp(x) E1(x) at 1e12");
  require(relative_difference(c.value, 0.56418958354775628695e-12) <= 1e-15
          && relative_difference(c.derivative, -0.56418958354775628695e-24) <= 1e-15, "erfcx at 1e12");
  std::printf("PASS xc wpbeh-special (%zu points; largest relative error: exp(x)E1(x) %.2g, derivative %.2g, erfcx %.2g, derivative %.2g)\n",
              table.rows.size(), worst[0], worst[1], worst[2], worst[3]);
}

SpinGradient gradient_of(const double up[3], const double down[3]) {
  SpinGradient g;
  for (int d = 0; d < 3; ++d) { g.component[d][0] = up[d]; g.component[d][1] = down[d]; }
  return g;
}

// The short-range exchange against the 50-digit evaluation of the definition
// (tools/wpbeh_reference.py --dump).  Columns of the fixture:
//   0 rho_up  1 rho_dn  2-4 grad rho_up  5-7 grad rho_dn  8 e_up  9 e_dn  10 exc
//   11 dexdd_up  12 dexdd_dn  13-15 dexdgd_up  16-18 dexdgd_dn  19 vsigma_upup
//   20 vsigma_dndn  21 w_up  22 s_up  23 w_dn  24 s_dn  25 tol_up  26 tol_dn
// with the three comparisons stated in its header.
void fixture(const std::string& path) {
  double omega = -1.0;
  {
    std::ifstream in(path);
    std::string line, word;
    while (std::getline(in, line)) {
      std::istringstream words(line);
      if (words >> word && word == "omega") words >> omega;
    }
  }
  require(omega > 0.0, "the fixture does not state omega");
  const Table table = read_table(path, 27);
  require(table.rows.size() == 160, "unexpected number of fixture points");
  double worst = 0.0;
  // channels on the far side of each change of the formula: s <= 0.08, s_raw > 8.3, w > 14
  std::size_t polynomial_channels = 0, rescaled_channels = 0, gaussian_channels = 0;
  for (std::size_t n = 0; n < table.rows.size(); ++n) {
    const std::vector<double>& row = table.rows[n];
    const SpinDensity density{row[0], row[1]};
    const SpinGradient gradient = gradient_of(&row[2], &row[5]);
    const ShortRangeExchangeResult r = wpbeh_short_range_exchange(density, gradient, omega, false);
    require(same_bits(r.density_used.up, row[0]) && same_bits(r.density_used.down, row[1]), "fixture density below the floor");

    // energy per volume: |d e| <= tol_up |e_up| + tol_dn |e_dn|
    const double energy = r.exchange_energy_density * (row[0] + row[1]);
    const double allowed_energy = row[25] * std::fabs(row[8]) + row[26] * std::fabs(row[9]);
    double ratio = std::fabs(energy - (row[8] + row[9])) / allowed_energy;
    const char* what = "energy";
    for (int s = 0; s < 2; ++s) {
      const double tol = row[25 + s], e_s = row[8 + s];
      // dexdd: relative difference at most 10 tol
      const double d_density = relative_difference(r.dexchange_ddensity[s], row[11 + s]) / (10.0 * tol);
      if (d_density > ratio) { ratio = d_density; what = "dexdd"; }
      // dexdgd: |difference| <= 10 tol max(|dexdgd_s|, 1e-6 |e_s| / |grad rho_s|)
      const double* g = &row[2 + 3 * s];
      const double* reference = &row[13 + 3 * s];
      const double gradient_norm = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
      const double reference_norm = std::sqrt(reference[0] * reference[0] + reference[1] * reference[1] + reference[2] * reference[2]);
      const double scale = std::fmax(reference_norm, 1e-6 * std::fabs(e_s) / gradient_norm);
      for (int d = 0; d < 3; ++d) {
        const double d_gradient = std::fabs(r.dexchange_dgradient[d][s] - reference[d]) / (10.0 * tol * scale);
        if (d_gradient > ratio) { ratio = d_gradient; what = "dexdgd"; }
      }
      const double s_raw = gradient_norm / (2.0 * std::cbrt(6.0 * pi * pi) * std::pow(row[s], 4.0 / 3.0));
      if (row[22 + 2 * s] <= 0.08) ++polynomial_channels;
      if (s_raw > 8.3) ++rescaled_channels;
      if (row[21 + 2 * s] > 14.0) ++gaussian_channels;
    }
    if (!(ratio <= 1.0)) {
      std::fprintf(stderr, "fixture point %zu: %s deviates by %.3g of the allowed difference\n", n, what, ratio);
      throw std::runtime_error("short-range exchange outside the tolerance of the fixture");
    }
    worst = std::fmax(worst, ratio);

    // the C entry returns the same bits and rewrites the density as the PBE entry does
    double dens[2] = {row[0], row[1]}, gdens[3][2], ex[1], dexdd[2], dexdgd[3][2];
    for (int d = 0; d < 3; ++d) { gdens[d][0] = gradient.component[d][0]; gdens[d][1] = gradient.component[d][1]; }
    require(openmx_xc_wpbeh_short_range(dens, gdens, 0, omega, ex, dexdd, dexdgd) == 1, "C short-range exchange failed");
    bool same = same_bits(ex[0], r.exchange_energy_density);
    for (int s = 0; s < 2; ++s) {
      same = same && same_bits(dexdd[s], r.dexchange_ddensity[s]);
      for (int d = 0; d < 3; ++d) same = same && same_bits(dexdgd[d][s], r.dexchange_dgradient[d][s]);
    }
    require(same, "C and C++ short-range exchange differ");
  }
  require(polynomial_channels == 60 && rescaled_channels == 80 && gaussian_channels == 32,
          "the fixture should cover both sides of the three changes of the formula");

  // Floors, the vanishing gradient and the symmetrization follow the exchange part of pbe().
  {
    const double zero[3] = {0.0, 0.0, 0.0}, some[3] = {0.02, -0.01, 0.03};
    const ShortRangeExchangeResult below = wpbeh_short_range_exchange({-1.0, 0.0}, gradient_of(zero, zero), omega, false);
    const PbeResult pbe_below = pbe({-1.0, 0.0}, gradient_of(zero, zero), false);
    require(below.density_used.up == 0.5e-14 && below.density_used.down == 0.5e-14
            && same_bits(below.density_used.up, pbe_below.density_used.up), "density floor of the short-range exchange");
    require(std::isfinite(below.exchange_energy_density) && below.exchange_energy_density < 0.0
            && std::isfinite(below.dexchange_ddensity[0]) && std::isfinite(below.dexchange_ddensity[1]),
            "short-range exchange at the density floor is not finite");
    const ShortRangeExchangeResult flat = wpbeh_short_range_exchange({0.3, 0.1}, gradient_of(zero, some), omega, false);
    for (int d = 0; d < 3; ++d) {
      require(flat.dexchange_dgradient[d][0] == 0.0, "gradient derivative at zero gradient");
      require(std::isfinite(flat.dexchange_dgradient[d][1]) && flat.dexchange_dgradient[d][1] != 0.0, "gradient derivative of the other spin");
    }
    const double tiny[3] = {1e-12, 0.0, 0.0};
    const ShortRangeExchangeResult nearly_flat = wpbeh_short_range_exchange({0.3, 0.1}, gradient_of(tiny, some), omega, false);
    require(relative_difference(flat.exchange_energy_density, nearly_flat.exchange_energy_density) <= 1e-14
            && relative_difference(flat.dexchange_ddensity[0], nearly_flat.dexchange_ddensity[0]) <= 1e-13,
            "zero gradient is not the limit of a small gradient");
    const double up[3] = {0.05, 0.01, -0.02};
    const ShortRangeExchangeResult symmetric = wpbeh_short_range_exchange({0.3, 0.1}, gradient_of(up, some), omega, true);
    const double mean[3] = {(up[0] + some[0]) / 2.0, (up[1] + some[1]) / 2.0, (up[2] + some[2]) / 2.0};
    const ShortRangeExchangeResult averaged = wpbeh_short_range_exchange({0.2, 0.2}, gradient_of(mean, mean), omega, false);
    require(same_bits(symmetric.exchange_energy_density, averaged.exchange_energy_density)
            && same_bits(symmetric.dexchange_ddensity[0], averaged.dexchange_ddensity[1])
            && same_bits(symmetric.dexchange_dgradient[2][1], averaged.dexchange_dgradient[2][0])
            && symmetric.density_used.up == 0.3 && symmetric.density_used.down == 0.1, "symmetrized short-range exchange");
    double dens[2] = {0.3, 0.1}, gdens[3][2] = {{0, 0}, {0, 0}, {0, 0}}, ex[1], dexdd[2], dexdgd[3][2];
    require(openmx_xc_wpbeh_short_range(nullptr, gdens, 0, omega, ex, dexdd, dexdgd) == 0
            && openmx_xc_wpbeh_short_range(dens, gdens, 0, omega, ex, dexdd, nullptr) == 0, "short-range exchange without an array accepted");
  }

  // Independent of the fixture: the derivatives against central differences of the energy per
  // volume, on both sides of the changes of the formula (s = 0.08 and s_raw = 8.3) and above
  // w = 14, and the uniform-gas limit of the unscreened functional.
  // Between w = 4 and w = 14 the rounding error of the energy is too large for a difference
  // quotient, and above w = 14 the energy depends too weakly on the gradient for one; the fixture
  // covers both.  Each case is (rho_up, rho_dn, s_raw of the up channel); the down channel has
  // half that reduced gradient.
  {
    const double rho_at_w14 = std::pow(omega / 14.0, 3) / (6.0 * pi * pi);
    const double cases[][3] = {{0.31, 0.07, 0.4}, {0.31, 0.07, 0.06}, {0.02, 0.5, 0.15}, {0.02, 0.5, 1.2}, {1e-3, 2e-3, 7.0},
                               {1e-3, 2e-3, 9.5}, {1e-3, 2e-3, 17.0}, {1e-3, 2e-3, 40.0},
                               {rho_at_w14 * 0.9, rho_at_w14 * 0.5, 0.6}, {2e-6, 3e-6, 2.5}};
    for (const double* c : cases) {
      // gradients of reduced size c[2] in the up channel, half of it in the down channel
      const double kf_factor = 2.0 * std::cbrt(6.0 * pi * pi);
      const double gu = c[2] * kf_factor * std::pow(c[0], 4.0 / 3.0), gd = 0.5 * c[2] * kf_factor * std::pow(c[1], 4.0 / 3.0);
      const double up[3] = {0.6 * gu, -0.48 * gu, 0.64 * gu}, down[3] = {-0.28 * gd, 0.96 * gd, 0.0};
      const SpinDensity density{c[0], c[1]};
      const SpinGradient gradient = gradient_of(up, down);
      auto energy = [&](const SpinDensity& d, const SpinGradient& g) {
        return wpbeh_short_range_exchange(d, g, omega, false).exchange_energy_density * (d.up + d.down);
      };
      const ShortRangeExchangeResult r = wpbeh_short_range_exchange(density, gradient, omega, false);
      for (int s = 0; s < 2; ++s) {
        const double rho0 = s ? density.down : density.up, h = 1e-4 * rho0;
        auto at_density = [&](double x) { return energy(SpinDensity{s ? density.up : x, s ? x : density.down}, gradient); };
        const double numerical = (at_density(rho0 + h) - at_density(rho0 - h)) / (2.0 * h);
        require(relative_difference(r.dexchange_ddensity[s], numerical) <= 2e-6, "d e/d rho_s against a central difference");
        const double w = omega / std::cbrt(6.0 * pi * pi * rho0);
        for (int d = 0; d < 3 && w <= 14.0; ++d) {
          const double g0 = gradient.component[d][s];
          if (g0 == 0.0) continue;
          const double hg = 1e-4 * std::fabs(g0);
          auto at_gradient = [&](double x) { SpinGradient g = gradient; g.component[d][s] = x; return energy(density, g); };
          const double numerical_g = (at_gradient(g0 + hg) - at_gradient(g0 - hg)) / (2.0 * hg);
          require(std::fabs(r.dexchange_dgradient[d][s] - numerical_g)
                  <= 2e-6 * std::fmax(std::fabs(numerical_g), 1e-6 * std::fabs(energy(density, gradient)) / std::fabs(g0)),
                  "d e/d grad rho_s against a central difference");
        }
      }
    }
    const double zero[3] = {0.0, 0.0, 0.0};
    const double rho = 0.4;
    const ShortRangeExchangeResult uniform = wpbeh_short_range_exchange({rho / 2.0, rho / 2.0}, gradient_of(zero, zero), 0.0, false);
    const double lda = -0.75 * std::cbrt(3.0 / pi) * std::cbrt(rho);
    // f(w = 0, s -> 0) = 1 - 4.8e-9: the published constants of the exchange hole are rounded
    const double missing = 1.0 - uniform.exchange_energy_density / lda;
    require(missing >= 4.7e-9 && missing <= 4.9e-9, "uniform-gas limit of the unscreened functional");
  }
  std::printf("PASS xc wpbeh-fixture (%zu points, omega %.3g; largest deviation / allowed %.3g)\n", table.rows.size(), omega, worst);
}

bool same_pbe_bits(const PbeResult& a, const PbeResult& b, bool exchange_too) {
  bool same = same_bits(a.correlation_energy_density, b.correlation_energy_density)
              && same_bits(a.density_used.up, b.density_used.up) && same_bits(a.density_used.down, b.density_used.down);
  if (exchange_too) same = same && same_bits(a.exchange_energy_density, b.exchange_energy_density);
  for (int s = 0; s < 2; ++s) {
    same = same && same_bits(a.dcorrelation_ddensity[s], b.dcorrelation_ddensity[s]);
    if (exchange_too) same = same && same_bits(a.dexchange_ddensity[s], b.dexchange_ddensity[s]);
    for (int d = 0; d < 3; ++d) {
      same = same && same_bits(a.dcorrelation_dgradient[d][s], b.dcorrelation_dgradient[d][s]);
      if (exchange_too) same = same && same_bits(a.dexchange_dgradient[d][s], b.dexchange_dgradient[d][s]);
    }
  }
  return same;
}

// The short-range exchange with one call of the kernel for each channel, as the library computed
// it before the second channel took the result of the first when both have the same density and
// norm of the gradient.  The floors and the symmetrization are those of the library.
ShortRangeExchangeResult two_kernel_calls(SpinDensity density, const SpinGradient& gradient, double omega,
                                          bool symmetrize) {
  const double den_min = 1.0e-14, gd_min = 1.0e-14;
  const double dens[2] = {openmx_xc_kernel_largest(0.5 * den_min, density.up),
                          openmx_xc_kernel_largest(0.5 * den_min, density.down)};
  double D[2], GD[3][2];
  for (int s = 0; s < 2; ++s) D[s] = symmetrize ? (dens[0] + dens[1]) / 2.0 : dens[s];
  for (int d = 0; d < 3; ++d) {
    for (int s = 0; s < 2; ++s) {
      GD[d][s] = symmetrize ? (gradient.component[d][0] + gradient.component[d][1]) / 2.0 : gradient.component[d][s];
    }
  }
  ShortRangeExchangeResult r;
  double energy = 0.0;
  for (int s = 0; s < 2; ++s) {
    const double norm = std::sqrt(GD[0][s] * GD[0][s] + GD[1][s] * GD[1][s] + GD[2][s] * GD[2][s]);
    const double floored_norm = openmx_xc_kernel_largest(0.5 * gd_min, norm);
    const detail::ChannelEnergy channel = detail::wpbeh_channel_energy(D[s], floored_norm, omega);
    energy += channel.energy;
    r.dexchange_ddensity[s] = channel.denergy_ddensity;
    for (int d = 0; d < 3; ++d) r.dexchange_dgradient[d][s] = channel.denergy_dgradient * (GD[d][s] / floored_norm);
  }
  r.exchange_energy_density = energy / (dens[0] + dens[1]);
  r.density_used = {dens[0], dens[1]};
  return r;
}

bool same_short_range_bits(const ShortRangeExchangeResult& a, const ShortRangeExchangeResult& b) {
  bool same = same_bits(a.exchange_energy_density, b.exchange_energy_density)
              && same_bits(a.density_used.up, b.density_used.up) && same_bits(a.density_used.down, b.density_used.down);
  for (int s = 0; s < 2; ++s) {
    same = same && same_bits(a.dexchange_ddensity[s], b.dexchange_ddensity[s]);
    for (int d = 0; d < 3; ++d) same = same && same_bits(a.dexchange_dgradient[d][s], b.dexchange_dgradient[d][s]);
  }
  return same;
}

// a - fraction * b as the library computes it; one unit in the last place is allowed for a
// compiler that contracts the product and the difference in this file.
bool is_difference(double value, double a, double fraction, double b) {
  const double expected = a - fraction * b;
  return same_bits(value, expected) || relative_difference(value, expected) <= 4.5e-16;
}

// The semilocal part of the screened hybrid: bit for bit pbe() at the fraction 0, and pbe()
// minus the fraction times the short-range exchange otherwise.  The global hybrid: pbe() at the
// fraction 0, and the exchange of pbe() times 1 - fraction otherwise.
void hybrid() {
  {
    double densities[2]={0.3,0.4}, gradient[3][2]={}, ex[1]={42.0}, dd[2], dg[3][2];
    require(!openmx_xc_wpbeh_short_range(densities,gradient,0,-1.0,ex,dd,dg) && ex[0]==42.0,
            "negative screening parameter accepted");
    for (double w : {0.11, 100.0, 1.e10, 1.e200}) {
      const auto r=detail::wpbeh_channel_energy(0.3,1.e300,w);
      require(std::isfinite(r.energy) && std::isfinite(r.denergy_ddensity) &&
              std::isfinite(r.denergy_dgradient), "extreme gradient or screening gave nonfinite exchange");
    }
    const auto a=detail::wpbeh_channel_energy(0.3,0.2,1.e9);
    const auto b=detail::wpbeh_channel_energy(0.3,0.2,2.e9);
    require(a.energy<0.0 && std::abs(a.energy/b.energy-4.0)<1.e-12 &&
            std::abs(a.denergy_ddensity/b.denergy_ddensity-4.0)<1.e-12,"large omega inverse-square limit");
  }
  const double densities[] = {-1e-13, 0.0, 4e-15, 5e-15, 1e-14, 1e-9, 4.4e-8, 1e-6, 1e-4, 2.5e-3, 0.0331, 0.2387, 1.0, 7.0};
  const double directions[][3] = {{0.0, 0.0, 0.0}, {0.6, -0.48, 0.64}, {-0.28, 0.96, 0.0}};
  const double reduced_gradients[] = {0.0, 0.05, 0.9, 1.7, 9.0, 20.0};
  const double fractions[] = {0.25, 1.0, -0.5};
  const double kf_factor = 2.0 * std::cbrt(6.0 * pi * pi);
  long checks = 0, same_channels = 0;
  for (double up : densities) for (double down : densities) {
    for (std::size_t i = 0; i < sizeof(reduced_gradients) / sizeof(reduced_gradients[0]); ++i) {
      const double s_up = reduced_gradients[i], s_down = reduced_gradients[(2 * i + 1) % 6];
      const double g_up = s_up * kf_factor * std::pow(std::fabs(up), 4.0 / 3.0), g_down = s_down * kf_factor * std::pow(std::fabs(down), 4.0 / 3.0);
      const double* du = directions[(i + 1) % 3];
      const double* dd = directions[i % 3];
      const double gu[3] = {g_up * du[0], g_up * du[1], g_up * du[2]}, gd[3] = {g_down * dd[0], g_down * dd[1], g_down * dd[2]};
      const SpinDensity density{up, down};
      const SpinGradient gradient = gradient_of(gu, gd);
      for (bool symmetrize : {false, true}) {
        const PbeResult p = pbe(density, gradient, symmetrize);
        // fraction 0: every output of pbe(), whatever omega is
        for (double omega : {0.11, 0.0, 3.0}) {
          require(same_pbe_bits(pbe_screened_hybrid(density, gradient, symmetrize, 0.0, omega), p, true), "fraction 0 differs from pbe()");
          ++checks;
        }
        double dens[2] = {up, down}, gdens[3][2], exc[2], dexdd[2], decdd[2], dexdgd[3][2], decdgd[3][2];
        double dens_p[2] = {up, down}, exc_p[2], dexdd_p[2], decdd_p[2], dexdgd_p[3][2], decdgd_p[3][2];
        for (int d = 0; d < 3; ++d) { gdens[d][0] = gu[d]; gdens[d][1] = gd[d]; }
        require(openmx_xc_pbe_screened_hybrid(dens, gdens, symmetrize ? 1 : 0, 0.0, 0.11, exc, dexdd, decdd, dexdgd, decdgd) == 1
                && openmx_xc_pbe(dens_p, gdens, symmetrize ? 1 : 0, exc_p, dexdd_p, decdd_p, dexdgd_p, decdgd_p) == 1, "C entries failed");
        require(std::memcmp(dens, dens_p, sizeof dens) == 0 && std::memcmp(exc, exc_p, sizeof exc) == 0
                && std::memcmp(dexdd, dexdd_p, sizeof dexdd) == 0 && std::memcmp(decdd, decdd_p, sizeof decdd) == 0
                && std::memcmp(dexdgd, dexdgd_p, sizeof dexdgd) == 0 && std::memcmp(decdgd, decdgd_p, sizeof decdgd) == 0,
                "C entry at fraction 0 differs from openmx_xc_pbe");

        // other fractions: the exchange outputs are pbe() minus the fraction times the short-range exchange
        const double omega = 0.11;
        const ShortRangeExchangeResult sr = wpbeh_short_range_exchange(density, gradient, omega, symmetrize);
        // The symmetrized channels, and the channels of up == down at the density floor, are
        // the same: the second channel takes the result of the first.
        require(same_short_range_bits(sr, two_kernel_calls(density, gradient, omega, symmetrize)),
                "the short-range exchange differs from one call of the kernel for each channel");
        if (symmetrize) ++same_channels;
        for (double fraction : fractions) {
          const PbeResult h = pbe_screened_hybrid(density, gradient, symmetrize, fraction, omega);
          require(same_pbe_bits(h, p, false), "the hybrid changed the correlation or the floored density");
          bool ok = is_difference(h.exchange_energy_density, p.exchange_energy_density, fraction, sr.exchange_energy_density);
          for (int s = 0; s < 2; ++s) {
            ok = ok && is_difference(h.dexchange_ddensity[s], p.dexchange_ddensity[s], fraction, sr.dexchange_ddensity[s]);
            for (int d = 0; d < 3; ++d) {
              ok = ok && is_difference(h.dexchange_dgradient[d][s], p.dexchange_dgradient[d][s], fraction, sr.dexchange_dgradient[d][s]);
            }
          }
          require(ok, "the hybrid is not pbe() minus the fraction times the short-range exchange");
          require(std::isfinite(h.exchange_energy_density) && std::isfinite(h.dexchange_ddensity[0]) && std::isfinite(h.dexchange_ddensity[1]),
                  "the hybrid is not finite");
          ++checks;
        }
        double dens_h[2] = {up, down};
        require(openmx_xc_pbe_screened_hybrid(dens_h, gdens, symmetrize ? 1 : 0, 0.25, omega, exc, dexdd, decdd, dexdgd, decdgd) == 1, "C hybrid failed");
        const PbeResult h = pbe_screened_hybrid(density, gradient, symmetrize, 0.25, omega);
        bool same = same_bits(exc[0], h.exchange_energy_density) && same_bits(exc[1], h.correlation_energy_density)
                    && same_bits(dens_h[0], h.density_used.up) && same_bits(dens_h[1], h.density_used.down);
        for (int s = 0; s < 2; ++s) {
          same = same && same_bits(dexdd[s], h.dexchange_ddensity[s]) && same_bits(decdd[s], h.dcorrelation_ddensity[s]);
          for (int d = 0; d < 3; ++d) {
            same = same && same_bits(dexdgd[d][s], h.dexchange_dgradient[d][s]) && same_bits(decdgd[d][s], h.dcorrelation_dgradient[d][s]);
          }
        }
        require(same, "C and C++ hybrid differ");

        // the global hybrid (PBE0): pbe() at the fraction 0, and the exchange outputs of pbe()
        // times 1 - fraction otherwise
        require(same_pbe_bits(pbe_global_hybrid(density, gradient, symmetrize, 0.0), p, true), "global fraction 0 differs from pbe()");
        ++checks;
        for (double fraction : fractions) {
          const PbeResult g = pbe_global_hybrid(density, gradient, symmetrize, fraction);
          const double kept = 1.0 - fraction;
          require(same_pbe_bits(g, p, false), "the global hybrid changed the correlation or the floored density");
          bool ok = same_bits(g.exchange_energy_density, kept * p.exchange_energy_density);
          for (int s = 0; s < 2; ++s) {
            ok = ok && same_bits(g.dexchange_ddensity[s], kept * p.dexchange_ddensity[s]);
            for (int d = 0; d < 3; ++d) ok = ok && same_bits(g.dexchange_dgradient[d][s], kept * p.dexchange_dgradient[d][s]);
          }
          require(ok, "the global hybrid is not 1 - fraction times the exchange of pbe()");
          if (fraction == 1.0) {
            bool zero = g.exchange_energy_density == 0.0;
            for (int s = 0; s < 2; ++s) {
              zero = zero && g.dexchange_ddensity[s] == 0.0;
              for (int d = 0; d < 3; ++d) zero = zero && g.dexchange_dgradient[d][s] == 0.0;
            }
            require(zero, "the global hybrid with the fraction 1 keeps some exchange");
          }
          ++checks;
        }
        double dens_g[2] = {up, down};
        require(openmx_xc_pbe_global_hybrid(dens_g, gdens, symmetrize ? 1 : 0, 0.25, exc, dexdd, decdd, dexdgd, decdgd) == 1, "C global hybrid failed");
        const PbeResult g = pbe_global_hybrid(density, gradient, symmetrize, 0.25);
        same = same_bits(exc[0], g.exchange_energy_density) && same_bits(exc[1], g.correlation_energy_density)
               && same_bits(dens_g[0], g.density_used.up) && same_bits(dens_g[1], g.density_used.down);
        for (int s = 0; s < 2; ++s) {
          same = same && same_bits(dexdd[s], g.dexchange_ddensity[s]) && same_bits(decdd[s], g.dcorrelation_ddensity[s]);
          for (int d = 0; d < 3; ++d) {
            same = same && same_bits(dexdgd[d][s], g.dexchange_dgradient[d][s]) && same_bits(decdgd[d][s], g.dcorrelation_dgradient[d][s]);
          }
        }
        require(same, "C and C++ global hybrid differ");
        double dens_g0[2] = {up, down};
        require(openmx_xc_pbe_global_hybrid(dens_g0, gdens, symmetrize ? 1 : 0, 0.0, exc, dexdd, decdd, dexdgd, decdgd) == 1
                && std::memcmp(dens_g0, dens_p, sizeof dens_g0) == 0 && std::memcmp(exc, exc_p, sizeof exc) == 0
                && std::memcmp(dexdd, dexdd_p, sizeof dexdd) == 0 && std::memcmp(decdd, decdd_p, sizeof decdd) == 0
                && std::memcmp(dexdgd, dexdgd_p, sizeof dexdgd) == 0 && std::memcmp(decdgd, decdgd_p, sizeof decdgd) == 0,
                "C global hybrid at fraction 0 differs from openmx_xc_pbe");
      }
    }
  }
  // HSE06 at a valence density: a quarter of the short-range exchange is removed, so the
  // exchange energy is less negative than that of PBE, by less than a quarter of it.
  {
    const double gu[3] = {0.05, -0.02, 0.01}, gd[3] = {0.03, 0.01, -0.04};
    const PbeResult p = pbe({0.2, 0.15}, gradient_of(gu, gd), false);
    const PbeResult h = pbe_screened_hybrid({0.2, 0.15}, gradient_of(gu, gd), false, 0.25, 0.11);
    require(h.exchange_energy_density > p.exchange_energy_density
            && h.exchange_energy_density < 0.75 * p.exchange_energy_density, "HSE06 exchange outside its bounds");
  }
  double dens[2] = {0.1, 0.1}, gdens[3][2] = {{0, 0}, {0, 0}, {0, 0}}, exc[2], dexdd[2], decdd[2], dexdgd[3][2], decdgd[3][2];
  require(openmx_xc_pbe_screened_hybrid(nullptr, gdens, 0, 0.25, 0.11, exc, dexdd, decdd, dexdgd, decdgd) == 0
          && openmx_xc_pbe_screened_hybrid(dens, gdens, 0, 0.25, 0.11, exc, dexdd, decdd, nullptr, decdgd) == 0, "hybrid without an array accepted");
  require(openmx_xc_pbe_global_hybrid(nullptr, gdens, 0, 0.25, exc, dexdd, decdd, dexdgd, decdgd) == 0
          && openmx_xc_pbe_global_hybrid(dens, gdens, 0, 0.25, exc, dexdd, decdd, dexdgd, nullptr) == 0, "global hybrid without an array accepted");
  // Without spin polarization OpenMX gives both channels half the density and the same gradient,
  // and calls the functional without the symmetrization.
  for (double rho : densities) for (double s_reduced : reduced_gradients) {
    const double g = s_reduced * kf_factor * std::pow(std::fabs(rho), 4.0 / 3.0);
    const double gv[3] = {g * directions[1][0], g * directions[1][1], g * directions[1][2]};
    const SpinDensity density{rho, rho};
    const SpinGradient gradient = gradient_of(gv, gv);
    require(same_short_range_bits(wpbeh_short_range_exchange(density, gradient, 0.11, false),
                                  two_kernel_calls(density, gradient, 0.11, false)),
            "the short-range exchange of equal spins differs from one call of the kernel for each channel");
    ++same_channels;
  }
  require(same_channels > 0, "no case with the same channels");
  std::printf("PASS xc hybrid (%ld comparisons, %ld points with the same channels)\n", checks, same_channels);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string name = argc > 1 ? argv[1] : "";
    const std::string fixture = argc > 2 ? argv[2] : "";
    if (name == "wpbeh-special") special(fixture);
    else if (name == "wpbeh-fixture") ::fixture(fixture);
    else if (name == "hybrid") hybrid();
    else throw std::runtime_error("unknown wpbeh test case");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
