// Common trial chemical potential search from OpenMX Cluster_DFT_ON2.c
// and EGAC_DFT.c. Keep the interpolation and refinement operation order.
#include <openmx/scf/chemical.h>
#include <array>
#include <cmath>
#include <limits>

namespace {
using Sample = OpenMXScfSample;

double fallback(double y, double factor = 1)
{
  return std::abs(y) > 0.02 ? -std::copysign(0.02, y) : -(y + factor*y*y);
}

// The legacy NVHPC host search contracts products and sums. A tiny change
// in the secant numerator can select another branch near a flat residual.
double multiply_add(double a, double b, double c)
{
#ifdef OPENMX_SCF_FUSED_INTERPOLATION
  return std::fma(a,b,c);
#else
  return a*b+c;
#endif
}

double predict(const OpenMXScfResponse (&history)[3], double y)
{
  const auto [a11, a12, z0] = history[0];
  const auto [a21, a22, z1] = history[1];
  const auto [a31, a32, z2] = history[2];
  const double a13 = a11*a12, a23 = a21*a22, a33 = a31*a32;
  double det = multiply_add(a21*a32,a13,a11*a22*a33);
  det = multiply_add(a31*a12,a23,det);
  det = multiply_add(-a11*a32,a23,det);
  det = multiply_add(-a31*a22,a13,det);
  det = multiply_add(-a21*a12,a33,det);
  if (det == 0) return fallback(y);
  // Cramer's rule for the three coefficients of the first-step response.
  const auto coefficient = [&](double c0, double c1, double c2) {
    return multiply_add(c2,z2,multiply_add(c1,z1,c0*z0)) / det;
  };
  const double a1 = coefficient(multiply_add(a22,a33,-a23*a32),
                                multiply_add(a13,a32,-a12*a33),
                                multiply_add(a12,a23,-a13*a22));
  const double a2 = coefficient(multiply_add(a23,a31,-a21*a33),
                                multiply_add(a11,a33,-a13*a31),
                                multiply_add(a13,a21,-a11*a23));
  const double a3 = coefficient(multiply_add(a21,a32,-a22*a31),
                                multiply_add(a12,a31,-a11*a32),
                                multiply_add(a11,a22,-a12*a21));
  const double denominator = multiply_add(a3,y,a2);
  if (denominator == 0) return fallback(y);
  const double step = -a1*y/denominator;
  return std::isfinite(step) ? step : fallback(y);
}

double linear(Sample a, Sample b)
{
  if (a.residual == b.residual) return std::numeric_limits<double>::quiet_NaN();
  return multiply_add(b.mu,a.residual,-a.mu*b.residual)/(a.residual - b.residual);
}

double quadratic(const Sample (&samples)[3])
{
  const auto [x0, y0] = samples[0];
  const auto [x1, y1] = samples[1];
  const auto [x2, y2] = samples[2];
  if (x0 == x1 || x0 == x2 || x1 == x2) return std::numeric_limits<double>::quiet_NaN();
  double a = y0/(x0-x2)/(x0-x1) - y1/(x1-x2)/(x0-x1) + y2/(x0-x2)/(x1-x2);
  double b = -(x2+x1)*y0/(x0-x2)/(x0-x1) + (x0+x2)*y1/(x1-x2)/(x0-x1) - (x1+x0)*y2/(x0-x2)/(x1-x2);
  double c = x1*x2*y0/(x0-x2)/(x0-x1) - x2*x0*y1/(x1-x2)/(x0-x1) + x0*x1*y2/(x0-x2)/(x1-x2);

  double scale = 0.3, previous = 1000;
  for (int iter = 0; iter < 100; ++iter) {
    const double g0 = a*x0*x0 + b*x0 + c - y0;
    const double g1 = a*x1*x1 + b*x1 + c - y1;
    const double g2 = a*x2*x2 + b*x2 + c - y2;
    const double da = 2.0*(g0*x0*x0 + g1*x1*x1 + g2*x2*x2);
    const double db = 2.0*(g0*x0 + g1*x1 + g2*x2);
    const double dc = 2.0*(g0 + g1 + g2);
    const double norm = std::sqrt(da*da + db*db + dc*dc);
    if (previous < norm) scale /= 1.5;
    previous = norm;
    a -= scale*da;
    b -= scale*db;
    c -= scale*dc;
    if (norm < 1e-11) break;
  }
  const double root = std::sqrt(std::abs(b*b-4*a*c));
  const double denom = b >= 0 ? b + root : 2.0*a;
  if (denom == 0) return std::numeric_limits<double>::quiet_NaN();
  return (b >= 0 ? -2.0*c : -b+root) / denom;
}

// Stable ordering for four samples, with no sort workspace or heap allocations.
template<class Key>
std::array<Sample, 4> ordered(std::array<Sample, 4> points, Key key)
{
  for (int i = 1; i < 4; ++i)
    for (int j = i; j > 0 && key(points[j]) < key(points[j-1]); --j)
      std::swap(points[j], points[j-1]);
  return points;
}

double interpolate(Sample (&samples)[3], Sample current)
{
  const std::array<Sample, 4> points{samples[0], samples[1], samples[2], current};
  auto sorted = ordered(points, [](Sample p) { return p.mu; });
  int bracket = -1;
  for (int i = 0; i < 3; ++i)
    if (sorted[i].residual * sorted[i+1].residual < 0) bracket = i;
  if (bracket < 0) {
    sorted = ordered(points, [](Sample p) { return std::abs(p.residual); });
  }
  // Keep the last sign change and the closer of the two outer residuals.
  const int first = bracket == 2 ||
      (bracket == 1 && std::abs(sorted[0].residual) >= std::abs(sorted[3].residual));
  for (int i = 0; i < 3; ++i) samples[i] = sorted[first+i];
  return bracket < 0 ? linear(samples[0], samples[1]) : quadratic(samples);
}
}  // namespace

extern "C" void openmx_scf_mu_seed(OpenMXScfMuHistory* history, double mu, double residual, double step)
{
  history->samples[0] = {mu, residual};
  history->first_step = step;
}

extern "C" double openmx_scf_mu_next(OpenMXScfMuHistory* history, int scf_iteration,
                                      int trial, double mu, double residual)
{
  auto& samples = history->samples;
  auto& responses = history->responses;
  if (trial == 1) {
    const double step = scf_iteration < 4 ? fallback(residual, 10) : predict(responses, residual);
    openmx_scf_mu_seed(history, mu, residual, step);
    return mu + step;
  }
  double candidate;
  if (trial == 2) {
    responses[2] = responses[1];
    responses[1] = responses[0];
    responses[0] = {samples[0].residual, history->first_step, residual};
    samples[1] = {mu, residual};
    candidate = linear(samples[0], samples[1]);
  } else if (trial == 3) {
    samples[2] = {mu, residual};
    candidate = quadratic(samples);
  } else {
    candidate = interpolate(samples, {mu, residual});
  }
  if (!std::isfinite(candidate)) return mu + fallback(residual);
  const double limit = trial == 2 ? 0.1 : 0.02;
  return std::abs(candidate-mu) > limit ? mu + std::copysign(limit, candidate-mu) : candidate;
}
