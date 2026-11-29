// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <openmx/desktop/surface.hpp>

namespace openmx::desktop {
namespace {
struct Vertex {
  Vec3 p;
  double v, w;
};
Vertex interpolate(const Vertex &a, const Vertex &b, double level) {
  const double t = std::clamp((level - a.v) / (b.v - a.v), 0.0, 1.0);
  return {a.p + (b.p - a.p) * t, level, a.w + (b.w - a.w) * t};
}
void append(std::vector<Triangle> &result, const Vertex &a, const Vertex &b,
            const Vertex &c, int channel, std::size_t limit) {
  if (norm(cross(b.p - a.p, c.p - a.p)) < 1e-18)
    return;
  if (result.size() >= limit)
    throw std::runtime_error(
        "Surface exceeds the triangle limit; reduce the mesh size.");
  result.push_back({{a.p, b.p, c.p}, {a.w, b.w, c.w}, channel});
}
} // namespace
std::vector<Triangle> isosurface(const ScalarGrid &g, double level, int channel,
                                 std::size_t limit,
                                 const std::function<bool()> &cancelled) {
  std::size_t size = 1;
  for (auto n : g.n) {
    if (n < (g.periodic ? 1u : 2u) || size > 64000000 / n)
      throw std::runtime_error("Invalid isosurface grid.");
    size *= n;
  }
  if (size != g.values.size() ||
      (!g.weights.empty() && g.weights.size() != size) || !g.steps.valid() ||
      !std::isfinite(level))
    throw std::runtime_error("Invalid scalar-grid data.");
  const std::array<std::array<int, 3>, 8> offsets{{{0, 0, 0},
                                                   {1, 0, 0},
                                                   {1, 1, 0},
                                                   {0, 1, 0},
                                                   {0, 0, 1},
                                                   {1, 0, 1},
                                                   {1, 1, 1},
                                                   {0, 1, 1}}};
  const std::array<std::array<int, 4>, 6> tetra{{{0, 1, 2, 6},
                                                 {0, 2, 3, 6},
                                                 {0, 3, 7, 6},
                                                 {0, 7, 4, 6},
                                                 {0, 4, 5, 6},
                                                 {0, 5, 1, 6}}};
  std::vector<Triangle> result;
  const std::size_t nx = g.n[0] - (g.periodic ? 0 : 1),
                    ny = g.n[1] - (g.periodic ? 0 : 1),
                    nz = g.n[2] - (g.periodic ? 0 : 1);
  for (std::size_t i = 0; i < nx; ++i) {
    if (cancelled && cancelled())
      throw std::runtime_error("Surface calculation cancelled.");
    for (std::size_t j = 0; j < ny; ++j)
      for (std::size_t k = 0; k < nz; ++k) {
        std::array<Vertex, 8> vertices;
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (std::size_t v = 0; v < 8; ++v) {
          const auto &d = offsets[v];
          const std::size_t x = i + d[0], y = j + d[1], z = k + d[2],
                            at = g.index(x % g.n[0], y % g.n[1], z % g.n[2]);
          const double val = g.values[at];
          if (!std::isfinite(val))
            throw std::runtime_error("Nonfinite grid value.");
          vertices[v] = {
              g.origin + g.steps.cartesian({double(x), double(y), double(z)}),
              val, g.weights.empty() ? 0 : g.weights[at]};
          lo = std::min(lo, val);
          hi = std::max(hi, val);
        }
        if (level < lo || level > hi || lo == hi)
          continue;
        for (const auto &t : tetra) {
          std::array<int, 4> inside{}, outside{};
          int ni = 0, no = 0;
          for (int v : t) {
            if (vertices[v].v < level)
              inside[ni++] = v;
            else
              outside[no++] = v;
          }
          if (ni == 0 || ni == 4)
            continue;
          if (ni == 1 || ni == 3) {
            const bool invert = ni == 3;
            const auto c = invert ? outside[0] : inside[0];
            const auto &other = invert ? inside : outside;
            const auto a = interpolate(vertices[c], vertices[other[0]], level),
                       b = interpolate(vertices[c], vertices[other[1]], level),
                       d = interpolate(vertices[c], vertices[other[2]], level);
            if (invert)
              append(result, a, d, b, channel, limit);
            else
              append(result, a, b, d, channel, limit);
          } else {
            const auto a = interpolate(vertices[inside[0]],
                                       vertices[outside[0]], level),
                       b = interpolate(vertices[inside[0]],
                                       vertices[outside[1]], level),
                       c = interpolate(vertices[inside[1]],
                                       vertices[outside[0]], level),
                       d = interpolate(vertices[inside[1]],
                                       vertices[outside[1]], level);
            append(result, a, b, c, channel, limit);
            append(result, b, d, c, channel, limit);
          }
        }
      }
  }
  return result;
}
std::vector<Triangle>
first_brillouin_zone(const std::vector<Triangle> &triangles, const Cell &b,
                     std::size_t limit,
                     const std::function<bool()> &cancelled) {
  if (!b.valid())
    throw std::runtime_error("Invalid reciprocal lattice.");
  // For any reduced fractional coordinate, R <= (|b1|+|b2|+|b3|)/2.
  // A reciprocal vector longer than 2R cannot cut that ball. For an omitted
  // integer vector n (some |n_i|>shell), |B n| >= (shell+1)/||B^-1||_F.
  const double radius = (norm(b.a[0]) + norm(b.a[1]) + norm(b.a[2])) / 2;
  const Vec3 e0 = b.fractional({1, 0, 0}), e1 = b.fractional({0, 1, 0}),
             e2 = b.fractional({0, 0, 1});
  const double inverse_norm =
      std::sqrt(dot(e0, e0) + dot(e1, e1) + dot(e2, e2));
  const int shell = static_cast<int>(std::ceil(2 * radius * inverse_norm));
  if (shell > 12)
    throw std::runtime_error("Reciprocal basis is too skewed; use a reduced "
                             "unit cell for first-BZ clipping.");
  std::vector<Vec3> planes;
  for (int i = -shell; i <= shell; ++i)
    for (int j = -shell; j <= shell; ++j)
      for (int k = -shell; k <= shell; ++k)
        if (i || j || k) {
          const auto g = b.cartesian({double(i), double(j), double(k)});
          if (norm(g) <= 2 * radius + 1e-10)
            planes.push_back(g);
        }
  std::sort(planes.begin(), planes.end(),
            [](Vec3 a, Vec3 c) { return dot(a, a) < dot(c, c); });
  std::vector<Triangle> result;
  for (const auto &triangle : triangles) {
    if (cancelled && cancelled())
      throw std::runtime_error("Surface calculation cancelled.");
    // Enumerating translated copies and clipping them, instead of independently
    // folding vertices, preserves the topology of triangles crossing BZ faces.
    Vec3 center = (triangle.p[0] + triangle.p[1] + triangle.p[2]) / 3;
    auto f = b.fractional(center);
    Vec3 base{std::round(f.x), std::round(f.y), std::round(f.z)};
    double extent = 0;
    for (const auto &p : triangle.p)
      extent = std::max(extent, norm(p - center));
    const int shifts =
        static_cast<int>(std::ceil((radius + extent) * inverse_norm)) + 1;
    if (shifts > 12)
      throw std::runtime_error(
          "Surface mesh is too coarse for this reciprocal cell.");
    for (int i = -shifts; i <= shifts; ++i)
      for (int j = -shifts; j <= shifts; ++j)
        for (int k = -shifts; k <= shifts; ++k) {
          const auto shift =
              b.cartesian(base + Vec3{double(i), double(j), double(k)});
          if (norm(center - shift) > radius + extent + 1e-10)
            continue;
          std::vector<Vertex> polygon;
          for (std::size_t v = 0; v < 3; ++v)
            polygon.push_back({triangle.p[v] - shift, 0, triangle.weight[v]});
          for (const auto &g : planes) {
            if (polygon.empty())
              break;
            std::vector<Vertex> clipped;
            const double half = dot(g, g) / 2;
            for (std::size_t p = 0; p < polygon.size(); ++p) {
              const auto &a = polygon[p];
              const auto &c = polygon[(p + 1) % polygon.size()];
              const double da = dot(a.p, g) - half, dc = dot(c.p, g) - half;
              const bool ia = da <= 1e-11, ic = dc <= 1e-11;
              if (ia)
                clipped.push_back(a);
              if (ia != ic) {
                const double t = da / (da - dc);
                clipped.push_back(
                    {a.p + (c.p - a.p) * t, 0, a.w + (c.w - a.w) * t});
              }
            }
            polygon = std::move(clipped);
          }
          for (std::size_t p = 1; p + 1 < polygon.size(); ++p)
            append(result, polygon[0], polygon[p], polygon[p + 1],
                   triangle.channel, limit);
        }
  }
  return result;
}
} // namespace openmx::desktop
