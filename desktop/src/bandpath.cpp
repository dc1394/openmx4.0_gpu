// SPDX-License-Identifier: GPL-3.0-or-later
#include <openmx/desktop/bandpath.hpp>
#include <openmx/desktop/document.hpp>
#include <algorithm>
#include <charconv>

namespace openmx::desktop {
std::vector<BandSegment> parse_band_segments(const std::vector<std::string> &rows) {
  std::vector<BandSegment> segments;
  for (const auto &row : rows) {
    const auto f = tokens(row);
    if (f.empty()) continue;
    if (f.size() != 9)
      throw std::runtime_error("k点経路の各行には点数、始点と終点の3座標、2つの点名が必要です。");
    const int n = positive_count(f[0]);
    if (f[7].size() >= 500 || f[8].size() >= 500)
      throw std::runtime_error("k点のラベルが長すぎます。");
    segments.push_back({n, {number(f[1]), number(f[2]), number(f[3])},
                           {number(f[4]), number(f[5]), number(f[6])}, f[7], f[8]});
  }
  return segments;
}
std::vector<std::string> band_rows(const std::vector<BandSegment> &segments) {
  std::vector<std::string> rows;
  for (const auto &s : segments) {
    std::string row = std::to_string(s.count);
    for (const auto p : {s.begin, s.end})
      for (int i=0; i<3; ++i) row += "  " + decimal(p[i]);
    rows.push_back(row + "  " + s.left + " " + s.right);
  }
  return rows;
}
Cell band_reference_cell(const Document &d, const Cell &cell) {
  const auto rows = d.block("Band.kpath.UnitCell");
  if (!rows.empty()) {
    Cell reference;
    const double scale = lower(d.value("Atoms.UnitVectors.Unit", "Ang")) == "au" ? bohr_angstrom : 1.;
    int n = 0;
    for (const auto &row : rows) {
      const auto f = tokens(row);
      if (f.empty()) continue;
      if (n == 3 || f.size() != 3) throw std::runtime_error("Band.kpath.UnitCell には3本の格子ベクトルが必要です。");
      reference.a[n++] = Vec3{number(f[0]), number(f[1]), number(f[2])} * scale;
    }
    if (n != 3 || !reference.valid()) throw std::runtime_error("Band.kpath.UnitCell の格子が無効です。");
    return reference;
  }
  return cell;
}
BandAxis input_band_axis(const Document &d, const Cell &cell) {
  BandAxis result;
  result.segments = parse_band_segments(d.block("Band.kpath"));
  const auto declared = d.value("Band.Nkpath", "0");
  int count = 0;
  const auto [end, error] = std::from_chars(declared.data(), declared.data()+declared.size(), count);
  if (error != std::errc{} || end != declared.data()+declared.size() || count < 0 ||
      static_cast<std::size_t>(count) != result.segments.size())
    throw std::runtime_error("Band.Nkpath を経路の区間数に合わせてください。");
  if (result.segments.empty()) return result;
  result.reciprocal = cell.reciprocal();
  if (!d.block("Band.kpath.UnitCell").empty()) {
    const auto reciprocal = band_reference_cell(d,cell).reciprocal();
    // Input_std.c converts the optional reference basis to the calculation basis before writing .Band.
    for (auto &s : result.segments) {
      s.begin = result.reciprocal.fractional(reciprocal.cartesian(s.begin));
      s.end   = result.reciprocal.fractional(reciprocal.cartesian(s.end));
    }
  }
  return result;
}
BandTicks band_ticks(const BandAxis &axis) {
  BandTicks ticks;
  double x = 0;
  std::string lastLabel;
  auto add = [&](const std::string &label) {
    if (ticks.empty() || ticks.back().first != x) ticks.emplace_back(x, label);
    else if (lastLabel != label) ticks.back().second += " | " + label;
    lastLabel = label;
  };
  for (const auto &s : axis.segments) {
    add(s.left);
    x += norm(axis.reciprocal.cartesian(s.end - s.begin));
    add(s.right);
  }
  return ticks;
}
bool same_band_sampling(const BandAxis &a, const BandAxis &b) {
  if (a.segments.empty() || a.segments.size() != b.segments.size()) return false;
  // Compare reciprocal metrics, which also accepts a rigid rotation of the same crystal.
  for (int i=0; i<3; ++i) for (int j=0; j<=i; ++j) {
    const auto x = dot(a.reciprocal.a[i], a.reciprocal.a[j]);
    const auto y = dot(b.reciprocal.a[i], b.reciprocal.a[j]);
    // Legacy Band exporters round reciprocal vectors or use a slightly
    // different Bohr radius. Scale off-diagonal tolerances by the vector norms.
    const double scale = std::max(norm(a.reciprocal.a[i])*norm(a.reciprocal.a[j]),
                                  norm(b.reciprocal.a[i])*norm(b.reciprocal.a[j]));
    if (std::abs(x-y) > 1e-6 * scale) return false;
  }
  for (std::size_t i=0; i<a.segments.size(); ++i) {
    const auto &s = a.segments[i], &t = b.segments[i];
    if (s.count != t.count || norm(s.begin-t.begin)>1e-7 || norm(s.end-t.end)>1e-7) return false;
  }
  return true;
}
} // namespace openmx::desktop
