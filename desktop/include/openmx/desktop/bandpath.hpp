// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "model.hpp"

namespace openmx::desktop {
class Document;
struct BandSegment {
  int count;
  Vec3 begin, end;
  std::string left, right;
};
struct BandAxis {
  Cell reciprocal; // rows in inverse Angstroms, including 2 pi
  std::vector<BandSegment> segments; // fractions of the above basis
};
using BandTicks = std::vector<std::pair<double, std::string>>;
std::vector<BandSegment> parse_band_segments(const std::vector<std::string> &rows);
std::vector<std::string> band_rows(const std::vector<BandSegment> &segments);
Cell band_reference_cell(const Document &input, const Cell &cell);
BandAxis input_band_axis(const Document &input, const Cell &cell);
BandTicks band_ticks(const BandAxis &axis);
bool same_band_sampling(const BandAxis &a, const BandAxis &b);
struct SuggestedBandPath {
  std::string lattice;
  std::vector<BandSegment> segments;
};
SuggestedBandPath viewer_band_path(const Cell &cell);
} // namespace openmx::desktop
