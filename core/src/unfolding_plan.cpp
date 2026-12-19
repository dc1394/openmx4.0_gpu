#include "unfolding_plan.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>

namespace openmx::core {
namespace {
constexpr double pi = 3.1415926535897932384626;
using Matrix = double[3][3];

std::array<std::size_t,2> dimensions(const OpenMXUnfoldingInput& input, const OpenMXUnfoldingCrystal& cell)
{
  if (cell.atom_count <= 0 || cell.atom_count != input.settings.atom_count || !input.atom_map ||
      !cell.sites || !cell.cells || !cell.cell_count)
    throw std::invalid_argument("invalid unfolding atom map or crystal dimensions");
  return {static_cast<std::size_t>(cell.atom_count), cell.cell_count};
}

double dot(const double a[3], const double b[3])
{
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

void cross(const double a[3], const double b[3], double c[3])
{
  c[0] = a[1]*b[2] - a[2]*b[1];
  c[1] = a[2]*b[0] - a[0]*b[2];
  c[2] = a[0]*b[1] - a[1]*b[0];
}

void transform(const double v[3], const double matrix[3][3], double out[3])
{
  for (int j = 0; j < 3; ++j) {
    out[j] = v[0]*matrix[0][j] + v[1]*matrix[1][j] + v[2]*matrix[2][j];
    if (!std::isfinite(out[j])) throw std::invalid_argument("non-finite unfolding wave vector");
  }
}

double distance(const OpenMXUnfoldingPoint& a, const OpenMXUnfoldingPoint& b)
{
  const auto x = a.cartesian[0] - b.cartesian[0];
  const auto y = a.cartesian[1] - b.cartesian[1];
  const auto z = a.cartesian[2] - b.cartesian[2];
  return std::sqrt(z*z + y*y + x*x);
}

// Rows of the reference reciprocal lattice in supercell reciprocal coordinates.
// Keep the same determinant evaluation order as the native unfolding solver.
void change_of_basis(const double r[3][3], const double ref[3][3], Matrix& change)
{
  const double determinant =
      r[0][0]*r[1][1]*r[2][2] + r[1][0]*r[2][1]*r[0][2] + r[2][0]*r[0][1]*r[1][2]
    - r[2][0]*r[1][1]*r[0][2] - r[0][1]*r[1][0]*r[2][2] - r[0][0]*r[2][1]*r[1][2];
  if (!std::isfinite(determinant) || determinant == 0.0)
    throw std::invalid_argument("singular supercell reciprocal lattice");
  for (int j = 0; j < 3; ++j) {
    double column[3];
    cross(r[(j+1)%3], r[(j+2)%3], column);
    for (double& v : column) v /= determinant;
    for (int i = 0; i < 3; ++i) change[i][j] = dot(ref[i], column);
  }
}
} // namespace

UnfoldingPlan::UnfoldingPlan(const OpenMXUnfoldingInput& input, const OpenMXUnfoldingCrystal& cell)
    : translation_ids_(dimensions(input, cell)),
      cells_(cell.cells, cell.cells+cell.cell_count)
{
  const auto& ref = input.settings.reference_vectors;
  Matrix reciprocal;
  for (int i = 0; i < 3; ++i) cross(ref[(i+1)%3], ref[(i+2)%3], reciprocal[i]);
  const double volume = dot(ref[0], reciprocal[0]);
  if (!std::isfinite(volume) || volume == 0.0)
    throw std::invalid_argument("singular or non-finite Unfolding.ReferenceVectors");
  volume_ratio_ = cell.volume / volume;
  if (!std::isfinite(volume_ratio_) || volume_ratio_ == 0.0)
    throw std::invalid_argument("invalid unfolding cell volume ratio");
  for (auto& row : reciprocal)
    for (double& v : row) v = 2.0*pi*v / volume;
  group_sites(input, cell);
  assign_cells(input.settings, cell, reciprocal);
  sample_path(input, cell, reciprocal);
}

void UnfoldingPlan::group_sites(const OpenMXUnfoldingInput& input, const OpenMXUnfoldingCrystal& cell)
{
  // Compress arbitrary map labels by first occurrence, preserving image order.
  std::map<int,int> labels;
  offsets_.push_back(0);
  for (int a = 0; a < cell.atom_count; ++a) {
    const int n = cell.sites[a].orbitals;
    if (n <= 0 || n > (INT_MAX-2)/2 - orbital_count_)
      throw std::invalid_argument("invalid orbital count for unfolding");
    orbitals_.push_back(n);
    orbital_count_ += n;
    const auto entry = labels.emplace(input.atom_map[a], static_cast<int>(labels.size()));
    if (entry.second) offsets_.push_back(0);
    const int group = entry.first->second;
    groups_.push_back(group);
    ++offsets_[group+1];
  }
  std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
  auto next = offsets_;
  images_.resize(cell.atom_count);
  for (int a = 0; a < cell.atom_count; ++a) images_[next[groups_[a]]++] = a;
}

void UnfoldingPlan::assign_cells(const OpenMXIoUnfolding& settings, const OpenMXUnfoldingCrystal& cell,
                                 const double reciprocal[3][3])
{
  const auto& ref = settings.reference_vectors;
  const auto& lattice = cell.lattice;
  const double shift[3] = {0.1, 0.1, 0.1};
  double margin[3];
  for (int j = 0; j < 3; ++j) {
    origin_[j] = settings.origin_given ? settings.origin[j] :
        (lattice[0][j] + lattice[1][j] + lattice[2][j])*0.5 -
        (ref[0][j] + ref[1][j] + ref[2][j])*0.5 - shift[j];
    margin[j] = dot(shift, reciprocal[j])*0.5/pi*0.5;
  }

  // Store only occupied translations. A large displacement must not create a
  // dense cube of unoccupied cells or change the order of orbital projection.
  using Key = std::array<int,3>;
  struct Entry { std::size_t index; int last_atom; };
  auto ids = translation_ids_.view();
  for (int attempt = 0; ; ++attempt) {
    std::map<Key,Entry> entries;
    translations_.clear();
    near_boundary_ = false;
    bool duplicate = false;
    for (int a = 0; a < cell.atom_count; ++a) {
      for (std::size_t c = 0; c < cell.cell_count; ++c) {
        double xyz[3];
        for (int j = 0; j < 3; ++j) {
          xyz[j] = cell.sites[a].position[j] - origin_[j];
          for (int k = 0; k < 3; ++k) xyz[j] += cell.cells[c].index[k] * lattice[k][j];
        }
        Key key;
        bool boundary = true;
        for (int j = 0; j < 3; ++j) {
          const double f = dot(xyz, reciprocal[j])*0.5/pi;
          // The original convention assigns exact negative integers to
          // the preceding cell. Do not replace this operation with floor.
          const double index = std::trunc(f) - (f < 0.0 ? 1.0 : 0.0);
          if (!std::isfinite(index) || index < INT_MIN || index > INT_MAX)
            throw std::invalid_argument("unfolding translation outside integer range");
          key[j] = static_cast<int>(index);
          const double diff = std::abs(f - index);
          boundary &= diff < margin[j] || 1.0 - diff < margin[j];
        }
        near_boundary_ |= boundary;
        const auto inserted = entries.emplace(key, Entry{translations_.size(), -1});
        auto& entry = inserted.first->second;
        if (inserted.second) {
          const double v[3] = {double(key[0]), double(key[1]), double(key[2])};
          OpenMXUnfoldingVector translation;
          transform(v, ref, translation.v);
          translations_.push_back(translation);
        }
        duplicate |= entry.last_atom == a;
        entry.last_atom = a;
        element(ids, a, c) = entry.index;
      }
    }
    if (!settings.origin_given && attempt == 0 && near_boundary_) {
      for (int j = 0; j < 3; ++j) origin_[j] -= shift[j];
      continue;
    }
    if (duplicate)
      throw std::invalid_argument("Cannot assign atoms in the reference cell properly! "
                                  "Duplicate translation. Check Unfolding.ReferenceVectors and Unfolding.Referenceorigin.");
    break;
  }
}

void UnfoldingPlan::sample_path(const OpenMXUnfoldingInput& input, const OpenMXUnfoldingCrystal& cell,
                                const double reciprocal[3][3])
{
  const auto& settings = input.settings;
  const bool explicit_path = settings.path_given != 0;
  if (explicit_path ? (!input.path || settings.path_count <= 0)
                    : (!input.kpoints || settings.kpoint_count <= 0))
    throw std::invalid_argument("missing unfolding path or k points");
  const bool single = !explicit_path && settings.kpoint_count == 1;
  const int paths = explicit_path ? settings.path_count : std::max(1, settings.kpoint_count - 1);
  if (paths > INT_MAX/2) throw std::length_error("too many unfolding segments");
  const auto endpoint = [&](int path, int end) {
    return explicit_path ? input.path[path].k[end] : input.kpoints[single ? 0 : path+end].k;
  };
  const auto label = [&](int path, int end) {
    return explicit_path ? input.path[path].label[end] : input.kpoints[single ? 0 : path+end].label;
  };
  Matrix change;
  change_of_basis(cell.reciprocal, reciprocal, change);
  std::vector<double> lengths(paths);
  double length = 0.0;
  for (int i = 0; i < paths; ++i) {
    double delta[3], cartesian[3];
    for (int j = 0; j < 3; ++j) delta[j] = endpoint(i,1)[j] - endpoint(i,0)[j];
    transform(delta, reciprocal, cartesian);
    lengths[i] = std::sqrt(dot(cartesian, cartesian));
    length += lengths[i];
  }
  if (!std::isfinite(length)) throw std::invalid_argument("non-finite unfolding path length");

  // Both endpoints of every segment are sampled, even for a zero-length
  // segment or a minimum grid. A lone k point has no second endpoint.
  const double interval = settings.desired_kpoints > paths ? length/(settings.desired_kpoints-1) : 0.0;
  segments_.resize(paths);
  int count = 0;
  for (int i = 0; i < paths; ++i) {
    const double steps = interval > 0.0 ? lengths[i]/interval : 1.0;
    if (steps >= INT_MAX) throw std::length_error("too many unfolding intervals");
    auto& segment = segments_[i];
    segment.count = single ? 1 : std::max(1, static_cast<int>(steps)) + 1;
    if (segment.count > INT_MAX-count) throw std::length_error("too many unfolding samples");
    count += segment.count;
    std::memcpy(segment.first, label(i,0), sizeof(segment.first));
    std::memcpy(segment.last, label(i,1), sizeof(segment.last));
    segment.first[sizeof(segment.first)-1] = segment.last[sizeof(segment.last)-1] = '\0';
  }
  points_.reserve(count);
  double tick = 0.0;
  for (int i = 0; i < paths; ++i) {
    auto& segment = segments_[i];
    const auto first = points_.size();
    const auto a = endpoint(i,0);
    const auto b = endpoint(i,1);
    for (int step = 0; step < segment.count; ++step) {
      OpenMXUnfoldingPoint point{};
      for (int j = 0; j < 3; ++j)
        point.reference[j] = single ? a[j] : a[j] + step*(b[j]-a[j])/(segment.count-1);
      transform(point.reference, change, point.supercell);
      transform(point.supercell, cell.reciprocal, point.cartesian);
      if (!points_.empty()) point.distance = points_.back().distance + distance(points_.back(), point);
      if (!std::isfinite(point.distance)) throw std::invalid_argument("non-finite unfolding distance");
      points_.push_back(point);
    }
    // Preserve the native plot ticks (sum over segments) and data distances
    // (sum over successive samples, including jumps in a disconnected path).
    segment.start = tick;
    tick += distance(points_[first], points_.back());
    segment.end = tick;
  }
}

OpenMXUnfoldingPlanView UnfoldingPlan::view() const noexcept
{
  return {static_cast<int>(orbitals_.size()), static_cast<int>(offsets_.size()-1), orbital_count_,
          near_boundary_, volume_ratio_, {origin_[0],origin_[1],origin_[2]},
          orbitals_.data(), groups_.data(), offsets_.data(), images_.data(),
          translation_ids_.extent(1), translations_.size(), translation_ids_.data(), translations_.data(),
          static_cast<int>(points_.size()), static_cast<int>(segments_.size()), points_.data(), segments_.data()};
}
} // namespace openmx::core
