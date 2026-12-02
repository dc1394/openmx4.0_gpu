// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace openmx::desktop {
inline constexpr double bohr_angstrom = 0.529177249;  // source/openmx_common.h: BohrR
inline constexpr double hartree_ev = 27.2113845;      // OpenMX's eV2Hartree
inline constexpr double pi = 3.14159265358979323846;
struct Vec3 {
  double x = 0, y = 0, z = 0;
  double &operator[](std::size_t i) { return i == 0 ? x : (i == 1 ? y : z); }
  double operator[](std::size_t i) const {
    return i == 0 ? x : (i == 1 ? y : z);
  }
  Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
  Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
  Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
  Vec3 operator/(double s) const { return *this * (1 / s); }
};
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm(Vec3 a) { return std::sqrt(dot(a, a)); }
inline bool finite(Vec3 a) {
  return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}
struct Cell {
  std::array<Vec3, 3> a{}; // rows: lattice vectors, Angstrom; reciprocal
                           // vectors use the same convention
  Vec3 cartesian(Vec3 f) const { return a[0] * f.x + a[1] * f.y + a[2] * f.z; }
  double determinant() const { return dot(a[0], cross(a[1], a[2])); }
  bool valid() const {
    return finite(a[0]) && finite(a[1]) && finite(a[2]) &&
           std::abs(determinant()) > 1e-12;
  }
  Vec3 fractional(Vec3 c) const {
    if (!valid())
      throw std::runtime_error("The unit cell is singular.");
    const double d = determinant();
    return {dot(c, cross(a[1], a[2])) / d, dot(c, cross(a[2], a[0])) / d,
            dot(c, cross(a[0], a[1])) / d};
  }
  Cell reciprocal() const {
    if (!valid())
      throw std::runtime_error(
          "A reciprocal cell needs nonsingular lattice vectors.");
    const double f = 2 * pi / determinant();
    return {{{cross(a[1], a[2]) * f, cross(a[2], a[0]) * f,
              cross(a[0], a[1]) * f}}};
  }
};
struct Atom {
  std::string species, element;
  Vec3 position{};
  std::vector<std::string>
      extra; // spin charges, angles and all subsequent fields, unchanged
  std::array<bool, 3> fixed{false, false, false};
};
struct Species {
  std::string name, basis, potential;
  std::string mass;
};
struct Structure {
  Cell cell;
  bool periodic = false;
  std::vector<Atom> atoms;
  std::vector<Species> species;
};
struct Frame {
  Structure structure;
  double time_fs = std::numeric_limits<double>::quiet_NaN();
  double energy_ha = std::numeric_limits<double>::quiet_NaN();
  double temperature_k = std::numeric_limits<double>::quiet_NaN();
  bool scf_converged = false;
  std::string comment;
};
struct Curve {
  std::string name;
  std::vector<double> x, y;
  int spin = 0;
};
struct PlotData {
  std::vector<Curve> curves;
  std::vector<std::pair<double, std::string>> ticks;
  std::string x_label, y_label;
};
struct Triangle {
  std::array<Vec3, 3> p;
  std::array<double, 3> weight{};
  int channel = 0;
};
struct ScalarGrid {
  std::array<std::size_t, 3> n{};
  Vec3 origin;
  Cell steps;
  bool periodic = false;
  std::vector<double> values, weights;
  std::string name;
  std::size_t index(std::size_t i, std::size_t j, std::size_t k) const {
    return (i * n[1] + j) * n[2] + k;
  }
};
std::string element_of(const std::string &species);
double covalent_radius(const std::string &element);
Structure supercell(const Structure &input, std::array<int, 3> repeats);
} // namespace openmx::desktop
