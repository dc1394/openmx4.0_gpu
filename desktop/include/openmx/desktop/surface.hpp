// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "model.hpp"
#include <functional>

namespace openmx::desktop {
// Original marching-tetrahedra implementation. Cube: finite domain. Fermi:
// periodic cells, including the wrap-around cells at every mesh boundary.
std::vector<Triangle> isosurface(const ScalarGrid &grid, double level,
                                 int channel = 0,
                                 std::size_t triangle_limit = 2000000,
                                 const std::function<bool()> &cancelled = {});
// Fold periodic surfaces into the Wigner-Seitz first Brillouin zone and clip
// triangles against reciprocal-lattice bisectors. Reject cells whose finite
// enumeration cannot certify that every possible cutting plane is included.
std::vector<Triangle>
first_brillouin_zone(const std::vector<Triangle> &triangles,
                     const Cell &reciprocal,
                     std::size_t triangle_limit = 2000000,
                     const std::function<bool()> &cancelled = {});
} // namespace openmx::desktop
