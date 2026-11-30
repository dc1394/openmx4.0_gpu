// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "model.hpp"
#include <optional>
#include <span>
#include <string_view>
namespace openmx::desktop {
struct BasisRecommendation {
  std::string_view potential, basis;
  double valence;
  std::string_view quick, precise;
};
enum class PotentialFamily { unspecified, ca, pbe };
std::span<const BasisRecommendation> standard_basis_catalog();
const BasisRecommendation *standard_basis(std::string_view potential);
std::string canonical_functional(std::string_view functional);
PotentialFamily functional_family(std::string_view functional);
std::optional<std::string>
potential_for_functional(std::string_view potential,
                         std::string_view functional);
std::optional<Species> standard_species(std::string_view element,
                                        std::string_view functional);
std::string species_element(const Species &species);
void initialize_species(Structure &structure, std::string_view functional);
} // namespace openmx::desktop
