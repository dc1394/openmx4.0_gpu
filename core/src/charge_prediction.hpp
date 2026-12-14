#pragma once

#include <openmx/scf/charge.hpp>

namespace openmx::core {

// Only the adapter to the legacy symmetric eigensolver needs row pointers.
struct ChargePrediction {
  scf::ChargeExtrapolator extrapolator;
  std::vector<double> current, eigenvectors, eigenvalues;
  std::vector<double*> rows;
};

}  // namespace openmx::core
