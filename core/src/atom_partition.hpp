#pragma once
#include "openmx_core_atom_partition.h"
#include <vector>

namespace openmx::core {

class AtomDistribution {
 public:
  AtomDistribution(const OpenMXAtomPartitionInput&, const OpenMXAtomPartition* previous);
  AtomDistribution(const AtomDistribution&) = delete;
  AtomDistribution& operator=(const AtomDistribution&) = delete;
  const OpenMXAtomPartition* view() const noexcept { return &view_; }

 private:
  std::vector<int> owners_, local_;
  std::vector<double> elapsed_;
  OpenMXAtomPartition view_{};
};

}  // namespace openmx::core
