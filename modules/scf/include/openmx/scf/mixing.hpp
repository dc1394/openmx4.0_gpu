#pragma once

#include "mixing.h"
#include <limits>
#include <stdexcept>

namespace openmx::scf {

// The numeric values are the native scf.Mixing.Type selectors.
enum class MixingMethod : int {
  simple=OPENMX_SCF_MIX_SIMPLE,
  diis=OPENMX_SCF_MIX_DIIS,
  gr_pulay=OPENMX_SCF_MIX_GR_PULAY,
  kerker=OPENMX_SCF_MIX_KERKER,
  diis_k=OPENMX_SCF_MIX_DIIS_K,
  diis_h=OPENMX_SCF_MIX_DIIS_H,
  adiis=OPENMX_SCF_MIX_ADIIS,
  diis_v=OPENMX_SCF_MIX_DIIS_V
};

struct MixingLayout {
  int density, reciprocal, hamiltonian;
};

// The history includes the current and trial rows. Hamiltonian mixing
// needs one further row. Simple and Kerker use fixed-size histories.
[[nodiscard]] constexpr MixingLayout mixing_layout(MixingMethod method, int history,
                                                    int start, int interval)
{
  if (start<0) throw std::invalid_argument("scf.Mixing.StartPulay cannot be negative");
  if (method==MixingMethod::simple) return {3,1,0};
  if (method==MixingMethod::kerker) return {3,3,0};
  if (history<1 || history>std::numeric_limits<int>::max()-3)
    throw std::invalid_argument("scf.Mixing.History must be positive and leave room for working rows");
  if (method==MixingMethod::diis && start<4)
    throw std::invalid_argument("For RMM-DIIS, scf.Mixing.StartPulay should be set to larger than 3.");
  const int slots=history+2;
  switch (method) {
    case MixingMethod::diis_k:
    case MixingMethod::diis_v:
      if (interval<=0)
        throw std::invalid_argument("scf.Mixing.EveryPulay must be positive for RMM-DIISK and RMM-DIISV");
      // The Gram matrix extent and MPI reduction count are native ints.
      if (slots>std::numeric_limits<int>::max()/slots)
        throw std::invalid_argument("scf.Mixing.History exceeds the reciprocal Gram matrix limit");
      return {3,slots,0};
    case MixingMethod::diis_h:
      return {3,1,slots+1};
    case MixingMethod::gr_pulay:
      if (slots-1>std::numeric_limits<int>::max()/slots)
        throw std::invalid_argument("scf.Mixing.History exceeds the GR-Pulay pair count limit");
      return {slots,1,slots+1};
    case MixingMethod::diis:
    case MixingMethod::adiis:
      return {slots,1,slots+1};
    default:
      throw std::invalid_argument("unknown scf.Mixing.Type");
  }
}

// An SCF keyword override takes precedence over automatic acceleration.
// The caller checks whether a restart from a later MD step is available.
[[nodiscard]] constexpr int restart_pulay_start(int current, int configured,
                                                int iteration, int limit, double squared_norm) noexcept
{
  if (current==configured && iteration<configured && configured<limit && squared_norm<0.01)
    return iteration+1;
  return current;
}

}  // namespace openmx::scf
