#ifndef OPENMX_MIXING_RHOK_INTERNAL_H
#define OPENMX_MIXING_RHOK_INTERNAL_H
#include "openmx_mixing_rhok_state.h"
#include "openmx_core_native_resources.h"
#include "openmx_core_mixing.h"
#include "openmx_core_energy.h"

struct OpenMXMixingRhokState {
  OpenMXMemoryLog *memory_log;
  struct OpenMXAdaptiveScf *adaptive;
  OpenMXMixingHistory *history; /* borrowed from this calculation */
  OpenMXBandEnergies *energies; /* borrowed from this calculation */
  int initialized;
  int diis_first_normal,diis_first_negf;
  int kerker_first_normal,kerker_first_negf;
};
typedef OpenMXMixingRhokState MixingRhokState;
#endif
