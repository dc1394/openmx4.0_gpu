#ifndef OPENMX_MIXING_V_INTERNAL_H
#define OPENMX_MIXING_V_INTERNAL_H
#include "openmx_mixing_v_state.h"
#include "openmx_core_native_resources.h"
#include "openmx_core_mixing.h"
#include "openmx_core_energy.h"

struct OpenMXMixingVState {
  OpenMXMemoryLog *memory_log;
  struct OpenMXAdaptiveScf *adaptive;
  OpenMXReciprocalHistory *potential; /* grid storage belongs to the calculation */
  OpenMXMixingHistory *history; /* borrowed from this calculation */
  OpenMXBandEnergies *energies; /* borrowed from this calculation */
  int initialized,diis_first,kerker_first;
};
typedef OpenMXMixingVState MixingVState;
#endif
