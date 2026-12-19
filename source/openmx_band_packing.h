#ifndef OPENMX_BAND_PACKING_H
#define OPENMX_BAND_PACKING_H

#include "openmx_core.h"
#include <stdio.h>

/* Record a workspace shape once per calculation. The same buffers are
   reconstructed for many components, k points and SCF iterations. The
   dense variant does not need the per-process end offsets (ie1). */
static inline void OpenMX_RecordBandPacking(OpenMXMemoryLog *log, const char *section,
                                             size_t ranks, size_t atoms, int has_end)
{
  if (!openmx_memory_first(log,section)) return;
  const char *const names[] = {"My_NZeros", "My_Matomnum", "is1", "ie1", "is2", "order_GA"};
  const size_t counts[] = {ranks, ranks, ranks, has_end ? ranks : 0, ranks, atoms+2};
  for (size_t i=0; i<sizeof(names)/sizeof(names[0]); ++i) {
    if (counts[i]) {
      char label[128];
      snprintf(label,sizeof(label),"%s: %s",section,names[i]);
      openmx_memory_record(log,label,sizeof(int)*counts[i]);
    }
  }
}

#endif
