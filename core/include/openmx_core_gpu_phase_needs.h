#ifndef OPENMX_CORE_GPU_PHASE_NEEDS_H
#define OPENMX_CORE_GPU_PHASE_NEEDS_H

#include <stddef.h>
#include <string.h>

/* Per physical GPU, in bytes, on this rank. The calculation's host-side
   phase planners publish in sequence. Full concurrency needs guide the
   Set_Hamiltonian cache. The separate plan_* entries describe the selected
   wave and must stay free beside Mixing_H's long-lived residual history. */
enum { OPENMX_GPU_PHASE_NEED_SLOTS = 12 };
typedef struct OpenMXGpuPhaseNeeds {
  struct {
    char name[32];
    size_t bytes;
  } entries[OPENMX_GPU_PHASE_NEED_SLOTS];
} OpenMXGpuPhaseNeeds;

static inline void OpenMX_GpuPhaseNeed_Register(OpenMXGpuPhaseNeeds *needs,
                                                const char *phase, size_t bytes)
{
  if (!needs || !phase || !*phase) return;
  for (int i=0; i<OPENMX_GPU_PHASE_NEED_SLOTS; ++i) {
    char *name = needs->entries[i].name;
    const size_t limit = sizeof(needs->entries[i].name)-1;
    if (!*name || strncmp(name,phase,limit)==0) {
      if (!*name) {
        strncpy(name,phase,limit);
        name[limit]='\0';
      }
      needs->entries[i].bytes=bytes;
      return;
    }
  }
}

static inline size_t OpenMX_GpuPhaseNeed_Max(const OpenMXGpuPhaseNeeds *needs)
{
  size_t peak=0;
  if (!needs) return 0;
  for (int i=0; i<OPENMX_GPU_PHASE_NEED_SLOTS; ++i) {
    if (needs->entries[i].bytes>peak && strncmp(needs->entries[i].name,"plan_",5)!=0)
      peak=needs->entries[i].bytes;
  }
  return peak;
}

static inline size_t OpenMX_GpuPhaseNeed_MaxPrefixed(const OpenMXGpuPhaseNeeds *needs,
                                                    const char *prefix)
{
  size_t peak=0;
  if (!needs || !prefix || !*prefix) return 0;
  const size_t length=strlen(prefix);
  for (int i=0; i<OPENMX_GPU_PHASE_NEED_SLOTS; ++i) {
    if (needs->entries[i].bytes>peak && strncmp(needs->entries[i].name,prefix,length)==0)
      peak=needs->entries[i].bytes;
  }
  return peak;
}

static inline size_t OpenMX_GpuPhaseNeed_Plan(const OpenMXGpuPhaseNeeds *needs)
{
  return OpenMX_GpuPhaseNeed_MaxPrefixed(needs,"plan_");
}
#endif
