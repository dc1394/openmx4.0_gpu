#ifndef OPENMX_IO_MD_SCHEDULE_H
#define OPENMX_IO_MD_SCHEDULE_H

#include "keyword_file.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { OPENMX_IO_MAX_MD_POINTS = 29 };
typedef enum {
  OPENMX_IO_MD_VELOCITY_SCALING, /* step, interval, temperature (K), retention */
  OPENMX_IO_MD_THERMOSTAT,       /* step, temperature (K) */
  OPENMX_IO_MD_PRESSURE          /* step, pressure (GPa) */
} OpenMXIoMDControl;

typedef struct {
  double step, value;
  int interval;                  /* zero for non-scaling schedules */
  double retention;
} OpenMXIoMDPoint;

typedef struct {
  int count;
  OpenMXIoMDPoint points[OPENMX_IO_MAX_MD_POINTS];
} OpenMXIoMDSchedule;

/* Read MD.TempControl or MD.CellPressureControl without consulting MD.Type.
   Return 1 for a complete block, 0 if absent, -1 for invalid arguments or
   malformed data. Only success modifies the caller's schedule. */
int openmx_io_read_md_schedule(OpenMXKeywordFiles *files, OpenMXIoMDControl control,
    OpenMXIoMDSchedule *out, char *message, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
