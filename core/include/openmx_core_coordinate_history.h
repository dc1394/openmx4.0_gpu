#ifndef OPENMX_CORE_COORDINATE_HISTORY_H
#define OPENMX_CORE_COORDINATE_HISTORY_H
#include "openmx_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One frame is a contiguous span of stride doubles. Geometry uses the
   original site and component indices: site 0 is padding, sites 1..atoms
   are followed by three cell-vector slots, and components are 1..3.
   Charge coordinates pack 3*atoms values without padding. */
typedef struct {
  double *data;
  size_t stride;
  int count;
} OpenMXHistoryFrames;

typedef struct {
  OpenMXHistoryFrames positions, residuals, charge;
} OpenMXCoordinateHistory;

/* Unchecked inner-loop accessors for valid frame and site indices. */
static inline double *openmx_history_frame(OpenMXHistoryFrames series, int frame)
{
  return series.data+(size_t)frame*series.stride;
}

static inline double *openmx_history_site(OpenMXHistoryFrames series, int frame, int site)
{
  return openmx_history_frame(series,frame)+4*(size_t)site;
}

/* Allocate one zeroed backing store per calculation. DIIS retains a spare
   frame for the native optimizer and restart format. Failed requests keep
   the existing store intact. Successful replacement, clear, finish and
   destruction invalidate previous views and require quiescent borrowers. */
int openmx_core_prepare_coordinate_history(OpenMXCoreContext *core, int atoms,
    int diis_depth, int charge_depth, char *error, size_t capacity);
OpenMXCoordinateHistory openmx_core_coordinate_history(const OpenMXCoreContext *core);

/* Shift the active geometry window one frame toward the past. Frame zero
   remains available for replacement. Charge extrapolation is independent. */
void openmx_core_shift_geometry(OpenMXCoordinateHistory history, int active_frames);

#ifdef __cplusplus
}
#endif
#endif
