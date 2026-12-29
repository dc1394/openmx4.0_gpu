#ifndef OPENMX_NC_STAGE_H
#define OPENMX_NC_STAGE_H
#include "mpi.h"
#include "../modules/io/include/openmx/io/nc_initialization.h"
#include "../modules/scf/include/openmx/scf/nc_density.h"
#include "../modules/scf/include/openmx/scf/nc_prediction.h"
#include "openmx_core_mixing.h"

/* Lifetime is one MPI invocation. Only the plan and the validated B-slab
   snapshot span the two calculations, never pointers into a freed core. */
typedef struct OpenMXNCStage {
  OpenMXNCPlan plan;
  OpenMXNCDensity *density;
  int final, read, saved, converged, iterations, failed, projected;
  double electrons, moment, residual;
} OpenMXNCStage;

/* A view for one DFT call. This object never enters the checkpoint. */
typedef struct {
  MPI_Comm comm;
  const OpenMXNCInput *input;
  OpenMXNCLayout layout;
  double **density;
  const double *atomic;
  const char *path, *name;
} OpenMXNCGrid;
int OpenMX_NC_Read_File(OpenMXMemoryLog *memory_log, const OpenMXNCDensity *expected);
int OpenMX_NC_Verify_File(const OpenMXNCGrid *grid, const OpenMXNCDensity *expected);
int OpenMX_NC_Restore(const OpenMXNCGrid *grid, OpenMXMemoryLog *log);
void OpenMX_NC_Checkpoint(const OpenMXNCGrid *grid, int write_ok, int iterations, double residual,
                         int converged, double moment);
int OpenMX_NC_Report_First_Grid(const OpenMXNCGrid *grid);
/* Collect short per-owner trace lines before writing to MPI stdout. */
void OpenMX_NC_Trace_Line(MPI_Comm comm, const char *line);
void OpenMX_NC_Trace_Slab(const OpenMXNCGrid *grid, int step);

/* Private to one call to DFT. The solver sees only OpenMXNCBandTrial. */
typedef struct {
  const OpenMXNCGrid *grid;
  OpenMXNCProgress progress;
  OpenMXNCBackup *saved;
  OpenMXMixingHistory initial;
  int phase, switch_after_mix, returned, reason, rank;
  double begin;
} OpenMXNCProjection;
enum { OPENMX_NC_DIRECT=0, OPENMX_NC_FIRST, OPENMX_NC_PREDICTING, OPENMX_NC_FULL };
int OpenMX_NC_Predict_Input(OpenMXNCProjection*, OpenMXNCBandTrial*,
                            OpenMXReciprocalHistory*, int gate);
int OpenMX_NC_Predict_Output(OpenMXNCProjection*, OpenMXNCBandTrial*, int remaining,
                             double norm2, OpenMXMemoryLog*);
void OpenMX_NC_Switch(OpenMXNCProjection*, OpenMXNCBandTrial*, OpenMXMixingHistory*,
                       OpenMXReciprocalHistory*, int step);

#endif
