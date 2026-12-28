#ifndef OPENMX_CORE_DYNAMICS_H
#define OPENMX_CORE_DYNAMICS_H
#include "openmx_core.h"
#include "openmx_core_coordinate_history.h"
#include "../../modules/io/include/openmx/io/geometry_restart.h"
#include "../../modules/io/include/openmx/io/md_schedule.h"
#include "../../modules/io/include/openmx/io/optimization.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Cell matrices retain OpenMX's one-based lattice and Cartesian indices. */
typedef struct {
  double velocity[4][4];
  double initial_metric[4][4]; /* Wentzcovitch F0, including on restart */
  double barostat_mass;         /* atomic units */
  double temperature_tolerance;
  int restriction;
  int log_started;
  OpenMXIoMDSchedule pressure; /* converted to Hartree / Bohr^3 */
} OpenMXCellDynamics;

typedef struct {
  double reference[4][4];
  double step_percent;
  int direction[3];
  int initialized;
} OpenMXCellScan;

typedef enum { OPENMX_SCAN_EVSLC, OPENMX_SCAN_DELTA } OpenMXCellScanMode;

/* Advance the cell after evaluating the current point. Returns 1 for a
   new cell and 0 for an invalid request or the last delta-factor point. */
int openmx_core_cell_scan(OpenMXCellScan *scan, OpenMXCellScanMode mode,
    int iteration, double cell[4][4]);

/* Linear interpolation, constant beyond the endpoints, zero if omitted. */
double openmx_core_cell_pressure(const OpenMXCellDynamics *cell, int iteration);

/* Project the cell driving tensor onto a cubic (1) or orthorhombic (2)
   cell. Other values retain the unrestricted tensor. */
void openmx_core_restrict_cell(int restriction, double driving[4][4]);

typedef enum {
  OPENMX_TEMP_SCALING, /* NVT: (previous, end], scaling interval resets at each knot */
  OPENMX_TEMP_RAMP,    /* NVT Langevin and NH: [start, next), no synthetic first point */
  OPENMX_TEMP_NPT      /* (previous, end], form the interpolation fraction first */
} OpenMXTemperatureRule;

typedef struct {
  int active, rescale;
  double target, retention;
} OpenMXTemperatureStep;

OpenMXTemperatureStep openmx_core_temperature_step(const OpenMXIoMDSchedule *schedule,
    int iteration, OpenMXTemperatureRule rule);

/* Per-calculation thermostat, cell and geometry state. */
typedef struct {
  double temperature;
  double target_temperature;
  double nose_coordinate;
  double nose_next_friction;
  double nose_friction;
  double nose_energy;
  double heat_bath_mass;
  double langevin_friction;
  OpenMXCellDynamics cell;
  OpenMXCellScan scan;

  /* Zero-initialized per calculation. A restart restores progress, but the
     current input controls the interval for subsequent method switches. */
  OpenMXIoGeometryState optimizer;
  int geometry_restart_loaded;
  int geometry_steps;    /* accepted optimizer history, independent of MD.Current.Iter */
  int cell_optimizer;    /* RFC variant for validating a lattice restart */

  double time_step_fs;
  int previous_steps;
  int initial_velocity_given;
  OpenMXIoMDSchedule temperature_control;
  OpenMXIoOptimization optimization;
  int converged;
  OpenMXCoordinateHistory history;
} OpenMXDynamicsState;

/* After completing one local step, advance only if the absolute limit
   permits it. The last step remains observable, including at INT_MAX. */
int openmx_core_next_iteration(int *local_step, int previous_steps,
    const OpenMXIoOptimization *optimization, int converged);

/* Apply the NPT velocity-scaling rule and publish this step's target. */
double openmx_core_npt_velocity_scale(OpenMXDynamicsState *state, int iteration);

typedef struct {
  int accelerated;     /* 0: steepest descent, 1: the requested optimizer */
  int local_iteration; /* one based for the accelerator */
  int reuse_scaling;   /* steepest descent recomputes on a switch back */
} OpenMXGeometryStep;

/* Advance once per accepted MD iteration, before writing its restart.
   No allocation. The record contains the next iteration's counters. */
OpenMXGeometryStep openmx_core_geometry_step(OpenMXIoGeometryState *state,
    int iteration, int start, int period);

/* Borrow the C++ context's direct value, initially all zero. Lookup never
   allocates. Invalid arguments preserve *out. Bind/clear/finish require
   quiescent users; native borrowers drain before values reset. Rebind after
   clear/finish and never retain a pointer past destruction. No default
   calculation or mutable process/thread-local state is used. */
int openmx_core_dynamics(OpenMXCoreContext*, OpenMXDynamicsState **out,
    char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
