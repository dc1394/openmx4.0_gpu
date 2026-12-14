#ifndef OPENMX_CORE_DYNAMICS_H
#define OPENMX_CORE_DYNAMICS_H
#include "openmx_core.h"
#include "../../modules/io/include/openmx/io/geometry_restart.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Cell matrices retain OpenMX's one-based lattice and Cartesian indices.
   The pressure knots, in contrast, occupy [0, pressure_count). */
enum { OPENMX_MAX_PRESSURE_KNOTS = 29 };
typedef struct {
  double velocity[4][4];
  double initial_metric[4][4]; /* Wentzcovitch F0, including on restart */
  double barostat_mass;         /* atomic units */
  double temperature_tolerance;
  int restriction;
  int log_started;
  int pressure_count;
  int pressure_step[OPENMX_MAX_PRESSURE_KNOTS];
  double pressure[OPENMX_MAX_PRESSURE_KNOTS]; /* Hartree / Bohr^3 */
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
  int optimization_period;
  int geometry_restart_loaded;
} OpenMXDynamicsState;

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
