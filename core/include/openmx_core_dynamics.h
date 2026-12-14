#ifndef OPENMX_CORE_DYNAMICS_H
#define OPENMX_CORE_DYNAMICS_H
#include "openmx_core.h"
#include "../../modules/io/include/openmx/io/geometry_restart.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Mutable temperature and Nose-Hoover state of one calculation, distinct
   from input settings (heat-bath mass, schedules) and physical energies.
   Native MD retains its arithmetic, units and update order. */
typedef struct {
  double temperature;
  double target_temperature;
  double nose_coordinate;
  double nose_next_friction;
  double nose_friction;
  double nose_energy;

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
