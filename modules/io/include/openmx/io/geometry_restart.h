#ifndef OPENMX_IO_GEOMETRY_RESTART_H
#define OPENMX_IO_GEOMETRY_RESTART_H

#ifdef __cplusplus
extern "C" {
#endif

/* Native OpenMX 4.0 rst4gopt sidecars, independent of MPI and the main
   coordinate/Hessian checkpoint. Integers and doubles use native encoding.
   The fields are serialized individually, without struct padding. */
typedef enum {
  OPENMX_IO_GEO_SD,        /* SD1 */
  OPENMX_IO_GEO_SEQUENCE,  /* RF1, DIIS1, BFGS1, EF1 */
  OPENMX_IO_GEO_EF_SCALE   /* EF2 */
} OpenMXIoGeometryFormat;

typedef struct {
  int local_iteration, descent_steps, accelerated_steps, accelerated, period;
  int correct_position;
  double scaling, user_step;
  double energy[10];       /* Hartree, legacy slots 1..5 with padding */
  double previous_energy, ef_scale;
} OpenMXIoGeometryState;

/* Return 1 on success, 0 for invalid arguments, open or I/O failure.
   Reads update only fields present in the file. A short read, invalid
   sequence, or wrong record length leaves all fields unchanged. The caller
   supplies initialized state and owns the file path and synchronization. */
int openmx_io_read_geometry_state(const char *path, OpenMXIoGeometryFormat format,
                                  OpenMXIoGeometryState *state);
int openmx_io_write_geometry_state(const char *path, OpenMXIoGeometryFormat format,
                                   const OpenMXIoGeometryState *state);
#ifdef __cplusplus
}
#endif
#endif
