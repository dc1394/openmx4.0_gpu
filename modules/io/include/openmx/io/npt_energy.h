#ifndef OPENMX_IO_NPT_ENERGY_H
#define OPENMX_IO_NPT_ENERGY_H
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  OPENMX_IO_NPT_VS_PR, OPENMX_IO_NPT_VS_WV,
  OPENMX_IO_NPT_NH_PR, OPENMX_IO_NPT_NH_WV
} OpenMXIoNptMethod;

/* The VS format uses fs and atomic mass units for the two header values.
   The NH format uses atomic units for both and omits the time column. */
typedef struct {
  OpenMXIoNptMethod method;
  int iteration;
  double time_step, barostat_mass;
  double volume, temperature, stress_gpa;
  double total, kinetic, barostat_kinetic, pressure_work, hamiltonian;
} OpenMXIoNptEnergy;

/* Append one legacy .npt.ene record. The caller requests a header at the
   start of each run, including when appending to a previous trajectory.
   Returns 1 on success, 0 on invalid arguments or open/write/close error. */
int openmx_io_append_npt_energy(const char *path, const OpenMXIoNptEnergy *record,
                                int write_header);

#ifdef __cplusplus
}
#endif
#endif
