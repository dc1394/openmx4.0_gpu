#ifndef OPENMX_IO_NC_INITIALIZATION_H
#define OPENMX_IO_NC_INITIALIZATION_H

#ifdef __cplusplus
extern "C" {
#endif

/* No pointers. The application broadcasts the host's single decision. */
typedef struct {
  int memory, density_only;
  unsigned long long generation;
  char collinear[500], noncollinear[500], message[256];
} OpenMXNCPlan;

/* 2 = request a projected trial with run-time solver checks,
   1 = staged inputs saved, 0 = direct (message explains an unsupported
   request), -1 = invalid selection or I/O failure. Does not edit the input. */
int openmx_io_nc_prepare(const char *path, OpenMXNCPlan *plan);

#ifdef __cplusplus
}
#endif
#endif
