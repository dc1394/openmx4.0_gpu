#ifndef OPENMX_CORE_POLES_H
#define OPENMX_CORE_POLES_H
#include "openmx_core.h"
#include "../../modules/scf/include/openmx/scf/poles.h"
#include "../../modules/scf/include/openmx/scf/chemical.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int cluster_count, egac_count, continuation, diis_history, green_function, spin_channels;
} OpenMXCorePoleSettings;

typedef struct {
  OpenMXScfJobs jobs;
  int diis_history, green_function;
} OpenMXEgacLayout;

typedef struct OpenMXCorePoleView {
  OpenMXScfView tables;
  OpenMXEgacLayout egac;
  OpenMXScfMuHistory *history;
} OpenMXCorePoleView;

/* Settings are populated during input, before prepare. Successful prepare
   replaces both contours and clears the search history. Failed preparation
   leaves prior tables and history intact. A view borrows from one context
   until prepare/clear/finish/destruction. Only the controlling SCF thread
   writes history. No default context or lazy allocation. */
OpenMXCorePoleSettings *openmx_core_pole_settings(OpenMXCoreContext *context);
int openmx_core_poles_prepare(OpenMXCoreContext *context, int egac, double beta,
    int atoms, int ranks, int rank, OpenMXScfEigenSolve solve,
    void *user, char *error, size_t capacity);
OpenMXCorePoleView openmx_core_poles_view(OpenMXCoreContext *context);

#ifdef __cplusplus
}
#endif
#endif
