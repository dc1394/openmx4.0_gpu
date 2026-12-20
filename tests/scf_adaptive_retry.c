/* Test-only interposer. One k-dense owner must reject both corrections.
   The other ranks see the production tolerance and the same Hamiltonian. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <openmx/scf/adaptive.h>

#if defined(OPENMX_TEST_CUDA_WORKSPACE)
#include <cuda_runtime_api.h>

/* Arm one allocation on the same host thread, after the first pass-2
   slot on rank 1. The small Al probe refines every column, so the next
   warm prepare needs two 512-byte-aligned complex product blocks. */
static _Thread_local size_t fail_bytes;
static _Thread_local int armed;
cudaError_t cudaMalloc(void **ptr, size_t bytes)
{
  __typeof__(&cudaMalloc) next = dlsym(RTLD_NEXT, "cudaMalloc");
  if (!next) abort();
  if (fail_bytes && bytes == fail_bytes) {
    fail_bytes = 0;
    *ptr = NULL;
    puts("<retry_test> owner=1 step=7 workspace");
    return cudaErrorMemoryAllocation;
  }
  return next(ptr, bytes);
}
#endif

int openmx_scf_trial_start(const OpenMXAdaptiveScf *cycle, OpenMXScfTrial *trial,
    double weight, int n, double beta, double mu, int warm, int two_pass)
{
  __typeof__(&openmx_scf_trial_start) next = dlsym(RTLD_NEXT, "openmx_scf_trial_start");
  if (!next) {
    fprintf(stderr, "Cannot interpose openmx_scf_trial_start: %s\n", dlerror());
    abort();
  }
  int rc = next(cycle, trial, weight, n, beta, mu, warm, two_pass);
  const char *rank = getenv("OMPI_COMM_WORLD_RANK");
  if (rc && trial->enforce && two_pass && cycle->step == 7 && rank && !strcmp(rank, "1")) {
#if defined(OPENMX_TEST_CUDA_WORKSPACE)
    if (!armed && warm) {
      armed = 1;
      fail_bytes = 2 * (((size_t)n*n*2*sizeof(double) + 511) / 512) * 512;
    }
#else
    trial->requested = 1;
    trial->tolerance = 0;
    puts("<retry_test> owner=1 step=7");
#endif
  }
  return rc;
}
