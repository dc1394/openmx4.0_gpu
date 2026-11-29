#ifndef OPENMX_GPU_POLICY_H
#define OPENMX_GPU_POLICY_H

#include "openmx_env.h"
#include "openmx_gpu_backend.h"

typedef enum {
    ELPA1 = 1,
    ELPA2 = 2,
    GPUSOLVER = 3,
    GPUSOLVER2 = 4,
    GPUSOLVER3 = 5
} SCF_Eigen_Lib;

#ifdef __cplusplus
extern "C" {
#endif
/* Normalized input selection. The active solver can temporarily fall back
   to ELPA2 during a GPU run, so it cannot decide GPU admission. */
extern int scf_eigen_lib_flag_input;
#ifdef __cplusplus
}
#endif

static inline int openmx_gpu_run_enabled(void)
{
#if OPENMX_GPU_CUDA || OPENMX_GPU_HIP
    return scf_eigen_lib_flag_input == GPUSOLVER && openmx_env_flag_at(OPENMX_ENV_GPU, 1);
#else
    return 0;
#endif
}

#endif
