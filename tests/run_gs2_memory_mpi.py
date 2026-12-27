#!/usr/bin/env python3
"""Exercise the production ELPA/COSMA admission and handle lifecycle with MPI.

CUDA, ELPA and BLACS are mocked; MPI collectives are real. No GPU is needed.
Run with mpicc/mpirun in PATH (CC/MPICC/MPIEXEC can override the tools).
"""
from pathlib import Path
import os
import shlex
import signal
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

CUDA = r'''
#pragma once
#include <stddef.h>
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
typedef struct { char bytes[16]; } cudaUUID_t;
struct cudaDeviceProp { cudaUUID_t uuid; };
int cudaGetDevice(int *);
int cudaGetDeviceCount(int *);
int cudaGetDeviceProperties(struct cudaDeviceProp *, int);
int cudaGetLastError(void);
int cudaPeekAtLastError(void);
'''
ELPA = r'''
#pragma once
#include <complex.h>
typedef void *elpa_t;
enum { ELPA_OK = 0, ELPA_API_VERSION = 1,
       ELPA_SOLVER_1STAGE = 1, ELPA_SOLVER_2STAGE = 2 };
int elpa_init(int);
void elpa_uninit(int *);
elpa_t elpa_allocate(int *);
void elpa_deallocate(elpa_t, int *);
void elpa_set_integer(elpa_t, const char *, int, int *);
int elpa_setup(elpa_t);
const char *elpa_strerr(int);
void elpa_eigenvectors_double(elpa_t, double *, double *, double *, int *);
void elpa_eigenvectors_double_complex(elpa_t, double complex *, double *, double complex *, int *);
void elpa_eigenvectors_a_h_a_d(elpa_t, double *, double *, double *, int *);
void elpa_eigenvectors_a_h_a_dc(elpa_t, double complex *, double *, double complex *, int *);
void elpa_eigenvectors_float(elpa_t, float *, float *, float *, int *);
void elpa_eigenvectors_float_complex(elpa_t, float complex *, float *, float complex *, int *);
void elpa_eigenvectors_a_h_a_f(elpa_t, float *, float *, float *, int *);
void elpa_eigenvectors_a_h_a_fc(elpa_t, float complex *, float *, float complex *, int *);
'''
DRIVER = r'''
#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cuda_runtime.h"
#include "openmx_scf_precision.h"
static int rank_id, rank_count, visible = 4, device, physical;
static int allocation_failure, property_failure, launcher_size;
static size_t device_free = (size_t)16 << 30;
int SCF_Gpu_Num = 4, level_stdout = 0;
static MPI_Comm grid_comm;
static void *test_malloc(size_t n) {
    return allocation_failure && rank_id == 1 ? NULL : malloc(n);
}
#define malloc test_malloc
#include "elpa_cosma_bridge.c"
#undef malloc

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "rank %d line %d: %s\n", rank_id, __LINE__, #x); MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)
int cudaGetDevice(int *d) { *d = device; return 0; }
int cudaGetDeviceCount(int *n) { *n = visible; return 0; }
int cudaGetDeviceProperties(struct cudaDeviceProp *p, int d) {
    (void)d;
    memset(p, 0, sizeof(*p)); p->uuid.bytes[0] = (char)(physical + 1);
    return property_failure && rank_id == 1;
}
int cudaGetLastError(void) { return 0; }
int cudaPeekAtLastError(void) { return 0; }
static int memory_queries;
cudaError_t OpenMX_GpuMemGetInfo(size_t *f, size_t *t) { ++memory_queries; *f = device_free; *t = (size_t)40 << 30; return 0; }
int openmx_gpu_local_size_noncollective(void) { return launcher_size; }
/* The actual rank map is appended from set_cuda_default_device_from_local_rank.c. */

void Cblacs_gridinfo(int ctx, int *nr, int *nc, int *mr, int *mc) {
    (void)ctx;
    MPI_Comm_size(grid_comm, nr); MPI_Comm_rank(grid_comm, mr); *nc = 1; *mc = 0;
}
void Cblacs_get(int ctx, int what, int *out) { (void)what; *out = ctx; }
MPI_Comm Cblacs2sys_handle(int ctx) { (void)ctx; return grid_comm; }
int numroc_(int *n, int *nb, int *rank, int *src, int *np) {
    int count = 0;
    for (int i = 0; i < *n; ++i) count += ((i / *nb + *src) % *np == *rank);
    return count;
}
unsigned long long openmx_host_mem_available(void) { return 1ULL << 40; }
unsigned long long openmx_host_mem_total(void) { return 1ULL << 40; }
double openmx_gs2_cosma_host_bytes(char a, char b, int m, int n, int k,
                                  const int *da, const int *db, const int *dc, int ctx, int z) {
    (void)a; (void)b; (void)m; (void)n; (void)k; (void)da; (void)db; (void)dc; (void)ctx; (void)z;
    return 1024.0;
}
static int live_handles, allocations, last_block, fail_setup, fail_allocate, fail_init;
static int handle_threads = 1, deallocations, fail_deallocate;
static const char *fail_key;
int elpa_init(int v) { (void)v; return fail_init ? 42 : 0; }
void elpa_uninit(int *err) { *err = 0; }
elpa_t elpa_allocate(int *err) {
    if (fail_allocate) { *err = 42; return NULL; }
    ++live_handles; ++allocations; handle_threads = 1; *err = 0; return &live_handles;
}
void elpa_deallocate(elpa_t h, int *err) {
    CHECK(h == &live_handles);
    /* Model ELPA's GPU destructor: the current OpenMP limit must match
       the number of handles created under the object's omp_threads. */
    CHECK(omp_get_max_threads() == handle_threads);
    --live_handles; ++deallocations; *err = fail_deallocate ? 42 : 0;
}
void elpa_set_integer(elpa_t h, const char *key, int v, int *err) {
    CHECK(h == &live_handles);
    if (strcmp(key, "nblk") == 0) last_block = v;
    *err = fail_key && strcmp(key, fail_key) == 0 ? 42 : 0;
    if (*err == 0 && strcmp(key, "omp_threads") == 0) handle_threads = v;
}
int elpa_setup(elpa_t h) {
    CHECK(h == &live_handles);
    MPI_Barrier(grid_comm); /* All ranks must enter setup together. */
    return fail_setup ? 42 : 0;
}
const char *elpa_strerr(int err) { (void)err; return "mock"; }
static int host_solves, float_probes;
/* Model the explicit-name dispatcher's fatal GPU-runtime probe on CPU-only
   nodes. A host solve must never enter it, even with GPU kernels disabled. */
void elpa_eigenvectors_double(elpa_t h, double *a, double *w, double *z, int *err) { CHECK(0); }
void elpa_eigenvectors_double_complex(elpa_t h, double complex *a, double *w, double complex *z, int *err) { CHECK(0); }
void elpa_eigenvectors_a_h_a_d(elpa_t h, double *a, double *w, double *z, int *err) {
    ++host_solves; w[0]=a[0]; z[0]=1.0; *err=0;
}
void elpa_eigenvectors_a_h_a_dc(elpa_t h, double complex *a, double *w, double complex *z, int *err) {
    ++host_solves; w[0]=creal(a[0]); z[0]=I; *err=0;
}
void elpa_eigenvectors_float(elpa_t h, float *a, float *w, float *z, int *err) { CHECK(0); }
void elpa_eigenvectors_float_complex(elpa_t h, float complex *a, float *w, float complex *z, int *err) { CHECK(0); }
void elpa_eigenvectors_a_h_a_f(elpa_t h, float *a, float *w, float *z, int *err) {
    MPI_Barrier(grid_comm); ++float_probes; a[0]=w[0]=z[0]=-999.0f; *err=0;
}
void elpa_eigenvectors_a_h_a_fc(elpa_t h, float complex *a, float *w, float complex *z, int *err) {
    MPI_Barrier(grid_comm); ++float_probes; a[0]=w[0]=z[0]=-999.0f; *err=0;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_id); MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
    CHECK(rank_count == 4 && argc == 2);
    omp_set_dynamic(0);
    omp_set_num_threads(3);
    grid_comm = MPI_COMM_WORLD;
    launcher_size = rank_count;
    unsetenv("OPENMX_GS2_ELPA_GPU"); unsetenv("OPENMX_GS2_GEMM_GPU");
    unsetenv("OPENMX_GS2_FP32_PROBE");
    unsetenv("OPENMX_GPU_RANK_MAP");
    setenv("OPENMX_GS2_GPU_RESERVE_MB", "0", 1);
    setenv("OPENMX_GS2_HOST_RESERVE_MB", "0", 1);
    setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "4", 1);

    if (strcmp(argv[1], "cap") == 0) {
        MPI_Comm sub;
        SCF_Gpu_Num = 1; device = physical = 0;
        MPI_Comm_split(MPI_COMM_WORLD, rank_id / 2, rank_id, &sub);
        int count = gs2_ranks_on_device(sub);
        CHECK(count == 4); /* two concurrent spin worlds on the one permitted GPU */
        gs2_mem_details det;
        device_free = 3 * ((size_t)1 << 30);
        CHECK(!gs2_gpu_verdict((size_t)1 << 30, count, sub, -1, 0, &det));
        MPI_Comm_free(&sub);
    }
    else if (strcmp(argv[1], "block") == 0 || strcmp(argv[1], "mod") == 0) {
        visible = SCF_Gpu_Num = 3;
        int modulo = strcmp(argv[1], "mod") == 0;
        if (modulo) setenv("OPENMX_GPU_RANK_MAP", "mod", 1);
        device = modulo ? rank_id % 3 : rank_id / 2; physical = device;
        CHECK(gs2_ranks_on_device(MPI_COMM_SELF) == (modulo ? (device == 0 ? 2 : 1) : 2));
    }
    else if (strcmp(argv[1], "uuid") == 0) {
        /* Different visibility orderings: ordinal 0/1 does not identify a GPU. */
        launcher_size = 1; setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "1", 1);
        device = rank_id % 2; physical = rank_id == 0 ? 0 : 1;
        CHECK(gs2_ranks_on_device(MPI_COMM_WORLD) == (rank_id == 0 ? 1 : 3));
    }
    else if (strcmp(argv[1], "allocation") == 0 || strcmp(argv[1], "query") == 0) {
        allocation_failure = strcmp(argv[1], "allocation") == 0;
        property_failure = !allocation_failure; device = physical = rank_id;
        /* One rank cannot census the devices: every rank must take a
           conservative bound without skipping a collective or hanging. */
        CHECK(gs2_ranks_on_device(MPI_COMM_WORLD) == 4);
    }
    else if (strcmp(argv[1], "grid-change") == 0 || strcmp(argv[1], "grid-cache-skew") == 0) {
        launcher_size = 1; setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "1", 1);
        device = physical = rank_id / 2; device_free = (size_t)20 << 20;
        int desc[9] = {1, 0, 512, 512, 64, 64, 0, 0, 512};
        grid_comm = MPI_COMM_SELF;
        CHECK(gs2_gemm_use_gpu("N", "N", 512, 512, 512, desc, desc, desc, 0));
        if (strcmp(argv[1], "grid-cache-skew") == 0 && rank_id == 0) openmx_gs2_grid_free(0);
        grid_comm = MPI_COMM_WORLD; desc[1] = strcmp(argv[1], "grid-change") == 0 ? 1 : 0;
        CHECK(!gs2_gemm_use_gpu("N", "N", 512, 512, 512, desc, desc, desc, 0));
    }
    else if (strcmp(argv[1], "overflow") == 0) {
        gs2_mem_details det;
        CHECK(!gs2_gpu_verdict(SIZE_MAX / 2 + 1, 2, MPI_COMM_WORLD, -1, 0, &det));
        CHECK(!gs2_gpu_verdict(SIZE_MAX - 32, 1, MPI_COMM_WORLD, 0, 0, &det));
    }
    else if (strncmp(argv[1], "mixed-", 6) == 0) {
        const int gemm = strcmp(argv[1], "mixed-gemm") == 0;
        if (rank_id == 0) setenv(gemm ? "OPENMX_GS2_GEMM_GPU" : "OPENMX_GS2_ELPA_GPU", "0", 1);
        if (gemm) {
            int desc[9] = {1, 0, 64, 64, 16, 16, 0, 0, 64};
            (void)gs2_gemm_use_gpu("N", "N", 64, 64, 64, desc, desc, desc, 0);
        } else {
            int err;
            (void)gs2_get_handle(0, 64, 64, 0, 16, &err);
        }
        CHECK(0); /* inconsistent kernel modes must stop collectively */
    }
    else if (strcmp(argv[1], "cpu-dispatch") == 0) {
        setenv("OPENMX_GS2_ELPA_GPU", "0", 1);
        int desc[9] = {1, 0, 64, 64, 16, 16, 0, 0, 64};
        double a[1] = {1.0}, w[1], z[1]; double complex ac[1] = {1.0}, zc[1];
        CHECK(openmx_gs2_eigen_real(64, 16, a, desc, w, z, desc)==0);
        CHECK(openmx_gs2_eigen_complex(64, 16, ac, desc, w, zc, desc)==0);
        CHECK(host_solves==2 && memory_queries==0);
        openmx_gs2_grid_free(0); CHECK(live_handles==0);
    }
    else if (strcmp(argv[1], "fp32-probe") == 0) {
        setenv("OPENMX_GS2_ELPA_GPU", "0", 1);
        setenv("OPENMX_GS2_FP32_PROBE", "1", 1);
        int desc[9] = {1, 0, 32, 32, 8, 8, 0, 0, 8};
        const double original = 1.0 + 0x1p-35;
        double a[8*32] = {original}, w[32], z[8*32];
        double complex ac[8*32] = {original + I}, zc[8*32];
        for (int phase=0; phase<4; ++phase) {
            openmx_set_fp32_enabled(phase!=0);
            if (phase==2) openmx_fp32_enter_reference();
            allocation_failure = phase==3;
            CHECK(openmx_gs2_eigen_real(32, 16, a, desc, w, z, desc)==0);
            CHECK(a[0]==original && w[0]==original && z[0]==1.0);
            CHECK(openmx_gs2_eigen_complex(32, 16, ac, desc, w, zc, desc)==0);
            CHECK(ac[0]==original+I && w[0]==original && zc[0]==I);
            CHECK(float_probes==(phase==0 ? 0 : 2));
        }
        CHECK(host_solves==8);
        openmx_gs2_grid_free(0); CHECK(live_handles==0);
    }
    else if (strcmp(argv[1], "scf-precision") == 0) {
        OpenMXScfPrecision precision = {0};
        CHECK(OpenMX_ScfPrecisionBeginStep(&precision, 1, 20, grid_comm)==0);
        if (rank_id==2) openmx_fp32_note_use(OPENMX_FP32_CACHED_ORBITALS);
        if (rank_id==3) openmx_fp32_note_use(OPENMX_FP32_USED);
        CHECK(!OpenMX_ScfPrecisionStop(&precision, 1, 20, 1, grid_comm));
        CHECK(precision.step==2 && openmx_fp32_enabled());
        CHECK(OpenMX_ScfPrecisionBeginStep(&precision, 2, 20, grid_comm)==
              (OPENMX_FP32_CACHED_ORBITALS | OPENMX_FP32_USED));
        CHECK(openmx_fp32_requested() && !openmx_fp32_enabled());
        CHECK(!OpenMX_ScfPrecisionStop(&precision, 2, 20, 1, grid_comm));
        OpenMX_ScfPrecisionPermitFirst(&precision, 1.e-20, rank_id==1 ? 2.e-16 : 0, 1.e-10, grid_comm);
        CHECK(!OpenMX_ScfPrecisionStop(&precision, 2, 20, 1, grid_comm));
        OpenMX_ScfPrecisionPermitFirst(&precision, 2.e-16, 0, 1.e-10, grid_comm);
        CHECK(!precision.accept_first);
        OpenMX_ScfPrecisionPermitFirst(&precision, 1.e-20, 0, 1.e-10, grid_comm);
        CHECK(!OpenMX_ScfPrecisionStop(&precision, 2, 20, 0, grid_comm));
        CHECK(OpenMX_ScfPrecisionStop(&precision, 2, 20, 1, grid_comm));
        CHECK(OpenMX_ScfPrecisionBeginStep(&precision, 3, 20, grid_comm)==0);
        CHECK(OpenMX_ScfPrecisionStop(&precision, 3, 20, 1, grid_comm));

        openmx_fp32_begin_scf();
        precision = (OpenMXScfPrecision){0};
        CHECK(openmx_fp32_enabled() && !openmx_fp32_usage());
        CHECK(OpenMX_ScfPrecisionBeginStep(&precision, 1, 20, grid_comm)==0);
        if (rank_id==0) openmx_fp32_note_use(OPENMX_FP32_USED);
        CHECK(OpenMX_ScfPrecisionBeginStep(&precision, 2, 20, grid_comm)==0);
        CHECK(OpenMX_ScfPrecisionBeginStep(&precision, 3, 20, grid_comm)==0);
        CHECK(OpenMX_ScfPrecisionStop(&precision, 3, 20, 1, grid_comm));
        if (rank_id==1) openmx_fp32_note_use(OPENMX_FP32_USED);
        /* A runtime cap change on a mixed step still triggers confirmation. */
        CHECK(!OpenMX_ScfPrecisionStop(&precision, 3, 3, 0, grid_comm));
        CHECK(precision.step==4);
        CHECK(OpenMX_ScfPrecisionBeginStep(&precision, 4, 3, grid_comm)==OPENMX_FP32_USED);
        CHECK(OpenMX_ScfPrecisionStop(&precision, 4, 3, 1, grid_comm));

        openmx_fp32_begin_scf();
        precision = (OpenMXScfPrecision){0};
        CHECK(OpenMX_ScfPrecisionBeginStep(&precision, 1, 1, grid_comm)==0);
        CHECK(!openmx_fp32_enabled());
        openmx_set_fp32_enabled(0);
        openmx_fp32_begin_scf();
        openmx_fp32_note_use(OPENMX_FP32_USED);
        CHECK(!openmx_fp32_requested() && !openmx_fp32_enabled() && !openmx_fp32_usage());
    }
    else if (strcmp(argv[1], "handle-thread-lifecycle") == 0) {
        int err;
        setenv("OPENMX_GS2_ELPA_GPU", "1", 1);
        CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err) && err == 0);
        CHECK(handle_threads == 1 && omp_get_max_threads() == 3);
        /* A new configuration evicts the old GPU handle; a cached solve
           leaves the same handle and the caller's thread limit intact. */
        CHECK(gs2_get_handle(0, 64, 32, 0, 16, &err) && deallocations == 1);
        CHECK(gs2_get_handle(0, 64, 32, 0, 16, &err) && allocations == 2);
        CHECK(omp_get_max_threads() == 3);
        openmx_gs2_grid_free(0);
        CHECK(live_handles == 0 && deallocations == 2 && omp_get_max_threads() == 3);
        CHECK(gs2_get_handle(0, 64, 64, 1, 16, &err));
        /* Even an error returned by the destructor must restore the
           caller's limit. Finalization remains idempotent. */
        fail_deallocate = 1;
        openmx_gs2_finalize();
        CHECK(live_handles == 0 && deallocations == 3 && omp_get_max_threads() == 3);
        openmx_gs2_finalize();
        CHECK(deallocations == 3);
    }
    else if (strcmp(argv[1], "handle-errors") == 0) {
        setenv("OPENMX_GS2_ELPA_GPU", "0", 1);
        const char *keys[] = {"omp_threads", "na", "nvidia-gpu", "solver", NULL};
        for (int i = 0; i < 5; ++i) {
            int err;
            fail_key = keys[i]; fail_setup = i == 4;
            CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err) == NULL && err == 42);
            CHECK(live_handles == 0);
        }
        fail_key = NULL; fail_setup = 0;
        int err;
        CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err) && err == 0 && live_handles == 1);
        openmx_gs2_grid_free(0);
        CHECK(live_handles == 0);
    }
    else if (strcmp(argv[1], "block-change") == 0) {
        int err;
        setenv("OPENMX_GS2_ELPA_GPU", "0", 1);
        CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err) && last_block == 16);
        CHECK(gs2_get_handle(0, 64, 64, 0, 8, &err) && last_block == 8);
        CHECK(allocations == 2 && live_handles == 1);
        openmx_gs2_grid_free(0); CHECK(live_handles == 0);
    }
    else if (strcmp(argv[1], "asymmetric-handle-errors") == 0) {
        int err;
        setenv("OPENMX_GS2_ELPA_GPU", "0", 1);
        fail_init = rank_id == 0;
        CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err) == NULL && err != 0);
        fail_init = 0;
        const char *keys[] = {"na", "nvidia-gpu", "solver", NULL, NULL};
        for (int j = 0; j < 5; ++j) {
            fail_key = rank_id == 0 ? keys[j] : NULL;
            fail_setup = rank_id == 0 && j == 3;
            fail_allocate = rank_id == 0 && j == 4;
            CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err) == NULL && err == 42);
            CHECK(live_handles == 0);
        }
        fail_key = NULL; fail_setup = fail_allocate = 0;
        CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err) && err == 0);
        openmx_gs2_grid_free(0); CHECK(live_handles == 0);
    }
    else if (strcmp(argv[1], "handle-cache-skew") == 0 ||
             strcmp(argv[1], "handle-comm-change") == 0 ||
             strcmp(argv[1], "handle-mode-skew") == 0) {
        int err, comm_change = strcmp(argv[1], "handle-comm-change") == 0;
        setenv("OPENMX_GS2_ELPA_GPU", "0", 1);
        if (comm_change) grid_comm = MPI_COMM_SELF;
        CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err));
        if (strcmp(argv[1], "handle-cache-skew") == 0 && rank_id == 0) openmx_gs2_grid_free(0);
        if (strcmp(argv[1], "handle-mode-skew") == 0 && rank_id == 0) gs2_slots[0].gpu = 1;
        grid_comm = MPI_COMM_WORLD;
        CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err) && err == 0);
        CHECK(allocations == 2 && live_handles == 1);
        CHECK(gs2_get_handle(0, 64, 64, 0, 16, &err) && allocations == 2);
        openmx_gs2_grid_free(0); CHECK(live_handles == 0);
    }
    else CHECK(0);
    CHECK(omp_get_max_threads() == 3);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank_id == 0) printf("PASS: %s\n", argv[1]);
    MPI_Finalize();
    return 0;
}
'''


def rank_map():
    source = (ROOT / "source/set_cuda_default_device_from_local_rank.c").read_text()
    start = source.index("int openmx_gpu_map_rank_to_device(")
    end = source.index("\n}\n", start) + 3
    return source[start:end]


def main():
    # The former "mixed-elpa"/"mixed-gemm" cases (one rank forcing the kernel
    # side through its own environment) are obsolete: the environment
    # registry (openmx_env.c) gives every rank the values of rank 0, so the
    # grid cannot disagree and the bridge no longer has a stop for it.
    cases = ["cap", "block", "mod", "uuid", "allocation", "query", "grid-change", "grid-cache-skew",
             "overflow", "cpu-dispatch", "fp32-probe", "scf-precision", "handle-thread-lifecycle", "handle-errors", "block-change",
             "asymmetric-handle-errors", "handle-cache-skew", "handle-comm-change", "handle-mode-skew"]
    failures = []
    with tempfile.TemporaryDirectory(prefix="openmx-gs2-memory-") as directory:
        tmp = Path(directory)
        (tmp / "elpa").mkdir()
        (tmp / "cuda_runtime.h").write_text(CUDA)
        (tmp / "elpa/elpa.h").write_text(ELPA)
        (tmp / "check.c").write_text(DRIVER + rank_map())
        exe = tmp / "check"
        command = shlex.split(os.environ.get("MPICC", "mpicc")) + [
            "-std=gnu11", "-O1", "-g", "-fopenmp", "-Wall", "-Wextra", "-ffunction-sections", "-fdata-sections",
            "-fsanitize=undefined", "-fno-sanitize-recover=all", "-Wl,--gc-sections",
            "-I" + str(tmp), "-I" + str(ROOT / "source"), str(tmp / "check.c"),
            str(ROOT / "source" / "openmx_env.c"), str(ROOT / "source" / "openmx_precision.c"), "-o", str(exe)]
        subprocess.run(command, check=True)
        for case in cases:
            command = shlex.split(os.environ.get("MPIEXEC", "mpirun --oversubscribe"))
            proc = subprocess.Popen(command + ["-np", "4", str(exe), case],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, start_new_session=True)
            try:
                output, _ = proc.communicate(timeout=15)
                if case.startswith("mixed-"):
                    ok = proc.returncode != 0 and "inconsistent" in output and "OPENMX_GS2_" in output
                else:
                    ok = proc.returncode == 0 and "PASS: " + case in output
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                output, _ = proc.communicate()
                output += "\nMPI collective timed out\n"
                ok = False
            print(("PASS: " if ok else "FAIL: ") + case, flush=True)
            if not ok:
                failures.append(case)
                print(output, flush=True)
    print(f"{len(cases) - len(failures)}/{len(cases)} distributed admission/lifecycle cases passed")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
