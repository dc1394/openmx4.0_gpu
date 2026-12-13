/**********************************************************************
  Set_Hamiltonian.c:

     Set_Hamiltonian.c is a subroutine to make Hamiltonian matrix
     within LDA or GGA.

  Log of Set_Hamiltonian.c:

     24/April/2002  Released by T. Ozaki
     17/April/2013  Modified by A.M. Ito

***********************************************************************/

#include "mpi.h"
#include "openmx_common.h"
#include "openmx_env.h"
#include "openmx_core_native_resources.h"
#include "openmx_grid_device_scope.h"
#include "openmx_host_simd.h"
#include "openmx_grid_assembly.h"
#if OPENMX_GPU_HIP
extern int openmx_gpu_is_apu(void);
#else
#include "grid_precision.h"
#include "orbs_grid_gpu.h"
#endif
#include "openmx_core_vna_matrix.h"
#if OPENMX_GPU_HIP
#include "openmx_gpu_task.h"
#endif
#include "openmx_gpu_workers.h"
#include "openmx_gpu_error.h"
#if !OPENMX_GPU_HIP
#include "openmx_gpu_views.h"
#include "openmx_gpu_task.h"
#endif
#include "openmx_host_memory.h"
#if !OPENMX_GPU_HIP
#include "openmx_precision.h"
#endif
#include "lapack_prototypes.h"
#if OPENMX_GPU_HIP
#include "set_hip_default_device_from_local_rank.h"
#else
#include "set_cuda_default_device_from_local_rank.h"
#include <accel.h>
#endif
#include <limits.h>
#include <math.h>
#include <omp.h>
#if !OPENMX_GPU_HIP
#include <openacc.h>
#include <stdint.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if OPENMX_GPU_HIP
#include <strings.h>
#else
#include <sys/mman.h>
#endif
#include <time.h>
#if OPENMX_GPU_HIP
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

typedef struct
{
    double memok;
    double base;
    double vpot;
    double matel;
    double barrier;
} SetHamiltonianProfileCounters;

typedef struct {
#if OPENMX_GPU_HIP
    int ready, cnt_kind;
    SetHamiltonianMETables t;
    int *pair_Mc_AN, *pair_h_AN, *pair_NO0, *pair_NO1, *pair_NOLG;
    int *nolg_MN, *nolg_Nc;
    size_t *pair_h_offset, *pair_nolg_offset, *pair_orbs0_offset, *pair_orbs1_offset;
    Type_Orbs_Grid *orbs0buf, *orbs1buf;
} SetHamiltonianMETableCache;
#else
    int ready;
    int resident_mask;
    int resident_blocked;
    /* classes whose host pages were returned to the kernel after their
       device copy became resident; the data must be repacked from the
       jagged sources before any host-side upload can use it again */
    int host_discarded;
    /* classes whose device copy was filled directly by the Ensure pack
       (through the bounce slab) so the multi-GiB host arrays were never
       written at all; a subset of host_discarded */
    int device_filled;
    int cnt_kind;
    int spin_count;
    int pair_count;
    int matomnum;
    size_t total_h;
    size_t total_nolg;
    size_t total_orbs0;
    size_t total_orbs1;
    int *pair_Mc_AN;
    int *pair_h_AN;
    int *pair_NO0;
    int *pair_NO1;
    int *pair_NOLG;
    int *nolg_MN;
    int *nolg_Nc;
    size_t *pair_h_offset;
    size_t *pair_nolg_offset;
    size_t *pair_orbs0_offset;
    size_t *pair_orbs1_offset;
    Type_Orbs_Grid *orbs0buf;
    Type_Orbs_Grid *orbs1buf;
} SetHamiltonianMatrixElementsCache;
#endif /* OPENMX_GPU_HIP */

typedef struct {
#if OPENMX_GPU_HIP
    int ready, matomnum, double_float;
    int *d_gla, *d_cla, *d_mgla;   /* every local atom's sphere: grid index, cell, grid-C index */
    size_t *atom_sph;              /* host: first sphere entry of each local atom (Matomnum + 2) */
    size_t sph_total;
    float *central_orbitals;
    size_t central_bytes;
    int central_ready, central_blocked;
} SetHamOTFState;
#else
    int ready;
    int cnt_kind, fp32_enabled;
    int matomnum;
    size_t gla_count;
    size_t *atom_gla_off;     /* [Matomnum+1], host */
    int *d_gla, *d_mgla, *d_cla;   /* acc_malloc, the rank's atoms' sphere points */
    size_t *atom_orbs0_off;
    float *d_orbs0;            /* optional complete central spheres, shared with density */
    int central_blocked;
    int nonresident_ranks;    /* of the last Set_Hamiltonian plan, for the density's share */
} SetHamiltonianOnTheFlyCache;
#endif

typedef struct {
#if OPENMX_GPU_HIP
    int a0, a1, na, np;
    int max_nolg, max_sphere, max_output, max_no;
    size_t bh, bn, bo0, bo1, sph;      /* H/DM entries, overlap points, orbital values, sphere points */
    size_t dyn_first;                  /* the batch's first H/DM entry in the rank's packing */
    size_t nc_first;                   /* the batch's first overlap point in the rank's point lists */
    size_t sph_first;                  /* the batch's first sphere point (Set_Hamiltonian_OTF_State.atom_sph) */
    size_t central_first;              /* first orbital value in the rank's central spheres */
    /* the arena: the descriptors [0, o_nc), the point lists, the H or DM
       blocks, then the device-only sections */
    size_t o_a_items, o_a_npts, o_a_ioff, o_a_ooff, o_a_soff;
    size_t o_p_items, o_p_npts, o_p_ioff, o_p_ooff, o_p_soff;
    size_t o_no0, o_no1, o_hoff, o_o0off, o_denoff;
    size_t o_nc, o_dyn, o_vb, o_den, o_o0, o_o1, end;
    unsigned char *desc;               /* host image of [0, o_nc) */
    int desc_pinned;
#else
    int first, last;          /* [first, last) of the full pair order; last == first: a pair beyond the workspace */
    int pair_count;
    int compact_orbs0;        /* one large pair, central orbitals only at its overlap points */
    int first_nolg;           /* first overlap point of that compact pair chunk */
    size_t total_h, total_nolg, total_orbs0_tiles, total_orbs1;
    int max_no, max_output_count, max_nolg;
    unsigned char *image;     /* geometry and, for matrix elements, the current H blocks */
    size_t image_bytes;
    size_t off_NO0, off_NO1, off_NOLG, off_h_off, off_nolg_off, off_orbs0_off, off_orbs1_off;
    size_t off_gla_off, off_out_base, off_pairs, off_Nc, off_central_pairs, off_h_data;
    int *pair_Mc_AN, *pair_h_AN;
    int image_pageable;       /* cudaMallocHost failed: a pageable image */
#endif /* OPENMX_GPU_HIP */
} SetHOTFBatch;

typedef struct {
#if OPENMX_GPU_HIP
    int valid, kind, matomnum, spin_count;
    size_t budget;
    int batch_count;
    SetHOTFBatch *batch;
    size_t arena_bytes, arena_without_central, central_values;
    double *dyn;                       /* the H (kind 0) or DM (kind 1) blocks of the whole rank */
    size_t dyn_count;
    int dyn_pinned;
    double *bounce;                    /* kind 1: the density of one batch, all spins */
    size_t bounce_count;
    int bounce_pinned;
#else
    int ready;
    int kind;                 /* 0 = matrix elements, 1 = density */
    int cnt_kind, matomnum, spin_count;
    int resident_central;
    size_t payload_bytes;
    int pair_count, batch_count;
    int *mc_table, *h_table;
    SetHOTFBatch *batch;
#endif
} SetHOTFPlan;

typedef struct {
#if OPENMX_GPU_HIP
    int ready, matomnum;
    int *nc;
    size_t nc_count;
    int nc_pinned;
    size_t *atom_nc;                   /* Matomnum + 2 */
    double *vstage;                    /* the potential grid on its way to the device */
    size_t vstage_count;
    int vstage_pinned;
} SetHOTFStatic;
#else
    int valid;                /* planned for the coming Set_Hamiltonian_OnTheFly_Density */
    int matomnum, spin_count;
    int explicit_limit;
    size_t largest;           /* preferred largest pair, including its full central tile */
    size_t minimum;           /* largest minimum feasible compact pair chunk */
    size_t all;               /* the batch bytes of all the rank's pairs */
    size_t fixed;             /* the density matrix and the output beside the batches */
    size_t free_bytes;        /* the free device memory at the preparation */
    size_t default_workspace; /* the bound's workspace at the preparation */
    size_t grown;             /* 0, or the workspace that replaces the bound's */
} SetHOTFDensityPlan;
#endif

/* Retained matrix-element/OTF storage belongs to one calculation. The
   borrowed orbital view is never dereferenced by the owner's reset. */
struct OpenMXHamiltonianGpuState {
  OpenMXOrbitalGpuState *orbital_state;
  int initialized;
  OpenMXGridDeviceAffinity affinity;
  SetHamiltonianProfileCounters profile;
#if OPENMX_GPU_HIP
  SetHamiltonianMETableCache cache;
  SetHamOTFState otf;
  SetHOTFPlan plans[2];
  SetHOTFStatic static_plan;
  size_t pinned_bytes;
  int residency_demoted, demote_checked, demote_enabled;
  int matrix_elements_gpu_used;
  size_t me_workspace, density_workspace;
  int me_batches, density_batches, density_noted, density_warned;
};

#define measure_time 0

/* Runtime phase profiling gated by OPENMX_BAND_PROFILE=1, in the NVIDIA
   version's format: one SETHPROF line per rank per call, and SETHOTFPROF /
   SETHOTFDENPROF lines of the on-the-fly paths, on stderr (no overhead when
   the variable is unset). */
#else
  SetHamiltonianMatrixElementsCache cache;
  SetHamiltonianOnTheFlyCache otf;
  SetHOTFPlan plans[2];
  SetHOTFDensityPlan density_plan;
  int density_ranks;
  double *potential_stage;
  size_t potential_capacity, test_need_now;
  int test_call_index, retry_reports;
  int last_device_ranks, last_concurrent, me_nonresident;
  size_t me_workspace, stream_workspace;
};

#define measure_time 0

/* Runtime phase profiling gated by OPENMX_BAND_PROFILE=1 (one SETHPROF line
   per rank per call on stderr; zero overhead when the variable is unset). */
#endif /* OPENMX_GPU_HIP */

static int SetH_ProfileEnabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_BAND_PROFILE, 0);
}

#define SETH_PROF_T0(t)                                                                                                \
    do {                                                                                                               \
        if (SetH_ProfileEnabled())                                                                                     \
            dtime(&(t));                                                                                               \
    } while (0)

#define SETH_PROF_ADD(field, t)                                                                                        \
    do {                                                                                                               \
        if (SetH_ProfileEnabled()) {                                                                                   \
            double _prof_t1;                                                                                           \
            dtime(&_prof_t1);                                                                                          \
            hamiltonian_state->profile.field += _prof_t1 - (t);                                                                         \
        }                                                                                                              \
    } while (0)

void Calc_MatrixElements_dVH_Vxc_VNA(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXGridWorkspace *grid, const OpenMXAtomicViews *atomic, int Cnt_kind, const OpenMXElectronicViews *electronic);
#if OPENMX_GPU_HIP
#include "openmx_seth_residency_hip.h"
#else
#include "openmx_seth_residency_cuda.h"
#endif

static void Set_Hamiltonian_abort(const char *where, const char *message, int myid)
{
    char error[768];
    snprintf(error, sizeof(error), "Set_Hamiltonian (rank %d): %s: %s", myid, where, message);
    openmx_gpu_fatal(error, __FILE__, __LINE__);
}

static size_t Set_Hamiltonian_checked_add(size_t a, size_t b, const char *label, int myid)
{
    if (b > ((size_t)-1) - a) {
        char message[256];
        snprintf(message, sizeof(message), "size overflow while estimating %s", label);
#if OPENMX_GPU_HIP
        Set_Hamiltonian_abort("OpenMP memory check", message, myid);
#else
        Set_Hamiltonian_abort("OpenACC memory check", message, myid);
#endif
    }

    return a + b;
}

static size_t Set_Hamiltonian_checked_mul(size_t a, size_t b, const char *label, int myid)
{
    if (a != 0 && b > ((size_t)-1) / a) {
        char message[256];
        snprintf(message, sizeof(message), "size overflow while estimating %s", label);
#if OPENMX_GPU_HIP
        Set_Hamiltonian_abort("OpenMP memory check", message, myid);
#else
        Set_Hamiltonian_abort("OpenACC memory check", message, myid);
#endif
    }

    return a * b;
}

static size_t Set_Hamiltonian_array_bytes(size_t count, size_t elem_size, const char *label, int myid)
{
    return Set_Hamiltonian_checked_mul(count, elem_size, label, myid);
}

static void Set_Hamiltonian_add_array_bytes(size_t *total, size_t count, size_t elem_size, const char *label, int myid)
{
    size_t bytes = Set_Hamiltonian_array_bytes(count, elem_size, label, myid);
    *total = Set_Hamiltonian_checked_add(*total, bytes, label, myid);
}

#if OPENMX_GPU_HIP
#include "openmx_seth_dispatch_hip.h"
#else
#include "openmx_seth_dispatch_cuda.h"
#endif

void Set_Hamiltonian_GpuSolver_SetMP(int *MP)
{
    int Anum = 1;

    if (MP == NULL) {
        return;
    }

    for (int GA_AN = 1; GA_AN <= atomnum; GA_AN++) {
        int wanA = WhatSpecies[GA_AN];
        MP[GA_AN] = Anum;
        Anum += Spe_Total_CNO[wanA];
    }
}

double Set_Hamiltonian(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXGridWorkspace *grid, OpenMXMixingVState *mixing_v, const OpenMXAtomicViews *atomic, const OpenMXVnaMatrixViews *vna, char * mode, int MD_iter, int SCF_iter, int SCF_iter0, int TRAN_Poisson_flag2,
                       int SucceedReadingDMfile, int Cnt_kind, double ***** H0, double ***** HNL, double ***** CDM,
                       double ***** H, const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis,
                       double exx_alpha, double exx_omega)
{
  double *****CntH=electronic->CntH;
  double *****CntOLP=electronic->CntOLP;
  double *****HCH=electronic->HCH;
  double *****H_Hub=electronic->H_Hub;
#if !OPENMX_GPU_HIP
  double *****H_XMCD=electronic->H_XMCD;
#endif
  double *****OLP=electronic->OLP;
  double *****iCntHNL=electronic->iCntHNL;
  double *****iHNL=electronic->iHNL;

    /***************************************************************
      Cnt_kind
        0:  Uncontracted Hamiltonian
        1:  Contracted Hamiltonian
  ***************************************************************/

    int    Mc_AN, Gc_AN, Mh_AN, h_AN, Gh_AN;
    int    i, j, k, Cwan, Hwan, NO0, NO1, spin, N, NOLG;
    int    Nc, Ncs, GNc, GRc, Nog, Nh, MN, XC_P_switch;
    double TStime, TEtime;
#if OPENMX_GPU_HIP
    double trace_base_end = 0.0, trace_vpot_end = 0.0, trace_matrix_end = 0.0;
#endif
    int    numprocs, myid;
    double time0, time1, time2, mflops;
    long   Num_C0, Num_C1;
#if OPENMX_GPU_HIP
    int    use_base_openmp, base_requested;

    int trace_timing;
#else
    int    use_base_openacc;
    int    matrix_openacc_enabled;
    SetHamiltonianGpuTurnPlan base_plan;
#endif
    double prof_t0 = 0.0;

    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);
    MPI_Barrier(mpi_comm_level1);
    dtime(&TStime);
#if OPENMX_GPU_HIP
    trace_timing = openmx_env_flag_at(OPENMX_ENV_SETHAM_TIMING, 0);
#endif

    if (Cnt_kind != 0 && Cnt_kind != 1) {
        Set_Hamiltonian_abort("Set_Hamiltonian", "Cnt_kind must be 0 or 1", myid);
    }

    if (SpinP_switch != 0 && SpinP_switch != 1 && SpinP_switch != 3) {
        Set_Hamiltonian_abort("Set_Hamiltonian", "SpinP_switch must be 0, 1, or 3", myid);
    }

#if OPENMX_GPU_HIP
    SETH_PROF_T0(prof_t0);
    base_requested = Set_Hamiltonian_OpenMP_Enabled();
    MPI_Allreduce(&base_requested,&use_base_openmp,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    SETH_PROF_ADD(memok, prof_t0);
#else
    memset(&base_plan, 0, sizeof(base_plan));
    base_plan.device_comm = MPI_COMM_NULL;
    matrix_openacc_enabled =
        (Set_Hamiltonian_OpenACC_Enabled() && Set_Hamiltonian_MatrixElements_OpenACC_Enabled());

    SETH_PROF_T0(prof_t0);
    int base_requested=scf_eigen_lib_flag==GPUSOLVER && Set_Hamiltonian_Base_OpenACC_Enabled();
    MPI_Allreduce(&base_requested,&use_base_openacc,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    SETH_PROF_ADD(memok, prof_t0);

    if (myid == Host_ID && mode != NULL && strcasecmp(mode, "stdout") == 0 && 0 < level_stdout) {
        printf("<Set_Hamiltonian>  Hamiltonian matrix for VNA+dVH+Vxc%s...\n",
               (use_base_openacc || matrix_openacc_enabled) ? " (GPU-accelerated)" : "");
        fflush(stdout);
    }
#endif

    /*****************************************************
                adding H0+HNL+(HCH) to H
  *****************************************************/

    if (measure_time)
        dtime(&time1);

    SETH_PROF_T0(prof_t0);
#if OPENMX_GPU_HIP
    if (use_base_openmp) {
        /* The stage vote (every rank: use_base_openmp is reduced): the base
           sum's device bytes against the free memory. After a host decision
           every rank takes the host loops below. */
        const size_t need = base_requested ? Set_Hamiltonian_Base_OpenMP_DeviceBytes(SCF_iter, myid) : 0;
        if (OpenMX_HostSimdStageOnHost("Set_Hamiltonian base", need, OpenMX_HostSimdDeviceBudget(0)))
            use_base_openmp = 0;
    }
    if (use_base_openmp) {
        Set_Hamiltonian_Base_OpenMP(vna, SCF_iter, H0, HNL, H, electronic);
#else
    if (use_base_openacc) {
        /* The stage vote (every rank: use_base_openacc is reduced): the base
           sum's device bytes against the free memory. After a host decision
           every rank takes the host loops below. */
        const size_t need = base_requested ? Set_Hamiltonian_Base_OpenACC_DeviceBytes(SCF_iter, myid) : 0;
        if (OpenMX_HostSimdStageOnHost("Set_Hamiltonian base", need, OpenMX_HostSimdDeviceBudget(0)))
            use_base_openacc = 0;
    }

    if (use_base_openacc) {
        Set_Hamiltonian_Base_OpenACC(vna, SCF_iter,H0,HNL,H, electronic);
#endif
    }

    /* spin non-collinear */

    else if (SpinP_switch == 3) {
#pragma omp parallel for if (omp_get_max_threads() > 1) private(Mc_AN, Gc_AN, Cwan, h_AN, Gh_AN, Hwan, i, j) schedule(static)
        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
            Gc_AN = M2G[Mc_AN];
            Cwan  = WhatSpecies[Gc_AN];
            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                Gh_AN = natn[Gc_AN][h_AN];

                Hwan = WhatSpecies[Gh_AN];
                for (i = 0; i < atomic->species.orbitals[Cwan]; i++) {
                    for (j = 0; j < atomic->species.orbitals[Hwan]; j++) {

                        if (ProExpn_VNA == 0) {
                            H[0][Mc_AN][h_AN][i][j] =
                                F_Kin_flag * H0[0][Mc_AN][h_AN][i][j] + F_NL_flag * HNL[0][Mc_AN][h_AN][i][j];
                            H[1][Mc_AN][h_AN][i][j] =
                                F_Kin_flag * H0[0][Mc_AN][h_AN][i][j] + F_NL_flag * HNL[1][Mc_AN][h_AN][i][j];
                            H[2][Mc_AN][h_AN][i][j] = F_NL_flag * HNL[2][Mc_AN][h_AN][i][j];
                            H[3][Mc_AN][h_AN][i][j] = 0.0;
                        } else {
                            H[0][Mc_AN][h_AN][i][j] = F_Kin_flag * H0[0][Mc_AN][h_AN][i][j] +
                                                      F_VNA_flag * openmx_double_block_row(&vna->potential,0,Mc_AN,h_AN,i)[j] +
                                                      F_NL_flag * HNL[0][Mc_AN][h_AN][i][j];
                            H[1][Mc_AN][h_AN][i][j] = F_Kin_flag * H0[0][Mc_AN][h_AN][i][j] +
                                                      F_VNA_flag * openmx_double_block_row(&vna->potential,0,Mc_AN,h_AN,i)[j] +
                                                      F_NL_flag * HNL[1][Mc_AN][h_AN][i][j];
                            H[2][Mc_AN][h_AN][i][j] = F_NL_flag * HNL[2][Mc_AN][h_AN][i][j];
                            H[3][Mc_AN][h_AN][i][j] = 0.0;
                        }

                        /* Effective Hubbard Hamiltonain --- added by MJ */

#if OPENMX_GPU_HIP
                        if ((Hub_U_switch == 1 || 1 <= Constraint_NCS_switch) && F_U_flag == 1 && 2 <= SCF_iter) {
#else
                        if ((Hub_U_switch == 1 || 1 <= Constraint_NCS_switch ||
                             Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1) &&
                            F_U_flag == 1 && 2 <= SCF_iter) {
#endif
                            H[0][Mc_AN][h_AN][i][j] += H_Hub[0][Mc_AN][h_AN][i][j];
                            H[1][Mc_AN][h_AN][i][j] += H_Hub[1][Mc_AN][h_AN][i][j];
                            H[2][Mc_AN][h_AN][i][j] += H_Hub[2][Mc_AN][h_AN][i][j];
                        }

                        /* core hole Hamiltonain */

                        if (core_hole_state_flag == 1) {
                            H[0][Mc_AN][h_AN][i][j] += HCH[0][Mc_AN][h_AN][i][j];
                            H[1][Mc_AN][h_AN][i][j] += HCH[1][Mc_AN][h_AN][i][j];
                            H[2][Mc_AN][h_AN][i][j] += HCH[2][Mc_AN][h_AN][i][j];
                        }
#if !OPENMX_GPU_HIP
                        if (xmcd_calc == 1) {
                            H[0][Mc_AN][h_AN][i][j] += H_XMCD[0][Mc_AN][h_AN][i][j];
                            H[1][Mc_AN][h_AN][i][j] += H_XMCD[1][Mc_AN][h_AN][i][j];
                            H[2][Mc_AN][h_AN][i][j] += H_XMCD[2][Mc_AN][h_AN][i][j];
                            H[3][Mc_AN][h_AN][i][j] += H_XMCD[3][Mc_AN][h_AN][i][j];
                        }
#endif
                    }
                }
            }
        }
    }

    /* spin collinear */

    else {

#pragma omp parallel for if (omp_get_max_threads() > 1) private(Mc_AN, Gc_AN, Cwan, h_AN, Gh_AN, Hwan, i, j, spin) schedule(static)
        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
            Gc_AN = M2G[Mc_AN];
            Cwan  = WhatSpecies[Gc_AN];
            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                Gh_AN = natn[Gc_AN][h_AN];
                Hwan  = WhatSpecies[Gh_AN];
                for (i = 0; i < atomic->species.orbitals[Cwan]; i++) {
                    for (j = 0; j < atomic->species.orbitals[Hwan]; j++) {
                        for (spin = 0; spin <= SpinP_switch; spin++) {

                            if (ProExpn_VNA == 0) {
                                H[spin][Mc_AN][h_AN][i][j] =
                                    F_Kin_flag * H0[0][Mc_AN][h_AN][i][j] + F_NL_flag * HNL[spin][Mc_AN][h_AN][i][j];
                            } else {
                                H[spin][Mc_AN][h_AN][i][j] = F_Kin_flag * H0[0][Mc_AN][h_AN][i][j] +
                                                             F_VNA_flag * openmx_double_block_row(&vna->potential,0,Mc_AN,h_AN,i)[j] +
                                                             F_NL_flag * HNL[spin][Mc_AN][h_AN][i][j];
                            }

                            /* Effective Hubbard Hamiltonain --- added by MJ */
                            if ((Hub_U_switch == 1 || 1 <= Constraint_NCS_switch) && F_U_flag == 1 && 2 <= SCF_iter) {
                                H[spin][Mc_AN][h_AN][i][j] += H_Hub[spin][Mc_AN][h_AN][i][j];
                            }

                            /* core hole Hamiltonain */
                            if (core_hole_state_flag == 1) {
                                H[spin][Mc_AN][h_AN][i][j] += HCH[spin][Mc_AN][h_AN][i][j];
                            }
                        }
                    }
                }
            }
        }
    }

#if !OPENMX_GPU_HIP
    Set_Hamiltonian_DestroyGpuTurnPlan(&base_plan);
    SETH_PROF_ADD(base, prof_t0);
#endif
    if (measure_time) {
        dtime(&time2);
        printf("myid=%4d Time1=%18.10f\n", myid, time2 - time1);
        fflush(stdout);
    }
#if OPENMX_GPU_HIP
    if (trace_timing) dtime(&trace_base_end);
#endif

    if (Cnt_kind == 1) {
        Contract_Hamiltonian(H, CntH, OLP, CntOLP, local_basis);
        if (SO_switch == 1)
            Contract_iHNL(iHNL, iCntHNL, local_basis);
    }
#if OPENMX_GPU_HIP
    SETH_PROF_ADD(base, prof_t0);
#endif

    /*****************************************************
   calculation of Vpot;
  *****************************************************/

    if (myid == 0 && measure_time)
        dtime(&time1);

    XC_P_switch = 1;
    SETH_PROF_T0(prof_t0);
    Set_Vpot(mixing_v, atomic, MD_iter, SCF_iter, SCF_iter0, TRAN_Poisson_flag2, XC_P_switch, exx_alpha, exx_omega);
    SETH_PROF_ADD(vpot, prof_t0);
#if OPENMX_GPU_HIP
    if (trace_timing) dtime(&trace_vpot_end);
#endif

    if (measure_time) {
        dtime(&time2);
        printf("myid=%4d Time2=%18.10f\n", myid, time2 - time1);
        fflush(stdout);
    }

    /*****************************************************
   calculation of matrix elements for dVH + Vxc (+ VNA)
  *****************************************************/

    SETH_PROF_T0(prof_t0);
    Calc_MatrixElements_dVH_Vxc_VNA(hamiltonian_state, grid, atomic, Cnt_kind, electronic);
    SETH_PROF_ADD(matel, prof_t0);
#if OPENMX_GPU_HIP
    if (trace_timing) dtime(&trace_matrix_end);
#endif

    /* for time */
    if (measure_time)
        dtime(&time1);
    SETH_PROF_T0(prof_t0);
    MPI_Barrier(mpi_comm_level1);
    SETH_PROF_ADD(barrier, prof_t0);
#if OPENMX_GPU_HIP
    {
        int local_gpu = hamiltonian_state->matrix_elements_gpu_used;
        int any_gpu = 0;
        if (scf_eigen_lib_flag == GPUSOLVER)
            MPI_Allreduce(&local_gpu, &any_gpu, 1, MPI_INT, MPI_MAX, mpi_comm_level1);
        if (myid == Host_ID && mode != NULL && strcasecmp(mode, "stdout") == 0 && 0 < level_stdout) {
            printf("<Set_Hamiltonian>  Hamiltonian matrix for VNA+dVH+Vxc%s...\n",
                   any_gpu ? " (GPU-accelerated)" : "");
            fflush(stdout);
        }
    }
#endif
    if (measure_time) {
        dtime(&time2);
        printf("myid=%4d Time Barrier=%18.10f\n", myid, time2 - time1);
        fflush(stdout);
    }

    if (SetH_ProfileEnabled()) {
        fprintf(stderr, "SETHPROF id=%d it=%d memok=%.3f base=%.3f vpot=%.3f matel=%.3f bar=%.3f\n", myid, SCF_iter,
                hamiltonian_state->profile.memok, hamiltonian_state->profile.base, hamiltonian_state->profile.vpot, hamiltonian_state->profile.matel, hamiltonian_state->profile.barrier);
        memset(&hamiltonian_state->profile, 0, sizeof(hamiltonian_state->profile));
    }

    dtime(&TEtime);
    time0 = TEtime - TStime;
#if OPENMX_GPU_HIP
    if (trace_timing) {
        double local_phase[5], max_phase[5];

        local_phase[0] = trace_base_end - TStime;
        local_phase[1] = trace_vpot_end - trace_base_end;
        local_phase[2] = trace_matrix_end - trace_vpot_end;
        local_phase[3] = TEtime - trace_matrix_end;
        local_phase[4] = time0;
        MPI_Reduce(local_phase, max_phase, 5, MPI_DOUBLE, MPI_MAX,
                   Host_ID, mpi_comm_level1);
        if (myid == Host_ID) {
            printf("<Set_Hamiltonian> timing SCF=%d max: base=%.6f Vpot/XC=%.6f matrix=%.6f barrier=%.6f total=%.6f s\n",
                   SCF_iter, max_phase[0], max_phase[1], max_phase[2],
                   max_phase[3], max_phase[4]);
            fflush(stdout);
        }
    }
    return time0;
}

#include "openmx_seth_otf_hip.h"

#include "openmx_seth_density_hip.h"

static void Set_Hamiltonian_Stream_PairCPU(int cnt_kind,int mc,int h,int rank, const OpenMXElectronicViews *electronic)
{
  double *****CntH=electronic->CntH;
  double *****H=electronic->H;

    const int gc=M2G[mc],gh=natn[gc][h],mh=F_G2M[gh];
    const int n0=cnt_kind?Spe_Total_CNO[WhatSpecies[gc]]:Spe_Total_NO[WhatSpecies[gc]];
    const int n1=cnt_kind?Spe_Total_CNO[WhatSpecies[gh]]:Spe_Total_NO[WhatSpecies[gh]];
    double *****target=cnt_kind?CntH:H;
    for(int spin=0;spin<=SpinP_switch;spin++)for(int i=0;i<n0;i++)for(int j=0;j<n1;j++) {
        double sum=0;
        for(int k=0;k<NumOLG[mc][h];k++) {
            int nc=GListTAtoms1[mc][h][k],nh=GListTAtoms2[mc][h][k],mn=MGridListAtom[mc][nc];
            const Type_Orbs_Grid *right=G2ID[gh]==rank?Orbs_Grid[mh][nh]:Orbs_Grid_FNAN[mc][h][k];
            sum+=((GridVol*Vpot_Grid[spin][mn])*(double)Orbs_Grid[mc][nc][i])*(double)right[j];
        }
        target[spin][mc][h][i][j]+=sum;
    }
}
#else
    return time0;
}

static void Set_Hamiltonian_Stream_PairCPU(int,int,int,int, const OpenMXElectronicViews *electronic);
static void Set_Hamiltonian_Stream_PairRangeCPU(int,int,int,int,int,int, const OpenMXElectronicViews *electronic);
#endif /* OPENMX_GPU_HIP */
static size_t SetH_capacity_bytes(int cnt_kind);
typedef struct {int n0,n1,points;} SetHCapacityPair;
typedef struct {int spins,max_no;double volume;} SetHCapacityParameters;
static void SetH_capacity_kernel(size_t first,size_t n,const void *parameters,void *const v[],int gpu)
{
    (void)first;const SetHCapacityParameters p=*(const SetHCapacityParameters*)parameters;
    const int spins=p.spins,max_no=p.max_no;const double volume=p.volume;
    const SetHCapacityPair *pairs=v[0];const size_t *pa=v[1],*pb=v[2],*pw=v[3];
    const double *a=openmx_gpu_task_ragged_data(v[1],n),*b=openmx_gpu_task_ragged_data(v[2],n),*w=openmx_gpu_task_ragged_data(v[3],n);
    double *out=v[4];
    /* Device exhaustion reaches this callback with host pointers. Keep the
       packed task's zero-seeded sum and padding contract in the host SIMD
       library; a GPU compiler never sees a Kokkos vector type. */
    if (!gpu) {
#if OPENMX_GPU_HIP
        const int mode=openmx_core_grid_simd(openmx_env_at(OPENMX_ENV_SETHAM_SIMD));
#else
        const int mode=OpenMX_HostSimdGridMode(OPENMX_ENV_SETHAM_SIMD);
#endif
        int done=1;
        for(size_t pair=0;pair<n && done;pair++) {
            OpenMXGridPackedHamiltonian host={pairs[pair].n0,pairs[pair].n1,
                pairs[pair].points,spins,(size_t)max_no,volume,
                a+pa[pair],b+pb[pair],w+pw[pair],out+pair*(size_t)spins*max_no*max_no};
            done=openmx_core_grid_hamiltonian_packed(&host,mode);
        }
        if(done)return;
    }
#if OPENMX_GPU_HIP
    const size_t plane=(size_t)max_no*max_no,stride=(size_t)spins*plane;
    /* The task arena already bounds n*stride. A small molecule can have
       only a few pairs but hundreds of independent matrix elements. Give
       each element a lane while retaining its ascending quadrature sum. */
#pragma omp target teams distribute parallel for is_device_ptr(pairs,pa,pb,pw,a,b,w,out) if(gpu)
    for(size_t element=0;element<n*stride;element++) {
        const size_t pair=element/stride,local=element%stride;
        const int n0=pairs[pair].n0,n1=pairs[pair].n1,points=pairs[pair].points;
        const int spin=(int)(local/plane),i=(int)((local%plane)/max_no),j=(int)(local%max_no);
        double sum=0;

        if(i<n0 && j<n1) {

            for(int k=0;k<points;k++) {
                double weight=volume*w[pw[pair]+(size_t)k*spins+spin];
                sum+=(weight*a[pa[pair]+(size_t)k*n0+i])*b[pb[pair]+(size_t)k*n1+j];
            }
        }
        out[element]=sum;
#else
#pragma acc parallel loop gang deviceptr(pairs,pa,pb,pw,a,b,w,out) if(gpu)
    for(size_t pair=0;pair<n;pair++) {
        const int n0=pairs[pair].n0,n1=pairs[pair].n1,points=pairs[pair].points;
#pragma acc loop vector
        for(int e=0;e<spins*max_no*max_no;e++) {
            int spin=e/(max_no*max_no),ij=e%(max_no*max_no),i=ij/max_no,j=ij%max_no;double sum=0;
            if(i<n0 && j<n1) {
#pragma acc loop seq
                for(int k=0;k<points;k++) {
                    double weight=volume*w[pw[pair]+(size_t)k*spins+spin];
                    sum+=(weight*a[pa[pair]+(size_t)k*n0+i])*b[pb[pair]+(size_t)k*n1+j];
                }
            }
            out[pair*(size_t)spins*max_no*max_no+e]=sum;
        }
#endif /* OPENMX_GPU_HIP */
    }
}

/* Enter once per quadrature phase on all ranks. Only ranks whose existing
   owner/streamed path declined pack work; completed ranks can lend GPUs.
   Bounded host tiles avoid duplicating a full orbital cache on the host. */
static int SetH_capacity_recover(int cnt_kind,int local_done,int rank, const OpenMXElectronicViews *electronic,
                                 int vote)
{
  double *****CntH=electronic->CntH;
  double *****H=electronic->H;

#if OPENMX_GPU_HIP
    int enabled=scf_eigen_lib_flag==GPUSOLVER && openmx_env_flag_at(OPENMX_ENV_GPU, 1) && Set_Hamiltonian_MatrixElements_OpenMP_Enabled();
#else
    int enabled=scf_eigen_lib_flag==GPUSOLVER && Set_Hamiltonian_MatrixElements_OpenACC_Enabled();
#endif
    int pending=enabled && !local_done,any=0;
    MPI_Allreduce(&pending,&any,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    if(!any)return local_done;
#if OPENMX_GPU_HIP
    /* vote: no preflight voted in this call (the capacity test or the GPU
       workers skip the fast paths), so the recovery is the stage's device
       route and takes the stage vote (every rank: any is reduced). This
       rank's packed tiles against its free memory less the capacity
       workers' reserve; after a host decision no rank packs, and the
       pending ranks take the host SIMD quadrature (the caller). */
#else
    /* vote: no turn plan voted in this call (no rank requested the device
       matrix elements, e.g. the DC and Krylov solvers), so the recovery is
       the stage's device route and takes the stage vote (every rank: any is
       reduced). This rank's packed tiles against its free memory less the
       capacity workers' reserve; after a host decision no rank packs, and
       the pending ranks take the host SIMD quadrature (the caller). */
#endif
    if(vote && OpenMX_HostSimdStageOnHost("Set_Hamiltonian",pending?SetH_capacity_bytes(cnt_kind):0,
                                          OpenMX_HostSimdDeviceBudget((size_t)256*1024*1024)))
        return local_done;
    int count=0,*mc_table=NULL,*h_table=NULL,ready=1;
    if(pending) {
        for(int mc=1;mc<=Matomnum;mc++)count+=FNAN[M2G[mc]]+1;
        mc_table=malloc((size_t)(count?count:1)*sizeof(int));h_table=malloc((size_t)(count?count:1)*sizeof(int));
        ready=mc_table && h_table;
        if(ready){int k=0;for(int mc=1;mc<=Matomnum;mc++)for(int h=0;h<=FNAN[M2G[mc]];h++){mc_table[k]=mc;h_table[k++]=h;}}
        else count=0;
    }
    SetHCapacityParameters parameters={SpinP_switch+1,0,GridVol};
    for(int s=0;s<SpeciesNum;s++){int no=cnt_kind?Spe_Total_CNO[s]:Spe_Total_NO[s];if(parameters.max_no<no)parameters.max_no=no;}
    const int spins=parameters.spins,max_no=parameters.max_no;
    const size_t out_stride=(size_t)spins*max_no*max_no;
    int first=0;
    for(;;) {
        int remaining=first<count,work_left=0;
        MPI_Allreduce(&remaining,&work_left,1,MPI_INT,MPI_MAX,mpi_comm_level1);if(!work_left)break;
        enum {MAX_PAIRS=256};SetHCapacityPair pair[MAX_PAIRS];
        size_t offsets[3][MAX_PAIRS+1]={{0}};
        size_t budget=67108864,bytes=0;int n=0;
        unsigned long long available=openmx_host_mem_available();int sharing=openmx_gpu_local_size_noncollective();if(sharing<1)sharing=1;
        if(available && budget>available/(4ULL*sharing))budget=(size_t)(available/(4ULL*sharing));
        while(first+n<count && n<MAX_PAIRS) {
            int mc=mc_table[first+n],h=h_table[first+n],gc=M2G[mc],gh=natn[gc][h];
            int n0=cnt_kind?Spe_Total_CNO[WhatSpecies[gc]]:Spe_Total_NO[WhatSpecies[gc]];
            int n1=cnt_kind?Spe_Total_CNO[WhatSpecies[gh]]:Spe_Total_NO[WhatSpecies[gh]],points=NumOLG[mc][h];
            size_t added=((size_t)points*((size_t)n0+n1+spins)+out_stride)*sizeof(double);
            if(n && (added>budget || bytes>budget-added))break;
            pair[n]=(SetHCapacityPair){n0,n1,points};
            offsets[0][n+1]=offsets[0][n]+(size_t)points*n0;
            offsets[1][n+1]=offsets[1][n]+(size_t)points*n1;
            offsets[2][n+1]=offsets[2][n]+(size_t)points*spins;
            n++;bytes+=added;
        }
        double *a=NULL,*b=NULL,*weights=NULL,*out=NULL;
        if(n) {
            a=malloc((offsets[0][n]?offsets[0][n]:1)*sizeof(double));
            b=malloc((offsets[1][n]?offsets[1][n]:1)*sizeof(double));
            weights=malloc((offsets[2][n]?offsets[2][n]:1)*sizeof(double));out=malloc((size_t)n*out_stride*sizeof(double));
            if(!a || !b || !weights || !out) {
                /* Earlier tiles have already been added: retry just these
                   pairs on the CPU, never add the full Hamiltonian twice. */
                for(int i=0;i<n;i++)Set_Hamiltonian_Stream_PairCPU(cnt_kind,mc_table[first+i],h_table[first+i],rank, electronic);
                first+=n;n=0;
            }
        }
        for(int i=0;i<n;i++) {
            int mc=mc_table[first+i],h=h_table[first+i],gh=natn[M2G[mc]][h],mh=F_G2M[gh];
            for(int k=0;k<pair[i].points;k++) {
                int nc=GListTAtoms1[mc][h][k],nh=GListTAtoms2[mc][h][k],mn=MGridListAtom[mc][nc];
                const Type_Orbs_Grid *left=Orbs_Grid[mc][nc],*right=G2ID[gh]==rank?Orbs_Grid[mh][nh]:Orbs_Grid_FNAN[mc][h][k];
                for(int j=0;j<pair[i].n0;j++)a[offsets[0][i]+(size_t)k*pair[i].n0+j]=left[j];
                for(int j=0;j<pair[i].n1;j++)b[offsets[1][i]+(size_t)k*pair[i].n1+j]=right[j];
                for(int s=0;s<spins;s++)weights[offsets[2][i]+(size_t)k*spins+s]=Vpot_Grid[s][mn];
            }
        }
        OpenMXGpuTask task={0};task.count=n;task.inputs=4;task.outputs=1;task.kernel=SetH_capacity_kernel;
        task.parameters=&parameters;task.parameter_bytes=sizeof(parameters);
        task.view[0]=(OpenMXGpuTaskView){pair,0,sizeof(pair[0])};
        task.view[1]=(OpenMXGpuTaskView){a,0,0,offsets[0],sizeof(double)};
        task.view[2]=(OpenMXGpuTaskView){b,0,0,offsets[1],sizeof(double)};
        task.view[3]=(OpenMXGpuTaskView){weights,0,0,offsets[2],sizeof(double)};
        task.view[4]=(OpenMXGpuTaskView){out,0,out_stride*sizeof(double)};
        openmx_gpu_task_execute(mpi_comm_level1,&task,enabled,"Hamiltonian-quadrature-capacity");
        for(int i=0;i<n;i++)for(int s=0;s<spins;s++)for(int row=0;row<pair[i].n0;row++)for(int col=0;col<pair[i].n1;col++) {
            double *****target=cnt_kind?CntH:H;
            target[s][mc_table[first+i]][h_table[first+i]][row][col]+=out[(size_t)i*out_stride+((size_t)s*max_no+row)*max_no+col];
        }
        free(a);free(b);free(weights);free(out);first+=n;
    }
    free(mc_table);free(h_table);return local_done || (pending && ready);
}

/* The bytes SetH_capacity_recover packs for all of this rank's pairs, the
   same accounting as its tiles (SIZE_MAX on overflow). */
static size_t SetH_capacity_bytes(int cnt_kind)
{
    const size_t spins=(size_t)SpinP_switch+1;
    size_t max_no=0,bytes=0;
    for(int s=0;s<SpeciesNum;s++){size_t no=(size_t)(cnt_kind?Spe_Total_CNO[s]:Spe_Total_NO[s]);if(max_no<no)max_no=no;}
    for(int mc=1;mc<=Matomnum;mc++)for(int h=0;h<=FNAN[M2G[mc]];h++) {
        int gc=M2G[mc],gh=natn[gc][h];
        size_t n0=(size_t)(cnt_kind?Spe_Total_CNO[WhatSpecies[gc]]:Spe_Total_NO[WhatSpecies[gc]]);
        size_t n1=(size_t)(cnt_kind?Spe_Total_CNO[WhatSpecies[gh]]:Spe_Total_NO[WhatSpecies[gh]]);
        size_t points=(size_t)NumOLG[mc][h];
        double added=((double)points*(double)(n0+n1+spins)+(double)(spins*max_no*max_no))*(double)sizeof(double);
        if((double)(SIZE_MAX-bytes)<=added)return SIZE_MAX;
        bytes+=(size_t)added;
    }
    return bytes;
}

#if OPENMX_GPU_HIP
/* The arena of this rank's on-the-fly matrix elements as SetH_OTF_GetPlan
   lays out its batches (consecutive atoms while a batch fits the budget, at
   least one atom), from the host accounting alone, with the potential grid
   that Calc_MatrixElements_dVH_Vxc_VNA_OnTheFly allocates behind it. */
static size_t SetH_OTF_StageBytes(int spin_count)
{
    const size_t budget = Set_Hamiltonian_OTF_Budget(0);
    size_t arena = 0;
    int Mc_AN = 1;

    while (Mc_AN <= Matomnum) {
        int a1 = Mc_AN + 1;
        size_t bytes;

        while (a1 <= Matomnum && SetH_OTF_KindBatchBytes(0, Mc_AN, a1 + 1, spin_count) <= budget) a1++;
        bytes = SetH_OTF_KindBatchBytes(0, Mc_AN, a1, spin_count);
        if (arena < bytes) arena = bytes;
        Mc_AN = a1;
    }
    return arena + SETH_OTF_ALIGN(sizeof(double) * (size_t)spin_count * (size_t)(My_NumGridC ? My_NumGridC : 1));
}

/* This rank's figures for the stage vote of Calc_MatrixElements_dVH_Vxc_VNA,
   after its preflight: the device path that needs the fewer pieces. The
   tables: the device group's whole requirement against its free memory,
   the admission figures of Set_Hamiltonian_DeviceMemoryOK. The on-the-fly
   tiles: the arena this rank allocates against its free memory less the
   allocation's reserve (SetH_OTF_LockedAlloc). Zero need: no device path
   of its own. */
static void SetH_stage_figures(size_t table_need, size_t table_budget, int Cnt_kind,
                               size_t *need_bytes, size_t *budget_bytes)
{
    const int spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);
    const size_t reserve = (size_t)256 * 1024 * 1024;
    size_t free_bytes = 0, total_bytes = 0;

    *need_bytes = table_need;
    *budget_bytes = table_budget;
    if (Cnt_kind != 0 || Matomnum <= 0 || !Set_Hamiltonian_OTF_Enabled() ||
        !Set_Hamiltonian_MatrixElements_OpenMP_Enabled() || !Set_Hamiltonian_OTF_Rank_Selected()) return;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
        (void)hipGetLastError();
        return;
    }
    {
        const size_t otf_need = SetH_OTF_StageBytes(spin_count);
        const size_t otf_budget = reserve < free_bytes ? free_bytes - reserve : 0;

        if (*need_bytes == 0 || *budget_bytes == 0 ||
            (0 < otf_budget && (double)otf_need / (double)otf_budget < (double)*need_bytes / (double)*budget_bytes)) {
            *need_bytes = otf_need;
            *budget_bytes = otf_budget;
#else
/* A pair (or a point range of one) that a streamed device batch could not
   take, on this rank alone: the host SIMD quadrature, or the scalar loop of
   the earlier code under OPENMX_HOST_SIMD=legacy. first/points NULL: whole
   pairs. No collectives, so any rank may take it at any time. */
static void SetH_host_ranges(OpenMXGridWorkspace *grid, int Cnt_kind, const OpenMXElectronicViews *electronic,
                             int count, const int *mc, const int *h, const int *first, const int *points, int myid)
{
    if (count <= 0) return;
    if (OpenMX_HostSimdMode() == OPENMX_HOST_SIMD_LEGACY) {
        for (int k = 0; k < count; k++)
            Set_Hamiltonian_Stream_PairRangeCPU(Cnt_kind, mc[k], h[k], first ? first[k] : 0,
                                                first ? points[k] : NumOLG[mc[k]][h[k]], myid, electronic);
        return;
    }
    OpenMX_Grid_Hamiltonian_CPU_Ranges(grid, Cnt_kind, electronic, (size_t)count, mc, h, first, points);
}

/* This rank's figures for the stage vote of Calc_MatrixElements_dVH_Vxc_VNA,
   from its turn plan: the device path that needs the fewer pieces. The
   tables (the waves, or the streamed batches): the whole requirement
   against the group's free memory less the reserve, the admission figures
   of the plan. The on-the-fly tiles: the target workspace the plan keeps
   for a rank outside the wave against the share the on-the-fly admission
   computes. Zero need: the rank requests no device work. */
static void SetH_stage_figures(const SetHamiltonianGpuTurnPlan *plan, size_t required_bytes, int Cnt_kind, int myid,
                               size_t *need_bytes, size_t *budget_bytes)
{
    const size_t otf_need = Set_Hamiltonian_OTF_ShareTarget(Cnt_kind, myid);

    *need_bytes = plan->selected ? required_bytes : 0;
    *budget_bytes = plan->reserve_bytes < plan->free_bytes ? plan->free_bytes - plan->reserve_bytes : 0;
    if (plan->selected && 0 < otf_need && plan->device_comm != MPI_COMM_NULL && 0 < *budget_bytes) {
        const size_t margin = Set_Hamiltonian_OTF_MarginBytes();
        const size_t base = plan->peak_bytes < plan->free_bytes ? plan->free_bytes - plan->peak_bytes : 0;
        int outside = plan->device_ranks - plan->concurrent_ranks;
        size_t share;

        if (outside <= 0) outside = plan->device_ranks > 0 ? plan->device_ranks : 1;
        share = margin < base ? (base - margin) / (size_t)outside : 0;
        if (0 < share && (double)otf_need / (double)share < (double)*need_bytes / (double)*budget_bytes) {
            *need_bytes = otf_need;
            *budget_bytes = share;
#endif /* OPENMX_GPU_HIP */
        }
    }
}

void Calc_MatrixElements_dVH_Vxc_VNA(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXGridWorkspace *grid, const OpenMXAtomicViews *atomic, int Cnt_kind, const OpenMXElectronicViews *electronic)
{
#if OPENMX_GPU_HIP
    int myid,use_tables=0,local_done=0,stage_on_host=0,stage_voted=0;
    hamiltonian_state->matrix_elements_gpu_used=0;
    MPI_Comm_rank(mpi_comm_level1,&myid);
    if(!(openmx_gpu_capacity_test_recovery() || openmx_gpu_workers_requested())) {
        int any_device=0;
        size_t table_need=0,table_budget=0;
        use_tables=Set_Hamiltonian_MatrixElements_Use_OpenMP(hamiltonian_state, Cnt_kind,myid,&any_device,&table_need,&table_budget);
        if(any_device) {
            /* The stage vote (every rank: any_device is reduced), with the
               figures of the device path this rank can take in the fewer
               pieces (SetH_stage_figures). After a host decision every rank
               takes the host SIMD quadrature below, without the tables, the
               tiles or the recovery. */
            size_t need=0,budget=0;
            SetH_stage_figures(table_need,table_budget,Cnt_kind,&need,&budget);
            stage_on_host=OpenMX_HostSimdStageOnHost("Set_Hamiltonian",need,budget);
            stage_voted=1;
        }
        if(stage_on_host) {
            /* tables left resident by an earlier call cannot serve the host
               path and would only pin memory the other stages need */
            if(0<Set_Hamiltonian_ME_ResidentBytes(hamiltonian_state))Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(hamiltonian_state);
        }
        else if(use_tables && (Set_Hamiltonian_ME_CacheReusable(hamiltonian_state, Cnt_kind) || Set_Hamiltonian_ME_KeepDeviceResident(hamiltonian_state))) {
            Calc_MatrixElements_dVH_Vxc_VNA_OpenMP(hamiltonian_state, grid, atomic, Cnt_kind, electronic);local_done=1;
        } else if(Calc_MatrixElements_dVH_Vxc_VNA_OnTheFly(hamiltonian_state, atomic, Cnt_kind,myid, electronic)) {
            if(Matomnum>0)hamiltonian_state->matrix_elements_gpu_used=1;
            local_done=1;
        } else if(use_tables) {
            Calc_MatrixElements_dVH_Vxc_VNA_OpenMP(hamiltonian_state, grid, atomic, Cnt_kind, electronic);local_done=1;
        }
    }
    /* All ranks rendezvous after the existing MI300A/Radeon fast paths.
       Completed ranks can lend capacity without adding their matrix twice.
       After a host vote no rank recovers on a device; the recovery votes
       itself when no preflight voted in this call. */
    if(stage_on_host || !SetH_capacity_recover(Cnt_kind,local_done,myid, electronic, !stage_voted))
        OpenMX_Grid_Hamiltonian_CPU(grid, Cnt_kind, electronic);
}

static size_t Set_Hamiltonian_Base_OpenMP_DeviceBytes(int SCF_iter, int myid)
#else
    int myid;
    int prefer_streaming = 0,local_done=0,stage_on_host=0,stage_voted=0;
    SetHamiltonianGpuTurnPlan plan;
    SetHamiltonianMatrixElementsWork work;

    MPI_Comm_rank(mpi_comm_level1, &myid);
    memset(&plan, 0, sizeof(plan));
    memset(&work, 0, sizeof(work));
    plan.device_comm = MPI_COMM_NULL;

    if (openmx_gpu_capacity_test_recovery()) goto capacity_recovery;

    {
        int enabled = Set_Hamiltonian_OpenACC_Enabled() && Set_Hamiltonian_MatrixElements_OpenACC_Enabled();
        int local_request = enabled && Set_Hamiltonian_OpenACC_Work_Rank_Selected;
        int any_request = 0;
        int resident_active = 0;
        size_t required_bytes = 0;
        size_t resident_request_class[SETH_RES_NCLASS] = {0, 0, 0, 0};

        hamiltonian_state->test_need_now = 0;

        if (local_request) {
            SetHamiltonianMatrixElementsCache *cache = &hamiltonian_state->cache;
            int cache_ok = Set_Hamiltonian_ME_CacheMatches(cache, Cnt_kind);
            int resident_mask = cache_ok ? cache->resident_mask : 0;
            int blocked = cache_ok ? cache->resident_blocked : 0;
            int want_more = Set_Hamiltonian_GpuResidentEnabled() && !blocked;

            hamiltonian_state->test_call_index++;
            hamiltonian_state->test_need_now = Set_Hamiltonian_GpuTestNeedBytes(hamiltonian_state->test_call_index);
            resident_active = (resident_mask != 0);

            if (resident_mask != 0) {
                /* Some classes already live on the device: charge the
                   per-iteration staging plus the classes that still travel,
                   and offer the missing classes for admission. */
                size_t class_bytes[SETH_RES_NCLASS];

                Set_Hamiltonian_MatrixElements_ResidentClassBytes(hamiltonian_state, Cnt_kind, myid, class_bytes);
                required_bytes = Set_Hamiltonian_MatrixElements_TransientBytes(cache, myid);
                for (int c = 0; c < SETH_RES_NCLASS; c++) {
                    if (!(resident_mask & (1 << c))) {
                        required_bytes = Set_Hamiltonian_checked_add(required_bytes, class_bytes[c],
                                                                     "matrix-elements staged classes", myid);
                        if (want_more) resident_request_class[c] = class_bytes[c];
                    }
                }
            }
            else {
                required_bytes = Set_Hamiltonian_MatrixElements_OpenACC_DeviceBytes(Cnt_kind, myid);
                if (want_more) {
                    Set_Hamiltonian_MatrixElements_ResidentClassBytes(hamiltonian_state, Cnt_kind, myid, resident_request_class);
                }
            }
        }

        /* This routine performs node- and device-level MPI collectives, so all
           ranks enter it irrespective of their local accelerator state. */
        MPI_Allreduce(&local_request, &any_request, 1, MPI_INT, MPI_MAX, mpi_comm_level1);
        if (any_request) {
            plan = Set_Hamiltonian_CreateGpuTurnPlan(hamiltonian_state, required_bytes, resident_request_class,
                                                     resident_active, Set_Hamiltonian_OTF_ShareTarget(Cnt_kind, myid),
                                                     "matrix-elements OpenACC path", myid);
            /* The stage vote (every rank: any_request is the same everywhere),
               with the figures of the device path this rank can take in the
               fewer pieces (SetH_stage_figures). After a host decision every
               rank takes the host SIMD quadrature below, without the waves,
               the tiles or the recovery. */
            size_t need = 0, budget = 0;
            SetH_stage_figures(&plan, required_bytes, Cnt_kind, myid, &need, &budget);
            stage_on_host = OpenMX_HostSimdStageOnHost("Set_Hamiltonian", need, budget);
            stage_voted = 1;
        }
    }

    if (!stage_on_host) {
    if (plan.device_comm != MPI_COMM_NULL && plan.device_ranks > 1) {
        /* OPENMX_SETHAM_STREAMING=2: stream whenever the device cannot hold
           every rank's whole allocation (the hybrid policy would leave the
           remaining ranks on the CPU), not only when it holds a single one */
        const int stream_short = (openmx_env_long_at(OPENMX_ENV_SETHAM_STREAMING, 0) == 2 &&
                                  plan.concurrent_ranks < plan.device_ranks);
        int can_stream = plan.use_gpu && (plan.concurrent_ranks == 1 || stream_short) &&
            !Set_Hamiltonian_GpuSerialWaves() &&
            Set_Hamiltonian_GpuRequestedMaxRanks() > 1 &&
            openmx_env_flag_at(OPENMX_ENV_SETHAM_STREAMING, 1) &&
            Set_Hamiltonian_MatrixElements_CudaKernel_Enabled();

        /* One whole-rank GPU allocation leaves every peer on the CPU.
           Prefer bounded batches across the device, while respecting an
           explicit one-rank cap or serialized waves. Agree before any H
           update so a disabled peer cannot retain the full allocation
           beside the other ranks' streaming arenas. */
        MPI_Allreduce(&can_stream, &prefer_streaming, 1, MPI_INT, MPI_MIN, plan.device_comm);
    }

    if (prefer_streaming) {
        /* Once the group chooses streaming, an allocation failure falls
           back to the CPU, never to a competing whole-rank GPU buffer.
           The on-the-fly tiles come first: no tables to stream at all. */
        local_done=Set_Hamiltonian_OnTheFly_MatrixElements(hamiltonian_state, grid, atomic, &plan,Cnt_kind,myid, electronic) ||
            Set_Hamiltonian_Stream_MatrixElements(hamiltonian_state, grid, &plan,Cnt_kind,myid, electronic);
    }
    else if (plan.use_gpu && Set_Hamiltonian_GpuSerialWaves()) {
        /* The orbital/topology cache is host-only.  Build it concurrently on
           all selected ranks before serializing access to the physical GPU;
           otherwise its first-use cost is repeated on the critical path of
           every wave. */
        Set_Hamiltonian_Ensure_OpenACC_MatrixElements_Cache(hamiltonian_state, Cnt_kind, myid, plan.resident_admit_mask);
        if (plan.resident_admit_mask != 0) Set_Hamiltonian_ME_EnterDeviceCache(hamiltonian_state, &plan);
        Set_Hamiltonian_Prepare_OpenACC_MatrixElements(hamiltonian_state, &work, Cnt_kind, myid, electronic);
        for (int turn = 0; turn < plan.turns; turn++) {
            MPI_Barrier(plan.device_comm);
            if (plan.turn == turn) {
                local_done = Set_Hamiltonian_Run_OpenACC_MatrixElements(hamiltonian_state, &work);
                acc_wait_all();
                acc_clear_freelists();
            }
            MPI_Barrier(plan.device_comm);
        }
        Set_Hamiltonian_Finish_OpenACC_MatrixElements(&work, electronic);
    }
    else if (plan.use_gpu && plan.turn == 0) {
        Set_Hamiltonian_Ensure_OpenACC_MatrixElements_Cache(hamiltonian_state, Cnt_kind, myid, plan.resident_admit_mask);
        if (plan.resident_admit_mask != 0) Set_Hamiltonian_ME_EnterDeviceCache(hamiltonian_state, &plan);
        Set_Hamiltonian_Prepare_OpenACC_MatrixElements(hamiltonian_state, &work, Cnt_kind, myid, electronic);
        local_done = Set_Hamiltonian_Run_OpenACC_MatrixElements(hamiltonian_state, &work);
        acc_wait_all();
        acc_clear_freelists();
        Set_Hamiltonian_Finish_OpenACC_MatrixElements(&work, electronic);
    }
    else {
        /* A rank's full orbital table can exceed the entire device.  In
           that case waves alone cannot help: stream bounded pair batches
           without constructing the full host/device table cache. */
        int streamed = 0;
        /* a rank without resident tables: the on-the-fly tiles on the
           device beside the resident ranks, before the CPU */
        if (plan.selected && plan.device_comm != MPI_COMM_NULL) {
            streamed = Set_Hamiltonian_OnTheFly_MatrixElements(hamiltonian_state, grid, atomic, &plan, Cnt_kind, myid, electronic);
        }
        if (!streamed && plan.selected && plan.device_comm != MPI_COMM_NULL && plan.concurrent_ranks == 0) {
            streamed = Set_Hamiltonian_Stream_MatrixElements(hamiltonian_state, grid, &plan, Cnt_kind, myid, electronic);
        }
        local_done=streamed;
    }
    } /* !stage_on_host */

capacity_recovery:
    if (!local_done) {
        Set_Hamiltonian_ME_ReleaseDeviceCache(hamiltonian_state, 0);
        hamiltonian_state->cache.resident_blocked = 1;
    }
    /* After a host vote every rank takes the host SIMD quadrature and none
       recovers on a device; otherwise the ranks without a device result
       recover as before (the recovery votes itself when no turn plan voted
       in this call). */
    if (stage_on_host || !SetH_capacity_recover(Cnt_kind,local_done,myid, electronic, !stage_voted))
        OpenMX_Grid_Hamiltonian_CPU(grid, Cnt_kind, electronic);

    if (plan.release_resident) {
        /* A registered GPU phase can no longer reach its full concurrency
           beside the resident tables: yield the memory now (the
           diagonalization follows within this very SCF iteration) and stay
           transient for the rest of this MD step. */
        Set_Hamiltonian_ME_ReleaseDeviceCache(hamiltonian_state, 1);
        hamiltonian_state->cache.resident_blocked = 1;
        if (plan.device_rank == 0 && 2 <= level_stdout) {
            printf("<Set_Hamiltonian> GPU resident cache released: a GPU phase needs %.3f GiB on device %d; "
                   "staying transient for this MD step\n",
                   (double)plan.registered_need_bytes / (1024.0 * 1024.0 * 1024.0),
                   plan.cuda_device);
            fflush(stdout);
        }
    }

    Set_Hamiltonian_DestroyGpuTurnPlan(&plan);
}

static size_t Set_Hamiltonian_Base_OpenACC_DeviceBytes(int SCF_iter, int myid)
#endif /* OPENMX_GPU_HIP */
{
    int Mc_AN, h_AN;
    int spin_count, pair_count;
    int add_hub, add_hch, use_vna;
    size_t total_mat, total_h, bytes;

    spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);
    add_hub = ((Hub_U_switch == 1 || 1 <= Constraint_NCS_switch) && F_U_flag == 1 && 2 <= SCF_iter);
    add_hch = (core_hole_state_flag == 1);
    use_vna = (ProExpn_VNA != 0);

    pair_count = 0;
    total_mat = 0;
    total_h = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        int Cwan = WhatSpecies[Gc_AN];

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int Gh_AN = natn[Gc_AN][h_AN];
            int Hwan = WhatSpecies[Gh_AN];
            size_t mat_size = Set_Hamiltonian_checked_mul((size_t)Spe_Total_NO[Cwan],
                                                          (size_t)Spe_Total_NO[Hwan],
                                                          "base matrix size", myid);
            size_t h_size = Set_Hamiltonian_checked_mul((size_t)spin_count, mat_size,
                                                        "base Hamiltonian size", myid);

            total_mat = Set_Hamiltonian_checked_add(total_mat, mat_size, "base total matrix", myid);
            total_h = Set_Hamiltonian_checked_add(total_h, h_size, "base total Hamiltonian", myid);
            pair_count++;
        }
    }

    bytes = 0;
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(int), "base pair_NO0", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(int), "base pair_NO1", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t), "base pair_mat_offset", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t), "base pair_h_offset", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_h, sizeof(double), "base hbuf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_mat, sizeof(double), "base h0buf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_h, sizeof(double), "base hnlbuf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, use_vna ? total_mat : 1u, sizeof(double), "base hvnabuf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, add_hub ? total_h : 1u, sizeof(double), "base hhubbuf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, add_hch ? total_h : 1u, sizeof(double), "base hchbuf", myid);

    return bytes;
}

#if OPENMX_GPU_HIP
static size_t Set_Hamiltonian_MatrixElements_OpenMP_DeviceBytes(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind, int myid)
{
    int Mc_AN, h_AN;
    int spin_count, pair_count;
    size_t total_h, total_nolg, total_orbs0, total_orbs1, bytes;

    if (Cnt_kind != 0 && Cnt_kind != 1) {
        Set_Hamiltonian_abort("Calc_MatrixElements_dVH_Vxc_VNA_OpenMP", "Cnt_kind must be 0 or 1", myid);
    }

    spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);

    /* with the previous call's tables still resident only the potential and
       the output are uploaded */
    if (Set_Hamiltonian_ME_CacheReusable(hamiltonian_state, Cnt_kind)) {
        const SetHamiltonianMETables *t = &hamiltonian_state->cache.t;

        bytes = 0;
        Set_Hamiltonian_add_array_bytes(&bytes, t->total_h, sizeof(double), "matrix-elements hbuf", myid);
        Set_Hamiltonian_add_array_bytes(&bytes,
                                        Set_Hamiltonian_checked_mul((size_t)spin_count, t->total_nolg,
                                                                    "matrix-elements vpotbuf", myid),
                                        sizeof(double), "matrix-elements vpotbuf", myid);
        return bytes;
    }
#else
static void Set_Hamiltonian_MatrixElements_CountTotals(int Cnt_kind, int myid, int *pair_count_out,
                                                       size_t *total_h_out, size_t *total_nolg_out,
                                                       size_t *total_orbs0_out, size_t *total_orbs1_out)
{
    int Mc_AN, h_AN;
    int spin_count, pair_count;
    size_t total_h, total_nolg, total_orbs0, total_orbs1;

    if (Cnt_kind != 0 && Cnt_kind != 1) {
        Set_Hamiltonian_abort("Calc_MatrixElements_dVH_Vxc_VNA_OpenACC", "Cnt_kind must be 0 or 1", myid);
    }

    spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);
#endif /* OPENMX_GPU_HIP */

    pair_count = 0;
    total_h = 0;
    total_nolg = 0;
    total_orbs0 = 0;
    total_orbs1 = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        int Cwan = WhatSpecies[Gc_AN];
#if !OPENMX_GPU_HIP
        int central_NO0 = (Cnt_kind == 0) ? Spe_Total_NO[Cwan] : Spe_Total_CNO[Cwan];

        total_orbs0 = Set_Hamiltonian_checked_add(
            total_orbs0,
            Set_Hamiltonian_checked_mul((size_t)GridN_Atom[Gc_AN], (size_t)central_NO0,
                                        "matrix-elements unique orbs0 size", myid),
            "matrix-elements total unique orbs0", myid);
#endif

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int Gh_AN = natn[Gc_AN][h_AN];
            int Hwan = WhatSpecies[Gh_AN];
            int NOLG = NumOLG[Mc_AN][h_AN];
            int NO0, NO1;
#if OPENMX_GPU_HIP
            size_t mat_size, h_size, orbs0_size, orbs1_size;
#else
            size_t mat_size, h_size, orbs1_size;
#endif

            if (Cnt_kind == 0) {
                NO0 = Spe_Total_NO[Cwan];
                NO1 = Spe_Total_NO[Hwan];
            } else {
                NO0 = Spe_Total_CNO[Cwan];
                NO1 = Spe_Total_CNO[Hwan];
            }

            mat_size = Set_Hamiltonian_checked_mul((size_t)NO0, (size_t)NO1,
                                                   "matrix-elements matrix size", myid);
            h_size = Set_Hamiltonian_checked_mul((size_t)spin_count, mat_size,
                                                 "matrix-elements Hamiltonian size", myid);
#if OPENMX_GPU_HIP
            orbs0_size = Set_Hamiltonian_checked_mul((size_t)NOLG, (size_t)NO0,
                                                     "matrix-elements orbs0 size", myid);
#endif
            orbs1_size = Set_Hamiltonian_checked_mul((size_t)NOLG, (size_t)NO1,
                                                     "matrix-elements orbs1 size", myid);

            total_h = Set_Hamiltonian_checked_add(total_h, h_size, "matrix-elements total Hamiltonian", myid);
            total_nolg = Set_Hamiltonian_checked_add(total_nolg, (size_t)NOLG,
                                                     "matrix-elements total NOLG", myid);
            total_orbs1 = Set_Hamiltonian_checked_add(total_orbs1, orbs1_size,
                                                      "matrix-elements total orbs1", myid);
#if OPENMX_GPU_HIP
            (void)orbs0_size;
            pair_count++;
        }
        /* orbs0: the central atom's sphere once */
        total_orbs0 = Set_Hamiltonian_checked_add(
            total_orbs0,
            Set_Hamiltonian_checked_mul((size_t)GridN_Atom[Gc_AN],
                                        (size_t)((Cnt_kind == 0) ? Spe_Total_NO[Cwan] : Spe_Total_CNO[Cwan]),
                                        "matrix-elements orbs0 size", myid),
            "matrix-elements total orbs0", myid);
    }
#else
            pair_count++;
        }
    }

    *pair_count_out = pair_count;
    *total_h_out = total_h;
    *total_nolg_out = total_nolg;
    *total_orbs0_out = total_orbs0;
    *total_orbs1_out = total_orbs1;
}

static int Set_Hamiltonian_ME_CacheMatches(const SetHamiltonianMatrixElementsCache *cache, int Cnt_kind)
{
    int spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);

    /* a class whose host pages were discarded is fine as long as its device
       copy is still resident; once the device copy is gone too, the cache no
       longer holds the data anywhere and must be rebuilt */
    return (cache->ready && cache->cnt_kind == Cnt_kind && cache->spin_count == spin_count &&
            cache->matomnum == Matomnum && (cache->host_discarded & ~cache->resident_mask) == 0);
}

/* Per-class bytes of the SCF-invariant arrays that device residency can
   hold: the orbital tables, the grid index tables and the pair metadata. */
static void Set_Hamiltonian_MatrixElements_ResidentClassBytes(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind, int myid,
                                                              size_t class_bytes[SETH_RES_NCLASS])
{
    const SetHamiltonianMatrixElementsCache *cache = &hamiltonian_state->cache;
    int pair_count = 0;
    size_t total_h = 0, total_nolg = 0, total_orbs0 = 0, total_orbs1 = 0, bytes;
    int c;

    for (c = 0; c < SETH_RES_NCLASS; c++) class_bytes[c] = 0;
    if (Matomnum <= 0) return;

    if (Set_Hamiltonian_ME_CacheMatches(cache, Cnt_kind)) {
        pair_count = cache->pair_count;
        total_nolg = cache->total_nolg;
        total_orbs0 = cache->total_orbs0;
        total_orbs1 = cache->total_orbs1;
    }
    else {
        Set_Hamiltonian_MatrixElements_CountTotals(Cnt_kind, myid, &pair_count, &total_h, &total_nolg,
                                                   &total_orbs0, &total_orbs1);
    }

    bytes = 0;
    Set_Hamiltonian_add_array_bytes(&bytes, total_orbs1, sizeof(Type_Orbs_Grid), "matrix-elements orbs1buf", myid);
    class_bytes[SETH_RES_ORBS1] = bytes;

    bytes = 0;
    Set_Hamiltonian_add_array_bytes(&bytes, total_orbs0, sizeof(Type_Orbs_Grid), "matrix-elements orbs0buf", myid);
    class_bytes[SETH_RES_ORBS0] = bytes;

    bytes = 0;
    Set_Hamiltonian_add_array_bytes(&bytes, total_nolg, sizeof(int), "matrix-elements nolg_MN", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_nolg, sizeof(int), "matrix-elements nolg_Nc", myid);
    class_bytes[SETH_RES_NOLG] = bytes;

    bytes = 0;
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(int), "matrix-elements pair_NO0", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(int), "matrix-elements pair_NO1", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(int), "matrix-elements pair_NOLG", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t),
                                    "matrix-elements pair_h_offset", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t),
                                    "matrix-elements pair_nolg_offset", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t),
                                    "matrix-elements pair_orbs0_offset", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t),
                                    "matrix-elements pair_orbs1_offset", myid);
    class_bytes[SETH_RES_META] = bytes;
}

/* Bytes staged per SCF iteration: the Hamiltonian blocks (both ways) and the
   rank-local grid potential slice. */
static size_t Set_Hamiltonian_MatrixElements_TransientBytes(const SetHamiltonianMatrixElementsCache *cache,
                                                            int myid)
{
    size_t bytes = 0;

    Set_Hamiltonian_add_array_bytes(&bytes, cache->total_h, sizeof(double), "matrix-elements hbuf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes,
                                    Set_Hamiltonian_checked_mul((size_t)cache->spin_count, (size_t)My_NumGridC,
                                                                "matrix-elements vpotgrid", myid),
                                    sizeof(double), "matrix-elements vpotgrid", myid);
    return bytes;
}

static size_t Set_Hamiltonian_MatrixElements_OpenACC_DeviceBytes(int Cnt_kind, int myid)
{
    int pair_count = 0;
    size_t total_h = 0, total_nolg = 0, total_orbs0 = 0, total_orbs1 = 0, bytes;
    size_t rank_overhead_mb = Set_Hamiltonian_MatrixElements_CudaKernel_Enabled() ? 128u : 512u;

    if (Matomnum <= 0) return 0;

    Set_Hamiltonian_MatrixElements_CountTotals(Cnt_kind, myid, &pair_count, &total_h, &total_nolg,
                                               &total_orbs0, &total_orbs1);
#endif /* OPENMX_GPU_HIP */

    bytes = 0;
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(int), "matrix-elements pair_NO0", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(int), "matrix-elements pair_NO1", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(int), "matrix-elements pair_NOLG", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t),
                                    "matrix-elements pair_h_offset", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t),
                                    "matrix-elements pair_nolg_offset", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t),
                                    "matrix-elements pair_orbs0_offset", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, (size_t)pair_count, sizeof(size_t),
                                    "matrix-elements pair_orbs1_offset", myid);
#if OPENMX_GPU_HIP
    Set_Hamiltonian_add_array_bytes(&bytes, total_h, sizeof(double), "matrix-elements hbuf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes,
                                    Set_Hamiltonian_checked_mul((size_t)spin_count, total_nolg,
                                                                "matrix-elements vpotbuf", myid),
                                    sizeof(double), "matrix-elements vpotbuf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_nolg, sizeof(int), "matrix-elements nolg_Nc", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_orbs0, sizeof(Type_Orbs_Grid), "matrix-elements orbs0buf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_orbs1, sizeof(Type_Orbs_Grid), "matrix-elements orbs1buf", myid);

    return bytes;
#else
    Set_Hamiltonian_add_array_bytes(&bytes, total_nolg, sizeof(int), "matrix-elements nolg_MN", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_nolg, sizeof(int), "matrix-elements nolg_Nc", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_h, sizeof(double), "matrix-elements hbuf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes,
                                    Set_Hamiltonian_checked_mul((size_t)((SpinP_switch == 3) ? 4 : (SpinP_switch + 1)),
                                                                (size_t)My_NumGridC,
                                                                "matrix-elements vpotgrid", myid),
                                    sizeof(double), "matrix-elements vpotgrid", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_orbs0, sizeof(Type_Orbs_Grid), "matrix-elements orbs0buf", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, total_orbs1, sizeof(Type_Orbs_Grid), "matrix-elements orbs1buf", myid);

    /* OpenACC/CUDA runtime state and compiler-generated kernel storage are not
       represented by the explicit arrays above.  The default headroom is
       deliberately charged per concurrently active rank; it can be tuned for
       a particular compiler/runtime without weakening the per-device reserve. */
    rank_overhead_mb = (size_t)openmx_env_ulong_at(OPENMX_ENV_SETHAM_GPU_RANK_OVERHEAD_MB, rank_overhead_mb);
    Set_Hamiltonian_add_array_bytes(&bytes, rank_overhead_mb, 1024u * 1024u,
                                    "matrix-elements OpenACC per-rank overhead", myid);

    return bytes;
}

typedef struct {
    OpenMXGpuWorkers workers;
    int pair_count;
    int spin_count;
    int add_hub;
    int add_hch;
    int use_vna;
    size_t total_h;
    size_t total_mat;
    double f_kin;
    double f_nl;
    double f_vna;
    int spin_switch;
    const int *pair_NO0;
    const int *pair_NO1;
    const size_t *pair_mat_offset;
    const size_t *pair_h_offset;
    const double *h0buf;
    const double *hnlbuf;
    const double *hvnabuf;
    const double *hhubbuf;
    const double *hchbuf;
    double *target,*output[OPENMX_GPU_WORKERS_MAX];
    OpenMXGpuReadView input[OPENMX_GPU_WORKERS_MAX][9];
} SetH_BaseWork;

static int SetH_Base_worker(void *opaque,int worker,int phase)
{
    SetH_BaseWork *w=(SetH_BaseWork*)opaque;
    size_t first=openmx_gpu_worker_cut(w->total_h,worker,w->workers.count);
    size_t last=openmx_gpu_worker_cut(w->total_h,worker+1,w->workers.count);
    if (phase==OPENMX_GPU_WORKER_PREPARE) {
        if (!openmx_gpu_read_view(&w->input[worker][0],w->pair_NO0,(w->pair_count)*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][1],w->pair_NO1,(w->pair_count)*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][2],w->pair_mat_offset,(w->pair_count)*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][3],w->pair_h_offset,(w->pair_count)*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][4],w->h0buf,(w->total_mat)*sizeof(double))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][5],w->hnlbuf,(w->total_h)*sizeof(double))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][6],w->hvnabuf,(w->use_vna ? w->total_mat : 1)*sizeof(double))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][7],w->hhubbuf,(w->add_hub ? w->total_h : 1)*sizeof(double))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][8],w->hchbuf,(w->add_hch ? w->total_h : 1)*sizeof(double))) return 0;
        if (cudaMalloc((void**)&w->output[worker],(last-first)*sizeof(double))!=cudaSuccess) return 0;
    } else if (phase==OPENMX_GPU_WORKER_EXECUTE) {
    const int pair_count=w->pair_count;
    const int spin_count=w->spin_count;
    const int add_hub=w->add_hub;
    const int add_hch=w->add_hch;
    const int use_vna=w->use_vna;
    const size_t total_h=w->total_h;
    const size_t total_mat=w->total_mat;
    const double f_kin=w->f_kin;
    const double f_nl=w->f_nl;
    const double f_vna=w->f_vna;
    const int spin_switch=w->spin_switch;
    const int *pair_NO0=(const int*)w->input[worker][0].pointer;
    const int *pair_NO1=(const int*)w->input[worker][1].pointer;
    const size_t *pair_mat_offset=(const size_t*)w->input[worker][2].pointer;
    const size_t *pair_h_offset=(const size_t*)w->input[worker][3].pointer;
    const double *h0buf=(const double*)w->input[worker][4].pointer;
    const double *hnlbuf=(const double*)w->input[worker][5].pointer;
    const double *hvnabuf=(const double*)w->input[worker][6].pointer;
    const double *hhubbuf=(const double*)w->input[worker][7].pointer;
    const double *hchbuf=(const double*)w->input[worker][8].pointer;
    double *hbuf=w->output[worker];
#pragma acc parallel loop gang deviceptr(pair_NO0,pair_NO1,pair_mat_offset,pair_h_offset,h0buf,hnlbuf,hvnabuf,hhubbuf,hchbuf,hbuf)
        for (int pair = 0; pair < pair_count; pair++) {
            int NO1 = pair_NO1[pair];
            size_t mat_size = (size_t)pair_NO0[pair] * (size_t)NO1;
            size_t mat_off = pair_mat_offset[pair];
            size_t h_off = pair_h_offset[pair];
            size_t e;

            if (h_off >= last || h_off+(size_t)spin_count*mat_size <= first) continue;
            /* Materialize the bounds: NVHPC 24.7 otherwise declines the
               nested accelerator loop and dereferences device data on CPU. */
            const size_t begin = first > h_off ? first - h_off : 0;
            const size_t end = last - h_off < (size_t)spin_count * mat_size ?
                               last - h_off : (size_t)spin_count * mat_size;
#pragma acc loop vector
            for (e = begin; e < end; e++) {
                int spin = (int)(e / mat_size);
                size_t ij = e - (size_t)spin * mat_size;
                size_t idx = h_off + e;
                double v;

                if (spin_switch == 3) {
                    if (spin == 0 || spin == 1) {
                        v = f_kin * h0buf[mat_off + ij] + (use_vna ? f_vna * hvnabuf[mat_off + ij] : 0.0) +
                            f_nl * hnlbuf[idx];
                    } else if (spin == 2) {
                        v = f_nl * hnlbuf[idx];
                    } else {
                        v = 0.0;
                    }

                    if (spin < 3 && add_hub) {
                        v += hhubbuf[idx];
                    }
                    if (spin < 3 && add_hch) {
                        v += hchbuf[idx];
                    }
                } else {
                    v = f_kin * h0buf[mat_off + ij] + (use_vna ? f_vna * hvnabuf[mat_off + ij] : 0.0) +
                        f_nl * hnlbuf[idx];
                    if (add_hub) {
                        v += hhubbuf[idx];
                    }
                    if (add_hch) {
                        v += hchbuf[idx];
                    }
                }

                hbuf[idx-first] = v;
            }
        }
    } else if (phase==OPENMX_GPU_WORKER_COMMIT) {
        return openmx_gpu_copy_device(w->target+first,w->output[worker],(last-first)*sizeof(double));
    } else if (phase==OPENMX_GPU_WORKER_RELEASE) {
        if (w->output[worker]) cudaFree(w->output[worker]);
        for (int i=0;i<9;i++) openmx_gpu_read_view_release(&w->input[worker][i]);
    }
    return 1;
}

static int SetH_Base_Distributed(int pair_count, int spin_count, int add_hub, int add_hch, int use_vna, size_t total_h, size_t total_mat, double f_kin, double f_nl, double f_vna, const int *pair_NO0, const int *pair_NO1, const size_t *pair_mat_offset, const size_t *pair_h_offset, const double *h0buf, const double *hnlbuf, const double *hvnabuf, const double *hhubbuf, const double *hchbuf, double *hbuf)
{
    SetH_BaseWork w={0};
    openmx_gpu_workers_local(&w.workers,total_h);
    if (w.workers.count<2) return 0;
    w.pair_count=pair_count;
    w.spin_count=spin_count;
    w.add_hub=add_hub;
    w.add_hch=add_hch;
    w.use_vna=use_vna;
    w.total_h=total_h;
    w.total_mat=total_mat;
    w.f_kin=f_kin;
    w.f_nl=f_nl;
    w.f_vna=f_vna;
    w.spin_switch=SpinP_switch;
    w.pair_NO0=(const int*)acc_deviceptr((void*)pair_NO0);
    w.pair_NO1=(const int*)acc_deviceptr((void*)pair_NO1);
    w.pair_mat_offset=(const size_t*)acc_deviceptr((void*)pair_mat_offset);
    w.pair_h_offset=(const size_t*)acc_deviceptr((void*)pair_h_offset);
    w.h0buf=(const double*)acc_deviceptr((void*)h0buf);
    w.hnlbuf=(const double*)acc_deviceptr((void*)hnlbuf);
    w.hvnabuf=(const double*)acc_deviceptr((void*)hvnabuf);
    w.hhubbuf=(const double*)acc_deviceptr((void*)hhubbuf);
    w.hchbuf=(const double*)acc_deviceptr((void*)hchbuf);
    w.target=(double*)acc_deviceptr(hbuf);
    return openmx_gpu_workers_run(&w.workers,SetH_Base_worker,&w,"Hamiltonian-base");
#endif /* OPENMX_GPU_HIP */
}

typedef struct {int spins,nc,hub,hch,vna;double fkin,fnl,fvna;} SetHBaseCapacityParameters;
static void SetH_base_capacity_kernel(size_t first,size_t n,const void *parameters,void *const v[],int gpu)
{
    (void)first;const SetHBaseCapacityParameters p=*(const SetHBaseCapacityParameters*)parameters;
    const int spins=p.spins,nc=p.nc,hub=p.hub,hch=p.hch,vna=p.vna;
    const double fkin=p.fkin,fnl=p.fnl,fvna=p.fvna;
    const double *h0=v[0],*hnl=v[1],*hvna=v[2],*hhub=v[3],*hchv=v[4];double *out=v[5];
#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for is_device_ptr(h0,hnl,hvna,hhub,hchv,out) if(gpu)
#else
#pragma acc parallel loop deviceptr(h0,hnl,hvna,hhub,hchv,out) if(gpu)
#endif
    for(size_t i=0;i<n;i++)for(int spin=0;spin<spins;spin++) {
        size_t at=i*spins+spin;double value=0;
        if(!nc || spin<2)value=fkin*h0[i]+(vna?fvna*hvna[i]:0)+fnl*hnl[at];
        else if(spin==2)value=fnl*hnl[at];
        if(!nc || spin<3){if(hub)value+=hhub[at];if(hch)value+=hchv[at];}
        out[at]=value;
    }
}

#if OPENMX_GPU_HIP
static void Set_Hamiltonian_Base_OpenMP(const OpenMXVnaMatrixViews *vna, int SCF_iter, double *****H0, double *****HNL, double *****H, const OpenMXElectronicViews *electronic)
#else
static void Set_Hamiltonian_Base_OpenACC(const OpenMXVnaMatrixViews *vna, int SCF_iter, double *****H0, double *****HNL, double *****H, const OpenMXElectronicViews *electronic)
#endif
{
  double *****HCH=electronic->HCH;
  double *****H_Hub=electronic->H_Hub;

    int Mc_AN, h_AN, Gc_AN, Gh_AN, Cwan, Hwan;
    int numprocs, myid;
    int spin_count, pair_count, pair;
    int add_hub, add_hch, use_vna;
    double f_kin, f_nl, f_vna;
    int *pair_Mc_AN, *pair_h_AN, *pair_NO0, *pair_NO1;
    size_t *pair_mat_offset, *pair_h_offset;
    size_t total_mat, total_h;
    double *hbuf, *h0buf, *hnlbuf, *hvnabuf, *hhubbuf, *hchbuf;

    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);

    spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);
    add_hub = ((Hub_U_switch == 1 || 1 <= Constraint_NCS_switch) && F_U_flag == 1 && 2 <= SCF_iter);
    add_hch = (core_hole_state_flag == 1);
    use_vna = (ProExpn_VNA != 0);
    f_kin = (double)F_Kin_flag;
    f_nl = (double)F_NL_flag;
    f_vna = (double)F_VNA_flag;

    pair_count = 0;
    total_mat = 0;
    total_h = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];
        Cwan = WhatSpecies[Gc_AN];

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int NO0, NO1;

            Gh_AN = natn[Gc_AN][h_AN];
            Hwan = WhatSpecies[Gh_AN];
            NO0 = Spe_Total_NO[Cwan];
            NO1 = Spe_Total_NO[Hwan];
            total_mat += (size_t)NO0 * (size_t)NO1;
            total_h += (size_t)spin_count * (size_t)NO0 * (size_t)NO1;
            pair_count++;
        }
    }

#if OPENMX_GPU_HIP
    pair_Mc_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openmp pair_Mc_AN", myid);
    pair_h_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openmp pair_h_AN", myid);
    pair_NO0 = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openmp pair_NO0", myid);
    pair_NO1 = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openmp pair_NO1", myid);
    pair_mat_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openmp pair_mat_offset", myid);
    pair_h_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openmp pair_h_offset", myid);
    hbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * total_h, "openmp base hbuf", myid);
    h0buf = (double *)Set_Hamiltonian_malloc(sizeof(double) * total_mat, "openmp base h0buf", myid);
    hnlbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * total_h, "openmp base hnlbuf", myid);
    hvnabuf =
        (double *)Set_Hamiltonian_malloc(sizeof(double) * (use_vna ? total_mat : 1), "openmp base hvnabuf", myid);
    hhubbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * (add_hub ? total_h : 1), "openmp base hhubbuf", myid);
    hchbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * (add_hch ? total_h : 1), "openmp base hchbuf", myid);
#else
    pair_Mc_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openacc pair_Mc_AN", myid);
    pair_h_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openacc pair_h_AN", myid);
    pair_NO0 = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openacc pair_NO0", myid);
    pair_NO1 = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openacc pair_NO1", myid);
    pair_mat_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openacc pair_mat_offset", myid);
    pair_h_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openacc pair_h_offset", myid);
    hbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * total_h, "openacc base hbuf", myid);
    h0buf = (double *)Set_Hamiltonian_malloc(sizeof(double) * total_mat, "openacc base h0buf", myid);
    hnlbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * total_h, "openacc base hnlbuf", myid);
    hvnabuf =
        (double *)Set_Hamiltonian_malloc(sizeof(double) * (use_vna ? total_mat : 1), "openacc base hvnabuf", myid);
    hhubbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * (add_hub ? total_h : 1), "openacc base hhubbuf", myid);
    hchbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * (add_hch ? total_h : 1), "openacc base hchbuf", myid);
#endif /* OPENMX_GPU_HIP */

    if (!use_vna) hvnabuf[0]=0;
    if (!add_hub) hhubbuf[0]=0;
    if (!add_hch) hchbuf[0]=0;
    pair = 0;
    total_mat = 0;
    total_h = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];
        Cwan = WhatSpecies[Gc_AN];

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int NO0, NO1, spin, i, j;
            size_t mat_size;

            Gh_AN = natn[Gc_AN][h_AN];
            Hwan = WhatSpecies[Gh_AN];
            NO0 = Spe_Total_NO[Cwan];
            NO1 = Spe_Total_NO[Hwan];
            mat_size = (size_t)NO0 * (size_t)NO1;

            pair_Mc_AN[pair] = Mc_AN;
            pair_h_AN[pair] = h_AN;
            pair_NO0[pair] = NO0;
            pair_NO1[pair] = NO1;
            pair_mat_offset[pair] = total_mat;
            pair_h_offset[pair] = total_h;

            for (i = 0; i < NO0; i++) {
                for (j = 0; j < NO1; j++) {
                    size_t ij = (size_t)i * (size_t)NO1 + (size_t)j;
                    size_t mij = total_mat + ij;
                    h0buf[mij] = H0[0][Mc_AN][h_AN][i][j];
                    if (use_vna) {
                        hvnabuf[mij] = openmx_double_block_row(&vna->potential,0,Mc_AN,h_AN,i)[j];
                    }
                    for (spin = 0; spin < spin_count; spin++) {
                        size_t idx = (total_mat + ij) * spin_count + spin;
                        hnlbuf[idx] = (SpinP_switch == 3 && spin == 3) ? 0.0 : HNL[spin][Mc_AN][h_AN][i][j];
                        if (add_hub) {
                            hhubbuf[idx] = (SpinP_switch == 3 && spin == 3)?0:H_Hub[spin][Mc_AN][h_AN][i][j];
                        }
                        if (add_hch) {
                            hchbuf[idx] = (SpinP_switch == 3 && spin == 3)?0:HCH[spin][Mc_AN][h_AN][i][j];
                        }
                    }
                }
            }

            total_mat += mat_size;
            total_h += (size_t)spin_count * mat_size;
            pair++;
        }
    }

    SetHBaseCapacityParameters parameters={spin_count,SpinP_switch==3,add_hub,add_hch,use_vna,f_kin,f_nl,f_vna};
    OpenMXGpuTask task={0};task.count=total_mat;task.inputs=5;task.outputs=1;
    task.kernel=SetH_base_capacity_kernel;task.parameters=&parameters;task.parameter_bytes=sizeof(parameters);
    task.view[0]=(OpenMXGpuTaskView){h0buf,0,sizeof(double)};
    task.view[1]=(OpenMXGpuTaskView){hnlbuf,0,(size_t)spin_count*sizeof(double)};
    task.view[2]=(OpenMXGpuTaskView){hvnabuf,sizeof(double),use_vna?sizeof(double):0};
    task.view[3]=(OpenMXGpuTaskView){hhubbuf,sizeof(double),add_hub?(size_t)spin_count*sizeof(double):0};
    task.view[4]=(OpenMXGpuTaskView){hchbuf,sizeof(double),add_hch?(size_t)spin_count*sizeof(double):0};
    task.view[5]=(OpenMXGpuTaskView){hbuf,0,(size_t)spin_count*sizeof(double)};
#if OPENMX_GPU_HIP
    int enabled=scf_eigen_lib_flag==GPUSOLVER && Set_Hamiltonian_OpenMP_Enabled();
#else
    int enabled=scf_eigen_lib_flag==GPUSOLVER && Set_Hamiltonian_Base_OpenACC_Enabled();
#endif
    openmx_gpu_task_execute(mpi_comm_level1,&task,enabled,"Hamiltonian-base");

    for (pair = 0; pair < pair_count; pair++) {
        int NO0 = pair_NO0[pair];
        int NO1 = pair_NO1[pair];
        int spin, i, j;
        size_t mat_size = (size_t)NO0 * (size_t)NO1;
        size_t h_off = pair_h_offset[pair];
        Mc_AN = pair_Mc_AN[pair];
        h_AN = pair_h_AN[pair];

        for (spin = 0; spin < spin_count; spin++) {
            for (i = 0; i < NO0; i++) {
                for (j = 0; j < NO1; j++) {
                    size_t ij = (size_t)i * (size_t)NO1 + (size_t)j;
                    H[spin][Mc_AN][h_AN][i][j] = hbuf[h_off + ij * spin_count + spin];
                }
            }
        }
    }

    free(hchbuf);
    free(hhubbuf);
    free(hvnabuf);
    free(hnlbuf);
    free(h0buf);
    free(hbuf);
    free(pair_h_offset);
    free(pair_mat_offset);
    free(pair_NO1);
    free(pair_NO0);
    free(pair_h_AN);
    free(pair_Mc_AN);
}

#if OPENMX_GPU_HIP
#include "openmx_seth_matrix_hip.h"
#else
/* direct_mask: SETH_RES_* classes the caller's turn plan is about to admit
   as device-resident.  For those, the orbital/grid-index payload is packed
   straight into enter-data-created device buffers through a bounce slab and
   the host arrays are never written (META and nolg_Nc always stay host,
   they are host-read by Finish and Set_Density_Grid_GPU).  Pass 0 when no
   plan exists (the lazy Get...Tables build): the classic host pack runs. */
static SetHamiltonianMatrixElementsCache *Set_Hamiltonian_Ensure_OpenACC_MatrixElements_Cache(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind,
                                                                                              int myid,
                                                                                              int direct_mask)
{
    SetHamiltonianMatrixElementsCache *cache = &hamiltonian_state->cache;
    int spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);
    int pair_count = 0;
    int direct = 0;
    size_t total_h = 0, total_nolg = 0, total_orbs0 = 0, total_orbs1 = 0;
    SetHamiltonianDirectWriter w_orbs0 = {0}, w_orbs1 = {0}, w_mn = {0}, w_nc = {0};
    char *slabs = NULL;

    if (Cnt_kind != 0 && Cnt_kind != 1) {
        Set_Hamiltonian_abort("Calc_MatrixElements_dVH_Vxc_VNA_OpenACC", "Cnt_kind must be 0 or 1", myid);
    }

    if (SpinP_switch != 0 && SpinP_switch != 1 && SpinP_switch != 3) {
        Set_Hamiltonian_abort("Calc_MatrixElements_dVH_Vxc_VNA_OpenACC", "SpinP_switch must be 0, 1, or 3", myid);
    }

    if (direct_mask || cache->resident_mask || cache->device_filled)
        OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);
    if (Set_Hamiltonian_ME_CacheMatches(cache, Cnt_kind)) {
        return cache;
    }

    Set_Hamiltonian_Free_OpenACC_MatrixElements_Cache(hamiltonian_state);

    for (int Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        int Cwan = WhatSpecies[Gc_AN];
        int central_NO0 = (Cnt_kind == 0) ? Spe_Total_NO[Cwan] : Spe_Total_CNO[Cwan];

        total_orbs0 += (size_t)GridN_Atom[Gc_AN] * (size_t)central_NO0;

        for (int h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int NO0, NO1, NOLG;
            int Gh_AN = natn[Gc_AN][h_AN];
            int Hwan = WhatSpecies[Gh_AN];
            NOLG = NumOLG[Mc_AN][h_AN];

            if (Cnt_kind == 0) {
                NO0 = Spe_Total_NO[Cwan];
                NO1 = Spe_Total_NO[Hwan];
            } else {
                NO0 = Spe_Total_CNO[Cwan];
                NO1 = Spe_Total_CNO[Hwan];
            }

            total_h += (size_t)spin_count * (size_t)NO0 * (size_t)NO1;
            total_nolg += (size_t)NOLG;
            total_orbs1 += (size_t)NOLG * (size_t)NO1;
            pair_count++;
        }
    }

    cache->pair_Mc_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openacc pair_Mc_AN", myid);
    cache->pair_h_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openacc pair_h_AN", myid);
    cache->pair_NO0 = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openacc pair_NO0", myid);
    cache->pair_NO1 = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openacc pair_NO1", myid);
    cache->pair_NOLG = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openacc pair_NOLG", myid);
    cache->nolg_MN = (int *)Set_Hamiltonian_malloc(sizeof(int) * total_nolg, "openacc host nolg_MN", myid);
    cache->nolg_Nc = (int *)Set_Hamiltonian_malloc(sizeof(int) * total_nolg, "openacc nolg_Nc", myid);
    cache->pair_h_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openacc pair_h_offset", myid);
    cache->pair_nolg_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openacc pair_nolg_offset", myid);
    cache->pair_orbs0_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openacc pair_orbs0_offset", myid);
    cache->pair_orbs1_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openacc pair_orbs1_offset", myid);
    cache->orbs0buf =
        (Type_Orbs_Grid *)Set_Hamiltonian_malloc(sizeof(Type_Orbs_Grid) * total_orbs0, "openacc orbs0buf", myid);
    cache->orbs1buf =
        (Type_Orbs_Grid *)Set_Hamiltonian_malloc(sizeof(Type_Orbs_Grid) * total_orbs1, "openacc orbs1buf", myid);

    direct = (pair_count > 0)
                 ? (direct_mask & ((1 << SETH_RES_ORBS1) | (1 << SETH_RES_ORBS0) | (1 << SETH_RES_NOLG)))
                 : 0;
    if (direct != 0) {
        SetHGpuMapping maps[] = {
            {cache->orbs1buf, (direct & (1 << SETH_RES_ORBS1)) ? sizeof(Type_Orbs_Grid) * total_orbs1 : 0, 0},
            {cache->orbs0buf, (direct & (1 << SETH_RES_ORBS0)) ? sizeof(Type_Orbs_Grid) * total_orbs0 : 0, 0},
            {cache->nolg_MN, (direct & (1 << SETH_RES_NOLG)) ? sizeof(int) * total_nolg : 0, 0},
            {cache->nolg_Nc, (direct & (1 << SETH_RES_NOLG)) ? sizeof(int) * total_nolg : 0, 0}
        };
        if (!SetH_MapBatch(maps, 4, 0)) direct = 0;
    }
    if (direct != 0) {
        /* Own successful mappings before allocating the host bounce slabs;
           a partially built cache must already be releasable by its owner. */
        cache->device_filled = direct;
        cache->resident_mask |= direct;
        cache->host_discarded |= direct;
        Type_Orbs_Grid *orbs0buf = cache->orbs0buf;
        Type_Orbs_Grid *orbs1buf = cache->orbs1buf;
        int *nolg_MN = cache->nolg_MN;
        int *nolg_Nc = cache->nolg_Nc;
        const size_t slab_cap = (size_t)4 * 1024 * 1024;

        slabs = (char *)Set_Hamiltonian_malloc(slab_cap * 4, "pack-direct slabs", myid);

        if (direct & (1 << SETH_RES_ORBS1)) {
            w_orbs1.slab = slabs;
            w_orbs1.cap = slab_cap;
            w_orbs1.dev_base = (char *)acc_deviceptr(orbs1buf);
        }
        if (direct & (1 << SETH_RES_ORBS0)) {
            w_orbs0.slab = slabs + slab_cap;
            w_orbs0.cap = slab_cap;
            w_orbs0.dev_base = (char *)acc_deviceptr(orbs0buf);
        }
        if (direct & (1 << SETH_RES_NOLG)) {
            w_mn.slab = slabs + 2 * slab_cap;
            w_mn.cap = slab_cap;
            w_mn.dev_base = (char *)acc_deviceptr(nolg_MN);
            w_nc.slab = slabs + 3 * slab_cap;
            w_nc.cap = slab_cap;
            w_nc.dev_base = (char *)acc_deviceptr(nolg_Nc);
        }
    }

    int pair = 0;
    total_h = 0;
    total_nolg = 0;
    total_orbs0 = 0;
    total_orbs1 = 0;
    for (int Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        int Cwan = WhatSpecies[Gc_AN];
        int central_NO0 = (Cnt_kind == 0) ? Spe_Total_NO[Cwan] : Spe_Total_CNO[Cwan];
        size_t central_orbs0_offset = total_orbs0;

        if (direct & (1 << SETH_RES_ORBS0)) {
            /* Orbs_Grid rows are contiguous Type_Orbs_Grid, so a row is one
               push into the device stream and the host orbs0buf pages stay
               uncommitted */
            for (int Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {
                Set_Hamiltonian_DW_Push(&w_orbs0, Orbs_Grid[Mc_AN][Nc],
                                        sizeof(Type_Orbs_Grid) * (size_t)central_NO0);
            }
        } else {
            for (int Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {
                for (int i = 0; i < central_NO0; i++) {
                    cache->orbs0buf[central_orbs0_offset + (size_t)Nc * (size_t)central_NO0 + (size_t)i] =
                        Orbs_Grid[Mc_AN][Nc][i];
                }
            }
        }
        total_orbs0 += (size_t)GridN_Atom[Gc_AN] * (size_t)central_NO0;

        for (int h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int NO0, NO1, NOLG;
            size_t mat_size;
            int Gh_AN = natn[Gc_AN][h_AN];
            int Mh_AN = F_G2M[Gh_AN];
            int Hwan = WhatSpecies[Gh_AN];
            NOLG = NumOLG[Mc_AN][h_AN];

            if (Cnt_kind == 0) {
                NO0 = Spe_Total_NO[Cwan];
                NO1 = Spe_Total_NO[Hwan];
            } else {
                NO0 = Spe_Total_CNO[Cwan];
                NO1 = Spe_Total_CNO[Hwan];
            }

            mat_size = (size_t)NO0 * (size_t)NO1;

            cache->pair_Mc_AN[pair] = Mc_AN;
            cache->pair_h_AN[pair] = h_AN;
            cache->pair_NO0[pair] = NO0;
            cache->pair_NO1[pair] = NO1;
            cache->pair_NOLG[pair] = NOLG;
            cache->pair_h_offset[pair] = total_h;
            cache->pair_nolg_offset[pair] = total_nolg;
            cache->pair_orbs0_offset[pair] = central_orbs0_offset;
            cache->pair_orbs1_offset[pair] = total_orbs1;

            for (int Nog = 0; Nog < NOLG; Nog++) {
                int Nc = GListTAtoms1[Mc_AN][h_AN][Nog];
                int MN = MGridListAtom[Mc_AN][Nc];
                int Nh = GListTAtoms2[Mc_AN][h_AN][Nog];
                Type_Orbs_Grid *orbs1 = (G2ID[Gh_AN] == myid) ? Orbs_Grid[Mh_AN][Nh] : Orbs_Grid_FNAN[Mc_AN][h_AN][Nog];

                if (direct & (1 << SETH_RES_NOLG)) {
                    Set_Hamiltonian_DW_Push(&w_mn, &MN, sizeof(int));
                    Set_Hamiltonian_DW_Push(&w_nc, &Nc, sizeof(int));
                } else {
                    cache->nolg_MN[total_nolg + (size_t)Nog] = MN;
                }
                /* nolg_Nc always keeps a valid host copy: Set_Density_Grid_GPU
                   reads it on the host when building its CSR tables */
                cache->nolg_Nc[total_nolg + (size_t)Nog] = Nc;
                if (direct & (1 << SETH_RES_ORBS1)) {
                    Set_Hamiltonian_DW_Push(&w_orbs1, orbs1, sizeof(Type_Orbs_Grid) * (size_t)NO1);
                } else {
                    for (int j = 0; j < NO1; j++) {
                        cache->orbs1buf[total_orbs1 + (size_t)Nog * (size_t)NO1 + (size_t)j] = orbs1[j];
                    }
                }
            }

            total_h += (size_t)spin_count * mat_size;
            total_nolg += (size_t)NOLG;
            total_orbs1 += (size_t)NOLG * (size_t)NO1;
            pair++;
        }
    }

    if (direct != 0) {
        if (direct & (1 << SETH_RES_ORBS1)) {
            Set_Hamiltonian_DW_Flush(&w_orbs1);
            if (w_orbs1.dev_off != sizeof(Type_Orbs_Grid) * total_orbs1) {
                Set_Hamiltonian_abort("Ensure_OpenACC_MatrixElements_Cache",
                                      "pack-direct orbs1 stream is out of step", myid);
            }
        }
        if (direct & (1 << SETH_RES_ORBS0)) {
            Set_Hamiltonian_DW_Flush(&w_orbs0);
            if (w_orbs0.dev_off != sizeof(Type_Orbs_Grid) * total_orbs0) {
                Set_Hamiltonian_abort("Ensure_OpenACC_MatrixElements_Cache",
                                      "pack-direct orbs0 stream is out of step", myid);
            }
        }
        if (direct & (1 << SETH_RES_NOLG)) {
            Set_Hamiltonian_DW_Flush(&w_mn);
            Set_Hamiltonian_DW_Flush(&w_nc);
            if (w_mn.dev_off != sizeof(int) * total_nolg || w_nc.dev_off != sizeof(int) * total_nolg) {
                Set_Hamiltonian_abort("Ensure_OpenACC_MatrixElements_Cache",
                                      "pack-direct nolg stream is out of step", myid);
            }
        }
        free(slabs);
        /* For NOLG only nolg_MN's host pages are unwritten; nolg_Nc keeps
           its valid host copy for the density's CSR builder. */
    }

    cache->ready = 1;
    cache->cnt_kind = Cnt_kind;
    cache->spin_count = spin_count;
    cache->pair_count = pair_count;
    cache->matomnum = Matomnum;
    cache->total_h = total_h;
    cache->total_nolg = total_nolg;
    cache->total_orbs0 = total_orbs0;
    cache->total_orbs1 = total_orbs1;
    return cache;
}

#include "openmx_seth_matrix_cuda.h"

/* Fallback for a single pair larger than the streaming budget, or for a
   recoverable CUDA failure.  The initial H and the grid accumulation order
   agree with the device kernel; no partially computed batch is committed. */
static void Set_Hamiltonian_Stream_PairRangeCPU(int Cnt_kind, int Mc_AN, int h_AN, int first_nolg, int nolg, int myid, const OpenMXElectronicViews *electronic)
{
  double *****CntH=electronic->CntH;
  double *****H=electronic->H;

    const int Gc_AN = M2G[Mc_AN];
    const int Gh_AN = natn[Gc_AN][h_AN];
    const int Mh_AN = F_G2M[Gh_AN];
    const int NO0 = Cnt_kind == 0 ? Spe_Total_NO[WhatSpecies[Gc_AN]] : Spe_Total_CNO[WhatSpecies[Gc_AN]];
    const int NO1 = Cnt_kind == 0 ? Spe_Total_NO[WhatSpecies[Gh_AN]] : Spe_Total_CNO[WhatSpecies[Gh_AN]];
    const int spin_count = SpinP_switch == 3 ? 4 : SpinP_switch + 1;
    double *****target = Cnt_kind == 0 ? H : CntH;

    for (int spin = 0; spin < spin_count; spin++) {
        for (int i = 0; i < NO0; i++) {
            for (int j = 0; j < NO1; j++) {
                double sum = target[spin][Mc_AN][h_AN][i][j];
                for (int Nog = first_nolg; Nog < first_nolg + nolg; Nog++) {
                    const int Nc = GListTAtoms1[Mc_AN][h_AN][Nog];
                    const int Nh = GListTAtoms2[Mc_AN][h_AN][Nog];
                    const Type_Orbs_Grid *orb1 = G2ID[Gh_AN] == myid ?
                        Orbs_Grid[Mh_AN][Nh] : Orbs_Grid_FNAN[Mc_AN][h_AN][Nog];
                    sum += (GridVol * Vpot_Grid[spin][MGridListAtom[Mc_AN][Nc]]) *
                           Orbs_Grid[Mc_AN][Nc][i] * orb1[j];
                }
                target[spin][Mc_AN][h_AN][i][j] = sum;
            }
        }
    }
}

static void Set_Hamiltonian_Stream_PairCPU(int Cnt_kind, int Mc_AN, int h_AN, int myid, const OpenMXElectronicViews *electronic)
{
    Set_Hamiltonian_Stream_PairRangeCPU(Cnt_kind, Mc_AN, h_AN, 0, NumOLG[Mc_AN][h_AN], myid, electronic);
}

static void Set_Hamiltonian_Stream_FreeBatch(SetHamiltonianMatrixElementsCache *cache)
{
    free(cache->pair_Mc_AN);
    free(cache->pair_h_AN);
    free(cache->pair_NO0);
    free(cache->pair_NO1);
    free(cache->pair_NOLG);
    free(cache->pair_h_offset);
    free(cache->pair_nolg_offset);
    free(cache->pair_orbs0_offset);
    free(cache->pair_orbs1_offset);
    free(cache->nolg_MN);
    free(cache->nolg_Nc);
    free(cache->orbs0buf);
    free(cache->orbs1buf);
}

#include "openmx_seth_otf_cuda.h"

#include "openmx_seth_density_cuda.h"

#include "openmx_seth_stream_cuda.h"
#endif /* OPENMX_GPU_HIP */

/* Host quadrature and reusable worker storage live in the shared C++ core. */

static void SetH_Reset(OpenMXNativeResources *owner, void *metadata)
{
  OpenMXHamiltonianGpuState *hamiltonian_state=(OpenMXHamiltonianGpuState *)metadata;
#if OPENMX_GPU_HIP
  (void)owner;
  Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(hamiltonian_state);
  Set_Hamiltonian_OTF_Release(hamiltonian_state);
#else
  OpenMXGridDeviceScope previous = OpenMX_GridDeviceEnter(&hamiltonian_state->affinity);
  (void)owner;
  Set_Hamiltonian_Invalidate_OpenACC_MatrixElements_Cache(hamiltonian_state);
  if (hamiltonian_state->potential_stage) (void)cudaFreeHost(hamiltonian_state->potential_stage);
  hamiltonian_state->potential_stage = NULL;
  hamiltonian_state->potential_capacity = 0;
  OpenMX_GridDeviceLeave(previous);
#endif
}

OpenMXHamiltonianGpuState *Set_Hamiltonian_GPU_Bind_Resources(OpenMXCoreContext *core)
{
  OpenMXNativeResources *owner=NULL;
  void *metadata=NULL;
  char error[256];
  if (!openmx_core_native_resources_state(core, "Set_Hamiltonian_GPU",
      sizeof(OpenMXHamiltonianGpuState), SetH_Reset, &owner, &metadata, error, sizeof(error))) {
    fprintf(stderr, "OpenMX Hamiltonian GPU state: %s\n", error);
    abort();
  }
  OpenMXHamiltonianGpuState *hamiltonian_state=(OpenMXHamiltonianGpuState *)metadata;
  if (!hamiltonian_state->initialized) {
    hamiltonian_state->orbital_state=Set_Orbitals_Grid_GPU_Bind_Resources(core);
#if OPENMX_GPU_HIP
    hamiltonian_state->demote_enabled = 1;
    hamiltonian_state->me_batches = hamiltonian_state->density_batches = -1;
#else
    hamiltonian_state->last_device_ranks = hamiltonian_state->last_concurrent = hamiltonian_state->me_nonresident = -1;
#endif
    hamiltonian_state->initialized=1;
  }
  return hamiltonian_state;
}
