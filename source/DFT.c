/**********************************************************************
  DFT.c:

     DFT.c is a subroutine to perform self-consistent calculations
     within LDA or GGA.

  Log of DFT.c:

     22/Nov/2001  Released by T. Ozaki

***********************************************************************/

#include <stdio.h>
#include <limits.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <sys/stat.h>
#include "openmx_common.h"
#include "openmx_adaptive_scf.h"
#include "openmx_core_poles.h"
#include "openmx_gpu_topology.h"
#include "openmx_mgpu_band_plan.h"
#include "openmx_gpu_workers.h"
#include "openmx_hamiltonian_pack.h"
#include "openmx_env.h"
#include "openmx_grid_assembly.h"
#include "openmx_native_resources.h"
#include "openmx_local_basis.h"
#include "openmx_orbital_optimization.h"
#include "openmx_electronic.h"
#include "openmx_atomic.h"
#include "openmx_reciprocal.h"
#include "openmx_quadrature.h"
#include "openmx_vna_matrix.h"
#include "openmx_exact_exchange.h"
#include "openmx_scf_precision.h"
#if defined(OPENMX_TEST_SCF_CHECKPOINT) || defined(OPENMX_TEST_SCF_WIDTH)
#include "scf_checkpoint.h"
#endif
#include "openmx_io.h"
#include "openmx_nc_stage.h"
#include "openmx_core_unfolding.h"
#include "openmx_optical.h"
#include "mpi.h"
#include "tran_prototypes.h"
#include "lapack_prototypes.h"
#include "flpq_dm.h"
#include "elpa_cosma_bridge.h"
#include <omp.h>
#if OPENMX_GPU_HIP
#include "openmx_nonlocal_entry.h"
#include "openmx_vna_status.h"
#include "set_hip_default_device_from_local_rank.h"
#include "set_openmp_device_from_local_rank.h"
#include "eigen_refine_hooks.h"
#include <omp.h>
#else
#include "grid_precision.h"
#include "openmx_grid_study.h"
#include "set_cuda_default_device_from_local_rank.h"
#include "set_openacc_device_from_local_rank.h"
#include <openacc.h>
#endif

extern int TRAN_SCF_Iter_Band;

/* Storage for the declarations in flpq_dm.h. */
double *****DMmu;
double *****iDMmu;
int  flag_export_DM;
int  way_of_kpoint_DM;
int num_kpt_DM;
double *DM_KGrids1;
double *DM_KGrids2;
double *DM_KGrids3;
int  flag_energy_range_DM;
double DM_energy_range[2];
double DM_energy_broadening, DM_energy_broadening_upper, DM_energy_broadening_lower;
double DM_tilde_Beta_upper, DM_tilde_Beta_lower;

/* The eigensolver may change the number of collectives when a pass
   switches to FP64. Agree before any rank enters its spin/k-point group. */
static void OpenMX_AdaptiveAgree(OpenMXAdaptiveScf *a, int root, MPI_Comm comm)
{
    double choice[5]={a->force_fp64,a->plan.solve,a->plan.corrections,a->plan.tolerance,a->plan.warm};
    MPI_Bcast(choice,5,MPI_DOUBLE,root,comm);
    a->force_fp64=(int)choice[0];
    a->plan.solve=(int)choice[1];
    a->plan.corrections=(int)choice[2];
    a->plan.tolerance=choice[3];
    a->plan.warm=(int)choice[4];
}

static int OpenMX_AdaptiveInspect(OpenMXAdaptiveScf *a, MPI_Comm comm)
{
    double sums[OPENMX_OA_SUMS];
    MPI_Allreduce(a->local,sums,OPENMX_OA_SUMS,MPI_DOUBLE,MPI_SUM,comm);
    if (sums[OPENMX_OA_CALLS]==0) return 0;
    OpenMXScfInspection post=openmx_scf_inspect(a,sums);
    if (openmx_scf_controls_oa(a)) {
        MPI_Allreduce(MPI_IN_PLACE,&post.retry,1,MPI_INT,MPI_MAX,comm);
        if (post.retry) a->errors[a->step%OPENMX_RESPONSE_ERRORS]=0;
    }
    if (a->verbose) {
        printf("<adaptive_scf> inspect=%d solves=%.0f warm=%.0f once=%.0f twice=%.0f added=%.0f "
               "local_fp64=%.0f b1=%.6e error=%.6e dmu=%.6e trace=%.6e dN=%.6e shift_kBT=%.3e "
               "tau=%.6e check_rank_s=%.6e global_fp64=%d projected=%.0f projection_s=%.6e "
               "attempted=%.0f in_domain=%.0f weight=%.9g l2_all=%.9g\n",
               a->step,sums[OPENMX_OA_CALLS],sums[OPENMX_OA_WARM],sums[OPENMX_OA_ONCE],
               sums[OPENMX_OA_TWICE],sums[OPENMX_OA_ADDED],sums[OPENMX_OA_FAILED],
               post.first_error,post.error,post.delta_mu,post.charge_error,a->electron_error,post.thermal_shift,
               a->plan.solve==a->step ? a->plan.tolerance : 4.e-5,sums[OPENMX_OA_TIME],post.retry,
               sums[OPENMX_OA_PROJECTED_COUNT],sums[OPENMX_OA_PROJECTION_TIME],
               sums[OPENMX_OA_ATTEMPTS],sums[OPENMX_OA_IN_DOMAIN],sums[OPENMX_OA_WEIGHT],a->projection_l2);
        fflush(stdout);
    }
    return post.retry;
}

static int DFT_GPU_BasisCount(void);
static int DFT_GPU_DenseSwitchNum(void);
#if OPENMX_GPU_HIP
extern int BandNonCol_HamiltonianUseHipSolver(void);
extern int openmx_gpu_is_mi300a(void);
extern int openmx_magma_release_z_workspace(void);
extern int openmx_hipsolver_release_workspace(void);
#else
static int DFT_SetOLPKinUseGPU(void);
static int DFT_SetProExpnVNAUseGPU(void);
#endif
int Band_DFT_Col_GpuSwitchNum(void);
int Band_DFT_NonCol_GpuSwitchNum(void);
int Cluster_DFT_Col_GpuSwitchNum(void);
int Cluster_DFT_NonCol_GpuSwitchNum(void);

#if OPENMX_GPU_HIP
/* Report work actually completed on any rank's GPU, including mixed
   GPU/CPU stages. Every GPU rank participates regardless of stdout level. */
static const char *DFT_GPU_StageLabel(int local_gpu)
{
    int any_gpu = 0;
    if (scf_eigen_lib_flag == GPUSOLVER)
        MPI_Allreduce(&local_gpu, &any_gpu, 1, MPI_INT, MPI_MAX, mpi_comm_level1);
    return any_gpu ? " (GPU-accelerated)" : "";
}
#endif
/* effective GPU/CPU crossover of the global dense eigensolver paths; each
   band/cluster path has its own default and OPENMX_*_GPU_SWITCH_NUM knob
   (see the *_GpuSwitchNum helpers in the solver files) */
static int DFT_GPU_DenseSwitchNum(void)
{
    if (Solver==3) return (SpinP_switch==3) ? Band_DFT_NonCol_GpuSwitchNum()
                                            : Band_DFT_Col_GpuSwitchNum();
    if (Solver==2) return (SpinP_switch==3) ? Cluster_DFT_NonCol_GpuSwitchNum()
                                            : Cluster_DFT_Col_GpuSwitchNum();
    return GPU_CPU_SWITCH_NUM;
}

#if !OPENMX_GPU_HIP
static int DFT_SetOLPKinUseGPU(void)
{
    return (scf_eigen_lib_flag == GPUSOLVER && omp_get_max_threads() == 1);
}

static int DFT_SetProExpnVNAUseGPU(void)
{
    /* mirrors the cheap gates of the Set_ProExpn_VNA device batches; the
       memory quota may still fall back per node, which prints its own
       notice */
    if (scf_eigen_lib_flag != GPUSOLVER) return 0;
    return openmx_env_flag_at(OPENMX_ENV_SETPRO_GPU, 1);
}
#endif
/* GPU device initialization helper for SCF (added by H.Kawai, ported from 3.9.9 GPU)
 * Uses MPI_COMM_TYPE_SHARED to assign GPU per node-local rank. Global dense
 * solvers may fall back for small matrices; DC, DC-LNO and Krylov paths use
 * their local cluster matrix sizes and thresholds. */
static void DFT_GPU_DeviceInit(int basis_count)
{
    int myid0;

    if (!openmx_gpu_run_enabled()) return;

    MPI_Comm_rank(mpi_comm_level1,&myid0);
    scf_eigen_lib_flag = GPUSOLVER;

    if (Solver!=5 && Solver!=8 && Solver!=11 && basis_count < DFT_GPU_DenseSwitchNum() && myid0==Host_ID && 2<=level_stdout) {
#if OPENMX_GPU_HIP
        printf("<DFT> gpusolver requested; global matrix dimension %d is below %d, so global dense eigensolver paths use a CPU fallback while GPU kernels remain enabled.\n",
#else
        printf("<DFT> GPUSOLVER requested; global matrix dimension %d is below %d, so global dense eigensolver paths use a CPU fallback while GPU kernels remain enabled.\n",
#endif
               basis_count,DFT_GPU_DenseSwitchNum());
        fflush(stdout);
    }

    MPI_Comm node_comm, device_comm = MPI_COMM_NULL;
#if OPENMX_GPU_HIP
    int local_rank, local_size, hip_device_count = 0, omp_device_count = 0, device_count;
    int hip_device = -1, hip_ok = 0, hip_ok_all;
    /* fail_reason: 0=ok, 1=hipGetDeviceCount error, 2=zero HIP devices,
       3=OpenMP sees no target device, 4=hipSetDevice error,
       5=device context/module initialization impossible */
    int fail_reason = 0, fail_err = 0;
    hipError_t hip_err, set_err;
#else
    int local_rank, local_size, cuda_device_count = 0, acc_device_count = 0, device_count;
    int cuda_device = -1, cuda_ok = 0, cuda_ok_all;
    /* fail_reason: 0=ok, 1=cudaGetDeviceCount error, 2=zero CUDA devices,
       3=OpenACC sees no NVIDIA device, 4=cudaSetDevice error,
       5=device context/module initialization impossible (gpu_rank_device_usable) */
    int fail_reason = 0, fail_err = 0;
    cudaError_t cuda_err, set_err;
#endif

    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_size(node_comm, &local_size);

#if OPENMX_GPU_HIP
    hip_err = hipGetDeviceCount(&hip_device_count);
    if (hip_err != hipSuccess) {
        fail_reason = 1;
        fail_err = (int)hip_err;
    }
    else if (hip_device_count <= 0) {
        fail_reason = 2;
    }
    else if ((omp_device_count = omp_get_num_devices()) <= 0) {
        fail_reason = 3;
    }
    else {
        device_count = (hip_device_count < omp_device_count) ? hip_device_count : omp_device_count;
        if (0 < SCF_Gpu_Num && SCF_Gpu_Num < device_count) {
            if (myid0==Host_ID && 2 <= level_stdout) {
                printf("<DFT> scf.Gpu.Num caps the GPUs used per node at %d of the %d detected.\n",
                       SCF_Gpu_Num,device_count);
                fflush(stdout);
            }
            device_count = SCF_Gpu_Num;
        }
        hip_device = openmx_gpu_map_rank_to_device(local_rank, local_size, device_count);
        set_err = hipSetDevice(hip_device);
        if (set_err != hipSuccess) {
            fail_reason = 4;
            fail_err = (int)set_err;
        }
        else {
            omp_set_default_device(hip_device);
            if (!gpu_rank_device_usable()) fail_reason = 5;
            else                           hip_ok = 1;
        }
    }

    /* All ranks must select the same eigensolver; mixing GPU and ELPA
       collectives can otherwise deadlock. */
    MPI_Allreduce(&hip_ok, &hip_ok_all, 1, MPI_INT, MPI_MIN, mpi_comm_level1);

    const int chosen_device=hip_ok_all ? hip_device : MPI_UNDEFINED;
#else
    cuda_err = cudaGetDeviceCount(&cuda_device_count);
    if (cuda_err != cudaSuccess) {
        fail_reason = 1;
        fail_err = (int)cuda_err;
    }
    else if (cuda_device_count <= 0) {
        fail_reason = 2;
    }
    else {
        acc_device_count = acc_get_num_devices(acc_device_nvidia);
        if (acc_device_count <= 0) {
            fail_reason = 3;
        }
        else {
            device_count = (cuda_device_count < acc_device_count) ? cuda_device_count : acc_device_count;
            if (0 < SCF_Gpu_Num && SCF_Gpu_Num < device_count) {
                if (myid0==Host_ID && 2<=level_stdout) {
                    printf("<DFT> scf.Gpu.Num caps the GPUs used per node at %d of the %d detected.\n",
                           SCF_Gpu_Num,device_count);
                    fflush(stdout);
                }
                device_count = SCF_Gpu_Num;
            }
            cuda_device = openmx_gpu_map_rank_to_device(local_rank, local_size, device_count);
            set_err = cudaSetDevice(cuda_device);
            if (set_err != cudaSuccess) {
                fail_reason = 4;
                fail_err = (int)set_err;
            }
            else if (!gpu_rank_device_usable()) {
                /* the context or the device-module load cannot complete on
                   this rank (e.g. the node's contexts already fill the
                   device); committing to GPUSOLVER would abort mid-SCF */
                fail_reason = 5;
            }
            else {
                acc_set_device_num(cuda_device, acc_device_nvidia);
                /* the local-memory pool of the context is sized now, while
                   the device is empty, not at the first launch of a kernel
                   with a large stack frame in the crowded force phase */
                OpenMX_GpuPresizeKernelStack();
                cuda_ok = 1;
            }
        }
    }

    /* every rank must use the same eigensolver; a single rank without a
       usable device would otherwise split the ranks between the GPU and
       ELPA2 code paths and deadlock their collectives */
    MPI_Allreduce(&cuda_ok, &cuda_ok_all, 1, MPI_INT, MPI_MIN, mpi_comm_level1);

    const int chosen_device=cuda_ok_all ? cuda_device : MPI_UNDEFINED;
#endif
    device_comm=openmx_gpu_device_group(node_comm,chosen_device,0);
    MPI_Comm_free(&node_comm);
    if (device_comm != MPI_COMM_NULL) {
        int sharing,maximum;
        MPI_Comm_size(device_comm,&sharing);
        MPI_Comm_free(&device_comm);
        MPI_Allreduce(&sharing,&maximum,1,MPI_INT,MPI_MAX,mpi_comm_level1);
        openmx_gpu_workers_set_sharing(sharing,maximum);
    }
    if (chosen_device==MPI_UNDEFINED && gpusolver3_flag) {
        if (myid0==Host_ID) fprintf(stderr,"gpusolver3 requires usable GPUs and MAGMA; GPU initialization failed.\n");
        MPI_Abort(mpi_comm_level1,1);
        exit(1);
    }
#if OPENMX_GPU_HIP
    if (!hip_ok_all) {
#else
    if (!cuda_ok_all) {
#endif
        int numprocs, my_fail, nfail, worst_err, inbuf[2], outbuf[2];

        scf_eigen_lib_flag = ELPA2;
        /* without GPUs the gpusolver2 (ELPA-GPU/COSMA) cluster path is
           demoted to the ELPA2 path as well */
        gpusolver2_flag = 0;
        gpusolver3_flag = 0;

        MPI_Comm_size(mpi_comm_level1,&numprocs);
#if OPENMX_GPU_HIP
        my_fail = hip_ok ? 0 : 1;
        MPI_Allreduce(&my_fail, &nfail, 1, MPI_INT, MPI_SUM, mpi_comm_level1);
#else
        my_fail = (cuda_ok) ? 0 : 1;
        MPI_Allreduce(&my_fail, &nfail, 1, MPI_INT, MPI_SUM, mpi_comm_level1);

        /* report the failure of the rank with the most advanced reason,
           together with its own CUDA error code */
#endif
        inbuf[0] = fail_reason;
        inbuf[1] = myid0;
        MPI_Allreduce(inbuf, outbuf, 1, MPI_2INT, MPI_MAXLOC, mpi_comm_level1);
        worst_err = fail_err;
        MPI_Bcast(&worst_err, 1, MPI_INT, outbuf[1], mpi_comm_level1);

        if (myid0==Host_ID && 0<level_stdout) {
            printf("<DFT> GPUSOLVER requested, but GPU initialization failed on %d of %d MPI ranks; using ELPA2.\n",
                   nfail,numprocs);
#if OPENMX_GPU_HIP
            if (outbuf[0]==1) {
                printf("<DFT>   hipGetDeviceCount failed: %s (error %d).\n",
                       hipGetErrorString((hipError_t)worst_err),worst_err);
            }
            else if (outbuf[0]==2) {
                printf("<DFT>   hipGetDeviceCount reported 0 devices; check ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES.\n");
            }
            else if (outbuf[0]==3) {
                printf("<DFT>   omp_get_num_devices reported 0 target devices; check the OpenMP offload runtime and GPU visibility settings.\n");
            }
            else if (outbuf[0]==4) {
                printf("<DFT>   hipSetDevice failed: %s (error %d).\n",
                       hipGetErrorString((hipError_t)worst_err),worst_err);
            }
            else if (outbuf[0]==5) {
                printf("<DFT>   some ranks could not initialize their GPU (device memory exhausted by the node's HIP/OpenMP contexts, or OPENMX_GPU=0); reduce the MPI ranks per GPU or raise scf.Gpu.Num.\n");
#else
            switch (outbuf[0]) {
            case 1:
                printf("<DFT>   cudaGetDeviceCount failed: %s (error %d).\n",
                       cudaGetErrorString((cudaError_t)worst_err),worst_err);
                printf("<DFT>   nvidia-smi may still work in this state; check /dev/nvidia* and the CUDA driver stack, or restart the node/container.\n");
                break;
            case 2:
                printf("<DFT>   cudaGetDeviceCount reported 0 devices; check CUDA_VISIBLE_DEVICES and the GPUs assigned to this job.\n");
                break;
            case 3:
                printf("<DFT>   the OpenACC runtime reports no NVIDIA device (acc_get_num_devices=0); check ACC_DEVICE_TYPE and the NVHPC runtime installation.\n");
                break;
            case 4:
                printf("<DFT>   cudaSetDevice failed: %s (error %d).\n",
                       cudaGetErrorString((cudaError_t)worst_err),worst_err);
                break;
            case 5:
                printf("<DFT>   some ranks could not initialize their GPU (device memory exhausted by the node's CUDA contexts, or OPENMX_GPU=0); reduce the MPI ranks per GPU or raise scf.Gpu.Num.\n");
                break;
#endif /* OPENMX_GPU_HIP */
            }
            fflush(stdout);
        }
    }
}

#if OPENMX_GPU_HIP
extern int openmx_gpu_eigensolver_use_hipsolver(void);
#endif
static int DFT_GPU_EigensolverActive(void)
{
    if (scf_eigen_lib_flag!=GPUSOLVER) return 0;
    if (Solver==5 || Solver==8 || Solver==11) return 1;
    return (DFT_GPU_DenseSwitchNum()<=DFT_GPU_BasisCount());
}

static int DFT_GPU_BasisCount(void)
{
    int i,wan,basis_count;

    basis_count = 0;
    for (i=1; i<=atomnum; i++) {
        wan = WhatSpecies[i];
        basis_count += Spe_Total_CNO[wan];
    }

    if (SpinP_switch==3) basis_count *= 2;

    return basis_count;
}

/* The solver buffers and MPI partitions belong to one DFT call.  Only the
   active solver populates its fields.  Keep dimensions through postprocessing
   and release the buffers before changing solver (LNO, XANES). */
typedef struct {
  int n, n2, size_H1, TNum_LNOs;
  int *My_NZeros, *SP_NZeros, *SP_Atoms, *is2, *ie2, *MP, *order_GA;
  double *CDM1, *EDM1, *PDM1, *Work1;
  double *H1, *S1;
  double **ko_col, *ko_noncol, *ko, *koS;

  /* Spin and k-point partitions */
  int myworld1, myworld2, Num_Comm_World1, Num_Comm_World2;
  MPI_Comm *MPI_CommWD1, *MPI_CommWD2;
  int *Comm_World_StartID1, *Comm_World_StartID2;
  int *NPROCS_ID1, *Comm_World1, *NPROCS_WD1;
  int *NPROCS_ID2, *Comm_World2, *NPROCS_WD2;
  int T_knum, band_capacity;
  int ***k_op, *T_k_op, **T_k_ID;
  double *T_KGrids1, *T_KGrids2, *T_KGrids3;
  double ***EIGEN_Band;

  /* Distributed matrices and eigenvectors */
  double *Ss_Re, *Cs_Re, *Hs_Re, **Ss_LNO_Re;
  double *rHs11_Re, *rHs12_Re, *rHs22_Re, *iHs11_Re, *iHs12_Re, *iHs22_Re;
  double **EVec1_Re;
  dcomplex *EVec1_NonCol, **EVec1_Cx;
  dcomplex *Hs11_Cx, *Hs22_Cx, *Hs12_Cx;
  dcomplex *Hs2_Cx, *Ss2_Cx, *Cs2_Cx;
  dcomplex *Hs_Cx, *Ss_Cx, *Cs_Cx;

  /* Noncollinear transport */
  dcomplex **S_Band;
} DFTSolverWorkspace;

static int DFT_SetHamiltonianSelectedRank(const DFTSolverWorkspace *ws, int myid0)
{
    if (scf_eigen_lib_flag != GPUSOLVER) {
        return 1;
    }

    if (Solver == 2 || Solver == 12) {
        if (SpinP_switch == 1 &&
            ws->Comm_World_StartID1 != NULL &&
            0 < ws->Num_Comm_World1 &&
            0 <= ws->myworld1 &&
            ws->myworld1 < ws->Num_Comm_World1) {
            return (myid0 == ws->Comm_World_StartID1[ws->myworld1]);
        }

        return (myid0 == Host_ID);
    }

    if (Solver == 3) {
        if (ws->Comm_World_StartID1 != NULL &&
            ws->Comm_World_StartID2 != NULL &&
            0 < ws->Num_Comm_World1 &&
            0 < ws->Num_Comm_World2 &&
            0 <= ws->myworld1 &&
            ws->myworld1 < ws->Num_Comm_World1 &&
            0 <= ws->myworld2 &&
            ws->myworld2 < ws->Num_Comm_World2) {
            int root_rank;

            if (SpinP_switch != 1 && ws->myworld1 != 0) {
                return 0;
            }

            root_rank = ws->Comm_World_StartID1[ws->myworld1] + ws->Comm_World_StartID2[ws->myworld2];
            return (myid0 == root_rank);
        }

        return (myid0 == Host_ID);
    }

    return 1;
}

#if OPENMX_GPU_HIP
static void DFT_ConfigureSetHamiltonianOpenMP(const DFTSolverWorkspace *ws, int myid0)
{
    Set_Hamiltonian_Set_OpenMP_Rank_Selected(DFT_SetHamiltonianSelectedRank(ws, myid0));
}

static void DFT_PrepareGpuSolverHSPackedCache_Hip(OpenMXHamiltonianCache *cache, int SCF_iter, const OpenMXElectronicViews *electronic)
{
    /* The packed H/S cache feeds the dense-GPU band paths AND the collinear
       cluster solver (Cluster_DFT_Col consumes it whenever it is ready; a
       gamma-point-only band input is rerouted to Solver==2 by Input_std, so
       it lands there too).  Only the BAND consumers are demoted on an
       oversubscribed GPU (their switch number is forced unreachable), so only
       Solver==3 may skip the build then - that also avoids the large
       MPI_Gatherv that trips UCX's shared-memory assertion in that regime.
       For Solver==2 the cache must always be built: without it the cluster
       path takes a rarely exercised fallback that produced wrong total
       energies for large systems (5_5_13COb2, GFRAG in -runtestL) at
       24 ranks per GPU. */
    if (scf_eigen_lib_flag == GPUSOLVER &&
        (Solver == 2 ||
         (Solver == 3 && !openmx_band_gpu_dense_oversubscribed()))) {
        /* Atom order and overlap are invariant during an uncontracted SCF
           cycle.  Rebuild them at SCF 1 (and whenever contracted orbitals may
           change), then refresh only the Hamiltonian on later iterations. */
        const int refresh_static = (SCF_iter <= 1 || Cnt_switch == 1);
#else
static int DFT_SetHamiltonianOpenACCWorkSelectedRank(const DFTSolverWorkspace *ws, int myid0)
{

    if (scf_eigen_lib_flag != GPUSOLVER) {
        return 0;
    }

    if (Solver != 2 && Solver != 3 && Solver != 12) {
        return 0;
    }

    /* Set_Hamiltonian is atom-distributed rather than k-distributed.  On a
       large-memory GPU, allowing every rank with a local H segment to enter
       the per-device memory scheduler removes the CPU critical path. */
    if (!openmx_env_flag_at(OPENMX_ENV_SETHAM_GPU_KOWNER_ONLY, 0)) {
        return 1;
    }

    /* Compatibility/debug mode: retain the former k-owner-only policy. */
    if (Solver == 2 || Solver == 12) {
        return (myid0 == Host_ID);
    }

    if (Solver == 3) {
        if (ws->Comm_World_StartID1 != NULL && ws->Comm_World_StartID2 != NULL &&
            0 < ws->Num_Comm_World1 && 0 < ws->Num_Comm_World2 &&
            0 <= ws->myworld1 && ws->myworld1 < ws->Num_Comm_World1 &&
            0 <= ws->myworld2 && ws->myworld2 < ws->Num_Comm_World2) {
            int root_rank;

            /* Set_Hamiltonian constructs every spin component in one call.
               Select only one spin world's k roots so its GPU-user count is
               bounded by the number of distinct k-point owner processes. */
            if (ws->myworld1 != 0) {
                return 0;
            }
            root_rank = ws->Comm_World_StartID1[0] + ws->Comm_World_StartID2[ws->myworld2];
            return (myid0 == root_rank);
        }
        return (myid0 == Host_ID);
    }

    return 0;
}

static void DFT_ConfigureSetHamiltonianOpenACC(const DFTSolverWorkspace *ws, int myid0)
{
    Set_Hamiltonian_Set_OpenACC_Rank_Selected(DFT_SetHamiltonianSelectedRank(ws, myid0));
    Set_Hamiltonian_Set_OpenACC_Work_Rank_Selected(DFT_SetHamiltonianOpenACCWorkSelectedRank(ws, myid0));
}

static void DFT_PrepareGpuSolverHSPackedCache_Cuda(OpenMXHamiltonianCache *cache, const OpenMXElectronicViews *electronic)
{
    if (scf_eigen_lib_flag == GPUSOLVER && (Solver == 2 || Solver == 3)) {
#endif /* OPENMX_GPU_HIP */
        const OpenMXHamiltonianPacking input = {
            .atom_count = atomnum, .local_atom_count = Matomnum, .spin_mode = SpinP_switch,
            .local_to_global = M2G, .species = WhatSpecies, .orbitals = Spe_Total_CNO,
            .neighbor_count = FNAN, .neighbors = natn,
#if OPENMX_GPU_HIP
            .selected = Set_Hamiltonian_OpenMP_Rank_Is_Selected(), .use_contracted = Cnt_switch == 1,
            .reuse_static = 1, .refresh_static = refresh_static
        };
        const int rebuilt = Set_Hamiltonian_Build_GpuSolver_HS_Cache(cache, mpi_comm_level1, &input, electronic);
        if (openmx_env_flag_at(OPENMX_ENV_BAND_CACHE_TRACE, 0) &&
            Set_Hamiltonian_GpuSolver_Packed_CacheReady(cache)) {
            int rank;
            MPI_Comm_rank(mpi_comm_level1, &rank);
            if (rank == Host_ID) {
                printf("<DFT> packed HS cache: overlap/order %s, Hamiltonian refreshed\n",
                       rebuilt ? "rebuilt" : "reused");
                fflush(stdout);
            }
        }
#else
            .selected = Set_Hamiltonian_OpenACC_Rank_Is_Selected(), .use_contracted = Cnt_switch == 1,
            .reuse_static = 0, .refresh_static = 1
        };
        Set_Hamiltonian_Build_GpuSolver_HS_Cache(cache, mpi_comm_level1, &input, electronic);
#endif
    }
    else {
        Set_Hamiltonian_Invalidate_GpuSolver_HS_Cache(cache);
    }
}

typedef struct {
  const OpenMXAtomicViews *atomic;
  int rank, contracted, spin_mode;
  OpenMXOpticalPacking packing;
  const DFTSolverWorkspace *workspace;
  const OpenMXElectronicViews *electronic;
  const OpenMXLocalBasisViews *local_basis;
  const OpenMXIoOptical *settings;
} DFTOpticalInput;

static int Calc_optical_conductivities_dielectric_functions(
    OpenMXSolverInvocation *owner, void *data, double *elapsed);

static void Output_Energies_Forces(const OpenMXThermodynamicEnergies *thermo, const OpenMXBandEnergies *energies, const OpenMXEnergyComponents *components, FILE *fp);
static void Read_SCF_keywords(OpenMXScfControl *control,OpenMXMixingSettings *mix);

static void Allocate_Free_Cluster_Col(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag, const OpenMXElectronicViews *electronic);
static void Allocate_Free_Cluster_NonCol(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag, const OpenMXElectronicViews *electronic);
static void Allocate_Free_Cluster_Col_LNO(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag, const OpenMXElectronicViews *electronic);
static void Allocate_Free_Band_Col(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag, const OpenMXElectronicViews *electronic);
static OpenMXSpinSpiralOverlap *Allocate_Free_Band_NonCol(DFTSolverWorkspace *ws, int todo_flag, OpenMXCoreContext *core,
                                                       const OpenMXElectronicViews *electronic);
static void Allocate_Free_NEGF_NonCol(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag);
static OpenMXDFTGrid *Prepare_GridData(OpenMXCoreContext *core,const OpenMXMixingHistory *history);

/* FFT selector 3 is reserved for the atomic density. The third spin
   channel is the complex off-diagonal density (selector 4). */
static double Transform_Mixing_Density(OpenMXMemoryLog *memory_log, const OpenMXReciprocalHistory *density,int slot,int use_2d)
{
  double elapsed=0.0;
  for (size_t spin=0;spin<density->real.spins;++spin) {
    int component=spin==2 ? 4 : 1+(int)spin;
    double *real=openmx_mix_row(&density->real,slot,spin);
    double *imag=openmx_mix_row(&density->imag,slot,spin);
    elapsed+=use_2d ? FFT2D_Density(component,real,imag) : FFT_Density(memory_log, component,real,imag);
  }
  return elapsed;
}

double DFT(int MD_iter, int Cnt_Now, OpenMXCoreContext *core, OpenMXTimings *timings)
{
  const OpenMXNCInput *nc_input=openmx_core_nc_input(core);
  OpenMXNCStage *nc=nc_input->stage;
  int skip_postprocessing=0;
  OpenMXMemoryLog *memory_log = openmx_core_memory_log(core);
  DFTSolverWorkspace storage = {0};
  DFTSolverWorkspace *const ws = &storage;
  OpenMXCWFObservables *cwf_values=NULL;
  OpenMXChemicalPotentials *chemical=NULL;
  char chemical_error[256];
  if(!openmx_core_chemical_potentials(core,&chemical,chemical_error,sizeof(chemical_error))) {
    fprintf(stderr,"OpenMX chemical potentials: %s\n",chemical_error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }

  OpenMXThermodynamicEnergies *thermo=NULL;
  char thermodynamic_error[256];
  if(!openmx_core_thermodynamic_energies(core,&thermo,thermodynamic_error,sizeof(thermodynamic_error))) {
    fprintf(stderr,"OpenMX thermodynamic energies: %s\n",thermodynamic_error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }

  OpenMXBandEnergies *energies=NULL;
  char band_energy_error[256];
  if(!openmx_core_band_energies(core,&energies,band_energy_error,sizeof(band_energy_error))) {
    fprintf(stderr,"OpenMX band energies: %s\n",band_energy_error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }

  OpenMXEnergyComponents *components=NULL;
  char component_error[256];
  if(!openmx_core_energy_components(core,&components,component_error,sizeof(component_error))) {
    fprintf(stderr,"OpenMX energy components: %s\n",component_error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }

  const OpenMXCorePoleView poles=openmx_core_poles_view(core);
  const OpenMXNativeSolverStates solver_states=OpenMX_Native_Resources_Bind(core);
  OpenMXHamiltonianCache *hamiltonian_cache = Set_Hamiltonian_Cache_Bind_Resources(core);
  OpenMXOrbitalGpuState *orbital_state = Set_Orbitals_Grid_GPU_Bind_Resources(core);
  OpenMXHamiltonianGpuState *hamiltonian_state = Set_Hamiltonian_GPU_Bind_Resources(core);
  OpenMXDensityGpuState *density_state = Set_Density_Grid_GPU_Bind_Resources(core);
  OpenMXMixingHState *mixing_h=Mixing_H_Bind_Resources(core);
  OpenMXMixingRhokState *mixing_rhok=Mixing_Rhok_Bind_Resources(core);
  OpenMXMixingDMState *mixing_dm=Mixing_DM_Bind_Resources(core);
  OpenMXMixingVState *mixing_v=Mixing_V_Bind_Resources(core);
  OpenMXExactExchangeState *exact_exchange=Exact_Exchange_Bind_Resources(core);
  const int exx_local=Exact_Exchange_Enabled(exact_exchange) && Exact_Exchange_Local_Solver(Solver);
  /* the collinear cluster and band solvers add the exchange matrix of a
     hybrid functional to their Hamiltonians and collect the density matrices */
  Cluster_DFT_Col_ExactExchange(solver_states.cluster_col, Exact_Exchange_Enabled(exact_exchange) ? exact_exchange : NULL);
  Band_DFT_Col_ExactExchange(solver_states.band_col, Exact_Exchange_Enabled(exact_exchange) ? exact_exchange : NULL);
  OpenMXMixingHistory *mixing_history=NULL;
  char mixing_history_error[256];
  if(!openmx_core_mixing_history(core,&mixing_history,mixing_history_error,sizeof(mixing_history_error))) {
    fprintf(stderr,"OpenMX mixing history: %s\n",mixing_history_error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }
  OpenMXScfControl *scf_control=openmx_core_scf_control(core);
  OpenMXAdaptiveScf *adaptive=openmx_core_adaptive_scf(core);
  const OpenMXIoOptical *optical = openmx_core_optical_settings(core);
  OpenMXMixingSettings *mix=&mixing_history->settings;
  const OpenMXDensityCacheHooks density_cache_hooks=OpenMX_ClusterNonCol_DensityHooks(solver_states.cluster_noncol);

  const OpenMXLocalBasisViews local_basis_storage=OpenMX_LocalBasis(core,mpi_comm_level1);
  const OpenMXLocalBasisViews *local_basis=&local_basis_storage;
  double orbital_norm=1.0e5;

  const OpenMXElectronicViews electronic_storage=OpenMX_ElectronicMatrices(core,mpi_comm_level1);
  const OpenMXElectronicViews *electronic=&electronic_storage;
  double *****CntH=electronic->CntH;
  double *****CntOLP=electronic->CntOLP;
  double ******DM=electronic->DM;
  double ******DS_NL=electronic->DS_NL;
  double *****EDM=electronic->EDM;
  double *****H=electronic->H;
  double *****H0=electronic->H0;
  double *****HCH=electronic->HCH;
  double *****HNL=electronic->HNL;
  double *****OLP=electronic->OLP;
  double *****iCntHNL=electronic->iCntHNL;
  double ******iDM=electronic->iDM;
  double *****iHNL=electronic->iHNL;

  const OpenMXVnaMatrixViews matrices=OpenMX_VnaMatrices(core,mpi_comm_level1);
  const OpenMXVnaMatrixViews *vna=&matrices;
  const OpenMXReciprocalViews radial_views=OpenMX_ReciprocalTables(core);
  const OpenMXReciprocalViews *reciprocal=&radial_views;
  const OpenMXAtomicViews atomic_views=OpenMX_AtomicTables(core);
  const OpenMXAtomicViews *atomic=&atomic_views;
  double ECE[20],Eele0[2],Eele1[2];
  double pUele,ChemP_e0[2],dUele=1.0;
  double Norm1,Norm2,Norm3,Norm4,Norm5;
  double TotalE;
  double S_coordinate[3];
  double tmp,tmp0;
  int Cnt_kind=0, optical_contracted=0, Calc_CntOrbital_ON,spin,spinmax,m;
  int SCF_iter,SCF_iter_shift,SCF_MAX;
  OpenMXScfPrecision scf_precision = {0};
  int exx_inner_start = 0;  /* SCF_iter at which the present inner SCF of a hybrid functional began */
  double exx_criterion = 0.0; /* the criterion of the present inner SCF of a hybrid functional */
  int exx_loose = 0;        /* the step stops only on exx_criterion, which is larger than scf.criterion */
  int exx_outputs = 0;      /* K(R) of a hybrid functional is prepared for the band dispersion and the DOS */
  int i,j,k,fft_charge_flag,M1N;
  int orbitalOpt_iter,LSCF_iter,OrbOpt_end;
  int wanA,ETemp_controller;
  double time0,etime;
  double step[OPENMX_TIME_OUTPUT] = {0};
  double x,y,z;
  int po3,po,TRAN_Poisson_flag2;
  int  SucceedReadingDMfile,My_SucceedReadingDMfile;
  char file_DFTSCF[YOUSO10] = ".DFTSCF";
  char file_OrbOpt[YOUSO10] = ".OrbOpt";
  char operate[200];
  char *s_vec[20];
  double TStime,TEtime;
  FILE *fp_DFTSCF;
  FILE *fp_OrbOpt;

  int numprocs0,myid0;
  int numprocs1,myid1;

  dtime(&TStime);

  /* MPI */

  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);

  if (myid0==Host_ID && monitoring_memory_usage==1){
    Get_VSZ2(MD_iter);
  }

  /************************************************************
                       allocation of arrays
  *************************************************************/

  OpenMXSpinSpiralOverlap *spiral=NULL;
  if      (Solver==2 && SpinP_switch<=1)  Allocate_Free_Cluster_Col(memory_log, ws, 1, electronic);
  else if (Solver==2 && SpinP_switch==3)  Allocate_Free_Cluster_NonCol(memory_log, ws, 1, electronic);
  else if (Solver==3 && SpinP_switch<=1)  Allocate_Free_Band_Col(memory_log, ws, 1, electronic);
  else if (Solver==3 && SpinP_switch==3)  spiral=Allocate_Free_Band_NonCol(ws, 1, core, electronic);
  else if (Solver==4 && SpinP_switch==3)  Allocate_Free_NEGF_NonCol(memory_log, ws, 1);
  else if (Solver==12 && SpinP_switch<=1) Allocate_Free_Cluster_Col_LNO(memory_log, ws, 1, electronic);

  DFT_GPU_DeviceInit(DFT_GPU_BasisCount());
#if OPENMX_GPU_HIP
  DFT_ConfigureSetHamiltonianOpenMP(ws, myid0);
#else
  DFT_ConfigureSetHamiltonianOpenACC(ws, myid0);
#endif

  OpenMXDFTGrid *grid=Prepare_GridData(core,mixing_history);
  if (Cnt_switch==1) Begin_Orbital_Optimization(core,atomic);

  /****************************************************
    print some informations to the standard output
    and initialize times
  ****************************************************/

  if (Cnt_switch==1 && Cnt_Now==1 && MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
    printf("\n*******************************************************\n");      fflush(stdout);
    printf("             Orbital optimization                      \n");        fflush(stdout);
    printf("             SCF calculation at MD =%2d                \n",MD_iter);fflush(stdout);
    printf("*******************************************************\n\n");      fflush(stdout);
  }
  else if (MYID_MPI_COMM_WORLD==Host_ID  && 0<level_stdout){
    printf("\n*******************************************************\n");      fflush(stdout);
    printf("             SCF calculation at MD =%2d                \n",MD_iter);fflush(stdout);
    printf("*******************************************************\n\n");      fflush(stdout);
  }

  fnjoint(filepath,filename,file_DFTSCF);
  fnjoint(filepath,filename,file_OrbOpt);

  /* initialize */

  for (i=0; i<20; i++) ECE[i] = 0.0;

  fft_charge_flag = 0;
  TRAN_Poisson_flag2 = 0;

  /****************************************************
         Calculations of overlap and Hamiltonian
         matrices for DFTSCF
  ****************************************************/

  if (MYID_MPI_COMM_WORLD==Host_ID  && 0<level_stdout){
#if OPENMX_GPU_HIP
    printf("<MD=%2d>  Calculation of the overlap matrix\n",MD_iter);
    fflush(stdout);
  }

  step[OPENMX_TIME_OLP_KIN] = Set_OLP_Kin(memory_log, &atomic->real_harmonics,reciprocal, OLP,H0, electronic);

  int nonlocal_used_gpu = 0;
  step[OPENMX_TIME_NONLOCAL] = OpenMX_SetNonlocalWithStatus(memory_log, atomic, reciprocal, HNL,DS_NL, electronic, &nonlocal_used_gpu);
  {
    const char *gpu_label = DFT_GPU_StageLabel(nonlocal_used_gpu);
    if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
      printf("<MD=%2d>  Calculation of the nonlocal matrix%s\n",MD_iter,gpu_label);
      fflush(stdout);
    }
  }
#else
    printf("<MD=%2d>  Calculation of the overlap matrix%s\n",MD_iter,
           DFT_SetOLPKinUseGPU() ? " (GPU-accelerated)" : "");
    fflush(stdout);
  }

  step[OPENMX_TIME_OLP_KIN] = Set_OLP_Kin(memory_log, &atomic->real_harmonics,reciprocal, OLP,H0, electronic);

  if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
    printf("<MD=%2d>  Calculation of the nonlocal matrix%s\n",MD_iter,
           (scf_eigen_lib_flag==GPUSOLVER) ? " (GPU-accelerated)" : "");
    fflush(stdout);
  }

  step[OPENMX_TIME_NONLOCAL] = Set_Nonlocal(memory_log, atomic, reciprocal, HNL,DS_NL, electronic);
#endif /* OPENMX_GPU_HIP */

  if (core_hole_state_flag==1){
    if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
      printf("<MD=%2d>  Calculation of the core hole matrix\n",MD_iter);fflush(stdout);
    }
    step[OPENMX_TIME_NONLOCAL] += Set_CoreHoleMatrix(HCH, electronic);
  }

  if (ProExpn_VNA==1){
    const OpenMXGaussRuleData radial=OpenMX_RadialQuadrature(core,GL_Mesh,mpi_comm_level1);
#if OPENMX_GPU_HIP
    int vna_gpu_used = 0;
    step[OPENMX_TIME_VNA] = Set_ProExpn_VNA_WithStatus(memory_log, &atomic->real_harmonics,&radial,vna,reciprocal, &vna_gpu_used);
    {
      const char *gpu_label = DFT_GPU_StageLabel(vna_gpu_used);
      if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
        printf("<MD=%2d>  Calculation of the VNA projector matrix%s\n",MD_iter,gpu_label);
        fflush(stdout);
      }
    }
    {
      extern void openmx_gpu_zheevd_selftest(const char *label);

      if (openmx_env_flag_at(OPENMX_ENV_ZHEEVD_SELFTEST, 0) && MYID_MPI_COMM_WORLD == 0 && MD_iter == 1) {
        openmx_gpu_zheevd_selftest("post_HVNA");
      }
    }
#else
    if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
      printf("<MD=%2d>  Calculation of the VNA projector matrix%s\n",MD_iter,
             DFT_SetProExpnVNAUseGPU() ? " (GPU-accelerated)" : "");
      fflush(stdout);
    }
    step[OPENMX_TIME_VNA] = Set_ProExpn_VNA(memory_log, &atomic->real_harmonics,&radial,vna,reciprocal);
#endif
  }

  /* exact exchange of a hybrid functional: the quantities that the
     structure fixes (docs/EXX_IMPLEMENTATION_GUIDE.md, section 6.2).
     The SCF below starts with the semilocal functional. */
  if (Exact_Exchange_Enabled(exact_exchange)){
    const OpenMXExactExchangeLocalTopology local={Matomnum,M2G,FNAN,natn,ncn,atv_ijk,electronic};
    Exact_Exchange_Prepare(exact_exchange, atomic, Solver==3, exx_local ? &local : NULL,
                           mpi_comm_level1, level_stdout, file_DFTSCF);
  }

  /* SCF loop */

  if (Cnt_switch==1 && Cnt_Now==1){
    SCF_MAX = orbitalOpt_SCF*(orbitalOpt_MD+1)-1;
    orbital_norm = 1.0e+5;
  }
  else{
    SCF_MAX = scf_control->max_iterations;
  }

  orbitalOpt_iter = 1;
  OrbOpt_end = 0;
  SCF_iter = 0;
  LSCF_iter = 0;
  ETemp_controller = 0;
  SCF_iter_shift = 0;
  mixing_history->norm[0] = 100.0;

  mixing_history->consecutive = -1;
  po = 0;
  pUele  = 100.0;
  Norm1 = 100.0;
  Norm2 = 100.0;
  Norm3 = 100.0;
  Norm4 = 100.0;

  /*****************************************************
              read contraction coefficients
  *****************************************************/

  if ( Cnt_switch==1 && MD_iter!=1 ) File_CntCoes("read", local_basis);

  openmx_fp32_begin_scf();
  const OpenMXScfExperiment *experiment=&adaptive->experiment;
  const int trace=experiment->trace;
  const int profile_scf=experiment->profile;
  const int measure_scf=trace || profile_scf;
  long long product_totals[OPENMX_SCF_REFINE_COUNTS]={0};
  OpenMXScfTrend trend={0};
  const OpenMXNCGrid nc_grid={
    mpi_comm_level1,nc_input,
    {nc ? nc->plan.generation : 0,myid0,numprocs0,{Ngrid1,Ngrid2,Ngrid3},
     My_NumGridB_AB,atomnum,SpeciesNum,tv,Grid_Origin,WhatSpecies,nc_input->positions,
     nc_input->names,nc_input->basis,nc_input->potentials,nc_input->data_path},
    Density_Grid_B,ADensity_Grid_B,filepath,filename
  };
  if (experiment->nc_trace && myid0==Host_ID && SpinP_switch==3) {
    for (int i=1;i<=atomnum;i++) {
      const double m=nc_input->up[i]-nc_input->down[i];
      const double theta=nc_input->theta[i],phi=nc_input->phi[i];
      printf("<nc_initial> atom=%d x=%.17g y=%.17g z=%.17g\n",i,
             m*sin(theta)*cos(phi),m*sin(theta)*sin(phi),m*cos(theta));
    }
  }
  int predicted_start=0;
  const int horizon=experiment->horizon && (Solver==2 || Solver==3) && !Cnt_switch &&
      !GB_switch && !xanes_calc && !Exact_Exchange_Enabled(exact_exchange) ? experiment->horizon : 0;
  const int domain_ok=openmx_scf_scope_permits(&experiment->screening,SpinP_switch);
  if (myid0==Host_ID && experiment->screening.scope && 2<=level_stdout)
    printf("<scf_scope> domain=%d allowed=%d spin=%d model=%.17g\n",
           experiment->screening.scope,domain_ok,SpinP_switch,experiment->screening.electrons);
  const int can_adapt=domain_ok && (adaptive->requested || trace) && Solver==3 && !Cnt_switch && !GB_switch &&
                      !xanes_calc && !Exact_Exchange_Enabled(exact_exchange);
  const int confirm_residual=experiment->confirm_residual && can_adapt && !SpinP_switch &&
      !Hub_U_switch && mix->method==OPENMX_SCF_MIX_DIIS_K && !experiment->non_fermi;
  adaptive->mixing_only=1;
  if (can_adapt && adaptive->requested && adaptive->requested!=OPENMX_ADAPTIVE_MIXING &&
      (mix->method==OPENMX_SCF_MIX_DIIS_K || mix->method==OPENMX_SCF_MIX_DIIS_V) &&
      SpinP_switch<=1 && !Hub_U_switch && openmx_fp32_requested()) {
    /* Device admission precedes the collective configuration of the band
       solver. A fixed refinement count takes precedence over scf.Adaptive. */
    adaptive->kernel=openmx_scf_cell_kernel(&tv[1][1],&tv[2][1],&tv[3][1]);
    adaptive->mixing_only=!DFT_GPU_EigensolverActive() || !(adaptive->kernel>0);
    MPI_Allreduce(MPI_IN_PLACE,&adaptive->mixing_only,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    if (!adaptive->mixing_only) {
      adaptive->mixing_only=!Band_DFT_Col_AdaptiveAvailable(solver_states.band_col,DFT_GPU_BasisCount());
      MPI_Allreduce(MPI_IN_PLACE,&adaptive->mixing_only,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    }
  }
  openmx_scf_adaptive_begin(adaptive,mix->method,can_adapt,scf_control->criterion);
  OpenMXNCProjection projection={0};
  OpenMXNCBandTrial *nc_trial=&adaptive->nc_trial;
  memset(nc_trial,0,sizeof *nc_trial);
  if (experiment->nc_projected) {
    int eligible=OPENMX_GPU_CUDA && !nc_input->distributed && MD_iter==1 && Solver==3 && SpinP_switch==3 &&
       SO_switch==1 && !GB_switch && !Cnt_switch && !Constraint_NCS_switch &&
       !Hub_U_switch && !scf_stress_flag && Scf_RestartFromFile==-1 &&
       !openmx_fp32_requested() && !experiment->non_fermi && !adaptive->requested &&
       !mix->control_temperature && mix->method==OPENMX_SCF_MIX_DIIS_K &&
       mix->pulay_start>=3 && SCF_MAX>=6 && SCF_MAX<=360 && !Exact_Exchange_Enabled(exact_exchange);
    MPI_Allreduce(MPI_IN_PLACE,&eligible,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    if (eligible) {
      projection.grid=&nc_grid;
      projection.phase=OPENMX_NC_FIRST;
      projection.rank=myid0;
      projection.initial=*mixing_history;
      nc_trial->monitor=1;
    }
    else if (myid0==Host_ID) printf("<nc_prediction> gate=unsupported direct=1\n");
  }
#if OPENMX_GPU_CUDA
  /* Do not change the precision of the eigensolver, wavefunctions, or
     cached orbitals. These overrides apply to the two quadratures only. */
  OpenMXScfGridHistory grid_history={0};
  OpenMXGridStudy *grid_study=Set_Hamiltonian_GridStudy(hamiltonian_state);
  if (grid_study) memset(grid_study,0,sizeof *grid_study);
  int grid_mode=experiment->grid_policy;
  int study_grid=grid_mode || experiment->grid_replay || (trace && experiment->count_products);
  if (study_grid) {
    int ok=grid_study && Solver==3 && !Cnt_switch && !GB_switch && !xanes_calc &&
        !Exact_Exchange_Enabled(exact_exchange) && mix->method==OPENMX_SCF_MIX_DIIS_K &&
        !SpinP_switch && !Hub_U_switch && openmx_fp32_requested() && scf_eigen_lib_flag==GPUSOLVER &&
        !openmx_env_flag_at(OPENMX_ENV_GRID_FP32,0);
    MPI_Allreduce(MPI_IN_PLACE,&ok,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    if (!ok) study_grid=grid_mode=0;
  }
  int grid_observed=0;
#endif
  /* Only this path updates the thermal derivative and applies the
     charge-only correction at the same absolute SCF step. */
  if (experiment->autopath.mode || experiment->autopath.width || experiment->autopath.gain) {
    const OpenMXAutoPathOptions *p=&experiment->autopath;
    const char *reason=!domain_ok ? "requires a declared nonmagnetic bulk metal and model electron count" :
        Solver!=3 ? "requires periodic Band" :
        SpinP_switch!=0 && !(SpinP_switch==1 && !p->mode && p->width==OPENMX_WIDTH_NONE &&
            experiment->charge_screening && !experiment->screening.rule) ? "requires a nonmagnetic calculation" :
        mix->method!=OPENMX_SCF_MIX_DIIS_K ? "requires RMM-DIISK" :
        adaptive->requested!=OPENMX_ADAPTIVE_MIXING ? "requires scf.Adaptive mixing" :
        mix->pulay_interval!=1 ? "requires scf.Mixing.EveryPulay 1" :
        adaptive->mode!=OPENMX_ADAPTIVE_MIXING ? "adaptive mixing unavailable" : NULL;
    if (!reason) {
      adaptive->autopath.enabled=1;
      adaptive->autopath.mode=p->mode;
    }
    else if (experiment->screening.rule ||
             (experiment->charge_screening && p->width==OPENMX_WIDTH_NONE)) {
      /* A rejected screening-only request must never adjust a width. */
      adaptive->mode=OPENMX_ADAPTIVE_OFF;
    }
    if (myid0==Host_ID) {
      const char *names[]={"off","shadow","on"};
      if (reason) printf("<adaptive_scf> AutoPath %s disabled (%s)\n",names[p->mode],reason);
      else if (trace || 2<=level_stdout)
        printf("<adaptive_scf> AutoPath=%s S1=%.17g S2=%.17g single=%d width=%d gain=%.17g\n",
               names[p->mode],p->s1,p->s2,p->single,p->width,p->gain);
    }
  }
  if (adaptive->requested && myid0==Host_ID && 2<=level_stdout) {
    const char *modes[]={"off","diagnostic","mixing","oa","sequential"};
    printf("<adaptive_scf> requested=%s active=%s mixing_method=%d oa_eligible=%d\n",
           modes[adaptive->requested],modes[adaptive->mode],mix->method,openmx_scf_audits_oa(adaptive));
  }


  /****************************************************
            Start self consistent calculation
  ****************************************************/

  do {

    SCF_iter++;
    LSCF_iter++;
    if (nc_trial->monitor) {
      const int predict=projection.phase==OPENMX_NC_PREDICTING;
      memset(nc_trial,0,sizeof *nc_trial);
      nc_trial->step=SCF_iter;
      nc_trial->monitor=1;
      nc_trial->predict=predict;
      nc_trial->capture=experiment->nc_projected==2 && SCF_iter<=2;
    }

    const double decision_beta=Beta;
    const double decision_criterion=scf_control->criterion;
    double decision_norm=0;
    const double trace_start=measure_scf ? MPI_Wtime() : 0;
    double trace_solve=0, trace_check=0;
    const double mix_start=step[OPENMX_TIME_MIXING], diag_start=step[OPENMX_TIME_DIAGONALIZATION];
    double retry_time=0;
    const int original_shift=SCF_iter_shift;
    int retried=0;
    const int pending=scf_precision.step==SCF_iter;
    const int advanced=experiment->confirm==SCF_iter && SCF_iter<SCF_MAX &&
        OpenMX_ScfPrecisionReserve(&scf_precision,SCF_iter,mpi_comm_level1);
    const int precision_usage = OpenMX_ScfPrecisionBeginStep(&scf_precision, SCF_iter, SCF_MAX, mpi_comm_level1);
    if (adaptive->mode) {
      openmx_scf_adaptive_step(adaptive,SCF_iter,mix->method,scf_control->criterion,Beta);
      adaptive->autopath.iteration=LSCF_iter-SCF_iter_shift;
      adaptive->autopath.pulay_start=mix->pulay_start;
      adaptive->verbose=myid0==Host_ID && (trace || 2<=level_stdout);
    }
    else if (experiment->keep || measure_scf || experiment->verify_update || experiment->count_products ||
             experiment->warm_policy) {
      adaptive->step=SCF_iter;
      /* A traced solver outside the response model still has per-step
         refinement counts. It never enters openmx_scf_adaptive_step. */
      if (measure_scf || experiment->count_products) {
        memset(adaptive->refine_counts,0,sizeof adaptive->refine_counts);
        memset(adaptive->autopath.seconds,0,sizeof adaptive->autopath.seconds);
      }
    }
    if (precision_usage) adaptive->reference_from=SCF_iter;
#if OPENMX_GPU_CUDA
    if (study_grid) {
      memset(grid_study,0,sizeof *grid_study);
      grid_study->enabled=1;
      grid_study->mask=openmx_scf_grid_mask(&grid_history,grid_mode,SCF_iter);
      grid_study->replay=experiment->grid_replay && openmx_fp32_enabled();
    }
#endif
    if (experiment->keep && (experiment->trim_at ? experiment->trim_at==SCF_iter : precision_usage!=0))
      adaptive->trim_from=SCF_iter;
    if (trace && myid0==Host_ID)
      printf("<scf_trace> begin=%d limit=%d previous=%d usage=%d mixed=%d start=%d reason=%s "
             "rebuild=%d trim=%d beta=%.17g products=%d\n",SCF_iter,SCF_MAX,scf_precision.previous_usage,
             precision_usage,openmx_fp32_enabled(),scf_precision.step,
             predicted_start==SCF_iter ? "forecast" : pending ? "stop" : advanced ? "fixed" : scf_precision.step==SCF_iter ? "limit" : "none",
             !!(precision_usage&OPENMX_FP32_CACHED_ORBITALS),adaptive->trim_from,Beta,
             openmx_env_long_at(OPENMX_ENV_EIGEN_REFINE_PRODUCTS,7)==5 ? 5 : 7);
    if (precision_usage && myid0==Host_ID && 2<=level_stdout){
      printf("<DFT>  FP64 confirmation from SCF step %d\n", SCF_iter);
      fflush(stdout);
    }
    if (precision_usage & OPENMX_FP32_CACHED_ORBITALS){
      step[OPENMX_TIME_ORBITALS] += Set_Orbitals_Grid(hamiltonian_state, orbital_state, density_state, atomic, Cnt_kind, local_basis);
    }

#if OPENMX_GPU_HIP
    {
      extern void openmx_gpu_zheevd_selftest(const char *label);

      if (openmx_env_flag_at(OPENMX_ENV_ZHEEVD_SELFTEST, 0) && MYID_MPI_COMM_WORLD == 0 && MD_iter == 1 &&
          SCF_iter == 1) {
        openmx_gpu_zheevd_selftest("scf1_top");
#else
    /* A host-only run has no FP32 grid stage, including when an environment
       setting requests one. Its Pulay history must not be reset by it. */
    if (scf_eigen_lib_flag==GPUSOLVER){
      Grid_Precision_BeginStep(SCF_iter, SCF_MAX, sqrt(fabs(mixing_history->norm[0])), myid0, level_stdout);
      if (Grid_Precision_TakeHistoryReset()){
        const int usage = OpenMX_ScfPrecisionUsage(&scf_precision, mpi_comm_level1);
        const int shift = LSCF_iter - mix->pulay_start + 2;
        if ((usage & OPENMX_FP32_LOSSY_GRID) && 0<=shift && shift<LSCF_iter){
          SCF_iter_shift = shift;
          if (myid0==Host_ID && 2<=level_stdout){
            printf("<DFT>  mixing history restarted after FP32 grid integrals\n");
            fflush(stdout);
          }
        }
#endif
      }
    }

    /*****************************************************
                         print stdout
    *****************************************************/

    if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
      if (Cnt_switch==1 && Cnt_Now==1){
        printf("\n***************** Orbital optimization **************\n");fflush(stdout);
        printf("    MD=%2d  orbitalOpt_iter=%2d  G-SCF=%2d  L-SCF=%2d  \n",
               MD_iter,orbitalOpt_iter,SCF_iter,LSCF_iter);fflush(stdout);
      }
      else{
        printf("\n******************* MD=%2d  SCF=%2d *******************\n",
               MD_iter,SCF_iter);fflush(stdout);
      }
      fflush(stdout);
    }

    /*****************************************************
     setting of densities, potentials and KS Hamiltonian
    *****************************************************/
    /****************************************************
     if (SCF==1)
    ****************************************************/

    if (SCF_iter==1){

      if (MD_iter!=1) mixing_history->weight = mix->maximum_weight;

      if (Cnt_switch==0 || (Cnt_switch==1 && Cnt_Now==1)) Cnt_kind = 0;
      else if (Cnt_switch==1)                             Cnt_kind = 1;
      else                                                Cnt_kind = 0;

      step[OPENMX_TIME_ADEN] = Set_Aden_Grid(memory_log, atomic);

      if (Solver==4) {

        /*****************************************************
                          set grid for NEGF
	*****************************************************/

	TRAN_Set_Electrode_Grid(atomic, mpi_comm_level1,
                                &TRAN_Poisson_flag2,
				Grid_Origin, tv, Left_tv, Right_tv, gtv,
				Ngrid1, Ngrid2, Ngrid3);

	/* revised by Y. Xiao for Noncollinear NEGF calculations */
	if (SpinP_switch<2) {
	  TRAN_Allocate_Lead_Region(mpi_comm_level1);
	  TRAN_Allocate_Cregion(mpi_comm_level1, SpinP_switch,atomnum,WhatSpecies,atomic->species.contracted_orbitals);
	}
	else {
	  TRAN_Allocate_Lead_Region_NC(mpi_comm_level1);
	  TRAN_Allocate_Cregion_NC(mpi_comm_level1, SpinP_switch,atomnum,WhatSpecies,atomic->species.contracted_orbitals);
	} /* until here by Y. Xiao for Noncollinear NEGF calculations*/

        /*****************************************************
                         add density from Leads
        *****************************************************/

	TRAN_Add_Density_Lead(memory_log, mpi_comm_level1,
			      SpinP_switch, Ngrid1, Ngrid2, Ngrid3,
			      My_NumGridB_AB, Density_Grid_B);

	TRAN_Add_ADensity_Lead(mpi_comm_level1,
                               SpinP_switch, Ngrid1, Ngrid2, Ngrid3,
			       My_NumGridB_AB, ADensity_Grid_B);

      } /* end of if (Solver==4) */

      step[OPENMX_TIME_ORBITALS] += Set_Orbitals_Grid(hamiltonian_state, orbital_state, density_state, atomic, Cnt_kind, local_basis);

#if OPENMX_GPU_HIP
      {
        extern void openmx_gpu_zheevd_selftest(const char *label);

        if (openmx_env_flag_at(OPENMX_ENV_ZHEEVD_SELFTEST, 0) && MYID_MPI_COMM_WORLD == 0 && MD_iter == 1) {
          openmx_gpu_zheevd_selftest("post_grids");
        }
      }
#endif
      /* YTL-start */
      if (optical->enabled){
        step[OPENMX_TIME_ORBITALS] += Set_dOrbitals_Grid(atomic, Cnt_kind, local_basis);
        optical_contracted = Cnt_kind;
      }
      /* YTL-end */

      /******************************************************
                        read restart files
      ******************************************************/

      SucceedReadingDMfile = 0;
      if (Scf_RestartFromFile==1 && ((Cnt_switch==1 && Cnt_Now!=1) || Cnt_switch==0 ) ) {

        if (nc && nc->final) {
          const double start=MPI_Wtime();
          My_SucceedReadingDMfile=OpenMX_NC_Restore(&nc_grid,memory_log);
          etime=MPI_Wtime()-start;
          if (!My_SucceedReadingDMfile) {
            /* A fresh atomic density would silently turn this into a direct
               run. All ranks have voted against the staged handoff. */
            scf_convergence_flag=0;
            skip_postprocessing=1;
#if !OPENMX_GPU_HIP
            Grid_Precision_EndCycle();
            Set_Hamiltonian_OnTheFly_EndCycle(hamiltonian_state);
            Set_Density_Grid_GPU_EndCycle(density_state);
#endif
            goto release_scf_workspaces;
          }
        } else {
          My_SucceedReadingDMfile = RestartFileDFT("read",MD_iter,&energies->band,H,CntH,&etime, electronic,core);
        }

        /* Calling RestartFileDFT overwrites HNL.
        Thus, we call Set_Nonlocal again, since HNL depends on basis functions. */
        if (core_hole_state_flag==1) step[OPENMX_TIME_NONLOCAL] = Set_Nonlocal(memory_log, atomic, reciprocal, HNL,DS_NL, electronic);
        if (xmcd_calc==1) step[OPENMX_TIME_NONLOCAL] += Set_XMCD_penalty(0,pre_spin_moment,SCF_iter, electronic); // S. An

        step[OPENMX_TIME_RESTART] += etime;
        MPI_Barrier(mpi_comm_level1);
	MPI_Allreduce(&My_SucceedReadingDMfile, &SucceedReadingDMfile,
		      1, MPI_INT, MPI_PROD, mpi_comm_level1);

        if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
          if (nc && nc->plan.memory) {
            printf("<Restart>  Restored in-memory collinear density\n"); fflush(stdout);
          }
          else if (SucceedReadingDMfile==1){
            printf("<Restart>  Found restart files\n");          fflush(stdout);
	  }
          else{
            printf("<Restart>  Could not find restart files\n"); fflush(stdout);
	  }
	}

        /***********************************************************************
         If reading the restart files is terminated, the densities on grid are
         partially overwritten. So, Set_Aden_Grid() is called once more.
        ***********************************************************************/

        if (SucceedReadingDMfile==0){

          step[OPENMX_TIME_ADEN] += Set_Aden_Grid(memory_log, atomic);

          if (Solver==4) {
	    TRAN_Add_ADensity_Lead(mpi_comm_level1,
				   SpinP_switch, Ngrid1, Ngrid2, Ngrid3,
                                   My_NumGridB_AB, ADensity_Grid_B);
	  }
        }
      }

      if (xmcd_calc==1) step[OPENMX_TIME_NONLOCAL] += Set_XMCD_penalty(0,pre_spin_moment,SCF_iter, electronic); // S. An

      /*****************************************************
       FFT of the initial density for k-space charge mixing
      *****************************************************/

      if (experiment->nc_trace && SpinP_switch==3 && SCF_iter==1)
        OpenMX_NC_Trace_Slab(&nc_grid,0);

      if ( openmx_scf_mixes_density_grid(mix->method) && SCF_iter==1) {

        step[OPENMX_TIME_FFT] += Transform_Mixing_Density(memory_log, &grid->density,1,Solver==4 && TRAN_Poisson_flag2!=2);

      }

      if (SpinP_switch==3) diagonalize_nc_density(Density_Grid_B);

      /* In case the restart file is found */

      if (SucceedReadingDMfile && Cnt_switch==0) {

        if (core_hole_state_flag && Solver!=4 && ESM_switch==0){
	  step[OPENMX_TIME_POISSON] += Poisson(memory_log, 2,grid->potential_real,grid->potential_imag);
	}
        else if (core_hole_state_flag && Solver!=4 && ESM_switch!=0){
	  step[OPENMX_TIME_POISSON] += Poisson_ESM(memory_log, 2,grid->potential_real,grid->potential_imag); ESM_switch = 0;
	}
	else if (Solver!=4 && ESM_switch==0){
	  step[OPENMX_TIME_POISSON] += Poisson(memory_log, 1,grid->potential_real,grid->potential_imag);
	}
        else if (Solver!=4 && ESM_switch!=0){
	  step[OPENMX_TIME_POISSON] += Poisson_ESM(memory_log, 1,grid->potential_real,grid->potential_imag); /* added by Ohwaki */
	}
        else{
	  step[OPENMX_TIME_POISSON] += TRAN_Poisson(memory_log, grid->potential_real,grid->potential_imag,SCF_iter,TRAN_SCF_Iter_Band,SucceedReadingDMfile);
	}

	/*
	  Although the matrix of Hamiltonian is read from files, it would be better to
	  reconstruct the matrix using charge density read from files in order to avoid
	  abrupt change of NormRD at the second SCF step.
	  Also, if (Correct_Position_flag), then the reconstruction has to be done
	  regardless of the above reason.
	*/

        if (Correct_Position_flag || Use_of_Collinear_Restart==1 ||
              (SO_switch==0 && Hub_U_switch==0 && Constraint_NCS_switch==0
               && Zeeman_NCS_switch==0 && Zeeman_NCO_switch==0) /* non-spin-orbit coupling and non-LDA+U */
	    ){

          step[OPENMX_TIME_HAMILTONIAN] += Set_Hamiltonian(memory_log, hamiltonian_state, OpenMX_Grid_Workspace(core), mixing_v, atomic, vna, "nostdout",
                                    MD_iter,
                                    LSCF_iter-SCF_iter_shift,
                                    SCF_iter-SCF_iter_shift,
				    TRAN_Poisson_flag2,
                                    SucceedReadingDMfile,Cnt_kind,H0,HNL,DM[0],H, electronic, local_basis,
                                    Exact_Exchange_Semilocal_Alpha(exact_exchange),
                                    Exact_Exchange_Semilocal_Omega(exact_exchange));

	}

      } // end of if (Scf_RestartFromFile==1 && ((Cnt_switch==1 && Cnt_Now!=1) || Cnt_switch==0 ) )

      /* failure of reading restart files */
      else{

	if (Solver!=4 && ESM_switch==0){
	  step[OPENMX_TIME_POISSON] += Poisson(memory_log, 1,grid->potential_real,grid->potential_imag);
	}
        else if (Solver!=4 && ESM_switch!=0){
	  step[OPENMX_TIME_POISSON] += Poisson_ESM(memory_log, 1,grid->potential_real,grid->potential_imag); /* added by Ohwaki */
	}
	else if (Solver==4){
	  step[OPENMX_TIME_POISSON] += TRAN_Poisson(memory_log, grid->potential_real,grid->potential_imag,SCF_iter,TRAN_SCF_Iter_Band,SucceedReadingDMfile);
	}

#if OPENMX_GPU_HIP
	{
	  extern void openmx_gpu_zheevd_selftest(const char *label);

	  if (openmx_env_flag_at(OPENMX_ENV_ZHEEVD_SELFTEST, 0) && MYID_MPI_COMM_WORLD == 0 && MD_iter == 1 &&
	      SCF_iter == 1) {
	    openmx_gpu_zheevd_selftest("post_poisson1");
	  }
	}
#endif
	step[OPENMX_TIME_HAMILTONIAN] += Set_Hamiltonian(memory_log, hamiltonian_state, OpenMX_Grid_Workspace(core), mixing_v, atomic, vna, "nostdout",
                                  MD_iter,
                                  LSCF_iter-SCF_iter_shift,
                                  SCF_iter-SCF_iter_shift,
                                  TRAN_Poisson_flag2,
                                  SucceedReadingDMfile,Cnt_kind,H0,HNL,DM[0],H, electronic, local_basis,
                                  Exact_Exchange_Semilocal_Alpha(exact_exchange),
                                  Exact_Exchange_Semilocal_Omega(exact_exchange));
#if OPENMX_GPU_HIP
	{
	  extern void openmx_gpu_zheevd_selftest(const char *label);

	  if (openmx_env_flag_at(OPENMX_ENV_ZHEEVD_SELFTEST, 0) && MYID_MPI_COMM_WORLD == 0 && MD_iter == 1 &&
	      SCF_iter == 1) {
	    openmx_gpu_zheevd_selftest("post_setham1");
	  }
	}
#endif
      }

      if (Cnt_switch==1 && Cnt_Now==1){
        if (MD_iter==1) Initial_CntCoes2(memory_log, H,OLP, local_basis);

	Contract_Hamiltonian(H,CntH,OLP,CntOLP, local_basis);
        if (SO_switch==1) Contract_iHNL(iHNL,iCntHNL, local_basis);
      }

      /* switch a restart flag on for proceeding MD steps */
      if (MD_switch!=0 && Scf_RestartFromFile!=-1){
        Scf_RestartFromFile = 1;
        Use_of_Collinear_Restart = 0;
      }

      /* for the contracted diagonalization */

      if (Solver==12){
        if   (SucceedReadingDMfile==1){
	  if (SCF_iter==1) LNO("scf",SCF_iter,OLP[0],H,DM[0], local_basis);
	}
	else{
	  if (SCF_iter==1) LNO("guess",SCF_iter,OLP[0],H,DM[0], local_basis);
	}
      }

    } /* end of if (SCF_iter==1) */

    /****************************************************
     if (SCF!=1)
    ****************************************************/

    else {

      if (Cnt_switch==0 || (Cnt_switch==1 && Cnt_Now==1)) Cnt_kind = 0;
      else if (Cnt_switch==1)                             Cnt_kind = 1;
      else                                                Cnt_kind = 0;

      if (Solver!=4 && ESM_switch==0){
	step[OPENMX_TIME_POISSON] += Poisson(memory_log, fft_charge_flag,grid->potential_real,grid->potential_imag);
      }
      else if (Solver!=4 && ESM_switch!=0){
        step[OPENMX_TIME_POISSON] += Poisson_ESM(memory_log, fft_charge_flag,grid->potential_real,grid->potential_imag); /* added by Ohwaki */
      }
      else{
	step[OPENMX_TIME_POISSON] += TRAN_Poisson(memory_log, grid->potential_real,grid->potential_imag,SCF_iter,TRAN_SCF_Iter_Band,SucceedReadingDMfile);
      }

      /* construct matrix elements for LDA+U or Zeeman term, added by MJ */
      Eff_Hub_Pot(SCF_iter, OLP[0], electronic, local_basis) ;

      if (xmcd_calc == 1) step[OPENMX_TIME_POISSON] += Set_XMCD_penalty(1,pre_spin_moment,SCF_iter, electronic); // S. An

      step[OPENMX_TIME_HAMILTONIAN] += Set_Hamiltonian(memory_log, hamiltonian_state, OpenMX_Grid_Workspace(core), mixing_v, atomic, vna, "stdout",
                                MD_iter,
                                LSCF_iter-SCF_iter_shift,
                                SCF_iter-SCF_iter_shift,
                                TRAN_Poisson_flag2,
                                SucceedReadingDMfile,Cnt_kind,H0,HNL,DM[0],H, electronic, local_basis,
                                Exact_Exchange_Semilocal_Alpha(exact_exchange),
                                Exact_Exchange_Semilocal_Omega(exact_exchange));

      if (Cnt_switch==1 && Cnt_Now==1){
	Contract_Hamiltonian(H,CntH,OLP,CntOLP, local_basis);
	if (SO_switch==1) Contract_iHNL(iHNL,iCntHNL, local_basis);
      }

    } /* else for if (SCF!=1) */

    /****************************************************
     In case of RMM-DIISH, the mixing
     of Hamiltonian matrix elements is performed before
     the eigenvalue problem.

     Even for RMM-DIIS and RMM-ADIIS,
     during (LSCF_iter-SCF_iter_shift)<=(Pulay_SCF/2)
     Mixing_H is used instead of Mixing_DM.
     In Mixing_DM the function call is imediately returned
     during (LSCF_iter-SCF_iter_shift)<=(Pulay_SCF/2).
    ****************************************************/

    if ( mix->method==OPENMX_SCF_MIX_DIIS_H
       || ( Cnt_switch!=1 && SucceedReadingDMfile!=1
       && openmx_scf_starts_with_hamiltonian(mix->method)
       && (LSCF_iter-SCF_iter_shift)<=(mix->pulay_start/2))
       && Solver!=4 ){

      step[OPENMX_TIME_MIXING]  += Mixing_H(mixing_h, MD_iter, LSCF_iter-SCF_iter_shift, SCF_iter-SCF_iter_shift, electronic);
    }

    /****************************************************
                Solve the eigenvalue problem
    ****************************************************/

    if (measure_scf) trace_solve=MPI_Wtime();
    s_vec[0]="Recursion";     s_vec[1]="Cluster";  s_vec[2]="Band";
    s_vec[3]="NEGF";          s_vec[4]="DC";       s_vec[5]="GDC";
    s_vec[6]="Cluster-DIIS";  s_vec[7]="Krylov";   s_vec[8]="Cluster2";
    s_vec[9]="EGAC";          s_vec[10]="DC-LNO";  s_vec[11]="Cluster-LNO";

    if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
#if OPENMX_GPU_HIP
      const char *gpu_solver_label = "";
      if (DFT_GPU_EigensolverActive()) {
        if (Solver == 5 || Solver == 8 || Solver == 11) {
          /* O(N) paths decide from each local matrix and rank's policy.
             Enabling GPU dispatch does not imply that a solve uses it. */
          gpu_solver_label = " (GPU dispatch enabled; local CPU fallback may apply)";
        }
        else if (openmx_gpu_is_mi300a()) {
          /* Device initialization has completed. Actual backends and
             retries are reported by the common GPU eigensolver. */
          gpu_solver_label = " (GPU eigensolver dispatch enabled)";
        }
        else if (Solver == 3 && SpinP_switch == 3 &&
            openmx_gpu_eigensolver_use_hipsolver() &&
            !BandNonCol_HamiltonianUseHipSolver()) {
          gpu_solver_label = " (GPU-accelerated, hipSOLVER(S)+MAGMA(H))";
        }
        else {
          gpu_solver_label = openmx_gpu_eigensolver_use_hipsolver()
                           ? " (GPU-accelerated, hipSOLVER)"
                           : " (GPU-accelerated, MAGMA)";
        }
      }
      printf("<%s>  Solving the eigenvalue problem%s...\n",
             s_vec[Solver-1],gpu_solver_label);
#else
      printf("<%s>  Solving the eigenvalue problem%s...\n",
             s_vec[Solver-1],
             DFT_GPU_EigensolverActive() ? " (GPU-accelerated)" : "");
#endif /* OPENMX_GPU_HIP */
      if (!DFT_GPU_EigensolverActive() && DFT_GPU_DenseSwitchNum()<=DFT_GPU_BasisCount()){
        static int cpu_diag_notice_done = 0;
        if (!cpu_diag_notice_done && 2<=level_stdout){
          cpu_diag_notice_done = 1;
          printf("<%s>  Note: the CPU eigensolver prints nothing until every k point of an SCF iteration is done (matrix dimension %d); minutes of silence here are normal.\n",
                 s_vec[Solver-1],DFT_GPU_BasisCount());
        }
      }
      fflush(stdout);
    }

#if OPENMX_GPU_HIP
    DFT_PrepareGpuSolverHSPackedCache_Hip(hamiltonian_cache, SCF_iter, electronic);

    /* The non-collinear spinor diagonalization is extremely sensitive to
       the multi-GiB flattened orbital tables built by Set_Hamiltonian.  On
       MI300A even their host copies compete with the dense GPU eigensolvers
       for the same physical memory.  The packed H/S cache is complete here and
       the density-grid code has an independent service/fallback path, so
       release both the host tables and any device associations. */
    if (DFT_GPU_EigensolverActive() && Solver == 3 && SpinP_switch == 3) {

      if (openmx_env_flag_at(OPENMX_ENV_NC_EIGEN_DEMOTE_SETHAM, 1)) {
        Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(hamiltonian_state);
      }
    }

    {
      extern void openmx_gpu_zheevd_selftest(const char *label);

      if (openmx_env_flag_at(OPENMX_ENV_ZHEEVD_SELFTEST, 0) && MYID_MPI_COMM_WORLD == 0 && MD_iter == 1 &&
          SCF_iter == 1) {
        openmx_gpu_zheevd_selftest("post_pack");
      }
    }
#else
    DFT_PrepareGpuSolverHSPackedCache_Cuda(hamiltonian_cache, electronic);
#endif /* OPENMX_GPU_HIP */

    if (Cnt_switch==0){

      double *****local_hamiltonian=exx_local ? Exact_Exchange_Local_Hamiltonian(exact_exchange,electronic) : H;

      switch (Solver) {

      case 1:
	/* not supported */
	break;

      case 2:

	if (SpinP_switch<=1){

	  step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, "scf",LSCF_iter,SpinP_switch,
				     ws->ko_col,H,OLP[0],DM[0],EDM,
				     Eele0,Eele1,
				     ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
				     ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
				     ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
				     ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);

	}

	else if (SpinP_switch==3){

	  step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol(solver_states.cluster_noncol, atomic, "scf",LSCF_iter,SpinP_switch,
				      ws->ko_noncol,H,iHNL,OLP[0],DM[0],EDM,
				      Eele0,Eele1,
				      ws->MP,ws->is2,ws->ie2,
                                      ws->Ss_Re,ws->Cs_Re,
                                      ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
                                      ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
				      ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1, electronic);
	}

	break;

      case 3:

	if (SpinP_switch<=1){

          if (openmx_scf_controls_oa(adaptive))
            OpenMX_AdaptiveAgree(adaptive,Host_ID,mpi_comm_level1);
          for (int attempt=0; attempt<2; ++attempt) {
            const double solve_start=step[OPENMX_TIME_DIAGONALIZATION];
            step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_Col(solver_states.band_col, LSCF_iter,
				Kspace_grid1,Kspace_grid2,Kspace_grid3,
				SpinP_switch,0,
                                H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
				ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,
				ws->H1,ws->S1,
				ws->CDM1,ws->EDM1,
				ws->EVec1_Cx,
				ws->Ss_Cx,
				ws->Cs_Cx,
				ws->Hs_Cx,
				ws->k_op,ws->T_k_op,ws->T_k_ID,
				ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				ws->myworld1,
				ws->NPROCS_ID1,
				ws->Comm_World1,
				ws->NPROCS_WD1,
				ws->Comm_World_StartID1,
				ws->MPI_CommWD1,
				ws->myworld2,
				ws->NPROCS_ID2,
				ws->NPROCS_WD2,
				ws->Comm_World2,
				ws->Comm_World_StartID2,
				ws->MPI_CommWD2, electronic);
            if (attempt) {
              retry_time=step[OPENMX_TIME_DIAGONALIZATION]-solve_start;
              Band_DFT_Col_RefineForceFP64(solver_states.band_col,0);
              break;
            }
            if (!openmx_scf_audits_oa(adaptive)) break;
            if (!OpenMX_AdaptiveInspect(adaptive,mpi_comm_level1)) break;
            retried=1;
            /* The trial density matrix has not reached the mixer. Reuse
               this Hamiltonian and solve all spins/k-points again once. */
            Band_DFT_Col_RefineForceFP64(solver_states.band_col,1);
          }

	}
	else{

          if (GB_switch==0){

            step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol(solver_states.band_noncol, "scf",
                                     LSCF_iter,
                                     Kspace_grid1,Kspace_grid2,Kspace_grid3,
				     SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
				     ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
				     ws->H1,
				     ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,
				     ws->EVec1_Cx,
				     ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,
				     ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
				     ws->T_knum,ws->T_k_op,ws->T_k_ID,
				     ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				     ws->myworld1,
				     ws->NPROCS_ID1,
				     ws->Comm_World1,
				     ws->NPROCS_WD1,
				     ws->Comm_World_StartID1,
				     ws->MPI_CommWD1,
				     ws->myworld2,
				     ws->NPROCS_ID2,
				     ws->NPROCS_WD2,
				     ws->Comm_World2,
				     ws->Comm_World_StartID2,
				     ws->MPI_CommWD2, electronic);
	  }
          else if (GB_switch==1){
            /* added by T. B. Prayitno and supervised by Prof. F. Ishii*/
	    step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol_GB(memory_log, chemical, energies, LSCF_iter,
					spiral,
					SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1, electronic);
	  }

	}

	break;

      case 4:
	/* revised by Y. Xiao for Noncollinear NEGF calculations*/
	if (SpinP_switch<2) {
	  step[OPENMX_TIME_DIAGONALIZATION] += TRAN_DFT(solver_states.band_col, mpi_comm_level1, SucceedReadingDMfile,
			    level_stdout, LSCF_iter,SpinP_switch,H,iHNL,OLP[0],
			    atomnum,Matomnum,WhatSpecies, atomic->species.contracted_orbitals, FNAN, natn,ncn,
			    M2G, G2ID, F_G2M, atv_ijk, List_YOUSO,
			    DM[0],iDM[0],EDM,TRAN_DecMulP,Eele0,Eele1,ChemP_e0, electronic);
	}
	else {
	  step[OPENMX_TIME_DIAGONALIZATION] += TRAN_DFT_NC(solver_states.band_noncol, mpi_comm_level1, SucceedReadingDMfile,
			       level_stdout, LSCF_iter,SpinP_switch,H,iHNL,OLP[0],
			       atomnum,Matomnum,WhatSpecies, atomic->species.contracted_orbitals, FNAN, natn,ncn,
			       M2G, G2ID, F_G2M, atv_ijk, List_YOUSO,ws->koS,ws->S_Band,
			       DM[0],iDM[0],EDM,TRAN_DecMulP,Eele0,Eele1,ChemP_e0, electronic);
	} /* until here by Y. Xiao for Noncollinear NEGF calculations*/

	break;

      case 5:
	step[OPENMX_TIME_DIAGONALIZATION] += Divide_Conquer(solver_states.dc, "scf",LSCF_iter,local_hamiltonian,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1, electronic, local_basis);

	break;

      case 6:
	/* not supported */
	break;

      case 7:
	break;

      case 8:
	step[OPENMX_TIME_DIAGONALIZATION] += Krylov(solver_states.krylov, "scf",LSCF_iter,local_hamiltonian,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1);
	break;

      case 9:
	step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_ON2(&poles,chemical,"scf",LSCF_iter,SpinP_switch,0,electronic);
	break;

      case 10:
	step[OPENMX_TIME_DIAGONALIZATION] += EGAC_DFT(&poles,chemical,"scf",LSCF_iter,SpinP_switch,electronic);
	break;

      case 11:
	step[OPENMX_TIME_DIAGONALIZATION] += Divide_Conquer_LNO(solver_states.dclno, "scf",MD_iter,LSCF_iter,SucceedReadingDMfile,local_hamiltonian,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1, electronic, local_basis);
	break;

      case 12:
	if (SpinP_switch<=1){

	  step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col_LNO(memory_log, chemical,  "scf",LSCF_iter,SpinP_switch,
					ws->n, ws->TNum_LNOs,
					ws->ko_col,H,OLP[0],DM[0],EDM,
					Eele0,Eele1,
					ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
					ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
					ws->Ss_LNO_Re,ws->Cs_Re,ws->Hs_Re,
					ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1 , local_basis);

	}

	else if (SpinP_switch==3){

	}

	break;

      }
    }

    else{

      switch (Solver) {

      case 1:
	/* not supported */
	break;

      case 2:

	if (SpinP_switch<=1){

	  step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, "scf",LSCF_iter,SpinP_switch,
				   ws->ko_col,CntH,CntOLP[0],DM[0],EDM,
				   Eele0,Eele1,
				   ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
				   ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
				   ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
				   ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);
	}

	else if (SpinP_switch==3){
          /* not supported */
	}

	break;

      case 3:

	if (SpinP_switch<=1){

	  step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_Col(solver_states.band_col, LSCF_iter,
				Kspace_grid1,Kspace_grid2,Kspace_grid3,
				SpinP_switch,0,
                                CntH,iCntHNL,CntOLP[0],DM[0],EDM,Eele0,Eele1,
				ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,
				ws->H1,ws->S1,
				ws->CDM1,ws->EDM1,
				ws->EVec1_Cx,
				ws->Ss_Cx,
				ws->Cs_Cx,
				ws->Hs_Cx,
				ws->k_op,ws->T_k_op,ws->T_k_ID,
				ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				ws->myworld1,
				ws->NPROCS_ID1,
				ws->Comm_World1,
				ws->NPROCS_WD1,
				ws->Comm_World_StartID1,
				ws->MPI_CommWD1,
				ws->myworld2,
				ws->NPROCS_ID2,
				ws->NPROCS_WD2,
				ws->Comm_World2,
				ws->Comm_World_StartID2,
				ws->MPI_CommWD2, electronic);

	}

	else{

          if (GB_switch==0){

	    step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol(solver_states.band_noncol, "scf",
                                     LSCF_iter,
				     Kspace_grid1,Kspace_grid2,Kspace_grid3,
				     SpinP_switch,CntH,iCntHNL,CntOLP[0],DM[0],EDM,Eele0,Eele1,
				     ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
				     ws->H1,
				     ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,
				     ws->EVec1_Cx,
				     ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,
				     ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
				     ws->T_knum,ws->T_k_op,ws->T_k_ID,
				     ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				     ws->myworld1,
				     ws->NPROCS_ID1,
				     ws->Comm_World1,
				     ws->NPROCS_WD1,
				     ws->Comm_World_StartID1,
				     ws->MPI_CommWD1,
				     ws->myworld2,
				     ws->NPROCS_ID2,
				     ws->NPROCS_WD2,
				     ws->Comm_World2,
				     ws->Comm_World_StartID2,
				     ws->MPI_CommWD2, electronic);
	  }
          else if (GB_switch==1){
            /* added by T. B. Prayitno and supervised by Prof. F. Ishii*/
	    step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol_GB(memory_log, chemical, energies, LSCF_iter,
					spiral,
					SpinP_switch,CntH,iCntHNL,CntOLP[0],DM[0],EDM,Eele0,Eele1, electronic);
	  }

	}

	break;

      case 4:
	/* revised by Y. Xiao for Noncollinear NEGF calculations*/
	if (SpinP_switch<2) {
	  step[OPENMX_TIME_DIAGONALIZATION] += TRAN_DFT(solver_states.band_col, mpi_comm_level1, SucceedReadingDMfile,
			    level_stdout, LSCF_iter,SpinP_switch,H,iHNL,OLP[0],
			    atomnum,Matomnum,WhatSpecies, atomic->species.contracted_orbitals, FNAN, natn,ncn,
			    M2G, G2ID, F_G2M, atv_ijk, List_YOUSO,
			    DM[0],iDM[0],EDM,TRAN_DecMulP,Eele0,Eele1,ChemP_e0, electronic);
	}
	else {
	  step[OPENMX_TIME_DIAGONALIZATION] += TRAN_DFT_NC(solver_states.band_noncol, mpi_comm_level1, SucceedReadingDMfile,
			       level_stdout, LSCF_iter,SpinP_switch,H,iHNL,OLP[0],
			       atomnum,Matomnum,WhatSpecies, atomic->species.contracted_orbitals, FNAN, natn,ncn,
			       M2G, G2ID, F_G2M, atv_ijk, List_YOUSO,ws->koS,ws->S_Band,
			       DM[0],iDM[0],EDM,TRAN_DecMulP,Eele0,Eele1,ChemP_e0, electronic);
	} /* until here by Y. Xiao for Noncollinear NEGF calculations*/

	break;

      case 5:
	step[OPENMX_TIME_DIAGONALIZATION] += Divide_Conquer(solver_states.dc, "scf",LSCF_iter,CntH,iCntHNL,CntOLP[0],DM[0],EDM,Eele0,Eele1, electronic, local_basis);
	break;

      case 6:
	/* not supported */
	break;

      case 7:
	break;

      case 8:
	step[OPENMX_TIME_DIAGONALIZATION] += Krylov(solver_states.krylov, "scf",LSCF_iter,CntH,iCntHNL,CntOLP[0],DM[0],EDM,Eele0,Eele1);
	break;

      case 9:
	step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_ON2(&poles,chemical,"scf",LSCF_iter,SpinP_switch,1,electronic);
	break;

      case 10:
	/* not supported */
	break;

      case 11:
	step[OPENMX_TIME_DIAGONALIZATION] += Divide_Conquer_LNO(solver_states.dclno, "scf",MD_iter,LSCF_iter,SucceedReadingDMfile,CntH,iCntHNL,CntOLP[0],DM[0],EDM,Eele0,Eele1, electronic, local_basis);
	break;

      }
    }

    /* Green-function solvers produce a density, not individual eigenvalues.
       Use its trace with H for both energy estimates and the SCF residual. */
    if (Solver==9 || Solver==10) {
      double local[2];
      if (!openmx_core_collinear_band_trace(electronic,Cnt_switch,local)) {
        fprintf(stderr,"Invalid collinear density/Hamiltonian layout\n");
        MPI_Abort(mpi_comm_level1,1);
        abort();
      }
      MPI_Allreduce(local,Eele1,2,MPI_DOUBLE,MPI_SUM,mpi_comm_level1);
      Eele0[0] = Eele1[0];
      Eele0[1] = Eele1[1];
    }

    energies->os[0] = Eele0[0];
    energies->os[1] = Eele0[1];
    energies->is[0] = Eele1[0];
    energies->is[1] = Eele1[1];
    energies->band = energies->is[0] + energies->is[1];
    /* Cluster and Band add K in the dense solver. Local solvers use H+K
       directly in the sparse trace Eele1. */
    if (!exx_local && Exact_Exchange_Active(exact_exchange)) energies->band = energies->os[0] + energies->os[1];

    /*****************************************************
                   Orbital magnetic moment
    *****************************************************/

    if (SpinP_switch==3) Orbital_Moment("non", electronic);

    /*****************************************************
                      Mulliken charge
    *****************************************************/

    step[OPENMX_TIME_MULLIKEN] += Mulliken_Charge(trace ? "trace" : "stdout", electronic);

    /*****************************************************
                    check SCF-convergence
    *****************************************************/

    if (Solver==4) {
      dUele = 1.0; /* do not calculate Uele */
    }
    else {

      if (SCF_iter==1 || (projection.phase!=OPENMX_NC_DIRECT && SCF_iter-SCF_iter_shift==1))
        dUele = 1.0;
      else
        dUele = fabs(energies->band - pUele);
    }

    if (horizon || confirm_residual) decision_norm=mixing_history->norm[0];
    if (measure_scf) trace_check=MPI_Wtime();
    if (trace) {
      if (myid0==Host_ID) {
        const double signed_delta=energies->band-pUele;
        const double ulp=fabs(nextafter(energies->band,pUele)-energies->band);
        printf("<scf_trace> decision=%d band=%.17g prev=%.17g delta=%.17g ulp=%.17g z=%.17g "
               "norm=%.17g norm_step=%d criterion=%.17g energy_ok=%d norm_ok=%d\n",
               SCF_iter,energies->band,pUele,signed_delta,ulp,ulp ? fabs(signed_delta)/ulp : 0.0,
               mixing_history->norm[0],mix->method==OPENMX_SCF_MIX_DIIS_K ? SCF_iter-1 : -1,
               scf_control->criterion,SCF_iter>=2 && dUele<scf_control->criterion,
               mixing_history->norm[0]<10*scf_control->criterion);
      }
    }
    if (
	2<=SCF_iter &&
	((dUele<scf_control->criterion && mixing_history->norm[0]<(10*scf_control->criterion) && Cnt_switch==0)   ||
	 (dUele<scf_control->criterion && Cnt_switch==1 && Cnt_Now!=1)                     ||
	 (dUele<scf_control->criterion && Cnt_switch==1 && Cnt_Now==1 && OrbOpt_end==1))
	) po = 1;

    if (projection.phase==OPENMX_NC_PREDICTING ||
        (projection.phase==OPENMX_NC_FULL && SCF_iter<=projection.returned+1)) po=0;

    /* hybrid functional: an inner SCF from an exchange matrix that is still
       far from its fixed point may stop on a larger criterion than
       scf.criterion (scf.exx.inner.criterion.ratio); exx_criterion is
       scf.criterion otherwise */
    exx_criterion = scf_control->criterion;
    exx_loose = 0;
    if (Cnt_switch==0) exx_criterion = Exact_Exchange_Inner_Criterion(exact_exchange, scf_control->criterion);
    if (po==0 && 2<=SCF_iter && Cnt_switch==0 && scf_control->criterion<exx_criterion
        && dUele<exx_criterion && mixing_history->norm[0]<(10*exx_criterion)){
      po = 1;
      exx_loose = 1;
    }

    /* hybrid functional: an inner SCF with an exchange matrix stops only when
       its density has answered the matrix. The test above compares the band
       energies of two steps and passes as well when the mixing has hardly
       moved the density (docs/EXX_IMPLEMENTATION_GUIDE.md, section 6.6). */
    if (Cnt_switch==0 && Exact_Exchange_Active(exact_exchange)
        && !Exact_Exchange_Inner_Stop_Allowed(exact_exchange, mix->method, SCF_iter-exx_inner_start,
                                              sqrt(fabs(mixing_history->norm[0])), scf_control->criterion)) po = 0;

    if (po) {
      po = OpenMX_ScfPrecisionStop(&scf_precision, SCF_iter, SCF_MAX, po, mpi_comm_level1);
      if (trace && myid0==Host_ID)
        printf("<scf_trace> stop=%d site=decision in=1 out=%d reservation=%d\n",SCF_iter,po,scf_precision.step);
    }

#if OPENMX_GPU_HIP
    /*****************************************************
      the refined FP32 eigensolver (eigen_refine_gpu.h):
      a stop on a refined step also needs the printed NormRD
      below OPENMX_EIGEN_REFINE_STOP_GUARD (default 100, 0 off)
      times scf.criterion, since the test on dUele alone can
      pass by chance on such a step; a stop that stands has
      the step's Hamiltonian solved once more in FP64, so that
      the post-SCF energy density matrix and the forces come
      from FP64 vectors (the step's density matrix stands)
    *****************************************************/

    if (po==1 && Cnt_switch==0 && SCF_iter<SCF_MAX &&
        ((Solver==2 && SpinP_switch==3 && Cluster_DFT_NonCol_RefineLastRefined(solver_states.cluster_noncol)) ||
         (Solver==2 && SpinP_switch<=1 && Cluster_DFT_Col_RefineLastRefined(solver_states.cluster_col)) ||
         (Solver==3 && SpinP_switch<=1 && Band_DFT_Col_RefineLastRefined(solver_states.band_col)) ||
         (Solver==3 && SpinP_switch==3 && GB_switch==0 && Band_DFT_NonCol_RefineLastRefined(solver_states.band_noncol)))){

      double guard_factor = openmx_env_double_at(OPENMX_ENV_EIGEN_REFINE_STOP_GUARD, 100.0);
      double bound, normrd;
      if (guard_factor < 0) guard_factor = 0;
      bound = guard_factor*scf_control->criterion;
      normrd = sqrt(fabs(mixing_history->norm[0]));
      if (0.0<bound && bound<normrd){
        if (myid0==Host_ID && 2<=level_stdout){
          printf("<DFT>  eigensolver: the stop test passed on a refined FP32 step with NormRD %.3e above %.3e; "
                 "the SCF goes on\n", normrd, bound);
#else
    /* the refined FP32 eigensolver (OPENMX_EIGEN_REFINE) of the collinear
       cluster solver: an SCF that stops on a refined step has the step's
       Hamiltonian solved once more in FP64, and the density matrices, the
       band energy and the chemical potential recomputed from the vectors */
    /* a stop on a refined FP32 step also needs the residual norm of a
       converged FP64 run: the test on dUele alone can fire on a coincidence
       (RTX 5080, sidia333_col_cluster, 2026-10-07: dUele 7e-12 at step 15
       with NormRD 4.3e-8, five steps early and 2e-9 Ha off).  The bound is
       OPENMX_EIGEN_REFINE_STOP_GUARD (default 100) times scf.criterion; 0
       turns the guard off. */
    if (po==1 && Cnt_switch==0 && SCF_iter<SCF_MAX &&
        ((Solver==2 && SpinP_switch<=1 && Cluster_DFT_Col_RefineLastRefined(solver_states.cluster_col)) ||
         (Solver==3 && SpinP_switch<=1 && Band_DFT_Col_RefineLastRefined(solver_states.band_col)) ||
         (Solver==3 && SpinP_switch==3 && GB_switch==0 && Band_DFT_NonCol_RefineLastRefined(solver_states.band_noncol)) ||
         (Solver==2 && SpinP_switch==3 && Cluster_DFT_NonCol_RefineLastRefined(solver_states.cluster_noncol)))){
      double guard_factor = openmx_env_double_at(OPENMX_ENV_EIGEN_REFINE_STOP_GUARD, 100.0);
      double bound, normrd = sqrt(fabs(mixing_history->norm[0]));

      if (guard_factor<0.0) guard_factor = 0.0;
      bound = guard_factor*scf_control->criterion;
      if (0.0<bound && bound<normrd){
        if (myid0==Host_ID && 2<=level_stdout){
          printf("<DFT>  eigensolver: the stop test passed on a refined FP32 step with NormRD %.1e above %.1e; the SCF goes on\n",
                 normrd,bound);
#endif /* OPENMX_GPU_HIP */
          fflush(stdout);
        }
        po = 0;
      }
    }

    if (po==1 && Cnt_switch==0 && Solver==2 && SpinP_switch<=1 && Cluster_DFT_Col_RefineLastRefined(solver_states.cluster_col)){
#if OPENMX_GPU_HIP
      if (myid0==Host_ID && 2 <= level_stdout){
        printf("<DFT>  eigensolver: the SCF stops on a refined FP32 step; the Hamiltonian is solved once more in FP64\n");
#else
      if (myid0==Host_ID && 2<=level_stdout){
        printf("<DFT>  eigensolver: converged on a refined FP32 step; the Hamiltonian is solved once more in FP64\n");
#endif
        fflush(stdout);
      }
      Cluster_DFT_Col_RefineForceFP64(solver_states.cluster_col, 1);
      step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, "scf",LSCF_iter,SpinP_switch,
			       ws->ko_col,H,OLP[0],DM[0],EDM,
			       Eele0,Eele1,
			       ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
			       ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
			       ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
			       ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);
      Cluster_DFT_Col_RefineForceFP64(solver_states.cluster_col, 0);
      energies->os[0] = Eele0[0];
      energies->os[1] = Eele0[1];
      energies->is[0] = Eele1[0];
      energies->is[1] = Eele1[1];
      energies->band = energies->is[0] + energies->is[1];
    }

#if OPENMX_GPU_HIP
    if (po==1 && Cnt_switch==0 && Solver==2 && SpinP_switch==3 && Cluster_DFT_NonCol_RefineLastRefined(solver_states.cluster_noncol)){
      if (myid0==Host_ID && 2 <= level_stdout){
        printf("<DFT>  eigensolver: the SCF stops on a refined FP32 step; its Hamiltonian is solved once more in FP64\n");
        fflush(stdout);
      }
          step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol(solver_states.cluster_noncol, atomic, "fp64",LSCF_iter,SpinP_switch,
                                      ws->ko_noncol,H,iHNL,OLP[0],DM[0],EDM,
                                      Eele0,Eele1,
                                      ws->MP,ws->is2,ws->ie2,
                                      ws->Ss_Re,ws->Cs_Re,
                                      ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
                                      ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
                                      ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1, electronic);
    }

    if (po==1 && Cnt_switch==0 && Solver==3 && SpinP_switch<=1 && Band_DFT_Col_RefineLastRefined(solver_states.band_col)){
      if (myid0==Host_ID && 2 <= level_stdout){
        printf("<DFT>  eigensolver: the SCF stops on a refined FP32 step; the Hamiltonian is solved once more in FP64\n");
        fflush(stdout);
      }
      Band_DFT_Col_RefineForceFP64(solver_states.band_col, 1);
      step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_Col(solver_states.band_col, LSCF_iter,
                            Kspace_grid1,Kspace_grid2,Kspace_grid3,
                            SpinP_switch,0,
                            H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
                            ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,
                            ws->H1,ws->S1,
                            ws->CDM1,ws->EDM1,
                            ws->EVec1_Cx,
                            ws->Ss_Cx,
                            ws->Cs_Cx,
                            ws->Hs_Cx,
                            ws->k_op,ws->T_k_op,ws->T_k_ID,
                            ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
                            ws->myworld1,
                            ws->NPROCS_ID1,
                            ws->Comm_World1,
                            ws->NPROCS_WD1,
                            ws->Comm_World_StartID1,
                            ws->MPI_CommWD1,
                            ws->myworld2,
                            ws->NPROCS_ID2,
                            ws->NPROCS_WD2,
                            ws->Comm_World2,
                            ws->Comm_World_StartID2,
                            ws->MPI_CommWD2, electronic);
#else
    /* the refined FP32 eigensolver of the collinear band solver: the same
       FP64 re-solve of the stop step through a repeated call */
    if (po==1 && Cnt_switch==0 && Solver==3 && SpinP_switch<=1 && Band_DFT_Col_RefineLastRefined(solver_states.band_col)){
      if (myid0==Host_ID && 2<=level_stdout){
        printf("<DFT>  eigensolver: converged on a refined FP32 step; the Hamiltonians are solved once more in FP64\n");
        fflush(stdout);
      }
      Band_DFT_Col_RefineForceFP64(solver_states.band_col, 1);
      step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_Col(solver_states.band_col, LSCF_iter,Kspace_grid1,Kspace_grid2,Kspace_grid3,SpinP_switch,0,
                            H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,ws->H1,ws->S1,
                            ws->CDM1,ws->EDM1,ws->EVec1_Cx,ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,ws->k_op,ws->T_k_op,ws->T_k_ID,
                            ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
                            ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->myworld2,ws->NPROCS_ID2,ws->NPROCS_WD2,ws->Comm_World2,
                            ws->Comm_World_StartID2,ws->MPI_CommWD2, electronic);
#endif /* OPENMX_GPU_HIP */
      Band_DFT_Col_RefineForceFP64(solver_states.band_col, 0);
      energies->os[0] = Eele0[0];
      energies->os[1] = Eele0[1];
      energies->is[0] = Eele1[0];
      energies->is[1] = Eele1[1];
      energies->band = energies->is[0] + energies->is[1];
    }

#if OPENMX_GPU_HIP
    if (po==1 && Cnt_switch==0 && Solver==3 && SpinP_switch==3 && GB_switch==0 &&
        Band_DFT_NonCol_RefineLastRefined(solver_states.band_noncol)){
      if (myid0==Host_ID && 2 <= level_stdout){
        printf("<DFT>  eigensolver: the SCF stops on a refined FP32 step; the Hamiltonian is solved once more in FP64\n");
        fflush(stdout);
      }
      Band_DFT_NonCol_RefineForceFP64(solver_states.band_noncol, 1);
      step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol(solver_states.band_noncol, "scf",
                               LSCF_iter,
                               Kspace_grid1,Kspace_grid2,Kspace_grid3,
                               SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
                               ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
                               ws->H1,
                               ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,
                               ws->EVec1_Cx,
                               ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,
                               ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
                               ws->T_knum,ws->T_k_op,ws->T_k_ID,
                               ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
                               ws->myworld1,
                               ws->NPROCS_ID1,
                               ws->Comm_World1,
                               ws->NPROCS_WD1,
                               ws->Comm_World_StartID1,
                               ws->MPI_CommWD1,
                               ws->myworld2,
                               ws->NPROCS_ID2,
                               ws->NPROCS_WD2,
                               ws->Comm_World2,
                               ws->Comm_World_StartID2,
                               ws->MPI_CommWD2, electronic);
#else
    /* the refined FP32 eigensolver of the non-collinear band solver: the
       same FP64 re-solve of the stop step through a repeated call */
    if (po==1 && Cnt_switch==0 && Solver==3 && SpinP_switch==3 && GB_switch==0 && Band_DFT_NonCol_RefineLastRefined(solver_states.band_noncol)){
      if (myid0==Host_ID && 2<=level_stdout){
        printf("<DFT>  eigensolver: converged on a refined FP32 step; the Hamiltonians are solved once more in FP64\n");
        fflush(stdout);
      }
      Band_DFT_NonCol_RefineForceFP64(solver_states.band_noncol, 1);
      step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol(solver_states.band_noncol, "scf",LSCF_iter,Kspace_grid1,Kspace_grid2,Kspace_grid3,
                               SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
                               ws->H1,ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,ws->EVec1_Cx,ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
                               ws->T_knum,ws->T_k_op,ws->T_k_ID,ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,
                               ws->NPROCS_WD1,ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->myworld2,ws->NPROCS_ID2,ws->NPROCS_WD2,ws->Comm_World2,
                               ws->Comm_World_StartID2,ws->MPI_CommWD2, electronic);
#endif /* OPENMX_GPU_HIP */
      Band_DFT_NonCol_RefineForceFP64(solver_states.band_noncol, 0);
      energies->os[0] = Eele0[0];
      energies->os[1] = Eele0[1];
      energies->is[0] = Eele1[0];
      energies->is[1] = Eele1[1];
      energies->band = energies->is[0] + energies->is[1];
    }

#if !OPENMX_GPU_HIP
    /* the refined FP32 eigensolver (OPENMX_EIGEN_REFINE) of the non-collinear
       cluster solver: an SCF that stops on a refined step has the step's
       Hamiltonian solved once more in FP64, for the vectors the post-SCF
       energy density matrix is built from */
    if (po==1 && Cnt_switch==0 && Solver==2 && SpinP_switch==3 && Cluster_DFT_NonCol_RefineLastRefined(solver_states.cluster_noncol)){
      if (myid0==Host_ID && 2<=level_stdout){
        printf("<DFT>  eigensolver: converged on a refined FP32 step; the Hamiltonian is solved once more in FP64\n");
        fflush(stdout);
      }
      step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol(solver_states.cluster_noncol, atomic, "fp64",LSCF_iter,SpinP_switch,
				  ws->ko_noncol,H,iHNL,OLP[0],DM[0],EDM,
				  Eele0,Eele1,
				  ws->MP,ws->is2,ws->ie2,
				  ws->Ss_Re,ws->Cs_Re,
				  ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
				  ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
				  ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1, electronic);
    }
#endif
    /*****************************************************
      outer iteration of a hybrid functional
      (docs/EXX_IMPLEMENTATION_GUIDE.md, sections 6.1, 6.6)

      The inner SCF, with a fixed exchange matrix K, has
      stopped. Collect the density matrices from the local solver
      or recover them from the Cluster/Band eigenvectors, then build K.
      Unless the change of the exchange energy
      is below scf.exx.outer.criterion, the SCF goes on
      with the new K. The first inner SCF is the one of
      the semilocal functional.
    *****************************************************/

    if (po==1 && Cnt_switch==0 && (Solver==2 || Solver==3 || exx_local)
        && SpinP_switch<=1 && Exact_Exchange_Enabled(exact_exchange)){

      if (exx_local) {
        Exact_Exchange_Collect_Local(exact_exchange,electronic,mpi_comm_level1);
      }
      else {
        double deviation;

        Exact_Exchange_Collect_Begin(exact_exchange, SpinP_switch+1, mpi_comm_level1);
        if (Solver==2){
          step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, "scf",LSCF_iter,SpinP_switch,
                                   ws->ko_col,H,OLP[0],DM[0],EDM,
                                   Eele0,Eele1,
                                   ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
                                   ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
                                   ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
                                   ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);
        }
        else{
          step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_Col(solver_states.band_col, LSCF_iter,Kspace_grid1,Kspace_grid2,Kspace_grid3,SpinP_switch,0,
                                H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,ws->H1,ws->S1,
                                ws->CDM1,ws->EDM1,ws->EVec1_Cx,ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,ws->k_op,ws->T_k_op,ws->T_k_ID,
                                ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
                                ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->myworld2,ws->NPROCS_ID2,ws->NPROCS_WD2,ws->Comm_World2,
                                ws->Comm_World_StartID2,ws->MPI_CommWD2, electronic);
        }
        Exact_Exchange_Collect_End(exact_exchange, mpi_comm_level1);
        energies->os[0] = Eele0[0];
        energies->os[1] = Eele0[1];
        energies->is[0] = Eele1[0];
        energies->is[1] = Eele1[1];
        energies->band = energies->is[0] + energies->is[1];
        if (Exact_Exchange_Active(exact_exchange)) energies->band = energies->os[0] + energies->os[1];

        /* the collected matrices hold the density matrix of the solver on the
           elements of the neighbour list; a larger difference means that the
           solver handed over other vectors than the ones it used */
        deviation = Exact_Exchange_Density_Deviation(exact_exchange, SpinP_switch+1, Matomnum, M2G, FNAN, natn,
                                                     ncn, atv_ijk,
                                                     WhatSpecies, atomic->species.contracted_orbitals, ws->MP,
                                                     DM[0], mpi_comm_level1);
        if (myid0==Host_ID)
          Exact_Exchange_Log(exact_exchange,2,"<EXX>  density matrices collected: largest deviation from the solver %.3e\n",deviation);
        if (!(deviation<1.0e-8)){
          if (myid0==Host_ID)
            fprintf(stderr,"<EXX>  the collected density matrices differ from those of the solver by %.3e\n",deviation);
          MPI_Abort(mpi_comm_level1, 1);
        }
      }

      Exact_Exchange_Build(exact_exchange, mpi_comm_level1);

      if (myid0==Host_ID){
        Exact_Exchange_Log(exact_exchange,2,"<EXX>  outer iteration %2d at SCF=%4d  Uexx=%18.12f  delta=%11.3e (Hartree)\n",
                           Exact_Exchange_Outer_Iterations(exact_exchange),SCF_iter,
                           Exact_Exchange_Energy(exact_exchange),Exact_Exchange_Change(exact_exchange));
        if (exx_loose)
          Exact_Exchange_Log(exact_exchange,2,"<EXX>  the inner SCF of this build stopped on the criterion %.3e (scf.exx.inner.criterion.ratio)\n",
                             exx_criterion);
      }

      if (Exact_Exchange_Outer_Continue(exact_exchange, exx_loose)){
        /* the exchange matrix of the next inner SCF from the last builds
           (scf.exx.outer.extrapolation) */
        Exact_Exchange_Extrapolate(exact_exchange, mpi_comm_level1);
        if (exx_local && Solver==8 && Exact_Exchange_Semilocal_Alpha(exact_exchange)!=0.0)
          Krylov_Refresh_Embedding(solver_states.krylov);
        /* a new inner SCF. The mixing starts again through SCF_iter_shift,
           so that no extrapolation takes a residual that was measured with
           the exchange matrix before; the offset depends on the mixer.
           scf.maxIter counts the steps of each inner SCF. */
        int shift = Exact_Exchange_Mixing_Offset(mix->method, mix->pulay_start, LSCF_iter);
        if (0<=shift) SCF_iter_shift = shift;
        exx_inner_start = SCF_iter;
        po = 0;
      }
    }

    /*****************************************************
                     orbital optimization
    *****************************************************/

    if ( Cnt_switch==1 && Cnt_Now==1 && OrbOpt_end!=1 &&
	 ( LSCF_iter%orbitalOpt_SCF==0 ||
	   ( dUele<scf_control->criterion && mixing_history->norm[0]<1.0e-7 )
	   )
	 ){

      /* calculate the total energy */

      /*
	step[OPENMX_TIME_ORBITALS] += Set_Orbitals_Grid(orbital_state, 1);
	step[OPENMX_TIME_DENSITY] += Set_Density_Grid(density_state, OpenMX_Grid_Workspace(core), &density_cache_hooks, atomic, 1, 0, DM[0], Density_Grid_B, local_basis);
	step[OPENMX_TIME_FORCE] += Force(vna,reciprocal, H0,DS_NL,OLP,DM[0],EDM);
	step[OPENMX_TIME_ENERGY] += Total_Energy(vna, MD_iter,ECE);
	step[OPENMX_TIME_ORBITALS] += Set_Orbitals_Grid(orbital_state, 0);

	TotalE = 0.0;
	for (i=0; i<=12; i++){
	TotalE += ECE[i];
	}
	printf("orbitalOpt_iter=%3d Etot=%15.12f\n",orbitalOpt_iter,TotalE);
      */

      /* optimization of contraction coefficients */

      orbital_norm=Opt_Contraction(core,orbitalOpt_iter,0.0,electronic,local_basis);
      if (orbital_norm<orbitalOpt_criterion){

        SCF_MAX = SCF_iter + orbitalOpt_SCF - 1;
        OrbOpt_end = 1;
      }

      /* save the information at iteration */
      outputfile1(chemical, thermo, mixing_history, energies, components,4,MD_iter,orbitalOpt_iter,0,SCF_iter,file_OrbOpt,ChemP_e0,orbital_norm);

      orbitalOpt_iter++;
      LSCF_iter = 0;
      SCF_iter_shift = 0;
      ETemp_controller = 0;

      if ( (orbitalOpt_SCF*(orbitalOpt_MD+1)-1) < SCF_iter) po = 1;
      if (orbitalOpt_MD < orbitalOpt_iter){
        SCF_MAX = SCF_iter + orbitalOpt_SCF - 1;
        OrbOpt_end = 1;
      }
    }

    /*****************************************************
                   mixing of density matrices
    *****************************************************/

    if (SCF_iter==1 || LSCF_iter==0)          Calc_CntOrbital_ON = 1;
    else                                      Calc_CntOrbital_ON = 0;

    /********************************************************
      control the electric temperature
      for accelerating SCF convergence
    ********************************************************/

    if (Solver!=4 && mix->control_temperature==1){

      Norm5 = Norm4;
      Norm4 = Norm3;
      Norm3 = Norm2;
      Norm2 = Norm1;
      Norm1 = mixing_history->norm[0];
      tmp = (Norm1+Norm2+Norm3+Norm4+Norm5)/5.0;
      tmp0 = sqrt(fabs(mixing_history->norm[0]));

      if      (0.01<tmp0 && tmp<Norm1 && 6<LSCF_iter && ETemp_controller==0){
        E_Temp = 10.0*Original_E_Temp;
        const int shift = LSCF_iter - mix->pulay_start + 2;
        if (0<=shift && shift<LSCF_iter) SCF_iter_shift = shift;
        ETemp_controller = 1;
      }
      else if (tmp0<=0.01 && ETemp_controller<=1){
        E_Temp = 1.0*Original_E_Temp;
        const int shift = LSCF_iter - mix->pulay_start + 2;
        if (0<=shift && shift<LSCF_iter) SCF_iter_shift = shift;
        ETemp_controller = 2;
      }

      /* update Beta */
      Beta = 1.0/kB/E_Temp;
    }

    /********************************************************
     In case of NEGF,

     change SCF_iter_shift to delay the SCF step for Pulay-type
     mixing after NEGF.SCF.Iter.Band.
    ********************************************************/

    if (SCF_iter==TRAN_SCF_Iter_Band) SCF_iter_shift = TRAN_SCF_Iter_Band;

    /********************************************************
     simple, RMM-DIIS, or GR-Pulay mixing for density matrix
    ********************************************************/

    if (openmx_scf_mixes_density_matrix(mix->method)){

      step[OPENMX_TIME_MIXING]  += Mixing_DM(mixing_history, energies, mixing_dm, mixing_rhok, MD_iter,
			  LSCF_iter-SCF_iter_shift,
			  SCF_iter-SCF_iter_shift,
			  SucceedReadingDMfile,grid,electronic);

      step[OPENMX_TIME_DENSITY] += Set_Density_Grid(memory_log, density_state, OpenMX_Grid_Workspace(core), &density_cache_hooks, atomic, Cnt_kind,Calc_CntOrbital_ON,DM[0],Density_Grid_B, local_basis);

      if (Solver==4) {
	TRAN_Add_Density_Lead(memory_log, mpi_comm_level1,
			      SpinP_switch, Ngrid1, Ngrid2, Ngrid3,
			      My_NumGridB_AB, Density_Grid_B);
      }

      if (SpinP_switch==3) diagonalize_nc_density(Density_Grid_B);

      fft_charge_flag = 1;
    }

    /********************************************************
        Kerker or RMM-DIISK mixing for density in k-space
    ********************************************************/

    else if (openmx_scf_mixes_density_grid(mix->method)) {

      adaptive->autopath.iteration=LSCF_iter-SCF_iter_shift;
      adaptive->autopath.pulay_start=mix->pulay_start;
      if (adaptive->autopath.mode && (decision_beta!=Beta ||
          decision_criterion!=scf_control->criterion || adaptive->trim_from==SCF_iter ||
          original_shift!=SCF_iter_shift)) {
        memset(&adaptive->autopath.window,0,sizeof adaptive->autopath.window);
        if (adaptive->autopath.mode==OPENMX_AUTOPATH_ON) openmx_scf_reset_response(adaptive);
        if (decision_beta!=Beta) adaptive->spectrum_step=0;
      }

      step[OPENMX_TIME_DENSITY] += Set_Density_Grid(memory_log, density_state, OpenMX_Grid_Workspace(core), &density_cache_hooks, atomic, Cnt_kind,Calc_CntOrbital_ON,DM[0],Density_Grid_B, local_basis);

      int axis_gate=OPENMX_NC_UNSUPPORTED;
      if (SpinP_switch==3 && SCF_iter==1 && (experiment->nc_trace || nc_trial->monitor))
        axis_gate=OpenMX_NC_Report_First_Grid(&nc_grid);
      if (experiment->nc_trace && SpinP_switch==3 && SCF_iter<=3) {
        OpenMX_NC_Trace_Slab(&nc_grid,SCF_iter);
        double local[4]={0},global[4];
        for (int s=0;s<4;s++)
          for (int i=0;i<My_NumGridB_AB;i++) local[s]+=Density_Grid_B[s][i]*Density_Grid_B[s][i];
        MPI_Reduce(local,global,4,MPI_DOUBLE,MPI_SUM,Host_ID,mpi_comm_level1);
        if (myid0==Host_ID) printf("<nc_density> step=%d squared=%.17g,%.17g,%.17g,%.17g\n",
                                    SCF_iter,global[0],global[1],global[2],global[3]);
      }

      if (Solver==4) {
	TRAN_Add_Density_Lead(memory_log, mpi_comm_level1,
			      SpinP_switch, Ngrid1, Ngrid2, Ngrid3,
			      My_NumGridB_AB, Density_Grid_B);
      }

      const int discard_nc=nc_trial->monitor &&
          OpenMX_NC_Predict_Input(&projection,nc_trial,&grid->density,axis_gate);
      if (!discard_nc)
        step[OPENMX_TIME_FFT] += Transform_Mixing_Density(memory_log, &grid->density,0,Solver==4 && TRAN_Poisson_flag2!=2);

      if (SCF_iter==1){
	if (Solver!=4 || TRAN_Poisson_flag2==2)  step[OPENMX_TIME_FFT] += FFT_Density(memory_log, 3,grid->atomic_real,grid->atomic_imag);
	else                                     step[OPENMX_TIME_FFT] += FFT2D_Density(3,grid->atomic_real,grid->atomic_imag);
      }

#ifdef OPENMX_TEST_SCF_WIDTH
      /* The charge FFT is complete. Capture before the mixer overwrites
         its input, and before it shifts any Pulay history. */
      if (scf_width_snapshot(SCF_iter)) {
        if (!trace || po || Solver!=3 || SpinP_switch || MD_iter!=1 || Cnt_switch || Hub_U_switch ||
            GB_switch || mix->method!=OPENMX_SCF_MIX_DIIS_K || scf_precision.step ||
            Exact_Exchange_Enabled(exact_exchange) || SCF_iter_shift || LSCF_iter!=SCF_iter ||
            mix->pulay_interval!=1 || SCF_iter<mix->pulay_start || adaptive->mode!=OPENMX_ADAPTIVE_MIXING)
          scf_checkpoint_fail("unsupported pre-mixing state");
        double norms[]={Norm1,Norm2,Norm3,Norm4};
        scf_checkpoint(myid0,grid,solver_states.band_col,adaptive,mixing_history,&scf_precision,
                       &energies->band,&SCF_iter_shift,&ETemp_controller,norms);
        Norm1=norms[0]; Norm2=norms[1]; Norm3=norms[2]; Norm4=norms[3];
      }
#endif
      if (!discard_nc)
        step[OPENMX_TIME_MIXING] += Mixing_DM(mixing_history, energies, mixing_dm, mixing_rhok, MD_iter,
                                              LSCF_iter-SCF_iter_shift, SCF_iter-SCF_iter_shift,
                                              SucceedReadingDMfile,grid,electronic);

      fft_charge_flag = nc_trial->monitor && OpenMX_NC_Predict_Output(
          &projection,nc_trial,SCF_MAX-SCF_iter,mixing_history->norm[0],memory_log);
      if (fft_charge_flag)
        step[OPENMX_TIME_FFT] += Transform_Mixing_Density(memory_log,&grid->density,1,0);
      if (SpinP_switch==3) diagonalize_nc_density(Density_Grid_B);
    }

    /**********************************************************
     RMM-DIISH which is RMM-DIIS mixing method for Hamiltonian
     or
     RMM-DIISV mixing for Kohn-Sham potential in k-space
    **********************************************************/

    else if (mix->method==OPENMX_SCF_MIX_DIIS_H || mix->method==OPENMX_SCF_MIX_DIIS_V){

      step[OPENMX_TIME_DENSITY] += Set_Density_Grid(memory_log, density_state, OpenMX_Grid_Workspace(core), &density_cache_hooks, atomic,  Cnt_kind,Calc_CntOrbital_ON,DM[0],Density_Grid_B , local_basis);

      if (Solver==4) {
	TRAN_Add_Density_Lead(memory_log, mpi_comm_level1,
			      SpinP_switch, Ngrid1, Ngrid2, Ngrid3,
			      My_NumGridB_AB, Density_Grid_B);
      }

      if (SpinP_switch==3) diagonalize_nc_density(Density_Grid_B);

      fft_charge_flag = 1;
    }

    else {
      printf("unknown scf.Mixing.Type\n");fflush(stdout);
      MPI_Finalize();
      exit(0);
    }

    /*****************************************************
        calculate occupation number for LDA+U
        and calculate the effective potential
        for LDA+U, constraint for spin, Zeeman term for
        spin, Zeeman term for orbital
    *****************************************************/

    if (  Hub_U_switch==1
	  || 1<=Constraint_NCS_switch
	  || Zeeman_NCS_switch==1
	  || Zeeman_NCO_switch==1){

      Occupation_Number_LDA_U(SCF_iter, SucceedReadingDMfile, dUele, ECE, "stdout", electronic, local_basis);
    }

    /*****************************************************
                       print informations
    *****************************************************/

    if (MYID_MPI_COMM_WORLD==Host_ID){

      /* spin non-collinear */
      if (SpinP_switch==3){

        if (0<level_stdout){
          printf("<DFT>  Total Spin Moment    (muB) %12.9f   Angles %14.9f  %14.9f\n",
		 2.0*Total_SpinS,Total_SpinAngle0/PI*180.0,
		 Total_SpinAngle1/PI*180.0); fflush(stdout);
          printf("<DFT>  Total Orbital Moment (muB) %12.9f   Angles %14.9f  %14.9f\n",
		 Total_OrbitalMoment,
		 Total_OrbitalMomentAngle0/PI*180.0,
		 Total_OrbitalMomentAngle1/PI*180.0); fflush(stdout);
	}

        x = 2.0*Total_SpinS*sin(Total_SpinAngle0)*cos(Total_SpinAngle1);
        y = 2.0*Total_SpinS*sin(Total_SpinAngle0)*sin(Total_SpinAngle1);
        z = 2.0*Total_SpinS*cos(Total_SpinAngle0);

        x += Total_OrbitalMoment*sin(Total_OrbitalMomentAngle0)*cos(Total_OrbitalMomentAngle1);
        y += Total_OrbitalMoment*sin(Total_OrbitalMomentAngle0)*sin(Total_OrbitalMomentAngle1);
        z += Total_OrbitalMoment*cos(Total_OrbitalMomentAngle0);

        xyz2spherical( x,y,z, 0.0,0.0,0.0, S_coordinate );

        if (0<level_stdout){
          printf("<DFT>  Total Moment         (muB) %12.9f   Angles %14.9f  %14.9f\n",
                 S_coordinate[0],S_coordinate[1]/PI*180.0,S_coordinate[2]/PI*180.0);
	  fflush(stdout);
	}

      }
      /* spin collinear */
      else{
        if (0<level_stdout){
          printf("<DFT>  Total Spin Moment (muB) = %15.12f\n",2.0*Total_SpinS);fflush(stdout);
	}
      }

      if (mix->method==OPENMX_SCF_MIX_SIMPLE && 0<level_stdout){
        printf("<DFT>  Mixing_weight=%15.12f SCF_RENZOKU=%2d\n",
	       mixing_history->weight,mixing_history->consecutive);fflush(stdout);
      }
      else{
        if (0<level_stdout){
          printf("<DFT>  Mixing_weight=%15.12f\n",mixing_history->weight);fflush(stdout);
	}
      }

      if (0<level_stdout){
        printf("<DFT>  Uele   =%18.12f  dUele     =%17.12f\n",energies->band,dUele);fflush(stdout);
        printf("<DFT>  NormRD =%18.12f  Criterion =%17.12f\n",
               sqrt(fabs(mixing_history->norm[0])),scf_control->criterion);fflush(stdout);
      }
      else if (0==level_stdout){
        printf("<DFT> MD=%4d SCF=%4d   NormRD =%18.12f  Criterion =%17.12f\n",
               MD_iter,SCF_iter,sqrt(fabs(mixing_history->norm[0])),scf_control->criterion);fflush(stdout);
      }

    }

    if (Solver==4) {

      /* check whether the SCF converges or not */

      if ( sqrt(fabs(mixing_history->norm[0]))< scf_control->criterion ) {

	po = 1;

	/* printf("TRAN  NormRD < SCF_Criterion, SCF is satisfied \n");	*/
      }
    }

    outputfile1(chemical, thermo, mixing_history, energies, components,1,MD_iter,orbitalOpt_iter,Cnt_Now,SCF_iter,file_DFTSCF,ChemP_e0,orbital_norm);
    if (myid0==Host_ID) Exact_Exchange_Report_Iteration(exact_exchange,MD_iter,SCF_iter,po);

    if (po==0 && Cnt_switch==0 && Solver==2 && SpinP_switch==3){
      Cluster_DFT_NonCol_RefineAfterMixing(solver_states.cluster_noncol, sqrt(fabs(mixing_history->norm[0])));
    }
    if (po==0 && Cnt_switch==0 && Solver==2 && SpinP_switch<=1){
      Cluster_DFT_Col_RefineAfterMixing(solver_states.cluster_col, sqrt(fabs(mixing_history->norm[0])));
    }
    if (po==0 && Cnt_switch==0 && Solver==3 && SpinP_switch<=1){
      Band_DFT_Col_RefineAfterMixing(solver_states.band_col, sqrt(fabs(mixing_history->norm[0])));
    }
    if (po==0 && Cnt_switch==0 && Solver==3 && SpinP_switch==3 && GB_switch==0){
      Band_DFT_NonCol_RefineAfterMixing(solver_states.band_noncol, sqrt(fabs(mixing_history->norm[0])));
    }

    /*****************************************************
                         Uele -> pUele
    *****************************************************/

    pUele = energies->band;

    /*****************************************************
            Advance the Pulay start after a restart
    *****************************************************/

    if (1<MD_iter && SucceedReadingDMfile==1 && Scf_RestartFromFile!=-1)
      openmx_core_mixing_restart(mixing_history,SCF_iter,SCF_MAX);

    /*************************************************************
     If there is a proper file, change parameters controlling the
     SCF iteration, based on keywords described in the file.
    **************************************************************/

    Read_SCF_keywords(scf_control,mix);
    if (Cnt_switch==0) SCF_MAX = scf_control->max_iterations + exx_inner_start;
    if (projection.switch_after_mix) {
      OpenMX_NC_Switch(&projection,nc_trial,mixing_history,&grid->density,SCF_iter);
      SCF_iter_shift=SCF_iter;
      pUele=100.;
      Norm1=Norm2=Norm3=Norm4=100.;
      po=0;
      Band_DFT_NonCol_RefineEndCycle(solver_states.band_noncol);
    }
    /* A mid-run edit may not terminate on an approximate density. */
    if (projection.phase==OPENMX_NC_PREDICTING && SCF_MAX<SCF_iter+3)
      SCF_MAX=SCF_iter+3;
    if (projection.phase==OPENMX_NC_FULL && SCF_MAX<projection.returned+2)
      SCF_MAX=projection.returned+2;
    const int stop_input=po;
    if (experiment->warm_policy || trace) {
      const double r2=mixing_history->norm[0];
      adaptive->prior_r2=(!retried && original_shift==SCF_iter_shift &&
          decision_beta==Beta && decision_criterion==scf_control->criterion &&
          isfinite(r2) && r2>=0) ? r2 : -1.0;
    }
#if OPENMX_GPU_CUDA
    if (study_grid) {
      const double r2=mixing_history->norm[0];
      int sample=openmx_scf_grid_sample(r2,!retried && original_shift==SCF_iter_shift &&
          decision_beta==Beta && decision_criterion==scf_control->criterion &&
          mix->method==OPENMX_SCF_MIX_DIIS_K && openmx_fp32_enabled());
      if (grid_mode && grid_mode!=OPENMX_SCF_GRID_ALWAYS && !grid_history.first) {
        MPI_Allreduce(MPI_IN_PLACE,&sample,1,MPI_INT,MPI_MIN,mpi_comm_level1);
        openmx_scf_grid_advance(&grid_history,grid_mode,SCF_iter,sample);
      }
      grid_observed|=grid_study->observed;
      if (trace) {
        printf("<scf_grid> step=%d owner=%d policy=%d mask=%d observed=%d r2=%.17g sample=%d first=%d mixed=%d\n",
               SCF_iter,myid0,grid_mode,grid_study->mask,grid_study->observed,r2,sample,grid_history.first,
               openmx_fp32_enabled());
        if (grid_study->replay) for (int k=0;k<2;++k) {
          const OpenMXGridCost *c=k ? grid_study->d : grid_study->h;
          printf("<grid_replay> step=%d owner=%d part=%c n=%.0f peak=%.17g err2=%.17g ref2=%.17g "
                 "df=%d fp64=%d upload=%.9g kernel=%.9g download=%.9g in=%zu out=%zu "
                 "upload64=%.9g kernel64=%.9g download64=%.9g in64=%zu out64=%zu "
                 "tiles=%d centers=%d tile_bytes=%zu tile_upload=%.9g orbitals=%.9g\n",
                 SCF_iter,myid0,k ? 'D':'H',grid_study->count[k],grid_study->peak[k],
                 grid_study->err2[k],grid_study->ref2[k],c[0].succeeded,c[1].succeeded,
                 c[0].h2d,c[0].kernel,c[0].d2h,c[0].input,c[0].output,
                 c[1].h2d,c[1].kernel,c[1].d2h,c[1].input,c[1].output,
                 k ? grid_study->density_tiles : 0,k ? grid_study->resident_centers : 0,
                 k ? grid_study->tile_bytes : (size_t)0,k ? grid_study->tile_upload : 0.0,
                 k ? grid_study->orbital_seconds : 0.0);
        }
      }
    }
#endif
    if (confirm_residual && scf_precision.step==SCF_iter+1) {
      const int unchanged=!retried && decision_beta==Beta && original_shift==SCF_iter_shift &&
          decision_criterion==scf_control->criterion && mix->method==OPENMX_SCF_MIX_DIIS_K;
      OpenMX_ScfPrecisionPermitFirst(&scf_precision,decision_norm,mixing_history->norm[0],
                                     unchanged ? decision_criterion : 0,mpi_comm_level1);
      if (myid0==Host_ID && (trace || 2<=level_stdout))
        printf("<scf_confirm> mixed_step=%d permit_first=%d before=%.17g after=%.17g\n",
               SCF_iter,scf_precision.accept_first,decision_norm,mixing_history->norm[0]);
    }
    po = OpenMX_ScfPrecisionStop(&scf_precision, SCF_iter, SCF_MAX, po, mpi_comm_level1);
    /* Never override native decisions. Predict from the pre-mix norm.
       Any rank with an unreliable sample can veto the reservation. */
    if (horizon && !po && !scf_precision.step && SCF_iter<SCF_MAX && openmx_fp32_enabled()) {
      const int skip=retried || original_shift!=SCF_iter_shift || decision_beta!=Beta ||
          decision_criterion!=scf_control->criterion ||
          (adaptive->mode && (adaptive->local[OPENMX_OA_ADDED] || adaptive->local[OPENMX_OA_FAILED]));
      int forecast=openmx_scf_confirm_forecast(&trend,horizon,SCF_iter,dUele,decision_norm,
                                              decision_criterion,decision_beta,skip);
      MPI_Allreduce(MPI_IN_PLACE,&forecast,1,MPI_INT,MPI_MIN,mpi_comm_level1);
      if (forecast && OpenMX_ScfPrecisionReserve(&scf_precision,SCF_iter+1,mpi_comm_level1))
        predicted_start=SCF_iter+1;
      if (trace && myid0==Host_ID)
        printf("<scf_trace> forecast=%d horizon=%d possible=%d requested=%d\n",
               SCF_iter,horizon,trend.previous,predicted_start);
    }
#ifdef OPENMX_TEST_SCF_CHECKPOINT
    if (SCF_iter==OPENMX_TEST_SCF_CHECKPOINT && trace) {
      if (po || Solver!=3 || SpinP_switch || MD_iter!=1 || Cnt_switch || Hub_U_switch || GB_switch ||
          mix->method!=OPENMX_SCF_MIX_DIIS_K || scf_precision.step || !openmx_fp32_enabled() ||
          Exact_Exchange_Enabled(exact_exchange)) scf_checkpoint_fail("unsupported SCF state");
      double norms[]={Norm1,Norm2,Norm3,Norm4};
      scf_checkpoint(myid0,grid,solver_states.band_col,adaptive,mixing_history,&scf_precision,
                     &pUele,&SCF_iter_shift,&ETemp_controller,norms);
      Norm1=norms[0]; Norm2=norms[1]; Norm3=norms[2]; Norm4=norms[3];
      energies->band=pUele;
      Density_Grid_Copy_B2D(memory_log,Density_Grid_B);
    }
#endif
    if (experiment->count_products)
      for (int j=0;j<OPENMX_SCF_REFINE_COUNTS;++j) product_totals[j]+=adaptive->refine_counts[j];
    if (measure_scf) {
      const double end=MPI_Wtime();
      enum { times=7+OPENMX_AUTOPATH_TIMES };
      struct {double time; int rank;} local[times]={{end-trace_start,myid0},{trace_solve-trace_start,myid0},
          {trace_check-trace_solve,myid0},{end-trace_check,myid0},{step[OPENMX_TIME_MIXING]-mix_start,myid0},
          {step[OPENMX_TIME_DIAGONALIZATION]-diag_start,myid0},{retry_time,myid0}}, peak[times];
      for (int j=0;j<OPENMX_AUTOPATH_TIMES;++j) {
        local[7+j].time=adaptive->autopath.seconds[j];
        local[7+j].rank=myid0;
      }
      MPI_Reduce(local,peak,times,MPI_DOUBLE_INT,MPI_MAXLOC,Host_ID,mpi_comm_level1);
      int counts[OPENMX_SCF_REFINE_COUNTS];
      MPI_Reduce(adaptive->refine_counts,counts,OPENMX_SCF_REFINE_COUNTS,MPI_INT,MPI_SUM,Host_ID,mpi_comm_level1);
      if (myid0==Host_ID) {
        printf("%s stop=%d site=end in=%d out=%d reservation=%d norm_after=%.17g "
               "reset=%d shift=%d retry=%d usage=%d total=%.9g rank=%d pre=%.9g solve=%.9g post=%.9g "
               "mix_s=%.9g diag_s=%.9g retry_s=%.9g four=%d five=%d seven=%d corrections=%d warm=%d cold_retry=%d failed=%d "
               "grid_min_s=%.9g vote_s=%.9g scan_s=%.9g response_sum_s=%.9g "
               "occupation_s=%.9g derivative_s=%.9g thermal_s=%.9g allocation_s=%.9g kerker_s=%.9g predict_s=%.9g\n",
               trace ? "<scf_trace>" : "<scf_profile>",
               SCF_iter,stop_input,po,scf_precision.step,mixing_history->norm[0],SCF_iter_shift!=original_shift,
               SCF_iter_shift,retried,openmx_fp32_usage(),peak[0].time,peak[0].rank,peak[1].time,
               peak[2].time,peak[3].time,peak[4].time,peak[5].time,peak[6].time,
               counts[OPENMX_SCF_REFINE_FOUR],counts[OPENMX_SCF_REFINE_FIVE],counts[OPENMX_SCF_REFINE_SEVEN],
               counts[OPENMX_SCF_REFINE_CORRECTIONS],counts[OPENMX_SCF_REFINE_WARM],
               counts[OPENMX_SCF_REFINE_COLD_RETRY],counts[OPENMX_SCF_REFINE_FAILED],
               peak[7+OPENMX_AUTOPATH_GRID].time,peak[7+OPENMX_AUTOPATH_VOTE].time,
               peak[7+OPENMX_AUTOPATH_SCAN].time,peak[7+OPENMX_AUTOPATH_SUM].time,
               peak[7+OPENMX_AUTOPATH_OCCUPATIONS].time,peak[7+OPENMX_AUTOPATH_DERIVATIVE].time,
               peak[7+OPENMX_AUTOPATH_THERMAL].time,
               peak[7+OPENMX_AUTOPATH_ALLOC].time,peak[7+OPENMX_AUTOPATH_KERKER].time,
               peak[7+OPENMX_AUTOPATH_PREDICT].time);
        fflush(stdout);
      }
    }

    /************************************************************************
                              end of SCF calculation
    ************************************************************************/

  } while (po==0 && (SCF_iter<SCF_MAX || scf_precision.step==SCF_iter+1));
#if OPENMX_GPU_CUDA
  if (study_grid) {
    int used=0;
    MPI_Reduce(&grid_observed,&used,1,MPI_INT,MPI_BOR,Host_ID,mpi_comm_level1);
    if (myid0==Host_ID && (trace || 2<=level_stdout))
      printf("<scf_grid_end> policy=%d first=%d observed=%d\n",grid_mode,
             grid_mode==OPENMX_SCF_GRID_ALWAYS ? 1 : grid_history.first,used);
    memset(grid_study,0,sizeof *grid_study);
  }
#endif
  scf_convergence_flag = po!=0;
  if (experiment->fixed_width[0]) {
    long long limited=0;
    MPI_Reduce(&adaptive->screening.limited_components,&limited,1,MPI_LONG_LONG_INT,MPI_SUM,Host_ID,mpi_comm_level1);
    if (myid0==Host_ID && 2<=level_stdout) printf("<scf_fixed> limited_components=%lld\n",limited);
  }
  if (experiment->screening.floor && myid0==Host_ID && 2<=level_stdout)
    printf("<scf_filter> floor=%.17g\n",experiment->screening.floor);
  /* Optional evidence for a timed run. Only one collective after the
     complete SCF, independent of the number of (possibly empty) k owners. */
  if (experiment->count_products) {
    long long totals[OPENMX_SCF_REFINE_COUNTS];
    MPI_Reduce(product_totals,totals,OPENMX_SCF_REFINE_COUNTS,MPI_LONG_LONG_INT,MPI_SUM,Host_ID,mpi_comm_level1);
    if (myid0==Host_ID)
      printf("<scf_products> four=%lld five=%lld seven=%lld corrections=%lld warm=%lld cold_retry=%lld failed=%lld\n",
             totals[OPENMX_SCF_REFINE_FOUR],totals[OPENMX_SCF_REFINE_FIVE],totals[OPENMX_SCF_REFINE_SEVEN],
             totals[OPENMX_SCF_REFINE_CORRECTIONS],totals[OPENMX_SCF_REFINE_WARM],
             totals[OPENMX_SCF_REFINE_COLD_RETRY],totals[OPENMX_SCF_REFINE_FAILED]);
  }
  if (adaptive->autopath.mode && myid0==Host_ID && (trace || 2<=level_stdout)) {
    const OpenMXAutoPathState *s=&adaptive->autopath;
    printf("<adaptive_scf> autopath_updates=%d selected_step=%d retired_step=%d skipped=%d grid_minima=%d votes=%d\n",
           s->decisions,s->selected_step,s->retired_step,s->skipped,s->grid_reductions,s->votes);
  }
  if (openmx_scf_screen_only(adaptive) && myid0==Host_ID && (trace || 2<=level_stdout)) {
    const OpenMXScfScreeningState *s=&adaptive->screening;
    printf("<scf_screen> rule=%d decided=%d selected=%d first=%d evaluations=%d updates=%d applied=%d "
           "thermal=%.17g free_k2=%.17g min_g2=%.17g S_FE=%.17g first_k2=%.17g last_k2=%.17g grid_minima=%d votes=%d\n",
           experiment->screening.rule,s->decided,s->selected,adaptive->autopath.selected_step,
           s->evaluations,s->updates,s->applied,s->thermal,s->free_k2,adaptive->autopath.minimum_g2,
           s->suppression,s->first_k2,s->last_k2,adaptive->autopath.grid_reductions,adaptive->autopath.votes);
  }
  /* Postprocessing may call a mixer again to prepare output grids. */
  adaptive->mode=OPENMX_ADAPTIVE_OFF;
  adaptive->trim_from=0;
  adaptive->step=0;
  openmx_fp32_enter_reference();

  if (Cnt_switch==0 && Exact_Exchange_Enabled(exact_exchange)){
    if (!Exact_Exchange_Outer_Converged(exact_exchange)) scf_convergence_flag = 0;
    Exact_Exchange_Report_Scf(exact_exchange, mpi_comm_level1, po, scf_control->max_iterations);
  }

  if (myid0==Host_ID && (experiment->nc_trace || 2<=level_stdout || (!scf_convergence_flag && 0<level_stdout))){
    printf("<DFT>  SCF %s after %d steps (limit %d), residual %.6e, scf.criterion %.6e",
           scf_convergence_flag ? "converged" : "unconverged", SCF_iter, SCF_MAX,
           sqrt(fabs(mixing_history->norm[0])), scf_control->criterion);
    if (Solver!=4 && 1<SCF_iter) printf(", |delta Uele| %.6e", dUele);
    printf(", scf.fp32.enable=%s", openmx_fp32_requested() ? "on" : "off");
    if (scf_precision.usage && 0<scf_precision.step && scf_precision.step<=SCF_iter)
      printf(", FP64 confirmation started at step %d", scf_precision.step);
    else
      printf(", no mixed-step confirmation triggered");
    printf("\n");
    fflush(stdout);
  }

  /* an SCF cut by scf.maxIter (changed through the _SCF_keywords file) on a
     refined FP32 eigensolve: the same FP64 re-solve as at a stop */
  if (Cnt_switch==0 && Solver==2 && SpinP_switch<=1 && Cluster_DFT_Col_RefineLastRefined(solver_states.cluster_col)){
    if (myid0==Host_ID && 2<=level_stdout){
      printf("<DFT>  eigensolver: the SCF ended on a refined FP32 step; the Hamiltonian is solved once more in FP64\n");
      fflush(stdout);
    }
    Cluster_DFT_Col_RefineForceFP64(solver_states.cluster_col, 1);
    step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, "scf",LSCF_iter,SpinP_switch,
			       ws->ko_col,H,OLP[0],DM[0],EDM,
			       Eele0,Eele1,
			       ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
			       ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
			       ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
			       ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);
    Cluster_DFT_Col_RefineForceFP64(solver_states.cluster_col, 0);
    energies->os[0] = Eele0[0];
    energies->os[1] = Eele0[1];
    energies->is[0] = Eele1[0];
    energies->is[1] = Eele1[1];
    energies->band = energies->is[0] + energies->is[1];
  }
#if OPENMX_GPU_HIP
  if (Cnt_switch==0 && Solver==2 && SpinP_switch==3 && Cluster_DFT_NonCol_RefineLastRefined(solver_states.cluster_noncol)){
    if (myid0==Host_ID && 2 <= level_stdout){
      printf("<DFT>  eigensolver: the SCF ended on a refined FP32 step; its Hamiltonian is solved once more in FP64\n");
      fflush(stdout);
    }
    step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol(solver_states.cluster_noncol, atomic, "fp64",LSCF_iter,SpinP_switch,
                                      ws->ko_noncol,H,iHNL,OLP[0],DM[0],EDM,
                                      Eele0,Eele1,
                                      ws->MP,ws->is2,ws->ie2,
                                      ws->Ss_Re,ws->Cs_Re,
                                      ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
                                      ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
                                      ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1, electronic);
  }

  if (Cnt_switch==0 && Solver==3 && SpinP_switch<=1 && Band_DFT_Col_RefineLastRefined(solver_states.band_col)){
    if (myid0==Host_ID && 2 <= level_stdout){
      printf("<DFT>  eigensolver: the SCF ended on a refined FP32 step; the Hamiltonian is solved once more in FP64\n");
      fflush(stdout);
    }
    Band_DFT_Col_RefineForceFP64(solver_states.band_col, 1);
      step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_Col(solver_states.band_col, LSCF_iter,
                            Kspace_grid1,Kspace_grid2,Kspace_grid3,
                            SpinP_switch,0,
                            H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
                            ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,
                            ws->H1,ws->S1,
                            ws->CDM1,ws->EDM1,
                            ws->EVec1_Cx,
                            ws->Ss_Cx,
                            ws->Cs_Cx,
                            ws->Hs_Cx,
                            ws->k_op,ws->T_k_op,ws->T_k_ID,
                            ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
                            ws->myworld1,
                            ws->NPROCS_ID1,
                            ws->Comm_World1,
                            ws->NPROCS_WD1,
                            ws->Comm_World_StartID1,
                            ws->MPI_CommWD1,
                            ws->myworld2,
                            ws->NPROCS_ID2,
                            ws->NPROCS_WD2,
                            ws->Comm_World2,
                            ws->Comm_World_StartID2,
                            ws->MPI_CommWD2, electronic);
#else
  if (Cnt_switch==0 && Solver==3 && SpinP_switch<=1 && Band_DFT_Col_RefineLastRefined(solver_states.band_col)){
    if (myid0==Host_ID && 2<=level_stdout){
      printf("<DFT>  eigensolver: the SCF ended on a refined FP32 step; the Hamiltonians are solved once more in FP64\n");
      fflush(stdout);
    }
    Band_DFT_Col_RefineForceFP64(solver_states.band_col, 1);
    step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_Col(solver_states.band_col, LSCF_iter,Kspace_grid1,Kspace_grid2,Kspace_grid3,SpinP_switch,0,
                            H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,ws->H1,ws->S1,
                            ws->CDM1,ws->EDM1,ws->EVec1_Cx,ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,ws->k_op,ws->T_k_op,ws->T_k_ID,
                            ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
                            ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->myworld2,ws->NPROCS_ID2,ws->NPROCS_WD2,ws->Comm_World2,
                            ws->Comm_World_StartID2,ws->MPI_CommWD2, electronic);
#endif /* OPENMX_GPU_HIP */
    Band_DFT_Col_RefineForceFP64(solver_states.band_col, 0);
    energies->os[0] = Eele0[0];
    energies->os[1] = Eele0[1];
    energies->is[0] = Eele1[0];
    energies->is[1] = Eele1[1];
    energies->band = energies->is[0] + energies->is[1];
  }
  if (Cnt_switch==0 && Solver==3 && SpinP_switch==3 && GB_switch==0 && Band_DFT_NonCol_RefineLastRefined(solver_states.band_noncol)){
#if OPENMX_GPU_HIP
    if (myid0==Host_ID && 2 <= level_stdout){
      printf("<DFT>  eigensolver: the SCF ended on a refined FP32 step; the Hamiltonian is solved once more in FP64\n");
      fflush(stdout);
    }
    Band_DFT_NonCol_RefineForceFP64(solver_states.band_noncol, 1);
      step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol(solver_states.band_noncol, "scf",
                               LSCF_iter,
                               Kspace_grid1,Kspace_grid2,Kspace_grid3,
                               SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
                               ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
                               ws->H1,
                               ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,
                               ws->EVec1_Cx,
                               ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,
                               ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
                               ws->T_knum,ws->T_k_op,ws->T_k_ID,
                               ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
                               ws->myworld1,
                               ws->NPROCS_ID1,
                               ws->Comm_World1,
                               ws->NPROCS_WD1,
                               ws->Comm_World_StartID1,
                               ws->MPI_CommWD1,
                               ws->myworld2,
                               ws->NPROCS_ID2,
                               ws->NPROCS_WD2,
                               ws->Comm_World2,
                               ws->Comm_World_StartID2,
                               ws->MPI_CommWD2, electronic);
#else
    if (myid0==Host_ID && 2<=level_stdout){
      printf("<DFT>  eigensolver: the SCF ended on a refined FP32 step; the Hamiltonians are solved once more in FP64\n");
      fflush(stdout);
    }
    Band_DFT_NonCol_RefineForceFP64(solver_states.band_noncol, 1);
    step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol(solver_states.band_noncol, "scf",LSCF_iter,Kspace_grid1,Kspace_grid2,Kspace_grid3,
                               SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
                               ws->H1,ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,ws->EVec1_Cx,ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
                               ws->T_knum,ws->T_k_op,ws->T_k_ID,ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,
                               ws->NPROCS_WD1,ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->myworld2,ws->NPROCS_ID2,ws->NPROCS_WD2,ws->Comm_World2,
                               ws->Comm_World_StartID2,ws->MPI_CommWD2, electronic);
#endif /* OPENMX_GPU_HIP */
    Band_DFT_NonCol_RefineForceFP64(solver_states.band_noncol, 0);
    energies->os[0] = Eele0[0];
    energies->os[1] = Eele0[1];
    energies->is[0] = Eele1[0];
    energies->is[1] = Eele1[1];
    energies->band = energies->is[0] + energies->is[1];
  }
#if OPENMX_GPU_HIP
  /* the end of the SCF cycle: the band solvers' warm-start bases go, so the
     forces and the next cycle start with the memory free */
  if (Solver==3 && SpinP_switch<=1) Band_DFT_Col_RefineEndCycle(solver_states.band_col);
  if (Solver==3 && SpinP_switch==3 && GB_switch==0) Band_DFT_NonCol_RefineEndCycle(solver_states.band_noncol);
#else
  if (Cnt_switch==0 && Solver==2 && SpinP_switch==3 && Cluster_DFT_NonCol_RefineLastRefined(solver_states.cluster_noncol)){
    if (myid0==Host_ID && 2<=level_stdout){
      printf("<DFT>  eigensolver: the SCF ended on a refined FP32 step; the Hamiltonian is solved once more in FP64\n");
      fflush(stdout);
    }
    step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol(solver_states.cluster_noncol, atomic, "fp64",LSCF_iter,SpinP_switch,
				  ws->ko_noncol,H,iHNL,OLP[0],DM[0],EDM,
				  Eele0,Eele1,
				  ws->MP,ws->is2,ws->ie2,
				  ws->Ss_Re,ws->Cs_Re,
				  ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
				  ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
				  ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1, electronic);
  }

  /* the end of the SCF cycle: the band solvers' warm-start bases go, so
     the forces (and the next cycle) start with the device memory free */
  if (Solver==3 && SpinP_switch<=1) Band_DFT_Col_RefineEndCycle(solver_states.band_col);
  if (Solver==3 && SpinP_switch==3) Band_DFT_NonCol_RefineEndCycle(solver_states.band_noncol);
  Grid_Precision_EndCycle();
  /* the on-the-fly state of the grid integrals and the density's resident
     device buffers go as well, before the forces */
  Set_Hamiltonian_OnTheFly_EndCycle(hamiltonian_state);
  Set_Density_Grid_GPU_EndCycle(density_state);
#endif /* OPENMX_GPU_HIP */

  /*********************************************************************
   After achieving the SCF, the diagonalization with PAOs is performed
   in case of the contracted diagonalization with LNOs.
  *********************************************************************/

  if (Solver==12){

    if (SpinP_switch<=1){

      Allocate_Free_Cluster_Col_LNO(memory_log, ws, 2, electronic);
      Allocate_Free_Cluster_Col(memory_log, ws, 1, electronic);

      step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, "scf",1,SpinP_switch,
			       ws->ko_col,H,OLP[0],DM[0],EDM,
			       Eele0,Eele1,
			       ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
			       ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
			       ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
			       ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);

      energies->os[0] = Eele0[0];
      energies->os[1] = Eele0[1];
      energies->is[0] = Eele1[0];
      energies->is[1] = Eele1[1];
      energies->band = energies->is[0] + energies->is[1];

    }
  }

  /*******************************************************************
    if Solver==2 (Cluster) && SpinP_switch==3, calculate EDM and PDM.
  *******************************************************************/

  if (Solver==2 && SpinP_switch==3){

    double mgpu_edm_time=0.0;
    int mgpu_edm=Cluster_DFT_NonCol_MgpuCachedEDM(solver_states.cluster_noncol, ws->n,ws->size_H1,ws->MP,ws->ko_noncol,EDM,&mgpu_edm_time);
    step[OPENMX_TIME_DIAGONALIZATION] += mgpu_edm_time;
    step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol_ScatterGpuSolverCachedEVec(solver_states.cluster_noncol, ws->n*2,ws->is2,ws->ie2,ws->EVec1_NonCol);

    /* EDM */

    if (!mgpu_edm) {
    step[OPENMX_TIME_DIAGONALIZATION] += Calc_DM_Cluster_non_collinear_ScaLAPACK(chemical,  7, myid0, numprocs0, ws->size_H1, ws->is2, ws->ie2, ws->MP, ws->n, ws->n*2,
						      DM[0], iDM[0], EDM, ws->ko_noncol, ws->CDM1, ws->Work1, ws->EVec1_NonCol, electronic);

    step[OPENMX_TIME_DIAGONALIZATION] += Calc_DM_Cluster_non_collinear_ScaLAPACK(chemical,  8, myid0, numprocs0, ws->size_H1, ws->is2, ws->ie2, ws->MP, ws->n, ws->n*2,
						      DM[0], iDM[0], EDM, ws->ko_noncol, ws->CDM1, ws->Work1, ws->EVec1_NonCol, electronic);

    step[OPENMX_TIME_DIAGONALIZATION] += Calc_DM_Cluster_non_collinear_ScaLAPACK(chemical,  9, myid0, numprocs0, ws->size_H1, ws->is2, ws->ie2, ws->MP, ws->n, ws->n*2,
						      DM[0], iDM[0], EDM, ws->ko_noncol, ws->CDM1, ws->Work1, ws->EVec1_NonCol, electronic);

    step[OPENMX_TIME_DIAGONALIZATION] += Calc_DM_Cluster_non_collinear_ScaLAPACK(chemical,  10, myid0, numprocs0, ws->size_H1, ws->is2, ws->ie2, ws->MP, ws->n, ws->n*2,
						      DM[0], iDM[0], EDM, ws->ko_noncol, ws->CDM1, ws->Work1, ws->EVec1_NonCol, electronic);
    }

    /* Partial_DM */

    if (cal_partial_charge){

      step[OPENMX_TIME_DIAGONALIZATION] += Calc_DM_Cluster_non_collinear_ScaLAPACK(chemical,  11, myid0, numprocs0, ws->size_H1, ws->is2, ws->ie2, ws->MP, ws->n, ws->n*2,
							DM[0], iDM[0], EDM, ws->ko_noncol, ws->CDM1, ws->Work1, ws->EVec1_NonCol, electronic);

      step[OPENMX_TIME_DIAGONALIZATION] += Calc_DM_Cluster_non_collinear_ScaLAPACK(chemical,  12, myid0, numprocs0, ws->size_H1, ws->is2, ws->ie2, ws->MP, ws->n, ws->n*2,
							DM[0], iDM[0], EDM, ws->ko_noncol, ws->CDM1, ws->Work1, ws->EVec1_NonCol, electronic);
    }
  }

  /*******************************************************************
      calculation of the electric polarization by the analytic
      Berry connection formula for the occupied space
  *******************************************************************/

  if (Polarization_ABC_flag==1){

    if ( (Solver==2 || Solver==3) && SpinP_switch<=1){

      step[OPENMX_TIME_DIAGONALIZATION] += Electric_Polarization_BandCol(memory_log, LSCF_iter,
					     Kspace_grid1,Kspace_grid2,Kspace_grid3,
					     SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
					     ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,
					     ws->H1,ws->S1,
					     ws->CDM1,ws->EDM1,
					     ws->Ss_Cx,
					     ws->Cs_Cx,
					     ws->Hs_Cx,
					     ws->k_op,ws->T_k_op,ws->T_k_ID,
					     ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
					     ws->myworld1,
					     ws->NPROCS_ID1,
					     ws->Comm_World1,
					     ws->NPROCS_WD1,
					     ws->Comm_World_StartID1,
					     ws->MPI_CommWD1,
					     ws->myworld2,
					     ws->NPROCS_ID2,
					     ws->NPROCS_WD2,
					     ws->Comm_World2,
					     ws->Comm_World_StartID2,
					     ws->MPI_CommWD2);

    }

    else if ( (Solver==2 || Solver==3) && SpinP_switch==3){

      step[OPENMX_TIME_DIAGONALIZATION] += Electric_Polarization_BandNonCol(memory_log, LSCF_iter,
						Kspace_grid1,Kspace_grid2,Kspace_grid3,
						SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
						ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
						ws->H1,
						ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,
						ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,
						ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
						ws->k_op,ws->T_k_op,ws->T_k_ID,
						ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
						ws->myworld1,
						ws->NPROCS_ID1,
						ws->Comm_World1,
						ws->NPROCS_WD1,
						ws->Comm_World_StartID1,
						ws->MPI_CommWD1,
						ws->myworld2,
						ws->NPROCS_ID2,
						ws->NPROCS_WD2,
						ws->Comm_World2,
						ws->Comm_World_StartID2,
						ws->MPI_CommWD2, electronic);
    }
  }

  /*******************************************************************
    calculations of optical conductivities and dielectric functions,
    developed by YTL (2018/09/13)
  *******************************************************************/

  if (optical->enabled){

    OpenMXOpticalPacking packing = OPENMX_OPTICAL_CLUSTER;
    if (Solver == 3) {
      const int complex_terms = SpinP_switch == 3 && (SO_switch || Hub_U_switch ||
          Constraint_NCS_switch || Zeeman_NCS_switch || Zeeman_NCO_switch);
      packing = complex_terms ? OPENMX_OPTICAL_BAND_COMPLEX : OPENMX_OPTICAL_BAND;
    }
    DFTOpticalInput input = {
      atomic,myid0,optical_contracted,SpinP_switch,packing,ws,electronic,local_basis,optical
    };
    step[OPENMX_TIME_DIAGONALIZATION] += OpenMX_Solver_Run(Calc_optical_conductivities_dielectric_functions,&input);

  }

  /*******************************************************************
                 calculations of LNAO and LNBO
  *******************************************************************/

  if (LNAO_calc_flag==1){
    Calc_LNAO(OLP[0],H,DM[0]);
  }

  if (LNBO_calc_flag==1){
    Calc_LNBO(OLP[0],H,DM[0]);
  }

  /*******************************************************************
                        calculation of CWFs
  *******************************************************************/

  if (CWF_Calc==1){
    OpenMXCWFGrids *grids=NULL;
    char cwf_error[256];
    if(!openmx_core_cwf_grids(core,&grids,cwf_error,sizeof(cwf_error))) {
      fprintf(stderr,"OpenMX CWF grids: %s\n",cwf_error);
      MPI_Abort(mpi_comm_level1,1);
      abort();
    }
    if(!openmx_core_cwf_observables(core,&cwf_values,cwf_error,sizeof(cwf_error)) ||
        cwf_values->spin_channels!=(SpinP_switch==3 ? 1U:2U) ||
        cwf_values->row_capacity<(size_t)TNum_CWFs) {
      fprintf(stderr,"OpenMX CWF observables are unavailable or too small: %s\n",cwf_error);
      MPI_Abort(mpi_comm_level1,1);
      abort();
    }

    /* cluster and collinear calculation */

    if ( Solver==2 && SpinP_switch<=1 ){

      /* For CWF and MO guiding functions */

      if (CWF_Calc==1 && CWF_Guiding_Orbital==3){

        if (MYID_MPI_COMM_WORLD==Host_ID  && 0<level_stdout){
          printf("\n<DFT>  Calculation of MO-type guiding functions for CWFs\n");fflush(stdout);
	}

	step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, "ParDM",2,SpinP_switch,
				 ws->ko_col,H,OLP[0],DM[0],EDM,
				 Eele0,Eele1,
				 ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
				 ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
				 ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
				 ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);
      }

      /* calculation of CWFs */

      step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col_CWF(memory_log, grids, cwf_values, chemical,  LSCF_iter,SpinP_switch,
				    ws->ko_col,H,OLP[0],DM[0],EDM,
				    Eele0,Eele1,
				    ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
				    ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
				    ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
				    ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1 , electronic);

    }

    /* band and collinear calculation */

    else if ( Solver==3 && SpinP_switch<=1 ){

      /* For CWF and MO guiding functions */

      if (CWF_Calc==1 && CWF_Guiding_Orbital==3){

        if (MYID_MPI_COMM_WORLD==Host_ID  && 0<level_stdout){
          printf("\n<DFT>  Calculation of MO-type guiding functions for CWFs\n");fflush(stdout);
	}

	step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_Col(solver_states.band_col, LSCF_iter,
			      Kspace_grid1,Kspace_grid2,Kspace_grid3,
			      SpinP_switch,1, // flag for ParDM
			      H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
			      ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,
			      ws->H1,ws->S1,
			      ws->CDM1,ws->EDM1,
			      ws->EVec1_Cx,
			      ws->Ss_Cx,
			      ws->Cs_Cx,
			      ws->Hs_Cx,
			      ws->k_op,ws->T_k_op,ws->T_k_ID,
			      ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
			      ws->myworld1,
			      ws->NPROCS_ID1,
			      ws->Comm_World1,
			      ws->NPROCS_WD1,
			      ws->Comm_World_StartID1,
			      ws->MPI_CommWD1,
			      ws->myworld2,
			      ws->NPROCS_ID2,
			      ws->NPROCS_WD2,
			      ws->Comm_World2,
			      ws->Comm_World_StartID2,
			      ws->MPI_CommWD2, electronic);
      }

      /* calculation of CWFs */

      step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_Col_CWF(memory_log, grids, cwf_values, chemical,  LSCF_iter,
                                 CWF_Kgrid1,CWF_Kgrid2,CWF_Kgrid3,
				 SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
				 ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,
				 ws->H1,ws->S1,
				 ws->CDM1,ws->EDM1,
				 ws->EVec1_Cx,
				 ws->Ss_Cx,
				 ws->Cs_Cx,
				 ws->Hs_Cx,
                                 ws->k_op,ws->T_k_op,ws->T_k_ID,
				 ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				 ws->myworld1,
				 ws->NPROCS_ID1,
				 ws->Comm_World1,
				 ws->NPROCS_WD1,
				 ws->Comm_World_StartID1,
				 ws->MPI_CommWD1,
				 ws->myworld2,
				 ws->NPROCS_ID2,
				 ws->NPROCS_WD2,
				 ws->Comm_World2,
				 ws->Comm_World_StartID2,
				 ws->MPI_CommWD2,
				 Band_Nkpath, Band_N_perpath,
				 Band_kpath, Band_kname , electronic);
    }

    /* cluster and non-collinear calculation */

    else if ( Solver==2 && SpinP_switch==3 ){

      /* For CWF and MO guiding functions */

      if (CWF_Calc==1 && CWF_Guiding_Orbital==3){

        if (MYID_MPI_COMM_WORLD==Host_ID  && 0<level_stdout){
          printf("\n<DFT>  Calculation of MO-type guiding functions for CWFs\n");fflush(stdout);
	}

	step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol(solver_states.cluster_noncol, atomic, "ParDM",LSCF_iter,SpinP_switch,
				    ws->ko_noncol,H,iHNL,OLP[0],DM[0],EDM,
				    Eele0,Eele1,
				    ws->MP,ws->is2,ws->ie2,
				    ws->Ss_Re,ws->Cs_Re,
				    ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
				    ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
				    ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1, electronic);
      }

      /* calculation of CWFs */

      step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol_CWF(memory_log, grids, cwf_values, chemical,  LSCF_iter,SpinP_switch,
				       ws->ko_noncol,H,iHNL,OLP[0],DM[0],EDM,
				       Eele0,Eele1,
				       ws->MP,ws->is2,ws->ie2,
				       ws->Ss_Re,ws->Cs_Re,
				       ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
				       ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
				       ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1, electronic);

    }

    /* band and non-collinear calculation */

    else if ( Solver==3 && SpinP_switch==3 ){

      /* For CWF and MO guiding functions */

      if (CWF_Calc==1 && CWF_Guiding_Orbital==3){

        if (MYID_MPI_COMM_WORLD==Host_ID  && 0<level_stdout){
          printf("\n<DFT>  Calculation of MO-type guiding functions for CWFs\n");fflush(stdout);
	}

	step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol(solver_states.band_noncol, "ParDM",
				 LSCF_iter,
				 Kspace_grid1,Kspace_grid2,Kspace_grid3,
				 SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
				 ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
				 ws->H1,
				 ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,
				 ws->EVec1_Cx,
				 ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,
				 ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
				 ws->T_knum,ws->T_k_op,ws->T_k_ID,
				 ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				 ws->myworld1,
				 ws->NPROCS_ID1,
				 ws->Comm_World1,
				 ws->NPROCS_WD1,
				 ws->Comm_World_StartID1,
				 ws->MPI_CommWD1,
				 ws->myworld2,
				 ws->NPROCS_ID2,
				 ws->NPROCS_WD2,
				 ws->Comm_World2,
				 ws->Comm_World_StartID2,
				 ws->MPI_CommWD2, electronic);
      }

      /* calculation of CWFs */

      step[OPENMX_TIME_DIAGONALIZATION] += Band_DFT_NonCol_CWF(memory_log, grids, cwf_values, chemical,  LSCF_iter,
				    Kspace_grid1,Kspace_grid2,Kspace_grid3,
				    SpinP_switch,H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1,
				    ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
				    ws->H1,
				    ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,
				    ws->EVec1_Cx,
				    ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,
				    ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
				    ws->k_op,ws->T_k_op,ws->T_k_ID,
				    ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				    ws->myworld1,
				    ws->NPROCS_ID1,
				    ws->Comm_World1,
				    ws->NPROCS_WD1,
				    ws->Comm_World_StartID1,
				    ws->MPI_CommWD1,
				    ws->myworld2,
				    ws->NPROCS_ID2,
				    ws->NPROCS_WD2,
				    ws->Comm_World2,
				    ws->Comm_World_StartID2,
				    ws->MPI_CommWD2,
				    Band_Nkpath, Band_N_perpath,
				    Band_kpath, Band_kname , electronic);

    }

    /* generating interface files to Wannier90,
       such as mmn, ammn, eig, win */

    if (cwf2w90_output_flag){
      CWF2W90(chemical, ws->k_op,ws->T_k_op,ws->T_k_ID,ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,ws->MP,ws->order_GA);
    }

  } /* end of if (CWF_Calc==1) */

  /*******************************************************************
          making of the input data for TranMain
  *******************************************************************/

  /* revised by Y. Xiao for Noncollinear NEGF calculations */ /* iHNL is outputed */
  TRAN_Output_Trans_HS( mpi_comm_level1, Solver, SpinP_switch, chemical->chemical_potential, H, iHNL, OLP, H0,
                        atomnum, SpeciesNum, WhatSpecies,
                        atomic->species.contracted_orbitals, FNAN, natn, ncn, G2ID, atv_ijk,
                        Max_FSNAN, ScaleSize, F_G2M, TCpyCell, List_YOUSO,
                        filepath,filename,"tranb");

  /*******************************************************************
              save contraction coefficients
  *******************************************************************/

  if (Cnt_switch==1) File_CntCoes("write", local_basis);

  /*******************************************************************
              save orbital magnetic moment
  *******************************************************************/

  if (SpinP_switch==3) Orbital_Moment("write", electronic);

  /*******************************************************************
              save Mulliken charge
  *******************************************************************/

  step[OPENMX_TIME_MULLIKEN] += Mulliken_Charge("write", electronic);

  /*******************************************************************
            save occupation number in LDA+U
  *******************************************************************/

  /* ---- added by MJ */
  if (  Hub_U_switch==1
	|| 1<=Constraint_NCS_switch
	|| Zeeman_NCS_switch==1
	|| Zeeman_NCO_switch==1){

    Occupation_Number_LDA_U(SCF_iter, SucceedReadingDMfile, dUele, ECE, "write", electronic, local_basis);

  }

  /*****************************************************
            Natural Bond Orbital (NBO) Analysis

    NBO_switch = 1 : for Cluster
    NBO_switch = 2 : for Krylov
    NBO_switch = 3 : for Band
    NBO_switch = 4 : for Band (at designated k-points)
  *****************************************************/

  if (NBO_switch == 1){
    if (Solver == 2){
      Calc_NAO_Cluster(DM[0], electronic);
    }
    else{
      if (MYID_MPI_COMM_WORLD == Host_ID){
	printf("# NBO ERROR: Please check combination of calc. types of SCF and NAO\n");
      }
    }
  }

  if (NBO_switch == 2){
    if (Solver == 8){
      Calc_NAO_Krylov(chemical, H,OLP[0],DM[0]);
    }
    else{
      if (MYID_MPI_COMM_WORLD == Host_ID){
	printf("# NBO ERROR: Please check combination of calc. types of SCF and NAO\n");
      }
    }
  }

  /*
  if (NBO_switch == 3 || NBO_switch == 4){

    int Nkpoint_NAO;
    double **kpoint_NAO;

    if      (NBO_switch == 3) Nkpoint_NAO = T_knum;
    else if (NBO_switch == 4) Nkpoint_NAO = NAO_Nkpoint;

    kpoint_NAO = (double**)malloc(sizeof(double*)*(Nkpoint_NAO+1));
    for (i=0; i<(Nkpoint_NAO+1); i++){
      kpoint_NAO[i] = (double*)malloc(sizeof(double)*4);
    }

    if (NBO_switch == 3){
      for (i=0; i<Nkpoint_NAO; i++){
        kpoint_NAO[i][1] = T_KGrids1[i];
        kpoint_NAO[i][2] = T_KGrids2[i];
        kpoint_NAO[i][3] = T_KGrids3[i];
      }
    }
    else if (NBO_switch == 4){
      for (i=0; i<Nkpoint_NAO; i++){
	kpoint_NAO[i][1] = NAO_kpoint[i][1];
	kpoint_NAO[i][2] = NAO_kpoint[i][2];
	kpoint_NAO[i][3] = NAO_kpoint[i][3];
      }
    }

    Calc_NAO_Band(Nkpoint_NAO, kpoint_NAO, SpinP_switch, H, OLP[0]);

    for (i=0; i<(Nkpoint_NAO+1); i++){
      free(kpoint_NAO[i]);
    }
    free(kpoint_NAO);

  }
  */

  /*****************************************************
     the exchange matrix of a hybrid functional for the
     band dispersion and the DOS of the band solver, which
     build H(k) from the Hamiltonian of the neighbour list
     at k points of their own and add K(k) to it
     (docs/EXX_IMPLEMENTATION_GUIDE.md, section 6.5)
  *****************************************************/

  const int bloch_mo = MO_fileout==1 && MO_Nkpoint>0 && (Solver==3 || PeriodicGamma_flag==1);
  const int surface_only=fermisurfer_output && !Dos_fileout && !DosGauss_fileout;
  exx_outputs = (Solver==3 && Cnt_switch==0 && Exact_Exchange_Active(exact_exchange)
                 && ((Band_disp_switch==1 && Band_Nkpath>0) || Dos_fileout || DosGauss_fileout || surface_only));
  Exact_Exchange_End_Device_Phase(exact_exchange);
  if (exx_outputs) {
    Exact_Exchange_Prepare_Outputs(exact_exchange, atomic, mpi_comm_level1);
    Exact_Exchange_End_Device_Phase(exact_exchange);
  }

  /*****************************************************
                      Band dispersion
  *****************************************************/

  /* For the LNO method */

  if ( Band_disp_switch==1 && Band_Nkpath>0 && LNO_flag==1 ){

      LNO("scf",SCF_iter,OLP[0],H,DM[0], local_basis);
      Band_DFT_kpath_LNO(memory_log, chemical,  Band_Nkpath, Band_N_perpath,
                          Band_kpath, Band_kname,
                          SpinP_switch,H,iHNL,OLP[0], local_basis);
  }

  /* For the conventional method */

  if ( Band_disp_switch==1 && Band_Nkpath>0 ){
    if (Cnt_switch==0){

      Band_DFT_kpath(memory_log, chemical,  Band_Nkpath, Band_N_perpath,
                      Band_kpath, Band_kname,
                      SpinP_switch,H,iHNL,OLP[0],exact_exchange);
    }
    else {

      Band_DFT_kpath(memory_log, chemical,  Band_Nkpath, Band_N_perpath,
                      Band_kpath, Band_kname,
                      SpinP_switch,CntH,iCntHNL,CntOLP[0],NULL);
    }
  }

  /******************************************************
          calculation of density of states (DOS)
  ******************************************************/

  if (Dos_fileout || DosGauss_fileout || surface_only) {
    double *****local_hamiltonian=exx_local ? Exact_Exchange_Local_Hamiltonian(exact_exchange,electronic) : H;
    if (exx_local && Solver==8 && Exact_Exchange_Semilocal_Alpha(exact_exchange)!=0.0)
      Krylov_Refresh_Embedding(solver_states.krylov);

    /* cluster */
    if ( Solver==2 && (Dos_Kgrid[0]==1 && Dos_Kgrid[1]==1 && Dos_Kgrid[2]==1) ){

      if ( Cnt_switch==0 ){

	if (SpinP_switch<=1){

	  step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, "dos",LSCF_iter,SpinP_switch,
				   ws->ko_col,H,OLP[0],DM[0],EDM,
				   Eele0,Eele1,
				   ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
				   ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
				   ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
				   ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);
	}
	else if (SpinP_switch==3){

	  step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol(solver_states.cluster_noncol, atomic, "dos",LSCF_iter,SpinP_switch,
				      ws->ko_noncol,H,iHNL,OLP[0],DM[0],EDM,
				      Eele0,Eele1,
				      ws->MP,ws->is2,ws->ie2,
                                      ws->Ss_Re,ws->Cs_Re,
                                      ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
                                      ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
				      ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1, electronic);
	}
      }
      else {

	if (SpinP_switch<=1){

	  step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, "dos",LSCF_iter,SpinP_switch,
				   ws->ko_col,CntH,CntOLP[0],DM[0],EDM,
				   Eele0,Eele1,
				   ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
				   ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
				   ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
				   ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);
	}
	else if (SpinP_switch==3){
          /* not supported */
	}
      }
    }

    /* band */
    else if (    Solver==3
             || (Solver==2 && !(Dos_Kgrid[0]==1 && Dos_Kgrid[1]==1 && Dos_Kgrid[2]==1)) ){

      if (Cnt_switch==0){

	Band_DFT_Dosout(chemical,  Dos_Kgrid[0], Dos_Kgrid[1], Dos_Kgrid[2],
			 SpinP_switch, H, iHNL, OLP[0] , electronic, exact_exchange);
      }
      else {
	Band_DFT_Dosout(chemical,  Dos_Kgrid[0], Dos_Kgrid[1], Dos_Kgrid[2],
			 SpinP_switch, CntH, iCntHNL, CntOLP[0] , electronic, NULL);
      }
    }

    else if (Solver==4){ /* NEGF */

      TRAN_DFT_Dosout( mpi_comm_level1, level_stdout, LSCF_iter,SpinP_switch,H,iHNL,OLP[0],
		       atomnum,Matomnum,WhatSpecies, atomic->species.contracted_orbitals, FNAN, natn, ncn,
		       M2G, G2ID, atv_ijk, List_YOUSO, atomic->species.contracted_basis_rows, SpeciesNum, filename, filepath,
                       SucceedReadingDMfile,
		       DM[0],EDM,Eele0,Eele1 );

    }

    else if ( Solver==5 ){  /* divide-conquer */
      if (Cnt_switch==0){
        step[OPENMX_TIME_DIAGONALIZATION] += Divide_Conquer(solver_states.dc, "dos",LSCF_iter,local_hamiltonian,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1, electronic, local_basis);
      }
      else {
        step[OPENMX_TIME_DIAGONALIZATION] += Divide_Conquer(solver_states.dc, "dos",LSCF_iter,CntH,iCntHNL,CntOLP[0],DM[0],EDM,Eele0,Eele1, electronic, local_basis);
      }
    }

    else if ( Solver==8 ){  /* Krylov subspace method */
      if (Cnt_switch==0){
        step[OPENMX_TIME_DIAGONALIZATION] += Krylov(solver_states.krylov, "dos",LSCF_iter,local_hamiltonian,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1);
      }
      else {
        step[OPENMX_TIME_DIAGONALIZATION] += Krylov(solver_states.krylov, "dos",LSCF_iter,CntH,iCntHNL,CntOLP[0],DM[0],EDM,Eele0,Eele1);
      }
    }

    else if ( Solver==11 ){  /* DC-LNO */
      if (Cnt_switch==0){
	step[OPENMX_TIME_DIAGONALIZATION] += Divide_Conquer_LNO(solver_states.dclno, "dos",MD_iter,LSCF_iter,SucceedReadingDMfile,local_hamiltonian,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1, electronic, local_basis);
      }
      else {
	step[OPENMX_TIME_DIAGONALIZATION] += Divide_Conquer_LNO(solver_states.dclno, "dos",MD_iter,LSCF_iter,SucceedReadingDMfile,CntH,iCntHNL,CntOLP[0],DM[0],EDM,Eele0,Eele1, electronic, local_basis);
      }
    }
  }

  if (exx_outputs && !bloch_mo) Exact_Exchange_Release_Outputs(exact_exchange);

  /*****************************************************
       write a restart file if SpinP_switch!=3
  *****************************************************/

  int write_ok=0;
  if (Scf_RestartToFile && SpinP_switch!=3 && (!nc || scf_convergence_flag)){
    write_ok=RestartFileDFT("write",MD_iter,&energies->band,H,CntH,&etime, electronic,core);
    step[OPENMX_TIME_RESTART] += etime;
    MPI_Barrier(mpi_comm_level1);
  }
  if (nc) {
    const double start=MPI_Wtime();
    OpenMX_NC_Checkpoint(&nc_grid,write_ok || nc->plan.memory,SCF_iter,
                         sqrt(fabs(mixing_history->norm[0])),scf_convergence_flag,2.*Total_SpinS);
    step[OPENMX_TIME_RESTART]+=MPI_Wtime()-start;
    skip_postprocessing=nc->failed || (!nc->final && nc->plan.density_only);
    if (skip_postprocessing) goto release_scf_workspaces;
  }

  /****************************************************
      Note on the force calculation.
      If you first call Total_Energy.c before
      Force.c, then the force calculation will fail.
  ****************************************************/

  if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
    printf("<MD=%2d>  Force calculation\n",MD_iter);fflush(stdout);
  }

  if (Cnt_switch==1 && Cnt_Now==1) step[OPENMX_TIME_ORBITALS] += Set_Orbitals_Grid(hamiltonian_state, orbital_state, density_state, atomic, 1, local_basis);
  if (Solver!=12) step[OPENMX_TIME_DENSITY] += Set_Density_Grid(memory_log, density_state, OpenMX_Grid_Workspace(core), &density_cache_hooks, atomic, 1, 0, DM[0], Density_Grid_B, local_basis);

#if !OPENMX_GPU_HIP
  /* the final density may have rebuilt the on-the-fly tables and the
     density-grid device buffers that the end of the SCF cycle released;
     return them before the force batches size their workspaces */
  Set_Hamiltonian_OnTheFly_EndCycle(hamiltonian_state);
  Set_Density_Grid_GPU_EndCycle(density_state);
#endif
  if (Solver==4) {
    TRAN_Add_Density_Lead(memory_log, mpi_comm_level1,
			  SpinP_switch, Ngrid1, Ngrid2, Ngrid3,
                          My_NumGridB_AB, Density_Grid_B);
  }

  /* to save mixing densities between the previous and current ones
     do charge mixing */

  if (openmx_scf_mixes_density_grid(mix->method)) {

    step[OPENMX_TIME_FFT] += Transform_Mixing_Density(memory_log, &grid->density,0,Solver==4 && TRAN_Poisson_flag2!=2);

    step[OPENMX_TIME_MIXING] += Mixing_DM(mixing_history, energies, mixing_dm, mixing_rhok, 1,
                       LSCF_iter-SCF_iter_shift,
                       SCF_iter-SCF_iter_shift,
                       SucceedReadingDMfile,grid,electronic);
  }

  /* write a restart file, it is important to save
     charge density before calling diagonalize_nc_density */

  if (Scf_RestartToFile && SpinP_switch==3){
    RestartFileDFT("write",MD_iter,&energies->band,H,CntH,&etime, electronic,core);
    step[OPENMX_TIME_RESTART] += etime;
    MPI_Barrier(mpi_comm_level1);
  }

  if (SpinP_switch==3) diagonalize_nc_density(Density_Grid_B);

  /****************************************************
   if (Solver==9), calculate the energy density matrix
  ****************************************************/

  if (Solver==9){
    step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_ON2(&poles,chemical,"force",LSCF_iter,SpinP_switch,Cnt_switch,electronic);
  }

  /****************************************************
               calculation of forces
  ****************************************************/

release_scf_workspaces:
  openmx_scf_nc_discard(projection.saved);
#if OPENMX_GPU_HIP
  Mixing_H_Release_GPU(mixing_h);
  Cluster_DFT_Col_Release_GPU_Solver(solver_states.cluster_col);
  Cluster_DFT_NonCol_Release_GPU_Solver(solver_states.cluster_noncol);
  Divide_Conquer_Release_GPU_SCache(solver_states.dc);
  Krylov_Release_GPU_KUCache(solver_states.krylov);
  /* the end of the SCF cycle for the grid integrals (the NVIDIA version
     calls these right after the SCF loop): the on-the-fly state (sphere
     indices, PAO tables, batch plans) and the density's local-mode device
     buffers go before the forces, which do not read them.  Here and not
     at the end of the loop, because the Cnt_kind 1 density above takes the
     same paths on AMD and would rebuild them */
  Set_Hamiltonian_OnTheFly_EndCycle(hamiltonian_state);
  Set_Density_Grid_GPU_EndCycle(density_state);
  /* The dense-GEMM and eigensolver library workspaces of the SCF loop are
     dead weight from here on (they are re-created on demand at the next SCF
     step), but on a device shared by many ranks they can hold the very GiBs
     the force-stage batches need: a 216-atom noncollinear cluster run on one
     16-GiB GPU died in Force3's task-force allocation with them resident. */
  openmx_gemmul8ReleaseWorkspaces();
  /* OPENMX_GEMMUL8_TIMING=1: this rank's totals of the bridge's GEMMs over the SCF */
  openmx_gemmul8ReportTiming();
  (void)openmx_magma_release_z_workspace();
  (void)openmx_magma_release_d_workspace();
  openmx_magma_release_fp32_workspace();
  (void)openmx_hipsolver_release_workspace();
  openmx_gpusolver_cache_release();
#else
  /* The solver/mixing device caches go back before the forces so the force
     batches measure the true free GPU memory.  Set_Hamiltonian's resident
     orbital tables stay available through Force3: its GPU trace reads the
     FNAN orbitals directly from orbs1buf.  Band runs release these tables
     after Force3 so later VNA batches can use that device memory. */
  Divide_Conquer_Release_GPU_SCache(solver_states.dc);
  Krylov_Release_GPU_KUCache(solver_states.krylov);
  Cluster_DFT_Col_Release_GPU_Solver(solver_states.cluster_col);
  Cluster_DFT_NonCol_Release_GPU_Solver(solver_states.cluster_noncol);
  openmx_gpusolver_cache_release();
  Mixing_H_Release_GPU(mixing_h);
  /* Only scratch storage is released; later dense work recreates it on
     demand and the host eigenvectors/packed matrices remain intact.  The
     retained forms of the transformed overlap belong to this geometry. */
  openmx_gemmul8ReleaseWorkspaces();
  openmx_gemmul8ReleasePrepared();
#endif /* OPENMX_GPU_HIP */

  double exx_strain[9]={0.0};
  if (!skip_postprocessing && !orbitalOpt_Force_Skip){
    /* hybrid functional: dE_x/dtau of the last exchange matrix, which Force
       adds to the derivative of the total energy; NULL without one */
    double exx_begin, exx_end;
    const double *exx_gradient;
    dtime(&exx_begin);
    exx_gradient = Exact_Exchange_Gradient(exact_exchange, mpi_comm_level1,
                                           scf_stress_flag ? exx_strain : NULL);
    dtime(&exx_end);
    step[OPENMX_TIME_FORCE] += exx_end - exx_begin;
    step[OPENMX_TIME_FORCE] += Force(memory_log, hamiltonian_state, density_state, atomic, vna,reciprocal, H0,DS_NL,OLP,DM[0],EDM, electronic, local_basis,
                   exx_gradient,openmx_core_atom_partition(core));
  }

  if (scf_stress_flag){
    Stress(core,thermo, atomic, vna,reciprocal, H0,DS_NL,OLP,DM[0],EDM, electronic, local_basis,
           Exact_Exchange_Semilocal_Alpha(exact_exchange),Exact_Exchange_Semilocal_Omega(exact_exchange));
    for (int component=0; component<9; ++component) Stress_Tensor[component] += exx_strain[component];
  }

#if OPENMX_GPU_HIP
  /* the matrix-element tables that a non-band run (or a band run with
     OPENMX_FORCE_RELEASE_SCF_CACHES=0) kept on the device through Force3:
     nothing after the forces reads them, and the next geometry rebuilds
     them anyway (idempotent when Force already released them) */
  Set_Density_Grid_GPU_Invalidate(density_state);
  Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(hamiltonian_state);
#else
  /* Release any tables retained through Force3 by non-band runs or opt-out. */
  Set_Hamiltonian_Release_OpenACC_DeviceCache(hamiltonian_state);
#endif

  /*
  if (SpinP_switch==3) {
    Stress_NC(H0,DS_NL,OLP,DM[0],EDM);
  }
  else{
    Stress(vna,reciprocal, H0,DS_NL,OLP,DM[0],EDM);
  }
  */

  /****************************************************
     Restore the configured Pulay start for the next cycle
  ****************************************************/

  mix->pulay_start = mix->configured_start;

  if (skip_postprocessing) {
    dtime(&TEtime);
    time0=TEtime-TStime;
    goto Last1;
  }

  /****************************************************
     if the SCF iteration did not converge,
     set Scf_RestartFromFile = 0,
  ****************************************************/

  if (po==0 && Scf_RestartFromFile==1 && 0.3<mixing_history->norm[0]){
    Scf_RestartFromFile = 0;
  }

  /****************************************************
               calculate the total energy
  ****************************************************/

  if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
    printf("<MD=%2d>  Total Energy\n",MD_iter);fflush(stdout);
  }

  if (!orbitalOpt_Force_Skip) step[OPENMX_TIME_ENERGY] += Total_Energy(core,energies, cwf_values, atomic, vna, MD_iter,ECE, electronic, local_basis,
                                                    Exact_Exchange_Semilocal_Alpha(exact_exchange),
                                                    Exact_Exchange_Semilocal_Omega(exact_exchange));

  components->atomic_reference  = 0.0;
  components->core  = ECE[0];
  components->hartree[0]    = ECE[1];
  components->kinetic   = ECE[2];
  components->neutral_atom    = ECE[3];
  components->nonlocal    = ECE[4];
  components->hartree[1]    = ECE[5];
  components->xc[0]   = ECE[6];
  components->xc[1]   = ECE[7];
  components->hubbard   = ECE[8];
  components->spin_constraint    = ECE[9];
  components->zeeman_spin    = ECE[10];
  components->zeeman_orbital    = ECE[11];
  components->electric_field    = ECE[12];
  components->vdw   = ECE[13];
  components->core_hole    = ECE[14];
  components->hartree_double_counting  = ECE[15];
  components->xc_double_counting[0]= ECE[16];
  components->xc_double_counting[1]= ECE[17];

  /* the exact exchange of a hybrid functional: E_x of the last exchange
     matrix (equation (4) of docs/EXX_IMPLEMENTATION_GUIDE.md). xc[] is then
     the semilocal part. */
  const int hybrid_functional = Exact_Exchange_Enabled(exact_exchange);
  components->exact_exchange = hybrid_functional ? Exact_Exchange_Energy(exact_exchange) : 0.0;

  if ( Solver!=12 ){
    thermo->total = components->core + components->hartree[0] + components->kinetic + components->neutral_atom + components->nonlocal + components->hartree[1] + components->xc[0] + components->xc[1] + components->hubbard + components->spin_constraint + components->zeeman_spin + components->zeeman_orbital + components->electric_field + components->vdw + components->core_hole;
    if (hybrid_functional) thermo->total += components->exact_exchange;
    outputfile1(chemical, thermo, mixing_history, energies, components,hybrid_functional ? 5 : 2,MD_iter,0,0,SCF_iter,file_DFTSCF,ChemP_e0,orbital_norm);
  }
  else if ( Solver==12 ){
    thermo->total = energies->band + components->hartree[1] + components->hartree_double_counting + components->xc[0] + components->xc[1] + components->xc_double_counting[0] + components->xc_double_counting[1] + components->core + components->hartree[0];
    outputfile1(chemical, thermo, mixing_history, energies, components,3,MD_iter,0,0,SCF_iter,file_DFTSCF,ChemP_e0,orbital_norm);
  }

  /* elapsed time */
  dtime(&TEtime);
  time0 = TEtime - TStime;

  if ( Solver!=12 && MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout ){

    printf("\n*******************************************************\n");
    printf("             Total Energy (Hartree) at MD =%2d           \n",MD_iter);
    printf("*******************************************************\n\n");

    printf("  Uele  = %20.12f\n\n",energies->band);
    printf("  Ukin  = %20.12f\n",components->kinetic);
    printf("  UH0   = %20.12f\n",components->hartree[0]);
    printf("  UH1   = %20.12f\n",components->hartree[1]);
    printf("  Una   = %20.12f\n",components->neutral_atom);
    printf("  Unl   = %20.12f\n",components->nonlocal);
    printf("  Uxc0  = %20.12f\n",components->xc[0]);
    printf("  Uxc1  = %20.12f\n",components->xc[1]);
    if (hybrid_functional) printf("  Uexx  = %20.12f\n",components->exact_exchange);
    printf("  Ucore = %20.12f\n",components->core);
    printf("  Uhub  = %20.12f\n",components->hubbard);
    printf("  Ucs   = %20.12f\n",components->spin_constraint);
    printf("  Uzs   = %20.12f\n",components->zeeman_spin);
    printf("  Uzo   = %20.12f\n",components->zeeman_orbital);
    printf("  Uef   = %20.12f\n",components->electric_field);
    printf("  UvdW  = %20.12f\n",components->vdw);
    printf("  Uch   = %20.12f\n",components->core_hole);
    printf("  Utot  = %20.12f\n\n",thermo->total);
    printf("  UpV   = %20.12f\n",thermo->pressure_volume);
    printf("  Enpy  = %20.12f\n",thermo->total+thermo->pressure_volume);

    printf("  Note:\n\n");
    printf("  Uele:   band energy\n");
    printf("  Ukin:   kinetic energy\n");
    printf("  UH0:    electric part of screened Coulomb energy\n");
    printf("  UH1:    difference electron-electron Coulomb energy\n");
    printf("  Una:    neutral atom potential energy\n");
    printf("  Unl:    non-local potential energy\n");
    printf("  Uxc0:   exchange-correlation energy for alpha spin\n");
    printf("  Uxc1:   exchange-correlation energy for beta spin\n");
    if (hybrid_functional){
      printf("  Uexx:   exact exchange energy of the hybrid functional\n");
      printf("          (Uxc0 and Uxc1 are the semilocal part)\n");
    }
    printf("  Ucore:  core-core Coulomb energy\n");
    printf("  Uhub:   LDA+U energy\n");
    printf("  Ucs:    constraint energy for spin orientation\n");
    printf("  Uzs:    Zeeman term for spin magnetic moment\n");
    printf("  Uzo:    Zeeman term for orbital magnetic moment\n");
    printf("  Uef:    electric energy by electric field\n");
    printf("  UvdW:   semi-empirical vdW energy \n"); /* okuno */
    printf("  Uch:    penalty term to create a core hole\n");
    printf("  UpV:    pressure times volume\n");
    printf("  Enpy:   Enthalpy = Utot + UpV\n");
    printf("  (see also PRB 72, 045121(2005) for the energy contributions)\n\n");

  }

  else if ( Solver==12 && MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout ){

    printf("\n*******************************************************\n");
    printf("             Total Energy (Hartree) at MD =%2d           \n",MD_iter);
    printf("*******************************************************\n\n");

    printf("  Uele    = %20.12f\n\n",energies->band);
    printf("  UH0     = %20.12f\n",components->hartree[0]);
    printf("  UH1     = %20.12f\n",components->hartree[1]);
    printf("  Uxc0    = %20.12f\n",components->xc[0]);
    printf("  Uxc1    = %20.12f\n",components->xc[1]);
    printf("  UH_dc   = %20.12f\n",components->hartree_double_counting);
    printf("  Uxc0_dc = %20.12f\n",components->xc_double_counting[0]);
    printf("  Uxc1_dc = %20.12f\n",components->xc_double_counting[1]);
    printf("  Ucore   = %20.12f\n",components->core);
    printf("  UvdW    = %20.12f\n",components->vdw);
    printf("  Utot    = %20.12f\n\n",thermo->total);
    printf("  UpV     = %20.12f\n",thermo->pressure_volume);
    printf("  Enpy    = %20.12f\n",thermo->total+thermo->pressure_volume);

    printf("  Note:\n\n");
    printf("  Uele:    band energy\n");
    printf("  UH0:     electric part of screened Coulomb energy\n");
    printf("  UH1:     difference electron-electron Coulomb energy\n");
    printf("  Uxc0:    exchange-correlation energy for alpha spin\n");
    printf("  Uxc1:    exchange-correlation energy for beta spin\n");
    printf("  UH_dc:   double counting term related to UH0+UH1\n");
    printf("  Uxc0_dc: double counting term related to Uxc0\n");
    printf("  Uxc1_dc: double counting term related to Uxc0\n");
    printf("  Ucore:   core-core Coulomb energy\n");
    printf("  UvdW:    semi-empirical vdW energy \n"); /* okuno */
    printf("  UpV:     pressure times volume\n");
    printf("  Enpy:    Enthalpy = Utot + UpV\n\n");
  }

  if ( MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout ){

    printf("\n*******************************************************\n");
    printf("           Computational times (s) at MD =%2d            \n",MD_iter);
    printf("*******************************************************\n\n");

    printf("  DFT in total      = %10.5f\n\n",time0);
    printf("  Set_OLP_Kin       = %10.5f\n",step[OPENMX_TIME_OLP_KIN]);
    printf("  Set_Nonlocal      = %10.5f\n",step[OPENMX_TIME_NONLOCAL]);
    printf("  Set_ProExpn_VNA   = %10.5f\n",step[OPENMX_TIME_VNA]);
    printf("  Set_Hamiltonian   = %10.5f\n",step[OPENMX_TIME_HAMILTONIAN]);
    printf("  Poisson           = %10.5f\n",step[OPENMX_TIME_POISSON]);
    printf("  diagonalization   = %10.5f\n",step[OPENMX_TIME_DIAGONALIZATION]);
    printf("  Mixing_DM         = %10.5f\n",step[OPENMX_TIME_MIXING]);
    printf("  Force             = %10.5f\n",step[OPENMX_TIME_FORCE]);
    printf("  Total_Energy      = %10.5f\n",step[OPENMX_TIME_ENERGY]);
    printf("  Set_Aden_Grid     = %10.5f\n",step[OPENMX_TIME_ADEN]);
    printf("  Set_Orbitals_Grid = %10.5f\n",step[OPENMX_TIME_ORBITALS]);
    printf("  Set_Density_Grid  = %10.5f\n",step[OPENMX_TIME_DENSITY]);
    printf("  RestartFileDFT    = %10.5f\n",step[OPENMX_TIME_RESTART]);
    printf("  Mulliken_Charge   = %10.5f\n",step[OPENMX_TIME_MULLIKEN]);
    printf("  FFT(2D)_Density   = %10.5f\n",step[OPENMX_TIME_FFT]);
  }

  /* added by M.FUKUDA for flpq */
  /*****************************************************
                output files for flpq
   The correction:
   DFT.c
   iDM is added in calling TRAN_DFT(solver_states.band_col, )
   TRAN_DFT.c
   tran_prototypes.h
   flpq_dm.h
   out_openmx_lpq.c
   Allocate_DM_for_LPQ.c
   Cluster_DFT_Col_DMmu.c
   Cluster_DFT_NonCol_DMmu.c
   Band_DFT_Col_DMmu.c
   Band_DFT_NonCol_DMmu.c
   Input_std.c
  *****************************************************/

  if (flag_export_DM>0){

    if(flag_energy_range_DM>0){
      Allocate_DM_for_LPQ();

      if (Cnt_switch==0){

        switch (Solver) {

          case 1:
            /* not supported */
            break;

          case 2:

            if (SpinP_switch<=1){

              Cluster_DFT_Col_DMmu(memory_log, chemical, "scf",LSCF_iter,SpinP_switch,
                           ws->ko_col,H,OLP[0],DMmu,
                           ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
                           ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
                           ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
                           ws->CDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1);

            }

            else if (SpinP_switch==3){

              Cluster_DFT_NonCol_DMmu(memory_log, chemical, "scf",LSCF_iter,SpinP_switch,
                              ws->ko_noncol,H,iHNL,OLP[0],DMmu,iDMmu,
                              ws->MP,ws->is2,ws->ie2,
                              ws->Ss_Re,ws->Cs_Re,
                              ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
                              ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
                              ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1);
            }

            break;

          case 3:

            if (SpinP_switch<=1){
              //Band_DFT_Col_DM( Dos_Kgrid[0], Dos_Kgrid[1], Dos_Kgrid[2],
              //         SpinP_switch, H, iHNL, OLP[0] );
              //
              Band_DFT_Col_DMmu(memory_log, chemical, LSCF_iter,
				Kspace_grid1,Kspace_grid2,Kspace_grid3,
				SpinP_switch,H,iHNL,OLP[0],DMmu,
				ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,
				ws->H1,ws->S1,
				ws->CDM1,
				ws->EVec1_Cx,
				ws->Ss_Cx,
				ws->Cs_Cx,
				ws->Hs_Cx,
				ws->k_op,ws->T_k_op,ws->T_k_ID,
				ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				ws->myworld1,
				ws->NPROCS_ID1,
				ws->Comm_World1,
				ws->NPROCS_WD1,
				ws->Comm_World_StartID1,
				ws->MPI_CommWD1,
				ws->myworld2,
				ws->NPROCS_ID2,
				ws->NPROCS_WD2,
				ws->Comm_World2,
				ws->Comm_World_StartID2,
				ws->MPI_CommWD2);
            }
            else{
	      Band_DFT_NonCol_DMmu(memory_log, chemical, LSCF_iter,
				   Kspace_grid1,Kspace_grid2,Kspace_grid3,
				   SpinP_switch,H,iHNL,OLP[0],DMmu,iDMmu,
				   ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
				   ws->H1,
				   ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,
				   ws->EVec1_Cx,
				   ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,
				   ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
				   ws->k_op,ws->T_k_op,ws->T_k_ID,
				   ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				   ws->myworld1,
				   ws->NPROCS_ID1,
				   ws->Comm_World1,
				   ws->NPROCS_WD1,
				   ws->Comm_World_StartID1,
				   ws->MPI_CommWD1,
				   ws->myworld2,
				   ws->NPROCS_ID2,
				   ws->NPROCS_WD2,
				   ws->Comm_World2,
				   ws->Comm_World_StartID2,
				   ws->MPI_CommWD2);
            }

            break;

            case 4: break;
            case 5: break;
            case 6: break;
            case 7: break;
            case 8: break;
            case 9: break;
            case 10: break;
            case 11: break;
            case 12: break;

        } /* switch */
      } /* Cnt */
      else {

        switch (Solver) {

          case 1:
            /* not supported */
            break;

          case 2:
            if (SpinP_switch<=1){
              Cluster_DFT_Col_DMmu(memory_log, chemical, "scf",LSCF_iter,SpinP_switch,
                           ws->ko_col,CntH,CntOLP[0],DMmu,
                           ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
                           ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
                           ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
                           ws->CDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1);
            }
            else if (SpinP_switch==3){
                  /* not supported */
            }
            break;

          case 3:
            if (SpinP_switch<=1){
              Band_DFT_Col_DMmu(memory_log, chemical, LSCF_iter,
                              Kspace_grid1,Kspace_grid2,Kspace_grid3,
                              SpinP_switch,CntH,iCntHNL,CntOLP[0],DMmu,
                              ws->MP,ws->order_GA,ws->ko,ws->koS,ws->EIGEN_Band,
                              ws->H1,ws->S1,
                              ws->CDM1,
                              ws->EVec1_Cx,
                              ws->Ss_Cx,
                              ws->Cs_Cx,
                              ws->Hs_Cx,
                              ws->k_op,ws->T_k_op,ws->T_k_ID,
                              ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
                              ws->myworld1,
                              ws->NPROCS_ID1,
                              ws->Comm_World1,
                              ws->NPROCS_WD1,
                              ws->Comm_World_StartID1,
                              ws->MPI_CommWD1,
                              ws->myworld2,
                              ws->NPROCS_ID2,
                              ws->NPROCS_WD2,
                              ws->Comm_World2,
                              ws->Comm_World_StartID2,
                              ws->MPI_CommWD2);
            }
            else{
	      Band_DFT_NonCol_DMmu(memory_log, chemical, LSCF_iter,
				   Kspace_grid1,Kspace_grid2,Kspace_grid3,
				   SpinP_switch,CntH,iCntHNL,CntOLP[0],DMmu,iDMmu,
				   ws->MP,ws->order_GA,ws->ko_noncol,ws->koS,ws->EIGEN_Band,
				   ws->H1,
				   ws->Hs11_Cx,ws->Hs22_Cx,ws->Hs12_Cx,
				   ws->EVec1_Cx,
				   ws->Ss_Cx,ws->Cs_Cx,ws->Hs_Cx,
				   ws->Ss2_Cx,ws->Cs2_Cx,ws->Hs2_Cx,
				   ws->k_op,ws->T_k_op,ws->T_k_ID,
				   ws->T_KGrids1,ws->T_KGrids2,ws->T_KGrids3,
				   ws->myworld1,
				   ws->NPROCS_ID1,
				   ws->Comm_World1,
				   ws->NPROCS_WD1,
				   ws->Comm_World_StartID1,
				   ws->MPI_CommWD1,
				   ws->myworld2,
				   ws->NPROCS_ID2,
				   ws->NPROCS_WD2,
				   ws->Comm_World2,
				   ws->Comm_World_StartID2,
				   ws->MPI_CommWD2);
            }
            break;

            case 4: break;
            case 5: break;
            case 6: break;
            case 7: break;
            case 8: break;
            case 9: break;
            case 10: break;
            case 11: break;
            case 12: break;

        } /* switch */
      } /* Cnt */
    } /* if(flag_energy_range_DM>0) */

    if (MYID_MPI_COMM_WORLD==Host_ID){
      mkdir("OpenMX_LPQ_DM",0755);
    }

    if(flag_energy_range_DM>0){
      out_openmx_lpq(atomic, Cnt_kind,Calc_CntOrbital_ON,DMmu,iDMmu, local_basis);
      Free_Arrays_DM_for_LPQ();
    }
    else{
      out_openmx_lpq(atomic, Cnt_kind,Calc_CntOrbital_ON,DM[0],iDM[0], local_basis);
    }

  } /* if (flag_export_DM>0) */
  /* End addition by M.FUKUDA for flpq */

  /*****************************************************
         Calc. of Bloch waves at given k-points
  *****************************************************/

  if (bloch_mo) {
    if (Cnt_switch==0){
      if (!exx_outputs && Exact_Exchange_Active(exact_exchange)) {
        Exact_Exchange_Prepare_Outputs(exact_exchange, atomic, mpi_comm_level1);
        Exact_Exchange_End_Device_Phase(exact_exchange);
      }
      Band_DFT_MO(chemical, MO_Nkpoint, MO_kpoint, SpinP_switch, H, iHNL, OLP[0], exact_exchange);
      Exact_Exchange_Release_Outputs(exact_exchange);
    }
    else {
      Band_DFT_MO(chemical, MO_Nkpoint, MO_kpoint, SpinP_switch, CntH, iCntHNL, CntOLP[0], NULL);
    }
  }

  if (timings) {
    for (int slot=OPENMX_TIME_OLP_KIN; slot<=OPENMX_TIME_FFT; ++slot)
      timings->seconds[slot] += step[slot];
  }

  /* added by Chi-Cheng for unfolding */
  /*****************************************************
         Calc. of unfolded weight at given k-points
  *****************************************************/

  {
    const OpenMXUnfoldingInput *unfolding = openmx_core_unfolding(core);
    const OpenMXIoUnfolding *unfold = &unfolding->settings;

    if (unfold->enabled==1 && ((unfold->path_count>0) || (unfold->kpoint_count>0)) && (Solver==2 || Solver==3) ){
      if (Cnt_switch==0){
        Unfolding_Bands(unfolding, chemical, SpinP_switch, H, iHNL, OLP[0]);
      }
      else {
        Unfolding_Bands(unfolding, chemical, SpinP_switch, CntH, iCntHNL, CntOLP[0]);
      }
    }
  }
  /* end for unfolding */

  /*******************************************************************
     freeing of arrays for cluster and band calculations
  *******************************************************************/

  Last1:

  if      (Solver==2 && SpinP_switch<=1)  Allocate_Free_Cluster_Col(memory_log, ws, 2, electronic);
  else if (Solver==2 && SpinP_switch==3)  Allocate_Free_Cluster_NonCol(memory_log, ws, 2, electronic);
  else if (Solver==3 && SpinP_switch<=1)  Allocate_Free_Band_Col(memory_log, ws, 2, electronic);
  else if (Solver==3 && SpinP_switch==3)  Allocate_Free_Band_NonCol(ws, 2, core, electronic);
  else if (Solver==4 && SpinP_switch==3)  Allocate_Free_NEGF_NonCol(memory_log, ws, 2);
  else if (Solver==11){
    Divide_Conquer_LNO(solver_states.dclno,  "free",MD_iter,LSCF_iter,SucceedReadingDMfile,
		         H,iHNL,OLP[0],DM[0],EDM,Eele0,Eele1 , electronic, local_basis);
  }
  else if (Solver==12 && SpinP_switch<=1) Allocate_Free_Cluster_Col(memory_log, ws, 2, electronic);
  else if (Solver==12 && SpinP_switch==3) Allocate_Free_Cluster_NonCol(memory_log, ws, 2, electronic);

  /*********************************************************
                     XANES calculation
  *********************************************************/

  if ( (xanes_gs_fileout==1 || xanes_calc==1) && SpinP_switch<=1 ){

    char command[YOUSO10];

    if      (xanes_gs_fileout==1) sprintf(command,"lcaoout");
    else if (xanes_calc==1)       sprintf(command,"xanes");

    /* allocation of arrays */

    Allocate_Free_Cluster_Col(memory_log, ws, 1, electronic);

    /* call Cluster_DFT_Col */

    step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_Col(solver_states.cluster_col, atomic, command,1,SpinP_switch,
			     ws->ko_col,H,OLP[0],DM[0],EDM,
			     Eele0,Eele1,
			     ws->myworld1,ws->NPROCS_ID1,ws->Comm_World1,ws->NPROCS_WD1,
			     ws->Comm_World_StartID1,ws->MPI_CommWD1,ws->MP,ws->is2,ws->ie2,
			     ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,
			     ws->CDM1,ws->EDM1,ws->PDM1,ws->size_H1,ws->SP_NZeros,ws->SP_Atoms,ws->EVec1_Re,ws->Work1, electronic);

    /* freeing of arrays */

    Allocate_Free_Cluster_Col(memory_log, ws, 2, electronic);
  }

  else if ( (xanes_gs_fileout==1 || xanes_calc==1) && SpinP_switch==3 ){

    char command[YOUSO10];

    if      (xanes_gs_fileout==1) sprintf(command,"lcaoout");
    else if (xanes_calc==1)       sprintf(command,"xanes");

    /* allocation of arrays */

    Allocate_Free_Cluster_NonCol(memory_log, ws, 1, electronic);

    /* call Cluster_DFT_NonCol */

    step[OPENMX_TIME_DIAGONALIZATION] += Cluster_DFT_NonCol(solver_states.cluster_noncol, atomic, command,1,SpinP_switch,
				ws->ko_noncol,H,iHNL,OLP[0],DM[0],EDM,
				Eele0,Eele1,
				ws->MP,ws->is2,ws->ie2,
				ws->Ss_Re,ws->Cs_Re,
				ws->rHs11_Re,ws->rHs12_Re,ws->rHs22_Re,ws->iHs11_Re,ws->iHs12_Re,ws->iHs22_Re,
				ws->Ss2_Cx,ws->Hs2_Cx,ws->Cs2_Cx,
				ws->CDM1,ws->size_H1,ws->EVec1_NonCol,ws->Work1, electronic);

    /* freeing of arrays */

    Allocate_Free_Cluster_NonCol(memory_log, ws, 2, electronic);
  }

  /*********************************************************
          check if the calculation finished normally.
  *********************************************************/

  if (skip_postprocessing) goto release_dft_grid;
  char nanchar[300];

  /* check NormRD */

  sprintf(nanchar,"%8.4f",mixing_history->norm[0]);

  if (strstr(nanchar,"nan")!=NULL || strstr(nanchar,"NaN")!=NULL
   || strstr(nanchar,"inf")!=NULL || strstr(nanchar,"Inf")!=NULL){

    if (myid0==Host_ID){
      printf("The calculation was terminated due to the illegal SCF calculation.\n");
    }

    MPI_Finalize();
    exit(0);
  }

  /* check Utot */

  sprintf(nanchar,"%8.4f",thermo->total);

  if (strstr(nanchar,"nan")!=NULL || strstr(nanchar,"NaN")!=NULL
   || strstr(nanchar,"inf")!=NULL || strstr(nanchar,"Inf")!=NULL){

    if (myid0==Host_ID){
      printf("The calculation was terminated due to the illegal SCF calculation.\n");
    }

    MPI_Finalize();
    exit(0);
  }

  /* show a message about the SCF convergence */

  if (scf_convergence_flag==1){
    if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
      printf("\nThe SCF was achieved at MD=%4d\n",MD_iter);
    }
  }
  else{
    if (MYID_MPI_COMM_WORLD==Host_ID && 0<level_stdout){
      printf("\nThe SCF was not fully achieved at MD=%4d\n",MD_iter);
    }
  }

  /*********************************************************
                      freeing of arrays
  *********************************************************/

release_dft_grid:
  /* Separate the last Poisson use from grid release on all ranks. */
  MPI_Barrier(mpi_comm_level1);
  openmx_core_release_dft_grid(core);
  if (Cnt_switch==1) openmx_core_orbopt_end(core);

  if (Solver==4){

    if (SpinP_switch<=1) {
      TRAN_Deallocate_Lead_Region();
      TRAN_Deallocate_Cregion( SpinP_switch );
    }
    else{
      TRAN_Deallocate_Lead_Region_NC();
      TRAN_Deallocate_Cregion_NC( SpinP_switch );
    }

    TRAN_Deallocate_Electrode_Grid(Ngrid2);
  }

  Exact_Exchange_Finish_Report(exact_exchange, mpi_comm_level1);
  MPI_Barrier(mpi_comm_level1);

  return time0;
}

static void Read_SCF_keywords(OpenMXScfControl *control,OpenMXMixingSettings *mix)
{
  int myid,updated=0;
  int steps[2];
  double weights[4];
  MPI_Comm_rank(mpi_comm_level1,&myid);
  if (myid==Host_ID) {
    char path[sizeof(filepath)+sizeof(filename)+sizeof("_SCF_keywords")];
    snprintf(path,sizeof(path),"%s%s_SCF_keywords",filepath,filename);
    OpenMXScfOverrides values={control->max_iterations,mix->pulay_start,
        mix->minimum_weight,mix->maximum_weight,mix->kerker_factor,control->criterion};
    updated=openmx_io_read_scf_overrides(path,&values,stdout);
    if (updated>0) {
      printf("\n The keywords for SCF iteration are renewed by %s.\n",path);
      fflush(stdout);
      steps[0]=values.max_iterations;
      steps[1]=values.pulay_start;
      weights[0]=values.minimum_weight;
      weights[1]=values.maximum_weight;
      weights[2]=values.kerker_factor;
      weights[3]=values.criterion;
    } else if (updated<0) {
      fprintf(stderr,"Ignoring invalid SCF update in %s. Keeping previous settings.\n",path);
    }
  }

  MPI_Bcast(&updated,1,MPI_INT,Host_ID,mpi_comm_level1);
  if (updated<=0) return;
  /* Send typed fields without depending on C structure padding. */
  MPI_Bcast(steps,2,MPI_INT,Host_ID,mpi_comm_level1);
  MPI_Bcast(weights,4,MPI_DOUBLE,Host_ID,mpi_comm_level1);
  control->max_iterations=steps[0];
  mix->pulay_start=steps[1];
  mix->minimum_weight=weights[0];
  mix->maximum_weight=weights[1];
  mix->kerker_factor=weights[2];
  control->criterion=weights[3];
}

void Output_Energies_Forces(const OpenMXThermodynamicEnergies *thermo, const OpenMXBandEnergies *energies, const OpenMXEnergyComponents *components, FILE *fp)
{
  int ct_AN;
  double sumx,sumy,sumz;
  double AEx,AEy,AEz;

  fprintf(fp,"\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"                     Energies (Hartree)                    \n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"    Uatom                         = %20.14f\n",components->atomic_reference);
  fprintf(fp,"    Uele for   up-spin (OS)       = %20.14f\n",energies->os[0]);
  fprintf(fp,"    Uele for   up-spin (IS)       = %20.14f\n",energies->is[0]);
  fprintf(fp,"    Uele for down-spin (OS)       = %20.14f\n",energies->os[1]);
  fprintf(fp,"    Uele for down-spin (IS)       = %20.14f\n",energies->is[1]);
  fprintf(fp,"    Uxc for up-spin               = %20.14f\n",components->xc[0]);
  fprintf(fp,"    Uxc for down-spin             = %20.14f\n",components->xc[1]);
  fprintf(fp,"    UH0                           = %20.14f\n",components->hartree[0]);
  fprintf(fp,"    UH1                           = %20.14f\n",components->hartree[1]);
  fprintf(fp,"    UH2                           = %20.14f\n",UH2);
  fprintf(fp,"    Ucore                         = %20.14f\n",components->core);
  fprintf(fp,"    Udc  (Uxc+UH0+UH1+UH2+Ucore)  = %20.14f\n",Udc);
  fprintf(fp,"    Utot (Uele+Udc)               = %20.14f\n",thermo->total);
  fprintf(fp,"    Ucoh (Utot-Uatom)             = %20.14f\n",Ucoh);

  fprintf(fp,"\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"                  Energies/atom (Hartree)                  \n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"    Uatom                         = %20.14f\n",components->atomic_reference/atomnum);
  fprintf(fp,"    Uele for   up-spin (OS)       = %20.14f\n",energies->os[0]/atomnum);
  fprintf(fp,"    Uele for   up-spin (IS)       = %20.14f\n",energies->is[0]/atomnum);
  fprintf(fp,"    Uele for down-spin (OS)       = %20.14f\n",energies->os[1]/atomnum);
  fprintf(fp,"    Uele for down-spin (IS)       = %20.14f\n",energies->is[1]/atomnum);
  fprintf(fp,"    Uxc for up-spin               = %20.14f\n",components->xc[0]/atomnum);
  fprintf(fp,"    Uxc for down-spin             = %20.14f\n",components->xc[1]/atomnum);
  fprintf(fp,"    UH0                           = %20.14f\n",components->hartree[0]/atomnum);
  fprintf(fp,"    UH1                           = %20.14f\n",components->hartree[1]/atomnum);
  fprintf(fp,"    UH2                           = %20.14f\n",UH2/atomnum);
  fprintf(fp,"    Ucore                         = %20.14f\n",components->core/atomnum);
  fprintf(fp,"    Udc  (Uxc+UH0+UH1+UH2+Ucore)  = %20.14f\n",Udc/atomnum);
  fprintf(fp,"    Utot (Uele+Udc)               = %20.14f\n",thermo->total/atomnum);
  fprintf(fp,"    Ucoh (Utot-Uatom)             = %20.14f\n",Ucoh/atomnum);

  fprintf(fp,"\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"               Force on Atom (Hartree/bohr)                \n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"\n");

  fprintf(fp,"                   Fx            Fy            Fz\n");

  sumx = 0.0;
  sumy = 0.0;
  sumz = 0.0;

  for (ct_AN=1; ct_AN<=atomnum; ct_AN++){
    fprintf(fp,"   %i %i        %12.9f  %12.9f  %12.9f\n",
            ct_AN,WhatSpecies[ct_AN],
            -Gxyz[ct_AN][17],-Gxyz[ct_AN][18],-Gxyz[ct_AN][19]);

    sumx = sumx - Gxyz[ct_AN][17];
    sumy = sumy - Gxyz[ct_AN][18];
    sumz = sumz - Gxyz[ct_AN][19];
  }
  fprintf(fp,"\n");
  fprintf(fp,"   Sum of F   %12.9f  %12.9f  %12.9f\n",sumx,sumy,sumz);

  /****************************************************
                   Correction of Force
  ****************************************************/

  AEx = sumx/(double)atomnum;
  AEy = sumy/(double)atomnum;
  AEz = sumz/(double)atomnum;

  fprintf(fp,"\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"            Corrected Force on Atom (Hartree/bohr)         \n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"***********************************************************\n");
  fprintf(fp,"\n");

  fprintf(fp,"                   Fx            Fy            Fz\n");

  sumx = 0.0;
  sumy = 0.0;
  sumz = 0.0;

  for (ct_AN=1; ct_AN<=atomnum; ct_AN++){
    Gxyz[ct_AN][17] = Gxyz[ct_AN][17] + AEx;
    Gxyz[ct_AN][18] = Gxyz[ct_AN][18] + AEy;
    Gxyz[ct_AN][19] = Gxyz[ct_AN][19] + AEz;

    fprintf(fp,"   %i %i        %12.9f  %12.9f  %12.9f\n",
            ct_AN,WhatSpecies[ct_AN],
            -Gxyz[ct_AN][17],-Gxyz[ct_AN][18],-Gxyz[ct_AN][19]);

    sumx = sumx - Gxyz[ct_AN][17];
    sumy = sumy - Gxyz[ct_AN][18];
    sumz = sumz - Gxyz[ct_AN][19];
  }
  fprintf(fp,"\n");
  fprintf(fp,"   Sum of F   %12.9f  %12.9f  %12.9f\n",sumx,sumy,sumz);

}

static int Calc_optical_conductivities_dielectric_functions(
    OpenMXSolverInvocation *owner, void *data, double *elapsed)
{
  const DFTOpticalInput *input = data;
  const OpenMXAtomicViews *atomic = input->atomic;
  const OpenMXElectronicViews *electronic = input->electronic;
  const DFTSolverWorkspace *ws = input->workspace;
  const int myid0 = input->rank;
  OpenMXOpticalCalculation calc = {0};
  double *****H = electronic->H;
  double ****overlap = electronic->OLP[0];
  double *****iHNL = electronic->iHNL;

  double start, finish;
  dtime(&start);
  if (myid0 == Host_ID) printf("\n<Optical calculations start>\n");
  if (Solver == 2 || Solver == 3) {
    const int *grid = input->settings->grid;
    Initialize_optical(owner,input->settings,input->spin_mode,input->packing,atomic,input->local_basis,
                       input->contracted,electronic,&calc);

    if (Solver == 2) {
      Cluster_DFT_Optical_ScaLAPACK(&calc,atomic,"scf",1,ws->ko_col,H,iHNL,overlap,
          ws->myworld1,ws->NPROCS_WD1,ws->Comm_World_StartID1,ws->MPI_CommWD1,
          ws->is2,ws->ie2,ws->Ss_Re,ws->Cs_Re,ws->Hs_Re,ws->EVec1_Re);
    } else if (calc.spin_mode <= 1) {
      Band_DFT_Col_Optical_ScaLAPACK(&calc,grid[0],grid[1],grid[2]);
    } else {
      Band_DFT_NonCol_Optical(&calc,grid[0],grid[1],grid[2]);
    }
  }
  dtime(&finish);
  *elapsed = finish-start;
  if (myid0 == Host_ID) printf("<Optical calculations end, time=%7.5f (s)>\n",*elapsed);
  return 1;
}

static void Allocate_Free_Band_Col(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag, const OpenMXElectronicViews *electronic)
{
  double *****H=electronic->H;

  int ZERO=0, ONE=1,info,myid0,numprocs0,myid1,numprocs1,myid2,numprocs2;;
  int spinmax,i,j,k,ii,ij,ik,nblk_m,nblk_m2,wanA,spin,size_EVec1_Cx=0;
  int size_EVec1_guiding=0;
  double av_num;
  int ke,ks,n3;
  double tmp,tmp1;

  MPI_Barrier(mpi_comm_level1);
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);

  /********************************************
              allocation of arrays
  ********************************************/

  if (todo_flag==1){

    spinmax = SpinP_switch + 1;
    ws->Num_Comm_World1 = SpinP_switch + 1;

    ws->n = 0;
    for (i=1; i<=atomnum; i++){
      wanA = WhatSpecies[i];
      ws->n += Spe_Total_CNO[wanA];
    }
    ws->n2 = 2*ws->n;

    ws->is2 = (int*)malloc(sizeof(int)*numprocs0);
    ws->ie2 = (int*)malloc(sizeof(int)*numprocs0);

    ws->MP = (int*)malloc(sizeof(int)*List_YOUSO[1]);
    ws->order_GA = (int*)malloc(sizeof(int)*(List_YOUSO[1]+1));
    ws->My_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_Atoms = (int*)malloc(sizeof(int)*numprocs0);

    ws->ko = (double*)malloc(sizeof(double)*(ws->n+1));
    ws->koS = (double*)malloc(sizeof(double)*(ws->n+1));

    /* find size_H1 */

    ws->size_H1 = Get_OneD_HS_Col(0, H[0], &tmp, ws->MP, ws->order_GA, ws->My_NZeros, ws->SP_NZeros, ws->SP_Atoms);
    ws->H1 = (double*)malloc(sizeof(double)*ws->size_H1);
    ws->S1 = (double*)malloc(sizeof(double)*ws->size_H1);
    ws->CDM1 = (double*)malloc(sizeof(double)*ws->size_H1);
    ws->EDM1 = (double*)malloc(sizeof(double)*ws->size_H1);

    ws->T_knum = openmx_mgpu_band_kpoint_count(SpinP_switch,way_of_kpoint,
        Kspace_grid1,Kspace_grid2,Kspace_grid3,num_non_eq_kpt);
    if (!ws->T_knum) {
      fprintf(stderr,"DFT: invalid k-point grid extent\n");
      MPI_Abort(mpi_comm_level1,1);
      abort();
    }
    ws->k_op = (int***)malloc(sizeof(int**)*Kspace_grid1);
    for (i=0;i<Kspace_grid1; i++) {
      ws->k_op[i] = (int**)malloc(sizeof(int*)*Kspace_grid2);
      for (j=0;j<Kspace_grid2; j++) {
	ws->k_op[i][j] = (int*)malloc(sizeof(int)*Kspace_grid3);
      }
    }

    for (i=0; i<Kspace_grid1; i++) {
      for (j=0; j<Kspace_grid2; j++) {
	for (k=0; k<Kspace_grid3; k++) {
	  ws->k_op[i][j][k] = -999;
	}
      }
    }

    /* Added by N. Yamaguchi ***/

    if (way_of_kpoint==1){
      /* ***/

      for (i=0; i<Kspace_grid1; i++) {
	for (j=0; j<Kspace_grid2; j++) {
	  for (k=0; k<Kspace_grid3; k++) {

	    if ( ws->k_op[i][j][k]==-999 ) {

	      k_inversion(i,j,k,Kspace_grid1,Kspace_grid2,Kspace_grid3,&ii,&ij,&ik);

	      if ( i==ii && j==ij && k==ik ) {
		ws->k_op[i][j][k]    = 1;
	      }
	      else {
		ws->k_op[i][j][k]    = 2;
		ws->k_op[ii][ij][ik] = 0;
	      }
	    }

	  } /* k */
	} /* j */
      } /* i */

    } // end of if (way_of_kpoint==1)

    /* Added by N. Yamaguchi ***/

    else if (way_of_kpoint==3){

      for (i=0; i<Kspace_grid1; i++) {
        for (j=0; j<Kspace_grid2; j++) {
          for (k=0; k<Kspace_grid3; k++) {

            if ( ws->k_op[i][j][k]==-999 ) {
              if (i==0 || 2*i==Kspace_grid1){
                ii=i;
              } else {
                ii=Kspace_grid1-i;
              }
              if (j==0 || 2*j==Kspace_grid2){
                ij=j;
              } else {
                ij=Kspace_grid2-j;
              }
              if (k==0 || 2*k==Kspace_grid3){
                ik=k;
              } else {
                ik=Kspace_grid3-k;
              }
              if ((i==0 || 2*i==Kspace_grid1) && (j==0 || 2*j==Kspace_grid2) && (k==0 || 2*k==Kspace_grid3)){
                ws->k_op[i][j][k]    = 1;
              } else {
                ws->k_op[i][j][k]    = 2;
                ws->k_op[ii][ij][ik] = 0;
              }
            }
          } /* k */
        } /* j */
      } /* i */
    }
    /* ***/

    /* Postprocessors may rebuild the full mesh in the same buffers. */
    ws->band_capacity = way_of_kpoint==2
        ? openmx_band_grid_size(Kspace_grid1,Kspace_grid2,Kspace_grid3) : ws->T_knum;
    ws->T_KGrids1 = (double*)malloc(sizeof(double)*ws->band_capacity);
    ws->T_KGrids2 = (double*)malloc(sizeof(double)*ws->band_capacity);
    ws->T_KGrids3 = (double*)malloc(sizeof(double)*ws->band_capacity);
    ws->T_k_op    = (int*)malloc(sizeof(int)*ws->band_capacity);

    ws->T_k_ID    = (int**)malloc(sizeof(int*)*2);
    for (i=0; i<2; i++){
      ws->T_k_ID[i] = (int*)malloc(sizeof(int)*ws->band_capacity);
    }

    ws->EIGEN_Band = (double***)malloc(sizeof(double**)*spinmax);
    for (i=0; i<spinmax; i++){
      ws->EIGEN_Band[i] = (double**)malloc(sizeof(double*)*ws->band_capacity);
      for (j=0; j<ws->band_capacity; j++){
	ws->EIGEN_Band[i][j] = (double*)malloc(sizeof(double)*(ws->n+1));
	for (k=0; k<(ws->n+1); k++) ws->EIGEN_Band[i][j][k] = 1.0e+5;
      }
    }

    /***********************************************
      allocation of arrays for the first world
      and
      make the first level worlds
    ***********************************************/

    ws->NPROCS_ID1 = (int*)malloc(sizeof(int)*numprocs0);
    ws->Comm_World1 = (int*)malloc(sizeof(int)*numprocs0);
    ws->NPROCS_WD1 = (int*)malloc(sizeof(int)*ws->Num_Comm_World1);
    ws->Comm_World_StartID1 = (int*)malloc(sizeof(int)*ws->Num_Comm_World1);
    ws->MPI_CommWD1 = (MPI_Comm*)malloc(sizeof(MPI_Comm)*ws->Num_Comm_World1);

    Make_Comm_Worlds(mpi_comm_level1, myid0, numprocs0, ws->Num_Comm_World1, &ws->myworld1, ws->MPI_CommWD1,
		     ws->NPROCS_ID1, ws->Comm_World1, ws->NPROCS_WD1, ws->Comm_World_StartID1);

    MPI_Comm_size(ws->MPI_CommWD1[ws->myworld1],&numprocs1);
    MPI_Comm_rank(ws->MPI_CommWD1[ws->myworld1],&myid1);

    /***********************************************
        allocation of arrays for the second world
        and
        make the second level worlds
    ***********************************************/

    if (ws->T_knum<=numprocs1) ws->Num_Comm_World2 = ws->T_knum;
    else                   ws->Num_Comm_World2 = numprocs1;

    ws->NPROCS_ID2 = (int*)malloc(sizeof(int)*numprocs1);
    ws->Comm_World2 = (int*)malloc(sizeof(int)*numprocs1);
    ws->NPROCS_WD2 = (int*)malloc(sizeof(int)*ws->Num_Comm_World2);
    ws->Comm_World_StartID2 = (int*)malloc(sizeof(int)*ws->Num_Comm_World2);
    ws->MPI_CommWD2 = (MPI_Comm*)malloc(sizeof(MPI_Comm)*ws->Num_Comm_World2);

    Make_Comm_Worlds(ws->MPI_CommWD1[ws->myworld1], myid1, numprocs1, ws->Num_Comm_World2,
		     &ws->myworld2, ws->MPI_CommWD2, ws->NPROCS_ID2, ws->Comm_World2,
		     ws->NPROCS_WD2, ws->Comm_World_StartID2);

    MPI_Comm_size(ws->MPI_CommWD2[ws->myworld2],&numprocs2);
    MPI_Comm_rank(ws->MPI_CommWD2[ws->myworld2],&myid2);

    n3 = ws->n;
    av_num = (double)n3/(double)numprocs2;
    ke = (int)(av_num*(double)(myid2+1));
    ks = (int)(av_num*(double)myid2) + 1;
    if (myid2==0)             ks = 1;
    if (myid2==(numprocs2-1)) ke = n3;
    k = ke - ks + 2;

    ws->EVec1_Cx = (dcomplex**)malloc(sizeof(dcomplex*)*spinmax);
    for (spin=0; spin<spinmax; spin++){
      ws->EVec1_Cx[spin] = (dcomplex*)malloc(sizeof(dcomplex)*k*n3);
    }
    size_EVec1_Cx = spinmax*k*n3;

    /****************************************************
        setting for BLACS in the matrix size of nxn
    ****************************************************/

    Set_BLACS_variables( ws->MPI_CommWD2[ws->myworld2],numprocs2,myid2,ws->n,ws->n,&np_rows,&np_cols,&nblk,
                         &my_prow,&my_pcol,&na_rows,&na_cols,&bhandle2,&ictxt2,
                         &na_rows_max,&na_cols_max,descS );

    for (i=0; i<9; i++){ descH[i] = descS[i]; descC[i] = descS[i]; }
    ws->Ss_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows*na_cols);
    ws->Hs_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows*na_cols);
    ws->Cs_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows_max*na_cols_max);

    /* PrintMemory */

    if (openmx_memory_first(memory_log, __func__)) {
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: is2",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: ie2",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: MP",sizeof(int)*List_YOUSO[1]);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: order_GA",sizeof(int)*(List_YOUSO[1]+1));
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: My_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: SP_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: SP_Atoms",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: ko",sizeof(double)*(ws->n+1));
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: koS",sizeof(double)*(ws->n+1));
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: H1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: S1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: CDM1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: EDM1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: ko_op",sizeof(double)*Kspace_grid1*Kspace_grid2*Kspace_grid3);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: T_KGrids1",sizeof(double)*ws->band_capacity);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: T_KGrids2",sizeof(double)*ws->band_capacity);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: T_KGrids3",sizeof(double)*ws->band_capacity);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: T_k_ID",sizeof(int)*2*ws->band_capacity);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: EIGEN_Band",sizeof(double)*spinmax*ws->band_capacity*(ws->n+1));
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: NPROCS_ID1",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: Comm_World1",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: NPROCS_WD1",sizeof(int)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: Comm_World_StartID1",sizeof(int)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: MPI_CommWD1",sizeof(MPI_Comm)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: NPROCS_ID2",sizeof(int)*numprocs1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: Comm_World2",sizeof(int)*numprocs1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: NPROCS_WD2",sizeof(int)*ws->Num_Comm_World2);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: Comm_World_StartID2",sizeof(int)*ws->Num_Comm_World2);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: MPI_CommWD2",sizeof(MPI_Comm)*ws->Num_Comm_World2);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: EVec1_Cx",sizeof(dcomplex)*size_EVec1_Cx);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: Ss_Cx",sizeof(dcomplex)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: Hs_Cx",sizeof(dcomplex)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Band_Col: Cs_Cx",sizeof(dcomplex)*na_rows_max*na_cols_max);
    }

  } /* end of if (todo_flag==1) */

  /********************************************
               freeing of arrays
  ********************************************/

  if (todo_flag==2){

    spinmax = ws->Num_Comm_World1;

    free(ws->is2);
    free(ws->ie2);

    free(ws->MP);
    free(ws->order_GA);
    free(ws->My_NZeros);
    free(ws->SP_NZeros);
    free(ws->SP_Atoms);

    free(ws->ko);
    free(ws->koS);

    /* find size_H1 */

    free(ws->H1);
    free(ws->S1);
    free(ws->CDM1);
    free(ws->EDM1);

    for (i=0;i<Kspace_grid1; i++) {
      for (j=0;j<Kspace_grid2; j++) {
	free(ws->k_op[i][j]);
      }
      free(ws->k_op[i]);
    }
    free(ws->k_op);

    free(ws->T_KGrids1);
    free(ws->T_KGrids2);
    free(ws->T_KGrids3);
    free(ws->T_k_op);

    for (i=0; i<2; i++){
      free(ws->T_k_ID[i]);
    }
    free(ws->T_k_ID);

    for (i=0; i<spinmax; i++){
      for (j=0; j<ws->band_capacity; j++){
	free(ws->EIGEN_Band[i][j]);
      }
      free(ws->EIGEN_Band[i]);
    }
    free(ws->EIGEN_Band);

    /***********************************************
        allocation of arrays for the second world
        and
        make the second level worlds
    ***********************************************/

    MPI_Comm_size(ws->MPI_CommWD1[ws->myworld1],&numprocs1);

    if ( ws->Num_Comm_World2<=numprocs1 ) MPI_Comm_free(&ws->MPI_CommWD2[ws->myworld2]);

    free(ws->NPROCS_ID2);
    free(ws->Comm_World2);
    free(ws->NPROCS_WD2);
    free(ws->Comm_World_StartID2);
    free(ws->MPI_CommWD2);

    for (spin=0; spin<spinmax; spin++){
      free(ws->EVec1_Cx[spin]);
    }
    free(ws->EVec1_Cx);

    /***********************************************
      allocation of arrays for the first world
      and
      make the first level worlds
    ***********************************************/

    if ( ws->Num_Comm_World1<=numprocs0 ) MPI_Comm_free(&ws->MPI_CommWD1[ws->myworld1]);

    free(ws->NPROCS_ID1);
    free(ws->Comm_World1);
    free(ws->NPROCS_WD1);
    free(ws->Comm_World_StartID1);
    free(ws->MPI_CommWD1);

    /* ***************************************************
          setting for BLACS in the matrix size of n
    *************************************************** */

    free(ws->Ss_Cx);
    free(ws->Hs_Cx);
    free(ws->Cs_Cx);

    Cfree_blacs_system_handle(bhandle2);
    Cblacs_gridexit(ictxt2);

  } /* end of if (todo_flag==2) */

}

static OpenMXSpinSpiralOverlap *Allocate_Free_Band_NonCol(DFTSolverWorkspace *ws, int todo_flag, OpenMXCoreContext *core,
                                                       const OpenMXElectronicViews *electronic)
{
  OpenMXMemoryLog *memory_log = openmx_core_memory_log(core);
  double *****H=electronic->H;
  OpenMXSpinSpiralOverlap *spiral=NULL;

  int ZERO=0, ONE=1,info,myid0,numprocs0,myid1,numprocs1,myid2,numprocs2;;
  int spinmax,i,j,k,nblk_m,nblk_m2,wanA,spin,size_EVec1_Cx=0;
  double tmp,tmp1;

  MPI_Barrier(mpi_comm_level1);
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);

  /********************************************
              allocation of arrays
  ********************************************/

  if (todo_flag==1){

    spinmax = 1;
    ws->Num_Comm_World1 = 1;

    ws->n = 0;
    for (i=1; i<=atomnum; i++){
      wanA = WhatSpecies[i];
      if (Spe_Total_CNO[wanA]<0 || Spe_Total_CNO[wanA]>(INT_MAX-2)/2-ws->n) {
        fprintf(stderr,"DFT: invalid noncollinear band orbital count\n");
        MPI_Abort(mpi_comm_level1,1);
        abort();
      }
      ws->n += Spe_Total_CNO[wanA];
    }
    ws->n2 = 2*ws->n;

    if (GB_switch) {
      char error[256];
      OpenMXSpinSpiralMeshInput mesh={
        .mode=way_of_kpoint, .dimensions={Kspace_grid1,Kspace_grid2,Kspace_grid3},
        .shift=Shift_K_Point
      };
      if (mesh.mode==2) {
        mesh.special_count=num_non_eq_kpt;
        mesh.special[0]=NE_KGrids1;
        mesh.special[1]=NE_KGrids2;
        mesh.special[2]=NE_KGrids3;
        mesh.weights=NE_T_k_op;
      }
      spiral=openmx_core_prepare_spin_spiral(core,ws->n,&mesh,error,sizeof(error));
      if (!spiral) {
        fprintf(stderr,"DFT: %s\n",error);
        MPI_Abort(mpi_comm_level1,1);
        abort();
      }
    }

    ws->is2 = (int*)malloc(sizeof(int)*numprocs0);
    ws->ie2 = (int*)malloc(sizeof(int)*numprocs0);

    ws->MP = (int*)malloc(sizeof(int)*List_YOUSO[1]);
    ws->order_GA = (int*)malloc(sizeof(int)*(List_YOUSO[1]+1));
    ws->My_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_Atoms = (int*)malloc(sizeof(int)*numprocs0);

    ws->ko = (double*)malloc(sizeof(double)*(ws->n+1));
    ws->koS = (double*)malloc(sizeof(double)*(ws->n+1));
    ws->ko_noncol = (double*)malloc(sizeof(double)*(ws->n2+1));

    /* find size_H1 */

    ws->size_H1 = Get_OneD_HS_Col(0, H[0], &tmp, ws->MP, ws->order_GA, ws->My_NZeros, ws->SP_NZeros, ws->SP_Atoms);

    ws->H1 = (double*)malloc(sizeof(double)*ws->size_H1);

    /* No inversion reduction for noncollinear wave functions. Retain a
       full grid for the legacy polarization, CWF and DM postprocessors. */
    ws->T_knum = openmx_band_grid_size(Kspace_grid1,Kspace_grid2,Kspace_grid3);
    if (!ws->T_knum) {
      fprintf(stderr,"DFT: invalid k-point grid extent\n");
      MPI_Abort(mpi_comm_level1,1);
      abort();
    }
    ws->k_op = (int***)malloc(sizeof(int**)*Kspace_grid1);
    for (i=0;i<Kspace_grid1; i++) {
      ws->k_op[i] = (int**)malloc(sizeof(int*)*Kspace_grid2);
      for (j=0;j<Kspace_grid2; j++) {
        ws->k_op[i][j] = (int*)malloc(sizeof(int)*Kspace_grid3);
        for (k=0;k<Kspace_grid3; k++) ws->k_op[i][j][k] = 1;
      }
    }
    ws->band_capacity = ws->T_knum;
    ws->T_KGrids1 = (double*)malloc(sizeof(double)*ws->band_capacity);
    ws->T_KGrids2 = (double*)malloc(sizeof(double)*ws->band_capacity);
    ws->T_KGrids3 = (double*)malloc(sizeof(double)*ws->band_capacity);
    ws->T_k_op    = (int*)malloc(sizeof(int)*ws->band_capacity);

    ws->T_k_ID    = (int**)malloc(sizeof(int*)*2);
    for (i=0; i<2; i++){
      ws->T_k_ID[i] = (int*)malloc(sizeof(int)*ws->band_capacity);
    }

    ws->EIGEN_Band = (double***)malloc(sizeof(double**)*spinmax);
    for (i=0; i<spinmax; i++){
      ws->EIGEN_Band[i] = (double**)malloc(sizeof(double*)*ws->band_capacity);
      for (j=0; j<ws->band_capacity; j++){
	ws->EIGEN_Band[i][j] = (double*)malloc(sizeof(double)*(ws->n2+1));
	for (k=0; k<(ws->n2+1); k++) ws->EIGEN_Band[i][j][k] = 1.0e+5;
      }
    }

    /***********************************************
      allocation of arrays for the first world
      and
      make the first level worlds
    ***********************************************/

    ws->NPROCS_ID1 = (int*)malloc(sizeof(int)*numprocs0);
    ws->Comm_World1 = (int*)malloc(sizeof(int)*numprocs0);
    ws->NPROCS_WD1 = (int*)malloc(sizeof(int)*ws->Num_Comm_World1);
    ws->Comm_World_StartID1 = (int*)malloc(sizeof(int)*ws->Num_Comm_World1);
    ws->MPI_CommWD1 = (MPI_Comm*)malloc(sizeof(MPI_Comm)*ws->Num_Comm_World1);

    Make_Comm_Worlds(mpi_comm_level1, myid0, numprocs0, ws->Num_Comm_World1, &ws->myworld1, ws->MPI_CommWD1,
		     ws->NPROCS_ID1, ws->Comm_World1, ws->NPROCS_WD1, ws->Comm_World_StartID1);

    MPI_Comm_size(ws->MPI_CommWD1[ws->myworld1],&numprocs1);
    MPI_Comm_rank(ws->MPI_CommWD1[ws->myworld1],&myid1);

    /***********************************************
        allocation of arrays for the second world
        and
        make the second level worlds
    ***********************************************/

    if (ws->T_knum<=numprocs1) ws->Num_Comm_World2 = ws->T_knum;
    else                   ws->Num_Comm_World2 = numprocs1;

    ws->NPROCS_ID2 = (int*)malloc(sizeof(int)*numprocs1);
    ws->Comm_World2 = (int*)malloc(sizeof(int)*numprocs1);
    ws->NPROCS_WD2 = (int*)malloc(sizeof(int)*ws->Num_Comm_World2);
    ws->Comm_World_StartID2 = (int*)malloc(sizeof(int)*ws->Num_Comm_World2);
    ws->MPI_CommWD2 = (MPI_Comm*)malloc(sizeof(MPI_Comm)*ws->Num_Comm_World2);

    Make_Comm_Worlds(ws->MPI_CommWD1[ws->myworld1], myid1, numprocs1, ws->Num_Comm_World2,
		     &ws->myworld2, ws->MPI_CommWD2, ws->NPROCS_ID2, ws->Comm_World2,
		     ws->NPROCS_WD2, ws->Comm_World_StartID2);

    MPI_Comm_size(ws->MPI_CommWD2[ws->myworld2],&numprocs2);
    MPI_Comm_rank(ws->MPI_CommWD2[ws->myworld2],&myid2);

    double av_num;
    int ke,ks,n3;

    n3 = ws->n2;

    av_num = (double)n3/(double)numprocs2;
    ke = (int)(av_num*(double)(myid2+1));
    ks = (int)(av_num*(double)myid2) + 1;
    if (myid1==0)             ks = 1;
    if (myid1==(numprocs2-1)) ke = n3;
    k = ke - ks + 2;

    ws->EVec1_Cx = (dcomplex**)malloc(sizeof(dcomplex*)*spinmax);
    for (spin=0; spin<spinmax; spin++){
      ws->EVec1_Cx[spin] = (dcomplex*)malloc(sizeof(dcomplex)*k*n3);
    }
    size_EVec1_Cx = spinmax*k*n3;

    /****************************************************
          setting for BLACS in the matrix size of n
    ****************************************************/

    np_cols = (int)(sqrt((float)numprocs2));
    do{
      if((numprocs2%np_cols)==0) break;
      np_cols--;
    } while (np_cols>=2);
    np_rows = numprocs2/np_cols;

    nblk_m = NBLK;
    while((nblk_m*np_rows>ws->n || nblk_m*np_cols>ws->n) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&nblk,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    my_prow = myid2/np_cols;
    my_pcol = myid2%np_cols;

    na_rows = numroc_(&ws->n, &nblk, &my_prow, &ZERO, &np_rows);
    na_cols = numroc_(&ws->n, &nblk, &my_pcol, &ZERO, &np_cols );

    bhandle2 = Csys2blacs_handle(ws->MPI_CommWD2[ws->myworld2]);
    ictxt2 = bhandle2;
    Cblacs_gridinit(&ictxt2, "Row", np_rows, np_cols);

    ws->Ss_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows*na_cols);
    ws->Hs_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows*na_cols);

    MPI_Allreduce(&na_rows,&na_rows_max,1,MPI_INT,MPI_MAX,ws->MPI_CommWD2[ws->myworld2]);
    MPI_Allreduce(&na_cols,&na_cols_max,1,MPI_INT,MPI_MAX,ws->MPI_CommWD2[ws->myworld2]);
    ws->Cs_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows_max*na_cols_max);

    ws->Hs11_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows*na_cols);
    ws->Hs12_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows*na_cols);
    ws->Hs22_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows*na_cols);

    descinit_(descS, &ws->n, &ws->n, &nblk, &nblk, &ZERO, &ZERO, &ictxt2, &na_rows, &info);
    descinit_(descH, &ws->n, &ws->n, &nblk, &nblk, &ZERO, &ZERO, &ictxt2, &na_rows, &info);
    descinit_(descC, &ws->n, &ws->n, &nblk, &nblk, &ZERO, &ZERO, &ictxt2, &na_rows, &info);

    /****************************************************
          setting for BLACS in the matrix size of n2
    ****************************************************/

    int nblk_m2;

    np_cols2 = (int)(sqrt((float)numprocs2));
    do{
      if((numprocs2%np_cols2)==0) break;
      np_cols2--;
    } while (np_cols2>=2);
    np_rows2 = numprocs2/np_cols2;

    nblk_m2 = NBLK;
    while((nblk_m2*np_rows2>ws->n2 || nblk_m2*np_cols2>ws->n2) && (nblk_m2 > 1)){
      nblk_m2 /= 2;
    }
    if(nblk_m2<1) nblk_m2 = 1;

    MPI_Allreduce(&nblk_m2,&nblk2,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    my_prow2 = myid2/np_cols2;
    my_pcol2 = myid2%np_cols2;

    na_rows2 = numroc_(&ws->n2, &nblk2, &my_prow2, &ZERO, &np_rows2 );
    na_cols2 = numroc_(&ws->n2, &nblk2, &my_pcol2, &ZERO, &np_cols2 );

    bhandle1_2 = Csys2blacs_handle(ws->MPI_CommWD2[ws->myworld2]);
    ictxt1_2 = bhandle1_2;

    Cblacs_gridinit(&ictxt1_2, "Row", np_rows2, np_cols2);
    ws->Hs2_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows2*na_cols2);
    ws->Ss2_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows2*na_cols2);

    MPI_Allreduce(&na_rows2,&na_rows_max2,1,MPI_INT,MPI_MAX,ws->MPI_CommWD2[ws->myworld2]);
    MPI_Allreduce(&na_cols2,&na_cols_max2,1,MPI_INT,MPI_MAX,ws->MPI_CommWD2[ws->myworld2]);
    ws->Cs2_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows_max2*na_cols_max2);

    descinit_(descH2, &ws->n2,  &ws->n2,  &nblk2,  &nblk2,  &ZERO, &ZERO, &ictxt1_2, &na_rows2,  &info);
    descinit_(descC2, &ws->n2,  &ws->n2,  &nblk2,  &nblk2,  &ZERO, &ZERO, &ictxt1_2, &na_rows2,  &info);
    descinit_(descS2, &ws->n2,  &ws->n2,  &nblk2,  &nblk2,  &ZERO, &ZERO, &ictxt1_2, &na_rows2,  &info);

    /* PrintMemory */

    if (openmx_memory_first(memory_log, __func__)) {
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: is2",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: ie2",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: MP",sizeof(int)*List_YOUSO[1]);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: order_GA",sizeof(int)*(List_YOUSO[1]+1));
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: My_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: SP_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: SP_Atoms",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: ko",sizeof(double)*(ws->n+1));
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: koS",sizeof(double)*(ws->n+1));
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: ko_noncol",sizeof(double)*(ws->n2+1));
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: H1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: S1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: ko_op",sizeof(double)*Kspace_grid1*Kspace_grid2*Kspace_grid3);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: T_KGrids1",sizeof(double)*ws->band_capacity);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: T_KGrids2",sizeof(double)*ws->band_capacity);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: T_KGrids3",sizeof(double)*ws->band_capacity);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: T_k_ID",sizeof(int)*2*ws->band_capacity);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: EIGEN_Band",sizeof(double)*spinmax*ws->band_capacity*(ws->n2+1));
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: NPROCS_ID1",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Comm_World1",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: NPROCS_WD1",sizeof(int)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Comm_World_StartID1",sizeof(int)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: MPI_CommWD1",sizeof(MPI_Comm)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: NPROCS_ID2",sizeof(int)*numprocs1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Comm_World2",sizeof(int)*numprocs1);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: NPROCS_WD2",sizeof(int)*ws->Num_Comm_World2);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Comm_World_StartID2",sizeof(int)*ws->Num_Comm_World2);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: MPI_CommWD2",sizeof(MPI_Comm)*ws->Num_Comm_World2);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: EVec1_Cx",sizeof(dcomplex)*size_EVec1_Cx);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Ss_Cx",sizeof(dcomplex)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Hs_Cx",sizeof(dcomplex)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Cs_Cx",sizeof(dcomplex)*na_rows_max*na_cols_max);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Hs11_Cx",sizeof(dcomplex)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Hs12_Cx",sizeof(dcomplex)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Hs22_Cx",sizeof(dcomplex)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Hs2_Cx",sizeof(dcomplex)*na_rows2*na_cols2);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Ss2_Cx",sizeof(dcomplex)*na_rows2*na_cols2);
      openmx_memory_record(memory_log, "Allocate_Free_Band_NonCol: Cs2_Cx",sizeof(dcomplex)*na_rows_max2*na_cols_max2);
    }

  } /* if (todo_flag==1) */

  /********************************************
               freeing of arrays
  ********************************************/

  if (todo_flag==2){

    spinmax = ws->Num_Comm_World1;

    free(ws->is2);
    free(ws->ie2);

    free(ws->MP);
    free(ws->order_GA);
    free(ws->My_NZeros);
    free(ws->SP_NZeros);
    free(ws->SP_Atoms);

    free(ws->ko);
    free(ws->koS);
    free(ws->ko_noncol);

    free(ws->H1);

    for (i=0;i<Kspace_grid1; i++) {
      for (j=0;j<Kspace_grid2; j++) {
	free(ws->k_op[i][j]);
      }
      free(ws->k_op[i]);
    }
    free(ws->k_op);

    free(ws->T_KGrids1);
    free(ws->T_KGrids2);
    free(ws->T_KGrids3);
    free(ws->T_k_op);

    for (i=0; i<2; i++){
      free(ws->T_k_ID[i]);
    }
    free(ws->T_k_ID);

    for (i=0; i<spinmax; i++){
      for (j=0; j<ws->band_capacity; j++){
	free(ws->EIGEN_Band[i][j]);
      }
      free(ws->EIGEN_Band[i]);
    }
    free(ws->EIGEN_Band);

    /* ***************************************************
          setting for BLACS in the matrix size of n
    *************************************************** */

    free(ws->Ss_Cx);
    free(ws->Hs_Cx);
    free(ws->Cs_Cx);
    free(ws->Hs11_Cx);
    free(ws->Hs12_Cx);
    free(ws->Hs22_Cx);

    Cfree_blacs_system_handle(bhandle2);
    Cblacs_gridexit(ictxt2);

    /* ***************************************************
          setting for BLACS in the matrix size of n2
    *************************************************** */

    free(ws->Hs2_Cx);
    free(ws->Ss2_Cx);
    free(ws->Cs2_Cx);

    if (bhandle2 != bhandle1_2) Cfree_blacs_system_handle(bhandle1_2);
    Cblacs_gridexit(ictxt1_2);

    /***********************************************
        freeing of arrays for the second world
        and
        make the second level worlds
    ***********************************************/

    for (spin=0; spin<spinmax; spin++){
      free(ws->EVec1_Cx[spin]);
    }
    free(ws->EVec1_Cx);

    MPI_Comm_size(ws->MPI_CommWD1[ws->myworld1],&numprocs1);
    if ( ws->Num_Comm_World2<=numprocs1 ) MPI_Comm_free(&ws->MPI_CommWD2[ws->myworld2]);

    free(ws->MPI_CommWD2);
    free(ws->Comm_World_StartID2);
    free(ws->NPROCS_WD2);
    free(ws->Comm_World2);
    free(ws->NPROCS_ID2);

    /***********************************************
      freeing of arrays for the first world
      and
      make the first level worlds
    ***********************************************/

    if ( ws->Num_Comm_World1<=numprocs0 ) MPI_Comm_free(&ws->MPI_CommWD1[ws->myworld1]);

    free(ws->MPI_CommWD1);
    free(ws->Comm_World_StartID1);
    free(ws->NPROCS_WD1);
    free(ws->Comm_World1);
    free(ws->NPROCS_ID1);
    openmx_core_release_spin_spiral(core);
  }
  return spiral;
}

static void Allocate_Free_Cluster_Col(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag, const OpenMXElectronicViews *electronic)
{
  double *****H=electronic->H;

  int ZERO=0, ONE=1,info,myid0,numprocs0,myid1,numprocs1;
  int i,j,k,nblk_m,nblk_m2,wanA,spin,size_EVec1=0;
  double tmp,tmp1;

  MPI_Barrier(mpi_comm_level1);
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);

  /********************************************
              allocation of arrays
  ********************************************/

  if (todo_flag==1){

    ws->n = 0;
    for (i=1; i<=atomnum; i++){
      wanA  = WhatSpecies[i];
      ws->n += Spe_Total_CNO[wanA];
    }
    ws->n2 = ws->n*2;

    ws->MP = (int*)malloc(sizeof(int)*List_YOUSO[1]);
    ws->order_GA = (int*)malloc(sizeof(int)*(List_YOUSO[1]+1));
    ws->My_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_Atoms = (int*)malloc(sizeof(int)*numprocs0);

    ws->size_H1 = Get_OneD_HS_Col(0, H[0], &tmp, ws->MP, ws->order_GA, ws->My_NZeros, ws->SP_NZeros, ws->SP_Atoms);

    ws->CDM1 = (double*)malloc(sizeof(double)*ws->size_H1);
    ws->Work1 = (double*)malloc(sizeof(double)*ws->size_H1);
    ws->EDM1 = (double*)malloc(sizeof(double)*ws->size_H1);

    if (cal_partial_charge){
      ws->PDM1 = (double*)malloc(sizeof(double)*ws->size_H1);
    }

    ws->ko_col = (double**)malloc(sizeof(double*)*List_YOUSO[23]);
    for (i=0; i<List_YOUSO[23]; i++){
      ws->ko_col[i] = (double*)malloc(sizeof(double)*(ws->n+2));
      for (j=0; j<(ws->n+1); j++){
        ws->ko_col[i][j] = 1.0e+5;
      }
    }

    /***********************************************
        allocation of arrays for the first world
    ***********************************************/

    ws->Num_Comm_World1 = SpinP_switch + 1;

    ws->NPROCS_ID1 = (int*)malloc(sizeof(int)*numprocs0);
    ws->Comm_World1 = (int*)malloc(sizeof(int)*numprocs0);
    ws->NPROCS_WD1 = (int*)malloc(sizeof(int)*ws->Num_Comm_World1);
    ws->Comm_World_StartID1 = (int*)malloc(sizeof(int)*ws->Num_Comm_World1);
    ws->MPI_CommWD1 = (MPI_Comm*)malloc(sizeof(MPI_Comm)*ws->Num_Comm_World1);

    /***********************************************
             make the first level worlds
    ***********************************************/

    Make_Comm_Worlds(mpi_comm_level1, myid0, numprocs0, ws->Num_Comm_World1,
		     &ws->myworld1, ws->MPI_CommWD1, ws->NPROCS_ID1, ws->Comm_World1,
		     ws->NPROCS_WD1, ws->Comm_World_StartID1);

    /***********************************************
         for pallalel calculations in myworld1
    ***********************************************/

    MPI_Comm_size(ws->MPI_CommWD1[ws->myworld1],&numprocs1);
    MPI_Comm_rank(ws->MPI_CommWD1[ws->myworld1],&myid1);

    double av_num;
    int ke,ks;
    av_num = (double)ws->n/(double)numprocs1;
    ke = (int)(av_num*(double)(myid1+1));
    ks = (int)(av_num*(double)myid1) + 1;
    if (myid1==0)             ks = 1;
    if (myid1==(numprocs1-1)) ke = ws->n;
    k = ke - ks + 2;

    ws->EVec1_Re = (double**)malloc(sizeof(double*)*(SpinP_switch+1));
    for (spin=0; spin<(SpinP_switch+1); spin++){
      ws->EVec1_Re[spin] = (double*)malloc(sizeof(double)*k*ws->n);
    }
    size_EVec1 = (SpinP_switch+1)*k*ws->n;

    ws->is2 = (int*)malloc(sizeof(int)*numprocs1);
    ws->ie2 = (int*)malloc(sizeof(int)*numprocs1);

    /* setting for BLACS */

    np_cols = (int)(sqrt((float)numprocs1));
    do{
      if((numprocs1%np_cols)==0) break;
      np_cols--;
    } while (np_cols>=2);
    np_rows = numprocs1/np_cols;

    nblk_m = NBLK;
    while((nblk_m*np_rows>ws->n || nblk_m*np_cols>ws->n) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&nblk,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    my_prow = myid1/np_cols;
    my_pcol = myid1%np_cols;

    na_rows = numroc_(&ws->n, &nblk, &my_prow, &ZERO, &np_rows);
    na_cols = numroc_(&ws->n, &nblk, &my_pcol, &ZERO, &np_cols );

    bhandle1 = Csys2blacs_handle(ws->MPI_CommWD1[ws->myworld1]);
    ictxt1 = bhandle1;

    Cblacs_gridinit(&ictxt1, "Row", np_rows, np_cols);
    ws->Ss_Re = (double*)malloc(sizeof(double)*na_rows*na_cols);
    ws->Hs_Re = (double*)malloc(sizeof(double)*na_rows*na_cols);

    MPI_Allreduce(&na_rows,&na_rows_max,1,MPI_INT,MPI_MAX,ws->MPI_CommWD1[ws->myworld1]);
    MPI_Allreduce(&na_cols,&na_cols_max,1,MPI_INT,MPI_MAX,ws->MPI_CommWD1[ws->myworld1]);
    ws->Cs_Re = (double*)malloc(sizeof(double)*na_rows_max*na_cols_max);

    descinit_(descS, &ws->n,   &ws->n,   &nblk,  &nblk,  &ZERO, &ZERO, &ictxt1, &na_rows,  &info);
    descinit_(descH, &ws->n,   &ws->n,   &nblk,  &nblk,  &ZERO, &ZERO, &ictxt1, &na_rows,  &info);
    descinit_(descC, &ws->n,   &ws->n,   &nblk,  &nblk,  &ZERO, &ZERO, &ictxt1, &na_rows,  &info);

    /* PrintMemory */

    if (openmx_memory_first(memory_log, __func__)) {
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: MP",sizeof(int)*List_YOUSO[1]);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: order_GA",sizeof(int)*(List_YOUSO[1]+1));
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: My_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: SP_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: SP_Atoms",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: CDM1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Work1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: EDM1",sizeof(double)*ws->size_H1);
      if (cal_partial_charge){
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: PDM1",sizeof(double)*ws->size_H1);
      }

      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: ko_col",sizeof(double)*List_YOUSO[23]*(ws->n+2));
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: NPROCS_ID1",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Comm_World1",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: NPROCS_WD1",sizeof(int)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Comm_World_StartID1",sizeof(int)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: MPI_CommWD1",sizeof(MPI_Comm)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: EVec1_Re",sizeof(dcomplex)*size_EVec1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: is2",sizeof(int)*numprocs1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: ie2",sizeof(int)*numprocs1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Ss_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Hs_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Cs_Re",sizeof(double)*na_rows_max*na_cols_max);
    }


  } /* end of if (todo_flag==1) */

  /********************************************
               freeing of arrays
  ********************************************/

  if (todo_flag==2){

    /* setting for BLACS */

    openmx_gs2_grid_free(ictxt1);
    Cfree_blacs_system_handle(bhandle1);
    Cblacs_gridexit(ictxt1);

    free(ws->Cs_Re);
    free(ws->Hs_Re);
    free(ws->Ss_Re);

    /***********************************************
         for pallalel calculations in myworld1
    ***********************************************/

    free(ws->ie2);
    free(ws->is2);

    for (spin=0; spin<(SpinP_switch+1); spin++){
      free(ws->EVec1_Re[spin]);
    }
    free(ws->EVec1_Re);

    /***********************************************
       freeing of arrays for the first world
    ***********************************************/

    if ( ws->Num_Comm_World1<=numprocs0 ) MPI_Comm_free(&ws->MPI_CommWD1[ws->myworld1]);

    free(ws->MPI_CommWD1);
    free(ws->Comm_World_StartID1);
    free(ws->NPROCS_WD1);
    free(ws->Comm_World1);
    free(ws->NPROCS_ID1);

    for (i=0; i<List_YOUSO[23]; i++){
      free(ws->ko_col[i]);
    }
    free(ws->ko_col);

    if (cal_partial_charge){
      free(ws->PDM1);
    }

    free(ws->EDM1);
    free(ws->Work1);
    free(ws->CDM1);

    free(ws->SP_Atoms);
    free(ws->SP_NZeros);
    free(ws->My_NZeros);
    free(ws->order_GA);
    free(ws->MP);
  }
}

static void Allocate_Free_Cluster_NonCol(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag, const OpenMXElectronicViews *electronic)
{
  double *****H=electronic->H;

  int ZERO=0, ONE=1,info,size_EVec1=0;
  int i,j,k,nblk_m,nblk_m2,wanA,myid0,numprocs0,numprocs1;
  double tmp,tmp1;

  MPI_Barrier(mpi_comm_level1);
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);

  /********************************************
              allocation of arrays
  ********************************************/

  if (todo_flag==1){

    ws->n = 0;
    for (i=1; i<=atomnum; i++){
      wanA  = WhatSpecies[i];
      ws->n += Spe_Total_CNO[wanA];
    }
    ws->n2 = ws->n*2;

    ws->is2 = (int*)malloc(sizeof(int)*numprocs0);
    ws->ie2 = (int*)malloc(sizeof(int)*numprocs0);

    ws->MP = (int*)malloc(sizeof(int)*List_YOUSO[1]);
    ws->order_GA = (int*)malloc(sizeof(int)*(List_YOUSO[1]+1));
    ws->My_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_Atoms = (int*)malloc(sizeof(int)*numprocs0);
    ws->ko_noncol = (double*)malloc(sizeof(double)*(ws->n+1)*2);
    for (j=0; j<(ws->n+1); j++){
      ws->ko_noncol[j] = 1.0e+5;
    }

    ws->size_H1 = Get_OneD_HS_Col(0, H[0], &tmp, ws->MP, ws->order_GA, ws->My_NZeros, ws->SP_NZeros, ws->SP_Atoms);

    ws->CDM1 = (double*)malloc(sizeof(double)*ws->size_H1);
    ws->Work1 = (double*)malloc(sizeof(double)*ws->size_H1);

    double av_num;
    int ke,ks;
    av_num = (double)(ws->n*2)/(double)numprocs0;
    ke = (int)(av_num*(double)(myid0+1));
    ks = (int)(av_num*(double)myid0) + 1;
    if (myid0==0)             ks = 1;
    if (myid0==(numprocs0-1)) ke = ws->n*2;
    k = ke - ks + 2;
    ws->EVec1_NonCol = (dcomplex*)malloc(sizeof(dcomplex)*k*ws->n*2);
    size_EVec1 = k*ws->n*2;

    /****************************************************
          setting for BLACS in the matrix size of n
    ****************************************************/

    np_cols = (int)(sqrt((float)numprocs0));
    do{
      if((numprocs0%np_cols)==0) break;
      np_cols--;
    } while (np_cols>=2);
    np_rows = numprocs0/np_cols;

    nblk_m = NBLK;
    while((nblk_m*np_rows>ws->n || nblk_m*np_cols>ws->n) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&nblk,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    my_prow = myid0/np_cols;
    my_pcol = myid0%np_cols;

    na_rows = numroc_(&ws->n, &nblk, &my_prow, &ZERO, &np_rows);
    na_cols = numroc_(&ws->n, &nblk, &my_pcol, &ZERO, &np_cols );

    bhandle1 = Csys2blacs_handle(mpi_comm_level1);
    ictxt1 = bhandle1;

    Cblacs_gridinit(&ictxt1, "Row", np_rows, np_cols);
    ws->Ss_Re = (double*)malloc(sizeof(double)*na_rows*na_cols);
    ws->rHs11_Re = (double*)malloc(sizeof(double)*na_rows*na_cols);
    ws->rHs12_Re= (double*)malloc(sizeof(double)*na_rows*na_cols);
    ws->rHs22_Re = (double*)malloc(sizeof(double)*na_rows*na_cols);
    ws->iHs11_Re = (double*)malloc(sizeof(double)*na_rows*na_cols);
    ws->iHs12_Re = (double*)malloc(sizeof(double)*na_rows*na_cols);
    ws->iHs22_Re = (double*)malloc(sizeof(double)*na_rows*na_cols);

    MPI_Allreduce(&na_rows,&na_rows_max,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    MPI_Allreduce(&na_cols,&na_cols_max,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    ws->Cs_Re = (double*)malloc(sizeof(double)*na_rows_max*na_cols_max);

    descinit_(descS, &ws->n,  &ws->n,  &nblk,  &nblk,  &ZERO, &ZERO, &ictxt1, &na_rows,  &info);
    descinit_(descH, &ws->n,  &ws->n,  &nblk,  &nblk,  &ZERO, &ZERO, &ictxt1, &na_rows,  &info);
    descinit_(descC, &ws->n,  &ws->n,  &nblk,  &nblk,  &ZERO, &ZERO, &ictxt1, &na_rows,  &info);

    /*****************************************************
       setting for BLACS in the matrix size of n2
    *****************************************************/

    np_cols2 = (int)(sqrt((float)numprocs0));
    do{
      if((numprocs0%np_cols2)==0) break;
      np_cols2--;
    } while (np_cols2>=2);
    np_rows2 = numprocs0/np_cols2;

    nblk_m2 = NBLK;
    while((nblk_m2*np_rows2>ws->n2 || nblk_m2*np_cols2>ws->n2) && (nblk_m2 > 1)){
      nblk_m2 /= 2;
    }
    if(nblk_m2<1) nblk_m2 = 1;

    MPI_Allreduce(&nblk_m2,&nblk2,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    my_prow2 = myid0/np_cols2;
    my_pcol2 = myid0%np_cols2;

    na_rows2 = numroc_(&ws->n2, &nblk2, &my_prow2, &ZERO, &np_rows2 );
    na_cols2 = numroc_(&ws->n2, &nblk2, &my_pcol2, &ZERO, &np_cols2 );

    bhandle1_2 = Csys2blacs_handle(mpi_comm_level1);
    ictxt1_2 = bhandle1_2;

    Cblacs_gridinit(&ictxt1_2, "Row", np_rows2, np_cols2);
    ws->Hs2_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows2*na_cols2);
    ws->Ss2_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows2*na_cols2);

    MPI_Allreduce(&na_rows2,&na_rows_max2,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    MPI_Allreduce(&na_cols2,&na_cols_max2,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    ws->Cs2_Cx = (dcomplex*)malloc(sizeof(dcomplex)*na_rows_max2*na_cols_max2);

    descinit_(descH2, &ws->n2,  &ws->n2,  &nblk2,  &nblk2,  &ZERO, &ZERO, &ictxt1_2, &na_rows2,  &info);
    descinit_(descC2, &ws->n2,  &ws->n2,  &nblk2,  &nblk2,  &ZERO, &ZERO, &ictxt1_2, &na_rows2,  &info);
    descinit_(descS2, &ws->n2,  &ws->n2,  &nblk2,  &nblk2,  &ZERO, &ZERO, &ictxt1_2, &na_rows2,  &info);

    /* PrintMemory */

    if (openmx_memory_first(memory_log, __func__)) {
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: is2",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: ie2",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: MP",sizeof(int)*List_YOUSO[1]);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: order_GA",sizeof(int)*(List_YOUSO[1]+1));
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: My_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: SP_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: SP_Atoms",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: ko_col",sizeof(double)*(ws->n+1)*2);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: CDM1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Work1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: EVec1_NonCol",sizeof(dcomplex)*size_EVec1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Ss_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: rHs11_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: rHs12_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: rHs22_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: iHs11_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: iHs12_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: iHs22_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Cs_Re",sizeof(double)*na_rows_max*na_cols_max);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Hs2_Cx",sizeof(double)*na_rows2*na_cols2);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Ss2_Cx",sizeof(double)*na_rows2*na_cols2);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col: Cs2_Cx",sizeof(double)*na_rows_max2*na_cols_max2);
    }

  } /* if (todo_flag==1) */

  /********************************************
               freeing of arrays
  ********************************************/

  if (todo_flag==2){

    free(ws->is2);
    free(ws->ie2);
    free(ws->MP);
    free(ws->order_GA);
    free(ws->My_NZeros);
    free(ws->SP_NZeros);
    free(ws->SP_Atoms);
    free(ws->ko_noncol);
    free(ws->CDM1);
    free(ws->Work1);
    free(ws->EVec1_NonCol);

    /* ***************************************************
       setting for BLACS in the matrix size of n
       *************************************************** */

    free(ws->Ss_Re);
    free(ws->rHs11_Re);
    free(ws->rHs12_Re);
    free(ws->rHs22_Re);
    free(ws->iHs11_Re);
    free(ws->iHs12_Re);
    free(ws->iHs22_Re);
    free(ws->Cs_Re);

    openmx_gs2_grid_free(ictxt1);
    Cfree_blacs_system_handle(bhandle1);
    Cblacs_gridexit(ictxt1);

    /* ***************************************************
       setting for BLACS in the matrix size of n2
       *************************************************** */

    free(ws->Hs2_Cx);
    free(ws->Ss2_Cx);
    free(ws->Cs2_Cx);

    openmx_gs2_grid_free(ictxt1_2);
    if (bhandle1 != bhandle1_2) Cfree_blacs_system_handle(bhandle1_2);
    Cblacs_gridexit(ictxt1_2);
  }
}

static void Allocate_Free_Cluster_Col_LNO(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag, const OpenMXElectronicViews *electronic)
{
  double *****H=electronic->H;

  int ZERO=0, ONE=1,info,myid0,numprocs0,myid1,numprocs1;
  int i,k,nblk_m,nblk_m2,wanA,spin,size_EVec1=0;
  double tmp,tmp1;

  MPI_Barrier(mpi_comm_level1);
  MPI_Comm_size(mpi_comm_level1,&numprocs0);
  MPI_Comm_rank(mpi_comm_level1,&myid0);

  /********************************************
              allocation of arrays
  ********************************************/

  if (todo_flag==1){

    /* find the number of basis functions */

    ws->n = 0;
    for (i=1; i<=atomnum; i++){
      wanA  = WhatSpecies[i];
      ws->n += Spe_Total_CNO[wanA];
    }
    ws->n2 = ws->n*2;

    /* find the number of LNOs */

    ws->TNum_LNOs = 0;
    for (i=1; i<=atomnum; i++){
      wanA  = WhatSpecies[i];
      ws->TNum_LNOs += LNOs_Num_predefined[wanA];
    }

    /* allocation of arrays */

    ws->MP = (int*)malloc(sizeof(int)*List_YOUSO[1]);
    ws->order_GA = (int*)malloc(sizeof(int)*(List_YOUSO[1]+1));
    ws->My_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_NZeros = (int*)malloc(sizeof(int)*numprocs0);
    ws->SP_Atoms = (int*)malloc(sizeof(int)*numprocs0);

    ws->size_H1 = Get_OneD_HS_Col(0, H[0], &tmp, ws->MP, ws->order_GA, ws->My_NZeros, ws->SP_NZeros, ws->SP_Atoms);

    ws->CDM1 = (double*)malloc(sizeof(double)*ws->size_H1);
    ws->Work1 = (double*)malloc(sizeof(double)*ws->size_H1);
    ws->EDM1 = (double*)malloc(sizeof(double)*ws->size_H1);

    if (cal_partial_charge){
      ws->PDM1 = (double*)malloc(sizeof(double)*ws->size_H1);
    }

    ws->ko_col = (double**)malloc(sizeof(double*)*List_YOUSO[23]);
    for (i=0; i<List_YOUSO[23]; i++){
      ws->ko_col[i] = (double*)malloc(sizeof(double)*(ws->TNum_LNOs+2));
    }

    /***********************************************
        allocation of arrays for the first world
    ***********************************************/

    ws->Num_Comm_World1 = SpinP_switch + 1;

    ws->NPROCS_ID1 = (int*)malloc(sizeof(int)*numprocs0);
    ws->Comm_World1 = (int*)malloc(sizeof(int)*numprocs0);
    ws->NPROCS_WD1 = (int*)malloc(sizeof(int)*ws->Num_Comm_World1);
    ws->Comm_World_StartID1 = (int*)malloc(sizeof(int)*ws->Num_Comm_World1);
    ws->MPI_CommWD1 = (MPI_Comm*)malloc(sizeof(MPI_Comm)*ws->Num_Comm_World1);

    /***********************************************
             make the first level worlds
    ***********************************************/

    Make_Comm_Worlds(mpi_comm_level1, myid0, numprocs0, ws->Num_Comm_World1,
		     &ws->myworld1, ws->MPI_CommWD1, ws->NPROCS_ID1, ws->Comm_World1,
		     ws->NPROCS_WD1, ws->Comm_World_StartID1);

    /***********************************************
         for pallalel calculations in myworld1
    ***********************************************/

    MPI_Comm_size(ws->MPI_CommWD1[ws->myworld1],&numprocs1);
    MPI_Comm_rank(ws->MPI_CommWD1[ws->myworld1],&myid1);

    double av_num;
    int ke,ks;
    av_num = (double)ws->TNum_LNOs/(double)numprocs1;
    ke = (int)(av_num*(double)(myid1+1));
    ks = (int)(av_num*(double)myid1) + 1;
    if (myid1==0)             ks = 1;
    if (myid1==(numprocs1-1)) ke = ws->TNum_LNOs;
    k = ke - ks + 2;

    ws->EVec1_Re = (double**)malloc(sizeof(double*)*(SpinP_switch+1));
    for (spin=0; spin<(SpinP_switch+1); spin++){
      ws->EVec1_Re[spin] = (double*)malloc(sizeof(double)*k*ws->TNum_LNOs);
    }
    size_EVec1 = (SpinP_switch+1)*k*ws->TNum_LNOs;

    ws->is2 = (int*)malloc(sizeof(int)*numprocs1);
    ws->ie2 = (int*)malloc(sizeof(int)*numprocs1);

    /* setting for BLACS */

    np_cols = (int)(sqrt((float)numprocs1));
    do{
      if((numprocs1%np_cols)==0) break;
      np_cols--;
    } while (np_cols>=2);
    np_rows = numprocs1/np_cols;

    nblk_m = NBLK;
    while((nblk_m*np_rows>ws->TNum_LNOs || nblk_m*np_cols>ws->TNum_LNOs) && (nblk_m > 1)){
      nblk_m /= 2;
    }
    if(nblk_m<1) nblk_m = 1;

    MPI_Allreduce(&nblk_m,&nblk,1,MPI_INT,MPI_MIN,mpi_comm_level1);

    my_prow = myid1/np_cols;
    my_pcol = myid1%np_cols;

    na_rows = numroc_(&ws->TNum_LNOs, &nblk, &my_prow, &ZERO, &np_rows);
    na_cols = numroc_(&ws->TNum_LNOs, &nblk, &my_pcol, &ZERO, &np_cols );

    bhandle1 = Csys2blacs_handle(ws->MPI_CommWD1[ws->myworld1]);
    ictxt1 = bhandle1;

    Cblacs_gridinit(&ictxt1, "Row", np_rows, np_cols);

    ws->Ss_LNO_Re = (double**)malloc(sizeof(double*)*(SpinP_switch+1));
    for (spin=0; spin<(SpinP_switch+1); spin++){
      ws->Ss_LNO_Re[spin] = (double*)malloc(sizeof(double)*na_rows*na_cols);
    }

    ws->Hs_Re = (double*)malloc(sizeof(double)*na_rows*na_cols);

    MPI_Allreduce(&na_rows,&na_rows_max,1,MPI_INT,MPI_MAX,ws->MPI_CommWD1[ws->myworld1]);
    MPI_Allreduce(&na_cols,&na_cols_max,1,MPI_INT,MPI_MAX,ws->MPI_CommWD1[ws->myworld1]);
    ws->Cs_Re = (double*)malloc(sizeof(double)*na_rows_max*na_cols_max);

    descinit_(descS, &ws->TNum_LNOs,   &ws->TNum_LNOs,   &nblk,  &nblk,  &ZERO, &ZERO, &ictxt1, &na_rows,  &info);
    descinit_(descH, &ws->TNum_LNOs,   &ws->TNum_LNOs,   &nblk,  &nblk,  &ZERO, &ZERO, &ictxt1, &na_rows,  &info);
    descinit_(descC, &ws->TNum_LNOs,   &ws->TNum_LNOs,   &nblk,  &nblk,  &ZERO, &ZERO, &ictxt1, &na_rows,  &info);

    /* PrintMemory */

    if (openmx_memory_first(memory_log, __func__)) {
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: MP",sizeof(int)*List_YOUSO[1]);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: order_GA",sizeof(int)*(List_YOUSO[1]+1));
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: My_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: SP_NZeros",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: SP_Atoms",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: CDM1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: Work1",sizeof(double)*ws->size_H1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: EDM1",sizeof(double)*ws->size_H1);
      if (cal_partial_charge){
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: PDM1",sizeof(double)*ws->size_H1);
      }

      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: ko_col",sizeof(double)*List_YOUSO[23]*(ws->n+2));
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: NPROCS_ID1",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: Comm_World1",sizeof(int)*numprocs0);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: NPROCS_WD1",sizeof(int)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: Comm_World_StartID1",sizeof(int)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: MPI_CommWD1",sizeof(MPI_Comm)*ws->Num_Comm_World1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: EVec1_Re",sizeof(dcomplex)*size_EVec1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: is2",sizeof(int)*numprocs1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: ie2",sizeof(int)*numprocs1);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: Ss_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: Hs_Re",sizeof(double)*na_rows*na_cols);
      openmx_memory_record(memory_log, "Allocate_Free_Cluster_Col_LNO: Cs_Re",sizeof(double)*na_rows_max*na_cols_max);
    }


  } /* end of if (todo_flag==1) */

  /********************************************
               freeing of arrays
  ********************************************/

  if (todo_flag==2){

    /* setting for BLACS */

    Cfree_blacs_system_handle(bhandle1);
    Cblacs_gridexit(ictxt1);

    free(ws->Cs_Re);
    free(ws->Hs_Re);

    for (spin=0; spin<(SpinP_switch+1); spin++){
      free(ws->Ss_LNO_Re[spin]);
    }
    free(ws->Ss_LNO_Re);

    /***********************************************
         for pallalel calculations in myworld1
    ***********************************************/

    free(ws->ie2);
    free(ws->is2);

    for (spin=0; spin<(SpinP_switch+1); spin++){
      free(ws->EVec1_Re[spin]);
    }
    free(ws->EVec1_Re);

    /***********************************************
       freeing of arrays for the first world
    ***********************************************/

    if ( ws->Num_Comm_World1<=numprocs0 ) MPI_Comm_free(&ws->MPI_CommWD1[ws->myworld1]);

    free(ws->MPI_CommWD1);
    free(ws->Comm_World_StartID1);
    free(ws->NPROCS_WD1);
    free(ws->Comm_World1);
    free(ws->NPROCS_ID1);

    for (i=0; i<List_YOUSO[23]; i++){
      free(ws->ko_col[i]);
    }
    free(ws->ko_col);

    if (cal_partial_charge){
      free(ws->PDM1);
    }

    free(ws->EDM1);
    free(ws->Work1);
    free(ws->CDM1);

    free(ws->SP_Atoms);
    free(ws->SP_NZeros);
    free(ws->My_NZeros);
    free(ws->order_GA);
    free(ws->MP);
  }
}

static void Allocate_Free_NEGF_NonCol(OpenMXMemoryLog *memory_log, DFTSolverWorkspace *ws, int todo_flag)
{
  int i,wanA;

  MPI_Barrier(mpi_comm_level1);

  /********************************************
              allocation of arrays
  ********************************************/

  if (todo_flag==1){

    ws->n = 0;
    for (i=1; i<=atomnum; i++){
      wanA = WhatSpecies[i];
      ws->n += Spe_Total_CNO[wanA];
    }

    ws->koS = (double*)malloc(sizeof(double)*(ws->n+1));

    ws->S_Band = (dcomplex**)malloc(sizeof(dcomplex*)*(ws->n+1));
    for (i=0; i<ws->n+1; i++){
      ws->S_Band[i] = (dcomplex*)malloc(sizeof(dcomplex)*(ws->n+1));
    }

    /* PrintMemory */

    if (openmx_memory_first(memory_log, __func__)) {
      openmx_memory_record(memory_log, "Allocate_Free_NEGF_NonCol: koS",sizeof(double)*(ws->n+1));
      openmx_memory_record(memory_log, "Allocate_Free_NEGF_NonCol: S_Band",sizeof(dcomplex)*(ws->n+1)*(ws->n+1));
    }

  } /* end of if (todo_flag==1) */

  /********************************************
               freeing of arrays
  ********************************************/

  if (todo_flag==2){

    free(ws->koS);

    for (i=0; i<ws->n+1; i++){
      free(ws->S_Band[i]);
    }
    free(ws->S_Band);
  }
}

static OpenMXDFTGrid *Prepare_GridData(OpenMXCoreContext *core,const OpenMXMixingHistory *history)
{
  OpenMXMemoryLog *memory_log = openmx_core_memory_log(core);
  char error[256];
  const int density=openmx_scf_mixes_density_grid(history->settings.method);
  MPI_Barrier(mpi_comm_level1);
  OpenMXDFTGrid *grid=openmx_core_prepare_dft_grid(core,density ? history->reciprocal_slots : 0,
      SpinP_switch,My_Max_NumGridB,My_NumGridB_CB,error,sizeof(error));
  if (!grid) {
    fprintf(stderr,"DFT: %s\n",error);
    MPI_Abort(mpi_comm_level1,1);
    abort();
  }

  if (grid->first_use && openmx_memory_enabled(memory_log)) {
    const size_t row=sizeof(double)*(size_t)My_Max_NumGridB;
    openmx_memory_record(memory_log, "Allocate_Free_GridData: ReVk",row);
    openmx_memory_record(memory_log, "Allocate_Free_GridData: ImVk",row);
    if (density) {
      const OpenMXReciprocalPlane *plane=&grid->density.real;
      const size_t rows=plane->slots*plane->spins;
      const size_t residual=sizeof(double)*rows*plane->points;
      openmx_memory_record(memory_log, "Allocate_Free_GridData: ReRhoAtomk",row);
      openmx_memory_record(memory_log, "Allocate_Free_GridData: ImRhoAtomk",row);
      openmx_memory_record(memory_log, "Allocate_Free_GridData: ReRhok",row*rows);
      openmx_memory_record(memory_log, "Allocate_Free_GridData: ImRhok",row*rows);
      openmx_memory_record(memory_log, "Allocate_Free_GridData: Residual_ReRhok",residual);
      openmx_memory_record(memory_log, "Allocate_Free_GridData: Residual_ImRhok",residual);
    }
  }
  return grid;
}
