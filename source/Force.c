/**********************************************************************
  Force.c:

     Force.c is a subroutine to calculate force on atoms.

  Log of Force.c:

     22/Nov/2001  Released by T. Ozaki
     18/Apr/2013  Force3() modified by A.M. Ito

***********************************************************************/

#include "mpi.h"
#include "openmx_projector_exchange.h"
#include "openmx_common.h"
#include "openmx_xc.h"
#include "openmx_env.h"
#include "openmx_force_workspace.h"
#include "openmx_hubbard_dual_force.h"
#include "openmx_force_vna_halo.h"
#include "openmx_force_vna_case2.h"
#include "openmx_core_force_recovery.h"
#include "openmx_orbitals.h"
#include "openmx_core_vna_matrix.h"
#include "openmx_gpu_workers.h"
#include "openmx_force_checked.h"
#include "openmx_gpu_views.h"
#include "openmx_gpu_task.h"
#include "openmx_mgpu_runtime.h"
#include "openmx_gpu_bilinear.h"
#include "openmx_host_memory.h"
#include "openmx_host_simd.h"
#include "openmx_core_force_simd.h"
#include "openmx_core_orbitals_simd.h"
#include <math.h>
#include <omp.h>
#if OPENMX_GPU_HIP
#include "openmx_target.h"
#include "set_hip_default_device_from_local_rank.h"
#else
#include "set_cuda_default_device_from_local_rank.h"
#include <openacc.h>
#define Force_upload acc_memcpy_to_device
#define Force_download acc_memcpy_from_device
#define Force_device_alloc acc_malloc
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#if OPENMX_GPU_HIP
extern int openmx_gpu_is_apu(void);
extern int openmx_gpu_fp32_fp64_ratio(void);

/* Device-memory compatibility helpers for the OpenACC arenas used by the
   NVIDIA implementation.  The AMD port keeps their explicit device-pointer
   layout and backs it directly with HIP allocations and copies. */
static void *Force_device_alloc(size_t bytes)
{
    void *ptr = NULL;
    if (bytes == 0) bytes = 1;
    if (hipMalloc(&ptr, bytes) != hipSuccess) {
        /* Every caller handles NULL (a host path, a retry or a wait), so the
           failure is consumed here: HIP keeps it as the sticky last error,
           and a later kernel-launch check elsewhere must not see it. */
        (void)hipGetLastError();
        return NULL;
    }
    return ptr;
}

static void Force_upload(void *dst, const void *src, size_t bytes)
{
    if (bytes != 0 && hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice) != hipSuccess)
        openmx_gpu_fatal("Force: HIP memory copy failed", __FILE__, __LINE__);
}

static void Force_download(void *dst, const void *src, size_t bytes)
{
    if (bytes != 0 && hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost) != hipSuccess)
        openmx_gpu_fatal("Force: HIP memory copy failed", __FILE__, __LINE__);
}
#endif /* OPENMX_GPU_HIP */
#include <string.h>
#include <time.h>

#define measure_time 0

#define NVHPC_VERSION ( __NVCOMPILER_MAJOR__ * 10000 \
                       + __NVCOMPILER_MINOR__ * 100   \
                       + __NVCOMPILER_PATCHLEVEL__ )

#if OPENMX_GPU_HIP
static int Force_gpu_default_enabled(void)
{
    return openmx_gpu_is_apu() ? 0 : 1;
}
#endif

/* Stage-specific overrides inherit OPENMX_FORCE_GPU. The HIP default
   depends on whether the device shares memory with the host. */
static int Force_gpu_stage_default(void)
{
#if OPENMX_GPU_HIP
    return openmx_env_flag_at(OPENMX_ENV_FORCE_GPU, Force_gpu_default_enabled());
#else
    return openmx_env_flag_at(OPENMX_ENV_FORCE_GPU, 1);
#endif
}

static void Force_profile_report(const char* label, double local_elapsed,
    MPI_Comm comm, int myid, int numprocs)
{
    double max_elapsed = 0.0;
    double sum_elapsed = 0.0;

    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&local_elapsed, &sum_elapsed, 1, MPI_DOUBLE, MPI_SUM, 0, comm);

    if (myid == 0) {
        printf("[Force profile] %-12s max=%10.6f s  avg=%10.6f s\n",
            label, max_elapsed, sum_elapsed / (double)numprocs);
        fflush(stdout);
    }
}

#define malloc(size) Force_checked_malloc((size), __FILE__, __LINE__)

static void Force_accumulate_atom_time_from_terms(const size_t* atom_terms, size_t total_terms, double elapsed)
{
    int Mc_AN, Gc_AN;

    if (atom_terms == NULL || total_terms == 0 || elapsed <= 0.0) {
        return;
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];
        time_per_atom[Gc_AN] += elapsed * ((double)atom_terms[Mc_AN] / (double)total_terms);
    }
}

/* Device memory used transiently by the force batches (packed item arrays,
   reduction buffers) is claimed through explicit Force_device_alloc arenas, never
   through data-clause allocation: on a device shared by several MPI ranks a
   feasibility check made at batch begin can go stale while peer ranks claim
   their own stage buffers, and an OpenACC data clause that then runs out of
   memory aborts the whole run.  Force_device_alloc reports NULL instead, letting the
   caller wait for the peers' transients or fall back to the host. */

static void Force_gpu_pool_flush(void)
{
#if OPENMX_GPU_HIP
    if (hipDeviceSynchronize() == hipSuccess) ((void)0);
#else
    if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
#endif
}

static size_t Force_gpu_arena_off(size_t* pos, size_t bytes)
{
    size_t off = *pos;

    *pos = (off + bytes + 511U) & ~(size_t)511U;
    return off;
}

/* The node-wide device reserve of the force-phase budgets.  The ranks that
   share the device size their arenas to fill it down to this figure, so it
   has to cover what no budget accounts for: the small per-rank transients
   of the runtime (pool blocks, the first launch of a kernel whose stack
   frame exceeds the pre-sized limit), which add up with the rank count. */
static size_t Force_gpu_node_reserve(int node_ranks)
{
    if (node_ranks < 1) node_ranks = 1;
    return (size_t)256 * 1024 * 1024 + (size_t)node_ranks * (size_t)16 * 1024 * 1024;
}

/* one shot; the caller has a host fallback */
static void* Force_gpu_arena_try(size_t bytes)
{
    void* arena = Force_device_alloc(bytes);

    if (arena == NULL) {
        /* our own freelist may hoard mismatched freed blocks */
        Force_gpu_pool_flush();
        arena = Force_device_alloc(bytes);
    }
    return arena;
}

static void Force_Reduction_Kernel(size_t first,size_t n,const void *parameters,void *const v[],int gpu)
{
    (void)first;(void)parameters;
    const size_t *offsets=v[0];
    const double *weights=openmx_gpu_task_ragged_data(v[0],n);
    const double *vx=openmx_gpu_task_ragged_data(v[1],n);
    const double *vy=openmx_gpu_task_ragged_data(v[2],n);
    const double *vz=openmx_gpu_task_ragged_data(v[3],n);
    double *Fx=v[4],*Fy=v[5],*Fz=v[6];
#if OPENMX_GPU_HIP
    if (!gpu) {
        /* Keep the original atom-parallel CPU recovery and its ascending
           sum within each atom; only the device contraction changes. */
#pragma omp parallel for
        for (size_t atom=0;atom<n;atom++) {
            double sx=0,sy=0,sz=0;
            for (size_t i=offsets[atom];i<offsets[atom+1];i++) {
                sx+=weights[i]*vx[i];sy+=weights[i]*vy[i];sz+=weights[i]*vz[i];
            }
            Fx[atom]=sx;Fy[atom]=sy;Fz[atom]=sz;
        }
        return;
    }
    /* Match the CUDA vector reduction: a team cooperates on each ragged
       atom instead of leaving its entire FP64 sum to one GPU lane. */
#pragma omp target teams distribute thread_limit(256) is_device_ptr(offsets,weights,vx,vy,vz,Fx,Fy,Fz) if(gpu)
    for (size_t atom=0;atom<n;atom++) {
        double sx=0,sy=0,sz=0;

#pragma omp parallel for reduction(+:sx,sy,sz)
#else
#pragma acc parallel loop gang deviceptr(offsets,weights,vx,vy,vz,Fx,Fy,Fz) if(gpu)
    for (size_t atom=0;atom<n;atom++) {
        double sx=0,sy=0,sz=0;
#pragma acc loop vector reduction(+:sx,sy,sz)
#endif /* OPENMX_GPU_HIP */
        for (size_t i=offsets[atom];i<offsets[atom+1];i++) {
            sx+=weights[i]*vx[i];sy+=weights[i]*vy[i];sz+=weights[i]*vz[i];
        }
        Fx[atom]=sx;Fy[atom]=sy;Fz[atom]=sz;
    }
}

static void Force_reduce_xyz(int num_atoms,const size_t *offsets,size_t total_terms,
    const double *weights,const double *vx,const double *vy,const double *vz,
    double *Fx,double *Fy,double *Fz)
{
    (void)total_terms;
    OpenMXGpuTask t={0};t.count=(size_t)num_atoms;t.inputs=4;t.outputs=3;t.kernel=Force_Reduction_Kernel;
    const double *input[]={weights,vx,vy,vz};double *output[]={Fx,Fy,Fz};
    for (int i=0;i<4;i++) t.view[i]=(OpenMXGpuTaskView){(void*)input[i],0,0,offsets,sizeof(double)};
    for (int i=0;i<3;i++) {output[i][0]=0;t.view[4+i]=(OpenMXGpuTaskView){output[i]+1,0,sizeof(double)};}
    /* Force #2/#4/#5 enter this phase on every rank, including empty ones. */
    openmx_gpu_task_execute(mpi_comm_level1,&t,1,"force-atom-reduction");
}

static size_t Force2_Kinetic_OpenACC(double***** H0_src,
    double***** CDM0,
    double* Fx,
    double* Fy,
    double* Fz,
    size_t* atom_terms)
{
    int Mc_AN, Gc_AN, h_AN, q_AN;
    int Gh_AN, Mh_AN, Gq_AN;
    int Hwan, Qwan, i, j, kl;
    int ian, jan;
    size_t total_terms = 0;
    size_t* atom_offsets;
    double* weights;
    double* hx;
    double* hy;
    double* hz;
    size_t idx;

    atom_offsets = (size_t*)malloc(sizeof(size_t) * (Matomnum + 1));
    atom_offsets[0] = 0;
    if (atom_terms != NULL) {
        atom_terms[0] = 0;
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        size_t atom_count = 0;

        Gc_AN = M2G[Mc_AN];
        h_AN = 0;
        Gh_AN = natn[Gc_AN][h_AN];
        Hwan = WhatSpecies[Gh_AN];
        ian = Spe_Total_CNO[Hwan];

        for (q_AN = 0; q_AN <= FNAN[Gc_AN]; q_AN++) {
            Gq_AN = natn[Gc_AN][q_AN];
            Qwan = WhatSpecies[Gq_AN];
            jan = Spe_Total_CNO[Qwan];
            kl = RMI1[Mc_AN][h_AN][q_AN];

            if (0 <= kl) {
                atom_count = Force_checked_add_count(atom_count,
                    Force_checked_mul_count((size_t)ian, (size_t)jan, "Force2 atom block"),
                    "Force2 atom term count");
            }
        }

        total_terms = Force_checked_add_count(total_terms, atom_count, "Force2 total term count");
        atom_offsets[Mc_AN] = total_terms;
        if (atom_terms != NULL) {
            atom_terms[Mc_AN] = atom_count;
        }
    }

    if (total_terms == 0) {
        Force_reduce_xyz(Matomnum, atom_offsets, 0, NULL, NULL, NULL, NULL, Fx, Fy, Fz);
        free(atom_offsets);
        return 0;
    }

    weights = (double*)malloc(sizeof(double) * total_terms);
    hx = (double*)malloc(sizeof(double) * total_terms);
    hy = (double*)malloc(sizeof(double) * total_terms);
    hz = (double*)malloc(sizeof(double) * total_terms);

    idx = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        double pref;

        Gc_AN = M2G[Mc_AN];
        h_AN = 0;
        Gh_AN = natn[Gc_AN][h_AN];
        Mh_AN = F_G2M[Gh_AN];
        Hwan = WhatSpecies[Gh_AN];
        ian = Spe_Total_CNO[Hwan];

        for (q_AN = 0; q_AN <= FNAN[Gc_AN]; q_AN++) {
            Gq_AN = natn[Gc_AN][q_AN];
            Qwan = WhatSpecies[Gq_AN];
            jan = Spe_Total_CNO[Qwan];
            kl = RMI1[Mc_AN][h_AN][q_AN];

            if (kl < 0) {
                continue;
            }

            pref = (SpinP_switch == 0) ? ((q_AN == 0) ? 2.0 : 4.0) : ((q_AN == 0) ? 1.0 : 2.0);

            for (i = 0; i < ian; i++) {
                for (j = 0; j < jan; j++) {
                    if (SpinP_switch == 0) {
                        weights[idx] = pref * CDM0[0][Mh_AN][kl][i][j];
                    } else {
                        weights[idx] = pref * (CDM0[0][Mh_AN][kl][i][j] + CDM0[1][Mh_AN][kl][i][j]);
                    }

                    hx[idx] = H0_src[1][Mc_AN][q_AN][i][j];
                    hy[idx] = H0_src[2][Mc_AN][q_AN][i][j];
                    hz[idx] = H0_src[3][Mc_AN][q_AN][i][j];
                    idx++;
                }
            }
        }
    }

    Force_reduce_xyz(Matomnum, atom_offsets, total_terms, weights, hx, hy, hz, Fx, Fy, Fz);

    free(hz);
    free(hy);
    free(hx);
    free(weights);
    free(atom_offsets);

    return total_terms;
}

static size_t Force5_OpenACC(double***** OLP1,
    double***** EDM1,
    double* Fx,
    double* Fy,
    double* Fz,
    size_t* atom_terms)
{
    int Mc_AN, Gc_AN, Cwan, h_AN, Gh_AN, Hwan;
    int i, j;
    size_t total_terms = 0;
    size_t* atom_offsets;
    double* weights;
    double* hx;
    double* hy;
    double* hz;
    size_t idx;

    atom_offsets = (size_t*)malloc(sizeof(size_t) * (Matomnum + 1));
    atom_offsets[0] = 0;
    if (atom_terms != NULL) {
        atom_terms[0] = 0;
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        size_t atom_count = 0;

        Gc_AN = M2G[Mc_AN];
        Cwan = WhatSpecies[Gc_AN];

        for (h_AN = 1; h_AN <= FNAN[Gc_AN]; h_AN++) {
            Gh_AN = natn[Gc_AN][h_AN];
            Hwan = WhatSpecies[Gh_AN];

            atom_count = Force_checked_add_count(atom_count,
                Force_checked_mul_count((size_t)Spe_Total_CNO[Cwan], (size_t)Spe_Total_CNO[Hwan], "Force5 atom block"),
                "Force5 atom term count");
        }

        total_terms = Force_checked_add_count(total_terms, atom_count, "Force5 total term count");
        atom_offsets[Mc_AN] = total_terms;
        if (atom_terms != NULL) {
            atom_terms[Mc_AN] = atom_count;
        }
    }

    if (total_terms == 0) {
        Force_reduce_xyz(Matomnum, atom_offsets, 0, NULL, NULL, NULL, NULL, Fx, Fy, Fz);
        free(atom_offsets);
        return 0;
    }

    weights = (double*)malloc(sizeof(double) * total_terms);
    hx = (double*)malloc(sizeof(double) * total_terms);
    hy = (double*)malloc(sizeof(double) * total_terms);
    hz = (double*)malloc(sizeof(double) * total_terms);

    idx = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];
        Cwan = WhatSpecies[Gc_AN];

        for (h_AN = 1; h_AN <= FNAN[Gc_AN]; h_AN++) {
            Gh_AN = natn[Gc_AN][h_AN];
            Hwan = WhatSpecies[Gh_AN];

            for (i = 0; i < Spe_Total_CNO[Cwan]; i++) {
                for (j = 0; j < Spe_Total_CNO[Hwan]; j++) {
                    if (SpinP_switch == 0) {
                        weights[idx] = -4.0 * EDM1[0][Mc_AN][h_AN][i][j];
                    } else {
                        weights[idx] = -2.0 * (EDM1[0][Mc_AN][h_AN][i][j] + EDM1[1][Mc_AN][h_AN][i][j]);
                    }

                    hx[idx] = OLP1[1][Mc_AN][h_AN][i][j];
                    hy[idx] = OLP1[2][Mc_AN][h_AN][i][j];
                    hz[idx] = OLP1[3][Mc_AN][h_AN][i][j];
                    idx++;
                }
            }
        }
    }

    Force_reduce_xyz(Matomnum, atom_offsets, total_terms, weights, hx, hy, hz, Fx, Fy, Fz);

    free(hz);
    free(hy);
    free(hx);
    free(weights);
    free(atom_offsets);

    return total_terms;
}

static size_t Force4_OpenACC(const OpenMXAtomicViews *atomic, double* Fx,
    double* Fy,
    double* Fz,
    size_t* atom_terms)
{
    int Mc_AN, Gc_AN, Cwan, Nc, GNc, GRc, MNc;
    size_t total_terms = 0;
    size_t* atom_offsets;
    double* weights;
    double* vx;
    double* vy;
    double* vz;
    size_t idx;

    atom_offsets = (size_t*)malloc(sizeof(size_t) * (Matomnum + 1));
    atom_offsets[0] = 0;
    if (atom_terms != NULL) {
        atom_terms[0] = 0;
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        size_t atom_count;

        Gc_AN = M2G[Mc_AN];
        atom_count = (size_t)GridN_Atom[Gc_AN];
        total_terms = Force_checked_add_count(total_terms, atom_count, "Force4 total term count");
        atom_offsets[Mc_AN] = total_terms;
        if (atom_terms != NULL) {
            atom_terms[Mc_AN] = atom_count;
        }
    }

    if (total_terms == 0) {
        Force_reduce_xyz(Matomnum, atom_offsets, 0, NULL, NULL, NULL, NULL, Fx, Fy, Fz);
        free(atom_offsets);
        return 0;
    }

    weights = (double*)malloc(sizeof(double) * total_terms);
    vx = (double*)malloc(sizeof(double) * total_terms);
    vy = (double*)malloc(sizeof(double) * total_terms);
    vz = (double*)malloc(sizeof(double) * total_terms);

    idx = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];
        Cwan = WhatSpecies[Gc_AN];

        for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {
            double Cxyz[4];
            double x, y, z;
            double dx, dy, dz, r;
            double dvx, dvy, dvz;
            double tmp0, den;

            GNc = GridListAtom[Mc_AN][Nc];
            GRc = CellListAtom[Mc_AN][Nc];
            MNc = MGridListAtom[Mc_AN][Nc];

            Get_Grid_XYZ(GNc, Cxyz);
            x = Cxyz[1] + atv[GRc][1];
            y = Cxyz[2] + atv[GRc][2];
            z = Cxyz[3] + atv[GRc][3];
            dx = Gxyz[Gc_AN][1] - x;
            dy = Gxyz[Gc_AN][2] - y;
            dz = Gxyz[Gc_AN][3] - z;
            r = sqrt(dx * dx + dy * dy + dz * dz);

            if (r < 1.0e-10) {
                r = 1.0e-10;
            }

            if (1.0e-14 < r) {
                tmp0 = Dr_VNAF(atomic, Cwan, r);
                dvx = tmp0 * dx / r;
                dvy = tmp0 * dy / r;
                dvz = tmp0 * dz / r;
            } else {
                dvx = 0.0;
                dvy = 0.0;
                dvz = 0.0;
            }

            den = Density_Grid[0][MNc] + Density_Grid[1][MNc];
            weights[idx] = den * GridVol;
            vx[idx] = dvx;
            vy[idx] = dvy;
            vz[idx] = dvz;
            idx++;
        }
    }

    Force_reduce_xyz(Matomnum, atom_offsets, total_terms, weights, vx, vy, vz, Fx, Fy, Fz);

    free(vz);
    free(vy);
    free(vx);
    free(weights);
    free(atom_offsets);

    return total_terms;
}

static void Force_Term_Kernel(size_t first,size_t n,const void *parameters,void *const v[],int gpu)
{
    (void)first;(void)parameters;
    const double *w=v[0],*x=v[1],*y=v[2],*z=v[3];double *out=v[4];
    double sx=0,sy=0,sz=0;
#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for reduction(+:sx,sy,sz) is_device_ptr(w,x,y,z) if(gpu)
    for (size_t i=0;i<n;i++) {sx+=w[i]*x[i];sy+=w[i]*y[i];sz+=w[i]*z[i];}
#pragma omp target is_device_ptr(out) if(gpu)
    {out[0]=sx;out[1]=sy;out[2]=sz;}
}

static void Force_openmp_reduce_terms(size_t n,const double *w,const double *x,
    const double *y,const double *z,double *sx,double *sy,double *sz)
{
    double sums[3];const double *inputs[]={w,x,y,z};
    OpenMXGpuTask t={0};t.count=n;t.inputs=4;t.outputs=1;t.kernel=Force_Term_Kernel;
    for (int i=0;i<4;i++) t.view[i]=(OpenMXGpuTaskView){(void*)inputs[i],0,sizeof(double)};
    t.view[4]=(OpenMXGpuTaskView){sums,sizeof(sums),0};
    /* This is inside rank-specific pair loops; MPI is handled at their
       enclosing phase, never from this leaf reduction. */
    openmx_gpu_task_execute(MPI_COMM_NULL,&t,1,"force-term-reduction");
    if (sx) *sx=sums[0];if (sy) *sy=sums[1];if (sz) *sz=sums[2];
#else
#pragma acc parallel loop reduction(+:sx,sy,sz) deviceptr(w,x,y,z) if(gpu)
    for (size_t i=0;i<n;i++) {sx+=w[i]*x[i];sy+=w[i]*y[i];sz+=w[i]*z[i];}
#pragma acc serial deviceptr(out) if(gpu)
    {out[0]=sx;out[1]=sy;out[2]=sz;}
#endif
}

static size_t Force4B_pack_trace_terms(double***** CDM0,
    int Mh_AN,
    int kl,
    int ian,
    int jan,
    double pref,
    double** HVNAx,
    double** HVNAy,
    double** HVNAz,
    size_t idx,
    double* weights,
    double* hx,
    double* hy,
    double* hz)
{
    int i, j;

    for (i = 0; i < ian; i++) {
        double* cdm0_row = CDM0[0][Mh_AN][kl][i];
        double* hvnax_row = HVNAx[i];
        double* hvnay_row = HVNAy[i];
        double* hvnaz_row = HVNAz[i];

        if (SpinP_switch == 0) {
            for (j = 0; j < jan; j++) {
                weights[idx] = pref * cdm0_row[j];
                hx[idx] = hvnax_row[j];
                hy[idx] = hvnay_row[j];
                hz[idx] = hvnaz_row[j];
                idx++;
            }
        } else {
            double* cdm1_row = CDM0[1][Mh_AN][kl][i];

            for (j = 0; j < jan; j++) {
                weights[idx] = pref * (cdm0_row[j] + cdm1_row[j]);
                hx[idx] = hvnax_row[j];
                hy[idx] = hvnay_row[j];
                hz[idx] = hvnaz_row[j];
                idx++;
            }
        }
    }

    return idx;
}

static void Force3_gpu_abort(const char* message)
{
    openmx_gpu_fatal(message, __FILE__, __LINE__);
}

/* Batched device evaluation of the part-2 trace of Force3:
   sum over the overlap grid points of every (atom, neighbour) pair of
   Tr[ DM * (dChi0 x Chi1) ] * Vpot.  The per-pair partial forces come back
   to the host and are accumulated per atom in pair order.  Everything here
   is rank-local (no MPI collectives), so each rank decides independently. */

typedef struct {
    size_t dchi_base;
    size_t vpot_base;
    size_t orb1_base;
    size_t dm_off;
    int    vpot_stride;
    int    no0;
    int    no1;
    int    glist_off;
    int    n_olg;
    int    orb1_fnan;
    int    atom;
} Force3GpuPair;

/* Per-rank chunk budget for the batched trace, or zero when the rank should
   stay on the CPU path.  Every rank on the node shares one device here, so
   the resident orbital table plus one transient chunk of every sharing rank
   must fit next to the reserve.  Only the leading checks are collective;
   the returned decision may differ between ranks (the trace path itself has
   no MPI). */
/* The trace's chunk budget on this rank, 0 when the trace cannot run here.
   *host (same on every rank) reports the host SIMD policy vote of the stage:
   need = the resident tables plus the smallest chunk scratch, SIZE_MAX when
   the trace cannot start on this rank (the zero-budget cases below), budget =
   the per-rank share of the free memory above the node reserve. Every rank
   that requested the device trace reaches the vote; the per-rank budget
   arithmetic is unchanged. */
static size_t Force3_GpuChunkBudget(int *host)
{
    int Mc_AN, node_ranks = 1, queried;
    size_t orbs_bytes = 0, grid_pts = 0, resident_bytes;
    size_t free_bytes = 0, total_bytes = 0;
    size_t usable = 0, budget, need;
    /* the chunk scratch is mirrored on the host (gl/fn/dm packing), so a
       large cap multiplies host memory by the rank count; keep it small */
    const size_t budget_cap = (size_t)384 * 1024 * 1024;
    const size_t budget_floor = (size_t)192 * 1024 * 1024;
    size_t reserve;
    MPI_Comm node_comm = MPI_COMM_NULL;

    *host = 0;
    int requested=scf_eigen_lib_flag==GPUSOLVER;
    MPI_Allreduce(MPI_IN_PLACE,&requested,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    if (!requested || !openmx_env_flag_at(OPENMX_ENV_FORCE3_GPU, Force_gpu_stage_default())) return 0;

    if (openmx_gpu_capacity_test_recovery()) return 0;
    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Comm_size(node_comm, &node_ranks);
    MPI_Comm_free(&node_comm);
    if (node_ranks < 1) node_ranks = 1;
    reserve = Force_gpu_node_reserve(node_ranks);

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        orbs_bytes += (size_t)GridN_Atom[Gc_AN] * (size_t)Spe_Total_CNO[WhatSpecies[Gc_AN]]
            * sizeof(float);
        grid_pts += (size_t)GridN_Atom[Gc_AN];
    }
    /* device-resident tables: the orbital table, the per-spin grid
       potentials, and (with on-device derivatives) the grid coordinates */
    resident_bytes = orbs_bytes
        + grid_pts * (size_t)(SpinP_switch + 1) * sizeof(double)
        + grid_pts * 3 * sizeof(double);

    queried = OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) == OPENMX_GPU_SUCCESS;
    if (queried && free_bytes > reserve) usable = (free_bytes - reserve) / (size_t)node_ranks;
    need = Matomnum == 0 ? 0
        : usable > resident_bytes + budget_floor ? resident_bytes + budget_floor : SIZE_MAX;
    if (OpenMX_HostSimdStageOnHost("Force3", need, usable)) {
        *host = 1;
        return 0;
    }

    if (!queried) return 0;
    if (free_bytes <= reserve) return 0;
    if (usable <= resident_bytes + budget_floor) return 0;

    budget = usable - resident_bytes;
    if (budget_cap < budget) budget = budget_cap;
    return budget;
}

/* caps of the on-device orbital-derivative evaluation */
#define F3_DORB_L0MAX 3
#define F3_DORB_MULMAX 8

/* The device evaluation covers uncontracted bases with L0 <= 3 (the
   explicit real-harmonic formulas); anything else keeps the host
   Get_dOrbitals path with the derivative upload. */
static int Force3_GpuDorbMode(void)
{
    int w, L0;

    if (Cnt_switch != 0) return 0;
    if (!openmx_env_flag_at(OPENMX_ENV_FORCE3_GPU_DORB, 1)) return 0;

    for (w = 0; w < SpeciesNum; w++) {
        if (F3_DORB_L0MAX < Spe_MaxL_Basis[w]) return 0;
        for (L0 = 0; L0 <= Spe_MaxL_Basis[w]; L0++) {
            if (F3_DORB_MULMAX < Spe_Num_Basis[w][L0]) return 0;
        }
        if (Spe_Num_Mesh_PAO[w] < 6) return 0;
    }
    return 1;
}

static int Force3_GpuTrace_Part(const OpenMXAtomicViews *atomic, int first,int last,int myid,double *forces,const SetHamiltonianMETables *shared_tables,const float *shared_orbs1,const double* dchi_all, const size_t* dchi_off,
    double* vpot_dev_full, const size_t* vpot_off,
    double* xyz_dev_full, const size_t* xyz_off, int dorb_mode,
    size_t chunk_budget, const OpenMXElectronicViews *electronic)
{
  double ******DM=electronic->DM;

    int Mc_AN, h_AN;
    size_t orbs_local_count = 0;
    size_t* orb_off;
    float* orbs_dev;
    float* orb_stage;
    int chunk_lo;
    const int spins = SpinP_switch + 1;
    int success=0;

    /* per-species PAO tables of the on-device orbital derivatives */
    double* pao_rv = NULL;
    double* pao_rwf = NULL;
    size_t* rv_off = NULL;
    size_t* rwf_base = NULL;
    int* sp_mesh = NULL;
    int* sp_maxl = NULL;
    int* sp_nb = NULL;
    size_t pao_rv_count = 0, pao_rwf_count = 0;

    /* ---- flatten the local orbital table (float) into a device-resident
            buffer, one atom block at a time through a staging buffer ---- */

    orb_off = (size_t*)Force_checked_malloc(sizeof(size_t) * (size_t)(Matomnum + 2),
        __FILE__, __LINE__);

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        int NO0 = atomic->species.contracted_orbitals[WhatSpecies[Gc_AN]];

        orb_off[Mc_AN] = orbs_local_count;
        orbs_local_count += (size_t)GridN_Atom[Gc_AN] * (size_t)NO0;
    }
    orb_off[Matomnum + 1] = orbs_local_count;

    orbs_dev = (float*)Force_gpu_arena_try(sizeof(float) * (orbs_local_count == 0 ? 1 : orbs_local_count));
    if(!orbs_dev){free(orb_off);return 0;}
    {
        size_t maxorb = 0;

        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
            size_t cnt = orb_off[Mc_AN + 1] - orb_off[Mc_AN];
            if (maxorb < cnt) maxorb = cnt;
        }
        orb_stage = (float*)Force_checked_malloc(
            sizeof(float) * (maxorb == 0 ? 1 : maxorb), __FILE__, __LINE__);
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        int NO0 = atomic->species.contracted_orbitals[WhatSpecies[Gc_AN]];
        size_t cnt = orb_off[Mc_AN + 1] - orb_off[Mc_AN];
        int Nc;

#pragma omp parallel for if(!omp_in_parallel()) schedule(dynamic)
        for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {
            const Type_Orbs_Grid* src = Orbs_Grid[Mc_AN][Nc];
            float* dst = orb_stage + (size_t)Nc * (size_t)NO0;
            int i;

            for (i = 0; i < NO0; i++) dst[i] = (float)src[i];
        }

        if (cnt != 0) {
            Force_upload(orbs_dev + orb_off[Mc_AN], orb_stage, sizeof(float) * cnt);
        }
    }

    /* ---- flatten the PAO radial tables when the device evaluates the
            orbital derivatives itself ---- */

    if (dorb_mode) {
        int w, L0, Mul0, i;

        rv_off = (size_t*)Force_checked_malloc(sizeof(size_t) * (size_t)(SpeciesNum + 1), __FILE__, __LINE__);
        rwf_base = (size_t*)Force_checked_malloc(sizeof(size_t) * (size_t)(SpeciesNum + 1), __FILE__, __LINE__);
        sp_mesh = (int*)Force_checked_malloc(sizeof(int) * (size_t)SpeciesNum, __FILE__, __LINE__);
        sp_maxl = (int*)Force_checked_malloc(sizeof(int) * (size_t)SpeciesNum, __FILE__, __LINE__);
        sp_nb = (int*)Force_checked_malloc(sizeof(int) * (size_t)SpeciesNum * (F3_DORB_L0MAX + 1),
            __FILE__, __LINE__);

        for (w = 0; w < SpeciesNum; w++) {
            int nb_tot = 0;

            rv_off[w] = pao_rv_count;
            rwf_base[w] = pao_rwf_count;
            sp_mesh[w] = atomic->species.pao_mesh[w];
            sp_maxl[w] = atomic->species.basis_lmax[w];
            for (L0 = 0; L0 <= F3_DORB_L0MAX; L0++) {
                int nb = (L0 <= atomic->species.basis_lmax[w]) ? atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(L0)] : 0;

                sp_nb[w * (F3_DORB_L0MAX + 1) + L0] = nb;
                nb_tot += nb;
            }
            pao_rv_count += (size_t)atomic->species.pao_mesh[w];
            pao_rwf_count += (size_t)nb_tot * (size_t)atomic->species.pao_mesh[w];
        }
        rv_off[SpeciesNum] = pao_rv_count;
        rwf_base[SpeciesNum] = pao_rwf_count;

        pao_rv = (double*)Force_checked_malloc(sizeof(double) * (pao_rv_count == 0 ? 1 : pao_rv_count),
            __FILE__, __LINE__);
        pao_rwf = (double*)Force_checked_malloc(sizeof(double) * (pao_rwf_count == 0 ? 1 : pao_rwf_count),
            __FILE__, __LINE__);

        for (w = 0; w < SpeciesNum; w++) {
            size_t rpos = rwf_base[w];

            for (i = 0; i < atomic->species.pao_mesh[w]; i++) {
                pao_rv[rv_off[w] + (size_t)i] = openmx_radial_row2(&atomic->pao_radii,w)[i];
            }
            for (L0 = 0; L0 <= atomic->species.basis_lmax[w]; L0++) {
                for (Mul0 = 0; Mul0 < atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(L0)]; Mul0++) {
                    for (i = 0; i < atomic->species.pao_mesh[w]; i++) {
                        pao_rwf[rpos++] = openmx_radial_row4(&atomic->orbitals,w,L0,Mul0)[i];
                    }
                }
            }
        }
    }

    {
        const size_t rv_n = (pao_rv_count == 0 ? 1 : pao_rv_count);
        const size_t rwf_n = (pao_rwf_count == 0 ? 1 : pao_rwf_count);
        const size_t spn = (size_t)SpeciesNum;
        const size_t spl = (size_t)SpeciesNum * (F3_DORB_L0MAX + 1);
        double* rv_p = (dorb_mode ? pao_rv : (double*)orb_off);
        double* rwf_p = (dorb_mode ? pao_rwf : (double*)orb_off);
        size_t* rvo_p = (dorb_mode ? rv_off : orb_off);
        size_t* rwb_p = (dorb_mode ? rwf_base : orb_off);
        int* spm_p = (dorb_mode ? sp_mesh : (int*)orb_off);
        int* spx_p = (dorb_mode ? sp_maxl : (int*)orb_off);
        int* spb_p = (dorb_mode ? sp_nb : (int*)orb_off);
        const size_t rv_map = (dorb_mode ? rv_n : 1);
        const size_t rwf_map = (dorb_mode ? rwf_n : 1);
        const size_t sp_map = (dorb_mode ? spn : 1);
        const size_t spl_map = (dorb_mode ? spl : 1);
        const size_t spo_map = (dorb_mode ? spn + 1 : 1);

#if !OPENMX_GPU_HIP
        /* ---- plan the chunk partition up front; every chunk then reuses one
                set of device buffers sized to the largest chunk.  Per-chunk
                data regions would strand one pool block per distinct size (the
                NVHPC freelist reuses exact sizes only), and the node ranks
                sharing the device run it out of memory. ---- */
#endif
        /* ---- reuse Set_Hamiltonian's device-resident orbital table ----
           The FNAN staging buffer packed below (fn_buf) is byte-for-byte the
           pair-major table Set_Hamiltonian already keeps resident on the
           device as orbs1buf (same (pair, Nog*NO1 + j) layout).  When that
           residency is still up at force time, read it in place instead of
           re-packing ~160 MB/rank on the host and re-uploading it: the probe
           never triggers a build, and ranks whose Set_Hamiltonian ran on the
           CPU simply keep the staging path. */
        SetHamiltonianMETables f3_seth = {0};
        int f3_use_seth_orbs1 = 0;
        int* seth_pair_base = (int*)Force_checked_malloc(sizeof(int) * (size_t)(Matomnum + 2), __FILE__, __LINE__);
        {
            if (shared_tables && shared_orbs1) {
                f3_seth=*shared_tables;
                int base = 0;
                int mc0;

                for (mc0 = 1; mc0 <= Matomnum; mc0++) {
                    seth_pair_base[mc0] = base;
                    base += FNAN[M2G[mc0]] + 1;
                }
                if (base == f3_seth.pair_count) {
                    f3_use_seth_orbs1 = 1;
                }
            }
        }

#if OPENMX_GPU_HIP
        /* ---- plan the chunk partition up front; every chunk then reuses one
                set of device buffers sized to the largest chunk.  Per-chunk
                data regions would strand one pool block per distinct size (the
                NVHPC freelist reuses exact sizes only), and the node ranks
                sharing the device run it out of memory. ---- */
#endif
        int n_chunks = 0;
        int* chunk_bound = (int*)Force_checked_malloc(sizeof(int) * (size_t)(Matomnum + 2), __FILE__, __LINE__);
        int* plan_pairs = (int*)Force_checked_malloc(sizeof(int) * (size_t)(Matomnum + 1), __FILE__, __LINE__);
        size_t* plan_gl = (size_t*)Force_checked_malloc(sizeof(size_t) * (size_t)(Matomnum + 1), __FILE__, __LINE__);
        size_t* plan_fn = (size_t*)Force_checked_malloc(sizeof(size_t) * (size_t)(Matomnum + 1), __FILE__, __LINE__);
        size_t* plan_dm = (size_t*)Force_checked_malloc(sizeof(size_t) * (size_t)(Matomnum + 1), __FILE__, __LINE__);
        size_t max_pairs = 0, max_gl = 0, max_fn = 0, max_dm = 0;
        size_t max_dchi = 0, max_npts = 0;
        size_t max_atoms = 0;
#if OPENMX_GPU_HIP
        /* per-task force staging (3 doubles x npairs x max n_olg of the
           chunk): it must live inside the planned arena -- a separate
           allocation after the arena claim finds the device already spoken
           for and used to abort the run on memory-tight nodes */
        size_t max_tf = 0;
#endif

        chunk_bound[0] = first;
        chunk_lo = first;
        while (chunk_lo < last) {

            /* ---- grow a chunk of consecutive atoms under the budget ---- */

            int chunk_hi = chunk_lo; /* exclusive */
            int npairs = 0;
            size_t gl_count = 0, fn_count = 0, dm_count = 0;
#if OPENMX_GPU_HIP
            size_t chunk_maxolg = 0;
#endif

            while (chunk_hi < last) {
                int Gc_AN = M2G[chunk_hi];
                int NO0 = atomic->species.contracted_orbitals[WhatSpecies[Gc_AN]];
#if OPENMX_GPU_HIP
                size_t a_gl = 0, a_fn = 0, a_dm = 0, a_maxolg = 0, cand_maxolg;
#else
                size_t a_gl = 0, a_fn = 0, a_dm = 0;
#endif
                size_t chunk_bytes;
                int a_pairs = 0;

                for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                    int Gh_AN = natn[Gc_AN][h_AN];
                    int NO1 = atomic->species.contracted_orbitals[WhatSpecies[Gh_AN]];
                    size_t nolg = (size_t)NumOLG[chunk_hi][h_AN];

                    a_pairs++;
                    a_gl += nolg;
                    a_dm += (size_t)spins * (size_t)NO0 * (size_t)NO1;
#if OPENMX_GPU_HIP
                    if (a_maxolg < nolg) a_maxolg = nolg;
                    if (!f3_use_seth_orbs1 && G2ID[Gh_AN] != myid) a_fn += nolg * (size_t)NO1;
                }

                cand_maxolg = (chunk_maxolg < a_maxolg) ? a_maxolg : chunk_maxolg;
#else
                    if (!f3_use_seth_orbs1 && G2ID[Gh_AN] != myid) a_fn += nolg * (size_t)NO1;
                }
#endif
                chunk_bytes = (gl_count + a_gl) * 2 * sizeof(int)
                    + (fn_count + a_fn) * sizeof(float)
                    + (dm_count + a_dm) * sizeof(double)
#if OPENMX_GPU_HIP
                    + (size_t)(npairs + a_pairs) * cand_maxolg * 3 * sizeof(double)
#endif
                    + (dchi_off[chunk_hi + 1] - dchi_off[chunk_lo]) * sizeof(double);

                if (chunk_lo < chunk_hi && chunk_budget < chunk_bytes) break;

                gl_count += a_gl;
                fn_count += a_fn;
                dm_count += a_dm;
                npairs += a_pairs;
#if OPENMX_GPU_HIP
                chunk_maxolg = cand_maxolg;
#endif
                chunk_hi++;
            }

            plan_pairs[n_chunks] = npairs;
            plan_gl[n_chunks] = gl_count;
            plan_fn[n_chunks] = fn_count;
            plan_dm[n_chunks] = dm_count;
            n_chunks++;
            chunk_bound[n_chunks] = chunk_hi;

#if OPENMX_GPU_HIP
            if (max_tf < (size_t)npairs * chunk_maxolg) max_tf = (size_t)npairs * chunk_maxolg;
#endif
            if (max_pairs < (size_t)npairs) max_pairs = (size_t)npairs;
            if (max_gl < gl_count) max_gl = gl_count;
            if (max_fn < fn_count) max_fn = fn_count;
            if (max_dm < dm_count) max_dm = dm_count;
            {
                const size_t c_dchi = dchi_off[chunk_hi] - dchi_off[chunk_lo];
                const size_t c_npts = (xyz_off[chunk_hi] - xyz_off[chunk_lo]) / 3;

                if (max_dchi < c_dchi) max_dchi = c_dchi;
                if (max_npts < c_npts) max_npts = c_npts;
                if (max_atoms < (size_t)(chunk_hi - chunk_lo)) max_atoms = (size_t)(chunk_hi - chunk_lo);
            }

            chunk_lo = chunk_hi;
        }

        {
            const size_t pm_n = (max_pairs == 0 ? 1 : max_pairs);
            const size_t glb_n = (max_gl == 0 ? 1 : max_gl);
            const size_t fnb_n = (max_fn == 0 ? 1 : max_fn);
            const size_t dmb_n = (max_dm == 0 ? 1 : max_dm);
            const size_t pf_n = 3 * pm_n;
            const size_t pt_n = ((dorb_mode && max_npts != 0) ? max_npts : 1);
            const size_t am_n = ((dorb_mode && max_atoms != 0) ? max_atoms : 1);
            Force3GpuPair* pm = (Force3GpuPair*)Force_checked_malloc(
                sizeof(Force3GpuPair) * pm_n, __FILE__, __LINE__);
            int* pm_h = (int*)Force_checked_malloc(sizeof(int) * pm_n, __FILE__, __LINE__);
            int* gl1 = (int*)Force_checked_malloc(sizeof(int) * glb_n, __FILE__, __LINE__);
            int* gl2 = (int*)Force_checked_malloc(sizeof(int) * glb_n, __FILE__, __LINE__);
            float* fn_buf = (float*)Force_checked_malloc(sizeof(float) * fnb_n, __FILE__, __LINE__);
            double* dm_buf = (double*)Force_checked_malloc(sizeof(double) * dmb_n, __FILE__, __LINE__);
            double* pair_f = (double*)Force_checked_malloc(sizeof(double) * pf_n, __FILE__, __LINE__);
            int* pt_aidx = (int*)Force_checked_malloc(sizeof(int) * pt_n, __FILE__, __LINE__);
            int* a_wan = (int*)Force_checked_malloc(sizeof(int) * am_n, __FILE__, __LINE__);
            int* a_no0 = (int*)Force_checked_malloc(sizeof(int) * am_n, __FILE__, __LINE__);
            size_t* a_dchi = (size_t*)Force_checked_malloc(sizeof(size_t) * am_n, __FILE__, __LINE__);
            size_t* a_pt0 = (size_t*)Force_checked_malloc(sizeof(size_t) * am_n, __FILE__, __LINE__);
            double* dchi_dev;
            int ic;

            /* one arena claim covers the whole chunk-loop footprint
               (scratch, staged chunk buffers, radial tables).  A data
               region here would allocate piecemeal and abort fatally if
               a peer rank grabbed the memory in between; the arena wait
               is non-fatal and the kernels read the same-name shadow
               pointers below, so the kernel bodies stay verbatim */
            size_t arena_pos = 0;
            const size_t o_dchi = Force_gpu_arena_off(&arena_pos, (max_dchi == 0 ? 1 : max_dchi) * sizeof(double));
            const size_t o_rv   = Force_gpu_arena_off(&arena_pos, sizeof(*rv_p) * rv_map);
            const size_t o_rwf  = Force_gpu_arena_off(&arena_pos, sizeof(*rwf_p) * rwf_map);
            const size_t o_rvo  = Force_gpu_arena_off(&arena_pos, sizeof(*rvo_p) * spo_map);
            const size_t o_rwb  = Force_gpu_arena_off(&arena_pos, sizeof(*rwb_p) * spo_map);
            const size_t o_spm  = Force_gpu_arena_off(&arena_pos, sizeof(*spm_p) * sp_map);
            const size_t o_spx  = Force_gpu_arena_off(&arena_pos, sizeof(*spx_p) * sp_map);
            const size_t o_spb  = Force_gpu_arena_off(&arena_pos, sizeof(*spb_p) * spl_map);
            const size_t o_pm   = Force_gpu_arena_off(&arena_pos, sizeof(Force3GpuPair) * pm_n);
            const size_t o_gl1  = Force_gpu_arena_off(&arena_pos, sizeof(int) * glb_n);
            const size_t o_gl2  = Force_gpu_arena_off(&arena_pos, sizeof(int) * glb_n);
            const size_t o_fn   = Force_gpu_arena_off(&arena_pos, sizeof(float) * fnb_n);
            const size_t o_dm   = Force_gpu_arena_off(&arena_pos, sizeof(double) * dmb_n);
            const size_t o_pf   = Force_gpu_arena_off(&arena_pos, sizeof(double) * pf_n);
#if OPENMX_GPU_HIP
            const size_t o_tf   = Force_gpu_arena_off(&arena_pos, sizeof(double) * 3U * (max_tf == 0 ? 1 : max_tf));
#endif
            const size_t o_pt   = Force_gpu_arena_off(&arena_pos, sizeof(int) * pt_n);
            const size_t o_awan = Force_gpu_arena_off(&arena_pos, sizeof(int) * am_n);
            const size_t o_ano0 = Force_gpu_arena_off(&arena_pos, sizeof(int) * am_n);
            const size_t o_adchi = Force_gpu_arena_off(&arena_pos, sizeof(size_t) * am_n);
            const size_t o_apt0 = Force_gpu_arena_off(&arena_pos, sizeof(size_t) * am_n);
            unsigned char* chunk_arena =
                (unsigned char*)Force_gpu_arena_try(arena_pos);

            if(!chunk_arena)goto f3_chunk_cleanup;

            /* the radial tables are read-only for the whole chunk loop */
            Force_upload(chunk_arena + o_rv,  rv_p,  sizeof(*rv_p) * rv_map);
            Force_upload(chunk_arena + o_rwf, rwf_p, sizeof(*rwf_p) * rwf_map);
            Force_upload(chunk_arena + o_rvo, rvo_p, sizeof(*rvo_p) * spo_map);
            Force_upload(chunk_arena + o_rwb, rwb_p, sizeof(*rwb_p) * spo_map);
            Force_upload(chunk_arena + o_spm, spm_p, sizeof(*spm_p) * sp_map);
            Force_upload(chunk_arena + o_spx, spx_p, sizeof(*spx_p) * sp_map);
            Force_upload(chunk_arena + o_spb, spb_p, sizeof(*spb_p) * spl_map);

            dchi_dev = (double*)(void*)(chunk_arena + o_dchi);

    {
        for (ic = 0; ic < n_chunks; ic++) {

            {
                const int chunk_hi = chunk_bound[ic + 1];
                const int npairs = plan_pairs[ic];
                const size_t gl_count = plan_gl[ic];
                const size_t fn_count = plan_fn[ic];
                const size_t dm_count = plan_dm[ic];
                size_t gl_pos = 0, fn_pos = 0, dm_pos = 0;
                int p = 0, mc;
                size_t dchi_lo, dchi_len;

                chunk_lo = chunk_bound[ic];
                dchi_lo = dchi_off[chunk_lo];
                dchi_len = dchi_off[chunk_hi] - dchi_off[chunk_lo];

                /* offsets first (sequential), the bulk copies in parallel */

                for (mc = chunk_lo; mc < chunk_hi; mc++) {
                    int Gc_AN = M2G[mc];
                    int NO0 = atomic->species.contracted_orbitals[WhatSpecies[Gc_AN]];

                    for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                        int Gh_AN = natn[Gc_AN][h_AN];
                        int Mh_AN = F_G2M[Gh_AN];
                        int NO1 = atomic->species.contracted_orbitals[WhatSpecies[Gh_AN]];
                        int nolg = NumOLG[mc][h_AN];
                        int is_fnan = (G2ID[Gh_AN] != myid);

                        pm[p].dchi_base = dchi_off[mc] - dchi_lo;
                        /* vpot lives in the full device-resident buffer,
                           so its base offset is global, not chunk-relative */
                        pm[p].vpot_base = vpot_off[mc];
                        pm[p].vpot_stride = GridN_Atom[Gc_AN];
                        pm[p].no0 = NO0;
                        pm[p].no1 = NO1;
                        pm[p].glist_off = (int)gl_pos;
                        pm[p].n_olg = nolg;
                        pm[p].orb1_fnan = is_fnan;
                        if (is_fnan && f3_use_seth_orbs1) {
                            const int P = seth_pair_base[mc] + h_AN;

                            /* configuration drift here would silently read the
                               wrong orbitals, so verify the pair identity */
                            if (f3_seth.pair_Mc_AN[P] != mc || f3_seth.pair_h_AN[P] != h_AN ||
                                f3_seth.pair_NO1[P] != NO1 || f3_seth.pair_NOLG[P] != nolg) {
                                Force3_gpu_abort("Force3 GPU trace: Set_Hamiltonian pair table mismatch.");
                            }
                            pm[p].orb1_base = f3_seth.pair_orbs1_offset[P];
                        } else {
                            pm[p].orb1_base = is_fnan ? fn_pos : orb_off[Mh_AN];
                        }
                        pm[p].dm_off = dm_pos;
                        pm[p].atom = mc;
                        pm_h[p] = h_AN;

                        gl_pos += (size_t)nolg;
                        if (is_fnan && !f3_use_seth_orbs1) fn_pos += (size_t)nolg * (size_t)NO1;
                        dm_pos += (size_t)spins * (size_t)NO0 * (size_t)NO1;
                        p++;
                    }
                }

                if (p != npairs || gl_pos != gl_count || fn_pos != fn_count || dm_pos != dm_count) {
                    Force3_gpu_abort("Force3 GPU trace: inconsistent chunk assembly.");
                }

#pragma omp parallel for if(!omp_in_parallel()) schedule(dynamic)
                for (p = 0; p < npairs; p++) {
                    const int mc2 = pm[p].atom;
                    const int h2 = pm_h[p];
                    const int NO0 = pm[p].no0;
                    const int NO1 = pm[p].no1;
                    const int nolg = pm[p].n_olg;
                    size_t pos;

                    memcpy(gl1 + pm[p].glist_off, GListTAtoms1[mc2][h2], sizeof(int) * (size_t)nolg);
                    memcpy(gl2 + pm[p].glist_off, GListTAtoms2[mc2][h2], sizeof(int) * (size_t)nolg);

                    if (pm[p].orb1_fnan && !f3_use_seth_orbs1) {
                        int Nog, j;

                        for (Nog = 0; Nog < nolg; Nog++) {
                            const Type_Orbs_Grid* src = Orbs_Grid_FNAN[mc2][h2][Nog];
                            float* dst = fn_buf + pm[p].orb1_base + (size_t)Nog * (size_t)NO1;

                            for (j = 0; j < NO1; j++) dst[j] = (float)src[j];
                        }
                    }

                    pos = pm[p].dm_off;
                    {
                        int spin, i;

                        for (spin = 0; spin < spins; spin++) {
                            for (i = 0; i < NO0; i++) {
                                memcpy(dm_buf + pos, DM[0][spin][mc2][h2][i],
                                    sizeof(double) * (size_t)NO1);
                                pos += (size_t)NO1;
                            }
                        }
                    }
                }

                /* ---- stage the chunk into the fixed device buffers ---- */

                {
                    const size_t gl_u = (gl_count == 0 ? 1 : gl_count);
                    const size_t fn_u = (fn_count == 0 ? 1 : fn_count);
                    const size_t dm_u = (dm_count == 0 ? 1 : dm_count);
                    const size_t npairs_u = (size_t)(npairs == 0 ? 1 : npairs);

                    Force_upload(chunk_arena + o_pm,  pm,     sizeof(Force3GpuPair) * npairs_u);
                    Force_upload(chunk_arena + o_gl1, gl1,    sizeof(int) * gl_u);
                    Force_upload(chunk_arena + o_gl2, gl2,    sizeof(int) * gl_u);
                    if (!f3_use_seth_orbs1) {
                        Force_upload(chunk_arena + o_fn, fn_buf, sizeof(float) * fn_u);
                    }
                    Force_upload(chunk_arena + o_dm,  dm_buf, sizeof(double) * dm_u);
                }

                /* ---- the per-chunk orbital derivatives ---- */

                if (dorb_mode) {

                    {
                        int chunk_atoms = chunk_hi - chunk_lo;
                        size_t npts = (xyz_off[chunk_hi] - xyz_off[chunk_lo]) / 3;
                        const size_t xyz_lo = xyz_off[chunk_lo];
                        double* xyz_chunk = xyz_dev_full + xyz_lo;
                        int a;

                        for (a = 0; a < chunk_atoms; a++) {
                            int mc3 = chunk_lo + a;
                            int Gc_AN = M2G[mc3];
                            size_t p0 = (xyz_off[mc3] - xyz_lo) / 3;
                            size_t pe = (xyz_off[mc3 + 1] - xyz_lo) / 3;
                            size_t q;

                            a_wan[a] = WhatSpecies[Gc_AN];
                            a_no0[a] = atomic->species.contracted_orbitals[WhatSpecies[Gc_AN]];
                            a_dchi[a] = dchi_off[mc3] - dchi_lo;
                            a_pt0[a] = p0;
                            for (q = p0; q < pe; q++) pt_aidx[q] = a;
                        }

                        {
                            const int npts_c = (int)npts;
                            const size_t npts_u = (npts == 0 ? 1 : npts);
                            const size_t am_u = (size_t)chunk_atoms;

                            Force_upload(chunk_arena + o_pt,    pt_aidx, sizeof(int) * npts_u);
                            Force_upload(chunk_arena + o_awan,  a_wan,   sizeof(int) * am_u);
                            Force_upload(chunk_arena + o_ano0,  a_no0,   sizeof(int) * am_u);
                            Force_upload(chunk_arena + o_adchi, a_dchi,  sizeof(size_t) * am_u);
                            Force_upload(chunk_arena + o_apt0,  a_pt0,   sizeof(size_t) * am_u);
                            {
                                const int* pt_aidx = (const int*)(const void*)(chunk_arena + o_pt);
                                const int* a_wan = (const int*)(const void*)(chunk_arena + o_awan);
                                const int* a_no0 = (const int*)(const void*)(chunk_arena + o_ano0);
                                const size_t* a_dchi = (const size_t*)(const void*)(chunk_arena + o_adchi);
                                const size_t* a_pt0 = (const size_t*)(const void*)(chunk_arena + o_apt0);
                                const double* rv_p = (const double*)(const void*)(chunk_arena + o_rv);
                                const double* rwf_p = (const double*)(const void*)(chunk_arena + o_rwf);
                                const size_t* rvo_p = (const size_t*)(const void*)(chunk_arena + o_rvo);
                                const size_t* rwb_p = (const size_t*)(const void*)(chunk_arena + o_rwb);
                                const int* spm_p = (const int*)(const void*)(chunk_arena + o_spm);
                                const int* spx_p = (const int*)(const void*)(chunk_arena + o_spx);
                                const int* spb_p = (const int*)(const void*)(chunk_arena + o_spb);

#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for is_device_ptr(dchi_dev, xyz_chunk,      pt_aidx, a_wan, a_no0, a_dchi, a_pt0,      rv_p, rwf_p, rvo_p, rwb_p, spm_p, spx_p, spb_p)
#else
#pragma acc parallel loop gang vector_length(128) deviceptr(dchi_dev, xyz_chunk, \
    pt_aidx, a_wan, a_no0, a_dchi, a_pt0, \
    rv_p, rwf_p, rvo_p, rwb_p, spm_p, spx_p, spb_p)
#endif
                                for (int ip = 0; ip < npts_c; ip++) {
                                    const int a2 = pt_aidx[ip];
                                    const int wan = a_wan[a2];
                                    const int NO0 = a_no0[a2];
                                    const size_t Nc = (size_t)ip - a_pt0[a2];
                                    double* dchi = dchi_dev + a_dchi[a2] + Nc * (size_t)NO0 * 3;
                                    const double x = xyz_chunk[3 * (size_t)ip + 0];
                                    const double y = xyz_chunk[3 * (size_t)ip + 1];
                                    const double z = xyz_chunk[3 * (size_t)ip + 2];
                                    const int mesh = spm_p[wan];
                                    const int maxl = spx_p[wan];
                                    const double* rv = rv_p + rvo_p[wan];
                                    double RF[F3_DORB_L0MAX + 1][F3_DORB_MULMAX];
                                    double dRF[F3_DORB_L0MAX + 1][F3_DORB_MULMAX];
#if OPENMX_GPU_HIP
                                    /* Flat angular tables: L0*L0 + M0, with 2L0+1
                                       entries per L0.  Avoid unused rectangular
                                       slots and reduce each GPU lane's scratch
                                       storage while retaining the same values. */
#else
                                    /* the angular tables are flat, entry L0*L0 + M0
                                       (2L0+1 entries per L0): with the former
                                       [L0][2*L0MAX+1] layout the thread's stack
                                       frame was 1224 bytes, above the driver's
                                       1 KiB default, and the first launch grew the
                                       context's local-memory pool by ~26 MiB on a
                                       device the force arenas had already filled
                                       (18 ranks on 16 GB: cuLaunchKernel out of
                                       memory); the frame is 936 bytes now */
#endif
                                    double AF[(F3_DORB_L0MAX + 1) * (F3_DORB_L0MAX + 1)];
                                    double dAFQ[(F3_DORB_L0MAX + 1) * (F3_DORB_L0MAX + 1)];
                                    double dAFP[(F3_DORB_L0MAX + 1) * (F3_DORB_L0MAX + 1)];
                                    double xx = x, yy = y, zz = z;
                                    double R, Q, P;
                                    int po = 0;
                                    int L0, Mul0, M0, i1;

                                    /* xyz2spherical */
                                    {
                                        const double Min_r = 10e-15;
                                        const double Rmin0 = 10e-14;
                                        int pass;

                                        for (pass = 0; pass < 2; pass++) {
                                            double dum = xx * xx + yy * yy;
                                            double r = sqrt(dum + zz * zz);
                                            double r1 = sqrt(dum);
                                            double theta, phi, dum1;

                                            if (Min_r <= r) {
                                                if (r < fabs(zz)) dum1 = (zz >= 0.0 ? 1.0 : -1.0);
                                                else dum1 = zz / r;
                                                theta = acos(dum1);

                                                if (Min_r <= r1) {
                                                    if (r1 < fabs(yy)) dum1 = (yy >= 0.0 ? 1.0 : -1.0);
                                                    else dum1 = yy / r1;
                                                    if (0.0 <= xx) phi = asin(dum1);
                                                    else phi = PI - asin(dum1);
                                                } else {
                                                    phi = 0.0;
                                                }
                                            } else {
                                                theta = 0.5 * PI;
                                                phi = 0.0;
                                            }

                                            R = r;
                                            Q = theta;
                                            P = phi;

                                            if (pass == 0 && R < Rmin0) {
                                                xx += Rmin0;
                                                yy += Rmin0;
                                                zz += Rmin0;
                                            } else {
                                                break;
                                            }
                                        }
                                    }

                                    /* radial spline of every (L0, Mul0) */
                                    if (rv[mesh - 1] < R) {
                                        for (L0 = 0; L0 <= maxl; L0++) {
                                            const int nb = spb_p[wan * (F3_DORB_L0MAX + 1) + L0];
                                            for (Mul0 = 0; Mul0 < nb; Mul0++) {
                                                RF[L0][Mul0] = 0.0;
                                                dRF[L0][Mul0] = 0.0;
                                            }
                                        }
                                        po = 1;
                                    } else {
                                        int m;
                                        double rm_or_R;
                                        int below = (R < rv[0]);
                                        double h1, h2, h3, x1, x2, y1v, y2v, y12, y22;
                                        double dum, dum1, dum2, dum3, dum4;
                                        size_t rpos = rwb_p[wan];

                                        if (below) {
                                            m = 4;
                                            rm_or_R = rv[m];
                                        } else {
                                            int mp_min = 0, mp_max = mesh - 1;

                                            do {
                                                m = (mp_min + mp_max) / 2;
                                                if (rv[m] < R) mp_min = m;
                                                else mp_max = m;
                                            } while ((mp_max - mp_min) != 1);
                                            m = mp_max;
                                            rm_or_R = R;
                                        }

                                        /* the boundary meshes fold the outer stencil point back
                                           inward instead of reading past the table */
                                        h2 = rv[m] - rv[m - 1];
                                        h3 = (m == mesh - 1) ? 0.0 : (rv[m + 1] - rv[m]);
                                        h1 = (m == 1) ? 0.0 : (rv[m - 1] - rv[m - 2]);
                                        if (m == mesh - 1) h3 = -(h1 + h2);
                                        if (m == 1) h1 = -(h2 + h3);

                                        x1 = rm_or_R - rv[m - 1];
                                        x2 = rm_or_R - rv[m];
                                        y1v = x1 / h2;
                                        y2v = x2 / h2;
                                        y12 = y1v * y1v;
                                        y22 = y2v * y2v;

                                        dum = h1 + h2;
                                        dum1 = h1 / h2 / dum;
                                        dum2 = h2 / h1 / dum;
                                        dum = h2 + h3;
                                        dum3 = h2 / h3 / dum;
                                        dum4 = h3 / h2 / dum;

                                        for (L0 = 0; L0 <= maxl; L0++) {
                                            const int nb = spb_p[wan * (F3_DORB_L0MAX + 1) + L0];

                                            for (Mul0 = 0; Mul0 < nb; Mul0++) {
                                                const double* rwf = rwf_p + rpos;
                                                double f2 = rwf[m - 1];
                                                double f3 = rwf[m];
                                                double f4 = (m == mesh - 1) ? 0.0 : rwf[m + 1];
                                                double f1 = (m == 1) ? f4 : rwf[m - 2];
                                                double g1, g2, f, df;

                                                rpos += (size_t)mesh;

                                                if (m == mesh - 1) f4 = f1;

                                                dum = f3 - f2;
                                                g1 = dum * dum1 + (f2 - f1) * dum2;
                                                g2 = (f4 - f3) * dum3 + dum * dum4;

                                                f = y22 * (3.0 * f2 + h2 * g1 + (2.0 * f2 + h2 * g1) * y2v)
                                                    + y12 * (3.0 * f3 - h2 * g2 - (2.0 * f3 - h2 * g2) * y1v);

                                                df = 2.0 * y2v / h2 * (3.0 * f2 + h2 * g1 + (2.0 * f2 + h2 * g1) * y2v)
                                                    + y22 * (2.0 * f2 + h2 * g1) / h2
                                                    + 2.0 * y1v / h2 * (3.0 * f3 - h2 * g2 - (2.0 * f3 - h2 * g2) * y1v)
                                                    - y12 * (2.0 * f3 - h2 * g2) / h2;

                                                if (below) {
                                                    double aa, bb, cc, dd;
                                                    const double rm = rm_or_R;

                                                    if (L0 == 0) {
                                                        aa = 0.0;
                                                        bb = 0.5 * df / rm;
                                                        cc = 0.0;
                                                        dd = f - bb * rm * rm;
                                                    } else if (L0 == 1) {
                                                        aa = (rm * df - f) / (2.0 * rm * rm * rm);
                                                        bb = 0.0;
                                                        cc = df - 3.0 * aa * rm * rm;
                                                        dd = 0.0;
                                                    } else {
                                                        bb = (3.0 * f - rm * df) / (rm * rm);
                                                        aa = (f - bb * rm * rm) / (rm * rm * rm);
                                                        cc = 0.0;
                                                        dd = 0.0;
                                                    }

                                                    RF[L0][Mul0] = aa * R * R * R + bb * R * R + cc * R + dd;
                                                    dRF[L0][Mul0] = 3.0 * aa * R * R + 2.0 * bb * R + cc;
                                                } else {
                                                    RF[L0][Mul0] = f;
                                                    dRF[L0][Mul0] = df;
                                                }
                                            }
                                        }
                                    }

                                    /* angular parts and assembly */
                                    {
                                        const double Rmin0 = 10e-14;
                                        double dRx = 0.0, dRy = 0.0, dRz = 0.0;
                                        double dQx = 0.0, dQy = 0.0, dQz = 0.0;
                                        double dPx = 0.0, dPy = 0.0, dPz = 0.0;

                                        if (po == 0) {
                                            const double siQ = sin(Q);
                                            const double coQ = cos(Q);
                                            const double siP = sin(P);
                                            const double coP = cos(P);
                                            double dum, dum1, dum2;

                                            dRx = siQ * coP;
                                            dRy = siQ * siP;
                                            dRz = coQ;

                                            if (Rmin0 < R) {
                                                dQx = coQ * coP / R;
                                                dQy = coQ * siP / R;
                                                dQz = -siQ / R;
                                                dPx = -siP / R;
                                                dPy = coP / R;
                                                dPz = 0.0;
                                            }

                                            for (L0 = 0; L0 <= maxl; L0++) {
                                                if (L0 == 0) {
                                                    AF[0] = 0.282094791773878;
                                                    dAFQ[0] = 0.0;
                                                    dAFP[0] = 0.0;
                                                } else if (L0 == 1) {
                                                    dum = 0.48860251190292 * siQ;

                                                    AF[1] = dum * coP;
                                                    AF[2] = dum * siP;
                                                    AF[3] = 0.48860251190292 * coQ;

                                                    dAFQ[1] = 0.48860251190292 * coQ * coP;
                                                    dAFQ[2] = 0.48860251190292 * coQ * siP;
                                                    dAFQ[3] = -0.48860251190292 * siQ;

                                                    dAFP[1] = -0.48860251190292 * siP;
                                                    dAFP[2] = 0.48860251190292 * coP;
                                                    dAFP[3] = 0.0;
                                                } else if (L0 == 2) {
                                                    dum1 = siQ * siQ;
                                                    dum2 = 1.09254843059208 * siQ * coQ;
                                                    AF[4] = 0.94617469575756 * coQ * coQ - 0.31539156525252;
                                                    AF[5] = 0.54627421529604 * dum1 * (1.0 - 2.0 * siP * siP);
                                                    AF[6] = 1.09254843059208 * dum1 * siP * coP;
                                                    AF[7] = dum2 * coP;
                                                    AF[8] = dum2 * siP;

                                                    dAFQ[4] = -1.89234939151512 * siQ * coQ;
                                                    dAFQ[5] = 1.09254843059208 * siQ * coQ * (1.0 - 2.0 * siP * siP);
                                                    dAFQ[6] = 2.18509686118416 * siQ * coQ * siP * coP;
                                                    dAFQ[7] = 1.09254843059208 * (1.0 - 2.0 * siQ * siQ) * coP;
                                                    dAFQ[8] = 1.09254843059208 * (1.0 - 2.0 * siQ * siQ) * siP;

                                                    dAFP[4] = 0.0;
                                                    dAFP[5] = -2.18509686118416 * siQ * siP * coP;
                                                    dAFP[6] = 1.09254843059208 * siQ * (1.0 - 2.0 * siP * siP);
                                                    dAFP[7] = -1.09254843059208 * coQ * siP;
                                                    dAFP[8] = 1.09254843059208 * coQ * coP;
                                                } else {
                                                    AF[9] = 0.373176332590116 * (5.0 * coQ * coQ * coQ - 3.0 * coQ);
                                                    AF[10] = 0.457045799464466 * coP * siQ * (5.0 * coQ * coQ - 1.0);
                                                    AF[11] = 0.457045799464466 * siP * siQ * (5.0 * coQ * coQ - 1.0);
                                                    AF[12] = 1.44530572132028 * siQ * siQ * coQ * (coP * coP - siP * siP);
                                                    AF[13] = 2.89061144264055 * siQ * siQ * coQ * siP * coP;
                                                    AF[14] = 0.590043589926644 * siQ * siQ * siQ * (4.0 * coP * coP * coP - 3.0 * coP);
                                                    AF[15] = 0.590043589926644 * siQ * siQ * siQ * (3.0 * siP - 4.0 * siP * siP * siP);

                                                    dAFQ[9] = 0.373176332590116 * siQ * (-15.0 * coQ * coQ + 3.0);
                                                    dAFQ[10] = 0.457045799464466 * coP * coQ * (15.0 * coQ * coQ - 11.0);
                                                    dAFQ[11] = 0.457045799464466 * siP * coQ * (15.0 * coQ * coQ - 11.0);
                                                    dAFQ[12] = 1.44530572132028 * (coP * coP - siP * siP) * siQ * (2.0 * coQ * coQ - siQ * siQ);
                                                    dAFQ[13] = 2.89061144264055 * coP * siP * siQ * (2.0 * coQ * coQ - siQ * siQ);
                                                    dAFQ[14] = 1.770130769779932 * coP * coQ * siQ * siQ * (-3.0 + 4.0 * coP * coP);
                                                    dAFQ[15] = 1.770130769779932 * coQ * siP * siQ * siQ * (3.0 - 4.0 * siP * siP);

                                                    dAFP[9] = 0.0;
                                                    dAFP[10] = 0.457045799464466 * siP * (-5.0 * coQ * coQ + 1.0);
                                                    dAFP[11] = 0.457045799464466 * coP * (5.0 * coQ * coQ - 1.0);
                                                    dAFP[12] = -5.781222885281120 * coP * coQ * siP * siQ;
                                                    dAFP[13] = 2.89061144264055 * coQ * siQ * (coP * coP - siP * siP);
                                                    dAFP[14] = 1.770130769779932 * siP * siQ * siQ * (1.0 - 4.0 * coP * coP);
                                                    dAFP[15] = 1.770130769779932 * coP * siQ * siQ * (1.0 - 4.0 * siP * siP);
                                                }
                                            }
                                        }

                                        i1 = -1;
                                        for (L0 = 0; L0 <= maxl; L0++) {
                                            const int nb = spb_p[wan * (F3_DORB_L0MAX + 1) + L0];

                                            for (Mul0 = 0; Mul0 < nb; Mul0++) {
                                                for (M0 = 0; M0 <= 2 * L0; M0++) {
                                                    double dChiR, dChiQ, dChiP;

                                                    i1++;
                                                    if (po == 0) {
                                                        dChiR = dRF[L0][Mul0] * AF[L0 * L0 + M0];
                                                        dChiQ = RF[L0][Mul0] * dAFQ[L0 * L0 + M0];
                                                        dChiP = RF[L0][Mul0] * dAFP[L0 * L0 + M0];

                                                        dchi[(size_t)i1 * 3 + 0] = -dRx * dChiR - dQx * dChiQ - dPx * dChiP;
                                                        dchi[(size_t)i1 * 3 + 1] = -dRy * dChiR - dQy * dChiQ - dPy * dChiP;
                                                        dchi[(size_t)i1 * 3 + 2] = -dRz * dChiR - dQz * dChiQ - dPz * dChiP;
                                                    } else {
                                                        dchi[(size_t)i1 * 3 + 0] = 0.0;
                                                        dchi[(size_t)i1 * 3 + 1] = 0.0;
                                                        dchi[(size_t)i1 * 3 + 2] = 0.0;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                    }
                } else if (dchi_len != 0) {
                    Force_upload(dchi_dev, (void*)(dchi_all + dchi_lo),
                        dchi_len * sizeof(double));
                }

                if (0 < npairs) {
                    const int spin_count = spins;
                    const int npairs_c = npairs;
#if OPENMX_GPU_HIP
                    int max_n_olg = 0;
                    size_t task_count;
                    double *task_f_dev;
                    double *pair_f_dev = (double*)(void*)(chunk_arena + o_pf);

                    for (int pp = 0; pp < npairs_c; pp++) {
                        if (max_n_olg < pm[pp].n_olg) max_n_olg = pm[pp].n_olg;
                    }
                    task_count = (size_t)npairs_c * (size_t)max_n_olg;
                    if (max_tf < task_count)
                        Force3_gpu_abort("Force3 GPU trace: task-force slot smaller than planned.");
                    /* lives in the planned arena; a separate allocation here
                       used to fail once the arena had claimed the free memory */
                    task_f_dev = (double*)(void*)(chunk_arena + o_tf);
#endif

                    {
                        const Force3GpuPair* pm = (const Force3GpuPair*)(const void*)(chunk_arena + o_pm);
                        const int* gl1 = (const int*)(const void*)(chunk_arena + o_gl1);
                        const int* gl2 = (const int*)(const void*)(chunk_arena + o_gl2);
                        /* with the Set_Hamiltonian reuse the FNAN orbitals are
                           read from the resident orbs1buf device copy; the
                           pair orb1_base offsets were rewritten accordingly */
                        const float* fn_buf = f3_use_seth_orbs1
                            ? shared_orbs1
                            : (const float*)(const void*)(chunk_arena + o_fn);
                        const double* dm_buf = (const double*)(const void*)(chunk_arena + o_dm);
#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for is_device_ptr(dchi_dev, vpot_dev_full, orbs_dev, pm, gl1, gl2, fn_buf, dm_buf, task_f_dev)
                        for (int task = 0; task < npairs_c * max_n_olg; task++) {
                            const int pp = task / max_n_olg;
                            const int Nog = task - pp * max_n_olg;
#else
                        double* pair_f = (double*)(void*)(chunk_arena + o_pf);

#pragma acc parallel loop gang vector_length(128) deviceptr(dchi_dev, vpot_dev_full, orbs_dev, \
    pm, gl1, gl2, fn_buf, dm_buf, pair_f)
                        for (int pp = 0; pp < npairs_c; pp++) {
#endif
                            const int NO0 = pm[pp].no0;
                            const int NO1 = pm[pp].no1;
                            const int n_olg = pm[pp].n_olg;
                            const int gl_off = pm[pp].glist_off;
                            const int vstride = pm[pp].vpot_stride;
                            const int use_fn = pm[pp].orb1_fnan;
                            const size_t dbase = pm[pp].dchi_base;
                            const size_t vbase = pm[pp].vpot_base;
                            const size_t obase = pm[pp].orb1_base;
                            const size_t dmoff = pm[pp].dm_off;
                            double fx = 0.0, fy = 0.0, fz = 0.0;

#if OPENMX_GPU_HIP
                            if (Nog < n_olg) {
#else
#pragma acc loop vector reduction(+:fx, fy, fz)
                            for (int Nog = 0; Nog < n_olg; Nog++) {
#endif
                                const int Nc = gl1[gl_off + Nog];
                                const int Nh = gl2[gl_off + Nog];
                                const float* orb1 = use_fn
                                    ? (fn_buf + obase + (size_t)Nog * (size_t)NO1)
                                    : (orbs_dev + obase + (size_t)Nh * (size_t)NO1);
                                const double* dchi = dchi_dev + dbase + (size_t)Nc * (size_t)NO0 * 3;

                                for (int spin = 0; spin < spin_count; spin++) {
                                    const double* dm = dm_buf + dmoff
                                        + (size_t)spin * (size_t)NO0 * (size_t)NO1;
                                    double tmpx = 0.0, tmpy = 0.0, tmpz = 0.0;

                                    for (int i = 0; i < NO0; i++) {
                                        double tmp0 = 0.0;

                                        for (int j = 0; j < NO1; j++) {
                                            tmp0 += (double)orb1[j] * dm[(size_t)i * (size_t)NO1 + j];
                                        }

                                        tmpx += dchi[(size_t)i * 3 + 0] * tmp0;
                                        tmpy += dchi[(size_t)i * 3 + 1] * tmp0;
                                        tmpz += dchi[(size_t)i * 3 + 2] * tmp0;
                                    }

                                    {
                                        const double Vpt = vpot_dev_full[vbase + (size_t)spin * (size_t)vstride + Nc];

                                        fx += tmpx * Vpt;
                                        fy += tmpy * Vpt;
                                        fz += tmpz * Vpt;
                                    }
                                }
                            }

#if OPENMX_GPU_HIP
                            task_f_dev[3 * (size_t)task + 0] = fx;
                            task_f_dev[3 * (size_t)task + 1] = fy;
                            task_f_dev[3 * (size_t)task + 2] = fz;
                        }
                    }

                    /* Reduce the grid on the device into the pair slot that
                       is already part of the arena. Only three doubles per
                       pair cross PCIe; the large task array stays on device. */
#pragma omp target teams distribute thread_limit(128) is_device_ptr(task_f_dev, pair_f_dev)
                    for (int pp = 0; pp < npairs_c; pp++) {
                        double fx = 0.0, fy = 0.0, fz = 0.0;
#pragma omp parallel for reduction(+:fx,fy,fz)
                        for (int nog = 0; nog < max_n_olg; nog++) {
                            const size_t task = (size_t)pp * max_n_olg + nog;
                            fx += task_f_dev[3 * task + 0];
                            fy += task_f_dev[3 * task + 1];
                            fz += task_f_dev[3 * task + 2];
                        }
                        pair_f_dev[3 * (size_t)pp + 0] = fx;
                        pair_f_dev[3 * (size_t)pp + 1] = fy;
                        pair_f_dev[3 * (size_t)pp + 2] = fz;
                    }
                    Force_download(pair_f, pair_f_dev,
#else
                            pair_f[3 * (size_t)pp + 0] = fx;
                            pair_f[3 * (size_t)pp + 1] = fy;
                            pair_f[3 * (size_t)pp + 2] = fz;
                        }
                    }

                    Force_download(pair_f, chunk_arena + o_pf,
#endif /* OPENMX_GPU_HIP */
                        sizeof(double) * 3U * (size_t)npairs_c);

                    {
                        int q = 0;

                        while (q < npairs) {
                            const int mc_atom = pm[q].atom;
                            const int Gc_AN = M2G[mc_atom];
                            double ax = 0.0, ay = 0.0, az = 0.0;

                            while (q < npairs && pm[q].atom == mc_atom) {
                                ax += pair_f[3 * (size_t)q + 0];
                                ay += pair_f[3 * (size_t)q + 1];
                                az += pair_f[3 * (size_t)q + 2];
                                q++;
                            }

                            if (forces) {
                                forces[3*(size_t)Gc_AN]+=ax*GridVol;
                                forces[3*(size_t)Gc_AN+1]+=ay*GridVol;
                                forces[3*(size_t)Gc_AN+2]+=az*GridVol;
                            } else {
                            Gxyz[Gc_AN][17] += ax * GridVol;
                            Gxyz[Gc_AN][18] += ay * GridVol;
                            Gxyz[Gc_AN][19] += az * GridVol;
                            }

                            if (2 <= level_stdout) {
                                printf("<Force>  force(3) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                                    myid, mc_atom, Gc_AN, ax * GridVol, ay * GridVol, az * GridVol);
                                fflush(stdout);
                            }
                        }
                    }
                }

            }
        }
    }

            success=1;
#if OPENMX_GPU_HIP
            openmx_target_free(chunk_arena);
#else
            acc_free(chunk_arena);
#endif
f3_chunk_cleanup:
            free(a_pt0);
            free(a_dchi);
            free(a_no0);
            free(a_wan);
            free(pt_aidx);
            free(pm_h);
            free(pair_f);
            free(dm_buf);
            free(fn_buf);
            free(gl2);
            free(gl1);
            free(pm);
        }

        free(plan_dm);
        free(plan_fn);
        free(plan_gl);
        free(plan_pairs);
        free(chunk_bound);
        free(seth_pair_base);
    }

    free(sp_nb);
    free(sp_maxl);
    free(sp_mesh);
    free(rwf_base);
    free(rv_off);
    free(pao_rwf);
    free(pao_rv);
#if OPENMX_GPU_HIP
    hipFree(orbs_dev);
#else
    acc_free(orbs_dev);
#endif
    free(orb_stage);
    free(orb_off);

    /* return the pooled chunk buffers to CUDA so the next force stage
       measures the true free memory */
#if OPENMX_GPU_HIP
    hipDeviceSynchronize();
    if (hipDeviceSynchronize() == hipSuccess) {
        ((void)0);
#else
    acc_wait_all();
    if (cudaDeviceSynchronize() == cudaSuccess) {
        acc_clear_freelists();
#endif
    }
    return success;
}

static int Force3_GpuTrace(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, const double *dchi,const size_t *dchi_off,
    double *potential,const size_t *vpot_off,double *xyz,const size_t *xyz_off,int dorb,size_t budget, const OpenMXElectronicViews *electronic)
{
    SetHamiltonianMETables tables;const float *orbs1=NULL;int rank;
    MPI_Comm_rank(mpi_comm_level1,&rank);int kind=Cnt_switch==1;
    int have=Set_Hamiltonian_MatrixElementsTables_Ready(hamiltonian_state, kind) && Set_Hamiltonian_GetMatrixElementsTables(hamiltonian_state, kind,&tables) && tables.orbs1_resident;
#if OPENMX_GPU_HIP
    if(have){orbs1=openmx_target_deviceptr((void*)tables.orbs1buf);if(!orbs1)have=0;}
#else
    if(have){orbs1=acc_deviceptr((void*)tables.orbs1buf);if(!orbs1)have=0;}
#endif
    return Force3_GpuTrace_Part(atomic, 1,Matomnum+1,rank,NULL,have?&tables:NULL,orbs1,dchi,dchi_off,potential,vpot_off,xyz,xyz_off,dorb,budget, electronic);
}

typedef struct {
    int mc,rank,points,no;double ***derivative,**potential;
    const OpenMXElectronicViews *electronic;
    size_t *offset;int *neighbor,*point;double force[3];
} Force3Capacity;
static int Force3_capacity_visit(void *context,size_t row,OpenMXBilinearEmit emit,void *target)
{
    Force3Capacity *c=context;int axis=row/c->points,nc=row%c->points;
    for(size_t k=c->offset[nc];k<c->offset[nc+1];k++){
        int h=c->neighbor[k],nog=c->point[k],gh=natn[M2G[c->mc]][h],no1=Spe_Total_CNO[WhatSpecies[gh]];
        int nh=GListTAtoms2[c->mc][h][nog],mh=F_G2M[gh];
        const Type_Orbs_Grid *orb=G2ID[gh]==c->rank?Orbs_Grid[mh][nh]:Orbs_Grid_FNAN[c->mc][h][nog];
        for(int spin=0;spin<=SpinP_switch;spin++){
            OpenMXBilinearTerm t={0};t.left=(OpenMXBilinearSpan){NULL,c->derivative[nc],axis,0,c->no,sizeof(double)};
            t.right=(OpenMXBilinearSpan){orb,NULL,0,1,no1,sizeof(Type_Orbs_Grid)};
            t.matrix_rows[0]=c->electronic->DM[0][spin][c->mc][h];t.scaled=1;t.scale[0]=c->potential[spin][nc];
            if(!emit(target,&t))return 0;
        }
    }
    return 1;
}
static void Force3_capacity_commit(void *context,size_t first,size_t last,const double *values)
{
    Force3Capacity *c=context;
    for(size_t row=first;row<last;row++)c->force[row/c->points]+=values[row-first];
}
static int Force3_capacity_atom(int mc,int rank,double ***derivative,double **potential,int enabled, const OpenMXElectronicViews *electronic)
{
    Force3Capacity c={0};c.electronic=electronic;c.mc=mc;c.rank=rank;c.derivative=derivative;c.potential=potential;
    size_t terms=0;int valid=1;
    if(mc){
        int gc=M2G[mc];c.points=GridN_Atom[gc];c.no=Spe_Total_CNO[WhatSpecies[gc]];
        for(int h=0;h<=FNAN[gc];h++)terms+=NumOLG[mc][h];
        c.offset=calloc((size_t)c.points+1,sizeof(size_t));
        c.neighbor=(malloc)((terms?terms:1)*sizeof(int));c.point=(malloc)((terms?terms:1)*sizeof(int));
        size_t *cursor=(malloc)(((size_t)c.points+1)*sizeof(size_t));
        valid=c.offset && c.neighbor && c.point && cursor;
        if(valid){
            for(int h=0;h<=FNAN[gc];h++)for(int k=0;k<NumOLG[mc][h];k++)c.offset[GListTAtoms1[mc][h][k]+1]++;
            for(int i=0;i<c.points;i++)c.offset[i+1]+=c.offset[i];
            memcpy(cursor,c.offset,((size_t)c.points+1)*sizeof(size_t));
            for(int h=0;h<=FNAN[gc];h++)for(int k=0;k<NumOLG[mc][h];k++){
                size_t at=cursor[GListTAtoms1[mc][h][k]]++;c.neighbor[at]=h;c.point[at]=k;
            }
        }
        free(cursor);
    }
    OpenMXBilinearSource source={(size_t)3*c.points,1,0,&c,Force3_capacity_visit,Force3_capacity_commit};
    int ok=openmx_gpu_bilinear_execute(mpi_comm_level1,&source,valid?0:-1,enabled,"force-grid-capacity");
    if(ok && mc)for(int axis=0;axis<3;axis++)Gxyz[M2G[mc]][17+axis]+=c.force[axis]*GridVol;
    free(c.offset);free(c.neighbor);free(c.point);return ok;
}

/* Point-major form of Force3 part 2 (OPENMX_HOST_SIMD): the pairs of one
   atom are taken in groups (in h order) whose overlap-grid visits fit the
   term buffer; the kernel visits every grid point once per group (its
   derivative row read once), forming the legacy per-visit terms into slots,
   and the master thread sums the slots in the legacy pair/point/spin order.
   The derivative volume must be flat (points of 3*List_YOUSO[7] doubles,
   rows of three), else the pair loop stays. */
#define F3_POINT_BLOCK 256
#define F3_POINT_GROUP_VISITS ((size_t)1 << 19)
typedef struct {
    OpenMXForceGridPoints view;
    size_t *point_offsets, *cursor, *pair_offset;
    int *visit_pair, *visit_row, *visit_term, *pair_columns;
    const float *const **pair_rows;
    double *terms, *dm;
    size_t dm_bytes, capacity, max_points;
    int spins, h_begin, h_end;
    double sum[3];
} Force3Points;

static void Force3_points_destroy(Force3Points *p)
{
    free(p->point_offsets); free(p->cursor); free(p->pair_offset);
    free(p->visit_pair); free(p->visit_row); free(p->visit_term); free(p->pair_columns);
    free((void*)p->pair_rows); free(p->terms); free(p->dm);
    memset(p, 0, sizeof(*p));
}

static void Force3_points_create(Force3Points *p, int mode)
{
    size_t capacity = F3_POINT_GROUP_VISITS, max_points = 1;
    int Mc_AN, h_AN;

    memset(p, 0, sizeof(*p));
    if (mode == OPENMX_HOST_SIMD_LEGACY) return;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        if (max_points < (size_t)GridN_Atom[Gc_AN]) max_points = (size_t)GridN_Atom[Gc_AN];
        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            if (capacity < (size_t)NumOLG[Mc_AN][h_AN]) capacity = (size_t)NumOLG[Mc_AN][h_AN];
        }
    }
    p->spins = SpinP_switch + 1;
    p->capacity = capacity;
    p->max_points = max_points;
    p->point_offsets = (size_t*)malloc(sizeof(size_t) * (max_points + 1));
    p->cursor = (size_t*)malloc(sizeof(size_t) * (max_points + 1));
    p->pair_offset = (size_t*)malloc(sizeof(size_t) * ((size_t)List_YOUSO[8] + 1));
    p->visit_pair = (int*)malloc(sizeof(int) * capacity);
    p->visit_row = (int*)malloc(sizeof(int) * capacity);
    p->visit_term = (int*)malloc(sizeof(int) * capacity);
    p->pair_columns = (int*)malloc(sizeof(int) * (size_t)List_YOUSO[8]);
    p->pair_rows = (const float *const **)malloc(sizeof(const float *const *) * (size_t)List_YOUSO[8]);
    p->terms = (double*)malloc(sizeof(double) * capacity * (size_t)p->spins * 3);
    p->dm_bytes = openmx_core_force_grid_density_bytes(List_YOUSO[7], List_YOUSO[7], p->spins, List_YOUSO[8]);
    p->dm = (double*)malloc(p->dm_bytes ? p->dm_bytes : sizeof(double));
    if (p->point_offsets == NULL || p->cursor == NULL || p->pair_offset == NULL || p->visit_pair == NULL ||
        p->visit_row == NULL || p->visit_term == NULL || p->pair_columns == NULL || p->pair_rows == NULL ||
        p->terms == NULL || p->dm == NULL) Force3_points_destroy(p);
}

/* The visits of the pairs [h_begin, h_end) of the atom, h_end chosen so that
   they fit the term buffer; 0 when the derivative volume is not flat or a
   density plane is refused (the pair loop then runs). */
static int Force3_points_plan(Force3Points *p, int Mc_AN, int Gc_AN, int NO0, int myid, double ******DM,
    double ***dChi0, double **Vpot_grid, int mode, int h_begin)
{
    const int fan = FNAN[Gc_AN], np = GridN_Atom[Gc_AN], spins = p->spins;
    const size_t point_stride = 3 * (size_t)List_YOUSO[7];
    const double *base = np ? dChi0[0][0] : NULL;
    size_t visits = 0, at;
    int h_AN, Nc, Nog, i, h_end = h_begin;

    if (h_begin == 0) {
        /* once per atom: the volume's point rows and their three-double rows */
        for (Nc = 0; Nc < np; Nc++) if (dChi0[Nc][0] != base + (size_t)Nc * point_stride) return 0;
        for (i = 1; i < NO0 && np; i++) if (dChi0[0][i] != dChi0[0][0] + 3 * (size_t)i) return 0;
    }
    while (h_end <= fan && visits + (size_t)NumOLG[Mc_AN][h_end] <= p->capacity) {
        visits += (size_t)NumOLG[Mc_AN][h_end];
        h_end++;
    }
    if (h_end == h_begin) return 0;
    for (Nc = 0; Nc <= np; Nc++) p->point_offsets[Nc] = 0;
    for (h_AN = h_begin; h_AN < h_end; h_AN++) {
        for (Nog = 0; Nog < NumOLG[Mc_AN][h_AN]; Nog++) p->point_offsets[GListTAtoms1[Mc_AN][h_AN][Nog] + 1]++;
    }
    for (Nc = 0; Nc < np; Nc++) p->point_offsets[Nc + 1] += p->point_offsets[Nc];
    memcpy(p->cursor, p->point_offsets, sizeof(size_t) * ((size_t)np + 1));
    visits = 0;
    for (h_AN = h_begin; h_AN < h_end; h_AN++) {
        const int Gh_AN = natn[Gc_AN][h_AN], Mh_AN = F_G2M[Gh_AN], NO1 = Spe_Total_CNO[WhatSpecies[Gh_AN]];
        const int local = G2ID[Gh_AN] == myid;
        const double *const *density[4] = { NULL, NULL, NULL, NULL };
        int spin;

        p->pair_offset[h_AN] = visits;
        p->pair_columns[h_AN] = NO1;
        p->pair_rows[h_AN] = local ? (const float *const *)Orbs_Grid[Mh_AN] : (const float *const *)Orbs_Grid_FNAN[Mc_AN][h_AN];
        for (spin = 0; spin < spins; spin++) density[spin] = (const double *const *)DM[0][spin][Mc_AN][h_AN];
        if (!openmx_core_force_grid_density(density, NO0, NO1, List_YOUSO[7], spins, h_AN, p->dm, p->dm_bytes, mode)) return 0;
        for (Nog = 0; Nog < NumOLG[Mc_AN][h_AN]; Nog++) {
            at = p->cursor[GListTAtoms1[Mc_AN][h_AN][Nog]]++;
            p->visit_pair[at] = h_AN;
            p->visit_row[at] = local ? GListTAtoms2[Mc_AN][h_AN][Nog] : Nog;
            p->visit_term[at] = (int)(visits + (size_t)Nog);
        }
        visits += (size_t)NumOLG[Mc_AN][h_AN];
    }
    memset(&p->view, 0, sizeof(p->view));
    p->view.rows = NO0;
    p->view.spins = spins;
    p->view.points = np;
    p->view.columns_max = List_YOUSO[7];
    p->view.pad_rows = ((size_t)NO0 + OPENMX_FORCE_SIMD_PAD - 1) / OPENMX_FORCE_SIMD_PAD * OPENMX_FORCE_SIMD_PAD;
    p->view.dm = p->dm;
    p->view.pair_columns = p->pair_columns;
    p->view.point_offsets = p->point_offsets;
    p->view.visit_pair = p->visit_pair;
    p->view.visit_row = p->visit_row;
    p->view.visit_term = p->visit_term;
    p->view.pair_rows = p->pair_rows;
    p->view.derivative = base;
    p->view.point_stride = point_stride;
    p->view.row_stride = 3;
    p->view.potential = (const double *const *)Vpot_grid;
    p->view.terms = p->terms;
    p->h_begin = h_begin;
    p->h_end = h_end;
    return 1;
}

/* The slots of the group in the legacy pair/point/spin order. */
static void Force3_points_sum(Force3Points *p, int Mc_AN)
{
    int h_AN, Nog, spin;

    for (h_AN = p->h_begin; h_AN < p->h_end; h_AN++) {
        for (Nog = 0; Nog < NumOLG[Mc_AN][h_AN]; Nog++) {
            for (spin = 0; spin < p->spins; spin++) {
                const double *term = p->terms + ((p->pair_offset[h_AN] + (size_t)Nog) * (size_t)p->spins + (size_t)spin) * 3;
                p->sum[0] += term[0];
                p->sum[1] += term[1];
                p->sum[2] += term[2];
            }
        }
    }
}

/* Force3 part 1 through the Core's orbital-derivative kernel (the cosine
   variant: direction cosines instead of the spherical angles, last-ulp
   differences from Get_dOrbitals_work) on blocks of grid points; the
   displacements are the dx, dy, dz of the loop. The tables are the PAO
   radial tables of every species as Set_Orbitals_Grid stages them. */
#define F3_DP_BLOCK 256
typedef struct {
    int active;
    OpenMXOrbitalsTables tables;
    double *rv, *rwf, translations[3];
    size_t *rv_off, *rwf_base;
    int *mesh, *maxl, *nb;
} Force3Dpoints;

static void Force3_dpoints_destroy(Force3Dpoints *d)
{
    free(d->rv); free(d->rwf); free(d->rv_off); free(d->rwf_base); free(d->mesh); free(d->maxl); free(d->nb);
    memset(d, 0, sizeof(*d));
}

static void Force3_dpoints_create(Force3Dpoints *d, const OpenMXAtomicViews *atomic, int mode, int cnt_switch, int dorb)
{
    size_t rv_count = 0, rwf_count = 0, rpos;
    int w, L0, Mul0, i;

    memset(d, 0, sizeof(*d));
    if (mode == OPENMX_HOST_SIMD_LEGACY || cnt_switch != 0 || dorb) return;
    /* the kernel covers L0 <= 3, at most eight radial functions per L0 and at least six mesh points */
    for (w = 0; w < SpeciesNum; w++) {
        if (atomic->species.basis_lmax[w] > 3 || atomic->species.pao_mesh[w] < 6) return;
        for (L0 = 0; L0 <= atomic->species.basis_lmax[w]; L0++) {
            if (atomic->species.basis[(size_t)w * atomic->species.angular_channels + (size_t)L0] > 8) return;
        }
    }
    d->rv_off = (size_t*)malloc(sizeof(size_t) * ((size_t)SpeciesNum + 1));
    d->rwf_base = (size_t*)malloc(sizeof(size_t) * ((size_t)SpeciesNum + 1));
    d->mesh = (int*)malloc(sizeof(int) * (size_t)SpeciesNum);
    d->maxl = (int*)malloc(sizeof(int) * (size_t)SpeciesNum);
    d->nb = (int*)malloc(sizeof(int) * (size_t)SpeciesNum * 4);
    if (d->rv_off == NULL || d->rwf_base == NULL || d->mesh == NULL || d->maxl == NULL || d->nb == NULL) { Force3_dpoints_destroy(d); return; }
    for (w = 0; w < SpeciesNum; w++) {
        int nb_tot = 0;

        d->rv_off[w] = rv_count;
        d->rwf_base[w] = rwf_count;
        d->mesh[w] = atomic->species.pao_mesh[w];
        d->maxl[w] = atomic->species.basis_lmax[w];
        for (L0 = 0; L0 <= 3; L0++) {
            const int nb = L0 <= atomic->species.basis_lmax[w]
                ? atomic->species.basis[(size_t)w * atomic->species.angular_channels + (size_t)L0] : 0;
            d->nb[w * 4 + L0] = nb;
            nb_tot += nb;
        }
        rv_count += (size_t)atomic->species.pao_mesh[w];
        rwf_count += (size_t)nb_tot * (size_t)atomic->species.pao_mesh[w];
    }
    d->rv_off[SpeciesNum] = rv_count;
    d->rwf_base[SpeciesNum] = rwf_count;
    d->rv = (double*)malloc(sizeof(double) * (rv_count ? rv_count : 1));
    d->rwf = (double*)malloc(sizeof(double) * (rwf_count ? rwf_count : 1));
    if (d->rv == NULL || d->rwf == NULL) { Force3_dpoints_destroy(d); return; }
    for (w = 0; w < SpeciesNum; w++) {
        rpos = d->rwf_base[w];
        for (i = 0; i < atomic->species.pao_mesh[w]; i++) d->rv[d->rv_off[w] + (size_t)i] = openmx_radial_row2(&atomic->pao_radii,w)[i];
        for (L0 = 0; L0 <= atomic->species.basis_lmax[w]; L0++) {
            for (Mul0 = 0; Mul0 < atomic->species.basis[(size_t)w * atomic->species.angular_channels + (size_t)L0]; Mul0++) {
                for (i = 0; i < atomic->species.pao_mesh[w]; i++) d->rwf[rpos++] = openmx_radial_row4(&atomic->orbitals,w,L0,Mul0)[i];
            }
        }
    }
    d->tables.rv = d->rv;
    d->tables.rwf = d->rwf;
    d->tables.translations = d->translations;
    d->tables.rv_off = d->rv_off;
    d->tables.rwf_base = d->rwf_base;
    d->tables.mesh = d->mesh;
    d->tables.maxl = d->maxl;
    d->tables.nb = d->nb;
    d->tables.species = SpeciesNum;
    d->tables.l0max = 3;
    d->tables.mulmax = 8;
    d->tables.cells = 1;
    d->active = 1;
}

/* The derivatives of a block of points [Nc0, Nc0+count) into their rows;
   a refused block takes Get_dOrbitals_work point by point. */
static void Force3_dpoints_block(const Force3Dpoints *d, const OpenMXAtomicViews *atomic, int Cwan, int NO0, int Nc0, int count,
    const OpenMXOrbitalsDisplacement *in, double *out, int mode, int use_gpu_trace, double *dchi_all, const size_t *dchi_off,
    int Mc_AN, double ***dChi0, double **dorbs0, OpenMXOrbitalBuffers work)
{
    const int ok = openmx_core_orbitals_dpoints_cosines(&d->tables, in, (size_t)count, out, mode);
    int k, i;

    for (k = 0; k < count; k++) {
        const int Nc = Nc0 + k;

        if (!ok) Get_dOrbitals_work(atomic, Cwan, in[k].x, in[k].y, in[k].z, dorbs0, work);
        for (i = 0; i < NO0; i++) {
            double* dchi = use_gpu_trace
                ? (dchi_all + dchi_off[Mc_AN] + ((size_t)Nc * (size_t)NO0 + (size_t)i) * 3)
                : dChi0[Nc][i];
            if (ok) {
                const double *src = out + ((size_t)k * (size_t)NO0 + (size_t)i) * 3;
                dchi[0] = src[0];
                dchi[1] = src[1];
                dchi[2] = src[2];
            } else {
                dchi[0] = dorbs0[1][i];
                dchi[1] = dorbs0[2][i];
                dchi[2] = dorbs0[3][i];
            }
        }
    }
}

/* Part-2 contraction of one (Mc_AN,h_AN) pair through the Core's host
   kernel (OPENMX_HOST_SIMD): lanes across the density-matrix rows, the
   legacy point/spin/row order, sums accumulated in place. 0 when refused. */
static int Force3_simd_pair(int mode, void *scratch, size_t bytes, int myid, int Mc_AN, int h_AN,
    int Mh_AN, int Gh_AN, int NO0, int NO1, double ******DM, double ***dChi0, double **Vpot_grid,
    double *sumx, double *sumy, double *sumz)
{
    OpenMXForceGridPair pair;
    double sums[3];
    int spin;

    if (mode == OPENMX_HOST_SIMD_LEGACY || scratch == NULL || NumOLG[Mc_AN][h_AN] <= 0) return 0;
    memset(&pair, 0, sizeof(pair));
    pair.rows = NO0;
    pair.columns = NO1;
    pair.spins = SpinP_switch + 1;
    pair.points = NumOLG[Mc_AN][h_AN];
    for (spin = 0; spin <= SpinP_switch; spin++) pair.density[spin] = (const double *const *)DM[0][spin][Mc_AN][h_AN];
    pair.center = GListTAtoms1[Mc_AN][h_AN];
    if (G2ID[Gh_AN] == myid) {
        pair.neighbor = GListTAtoms2[Mc_AN][h_AN];
        pair.neighbor_rows = (const float *const *)Orbs_Grid[Mh_AN];
    } else {
        pair.neighbor = NULL;
        pair.neighbor_rows = (const float *const *)Orbs_Grid_FNAN[Mc_AN][h_AN];
    }
    pair.derivative = (const double *const *const *)dChi0;
    pair.potential = (const double *const *)Vpot_grid;
    sums[0] = *sumx;
    sums[1] = *sumy;
    sums[2] = *sumz;
    if (!openmx_core_force_grid_pair(&pair, sums, scratch, bytes, mode)) return 0;
    *sumx = sums[0];
    *sumy = sums[1];
    *sumz = sums[2];
    return 1;
}

static void Force3_capacity_cpu(int Mc_AN,int myid,double ***dChi0,double **Vpot_grid, const OpenMXElectronicViews *electronic,
    OpenMXSolverInvocation *scratch)
{
  double ******DM=electronic->DM;

    int Gc_AN=M2G[Mc_AN],NO0=Spe_Total_CNO[WhatSpecies[Gc_AN]];
    double sumx=0,sumy=0,sumz=0;
            int h_AN;
#pragma omp parallel reduction(+:sumx,sumy,sumz)
            {
            const int f3_simd_mode = OpenMX_HostSimdMode();
            const size_t f3_simd_bytes = f3_simd_mode == OPENMX_HOST_SIMD_LEGACY ? 0
                : openmx_core_force_grid_scratch(List_YOUSO[7], List_YOUSO[7], SpinP_switch + 1);
            void *f3_simd = f3_simd_bytes ? OpenMX_Solver_Real(scratch, "Force3:simd", (f3_simd_bytes + sizeof(double) - 1) / sizeof(double)) : NULL;
#pragma omp for schedule(static)
            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                double orbs1[List_YOUSO[7]];

                int Gh_AN = natn[Gc_AN][h_AN];
                int Mh_AN = F_G2M[Gh_AN];
                int Hwan = WhatSpecies[Gh_AN];
                int NO1 = Spe_Total_CNO[Hwan];

                if (Force3_simd_pair(f3_simd_mode, f3_simd, f3_simd_bytes, myid, Mc_AN, h_AN, Mh_AN, Gh_AN, NO0, NO1,
                        DM, dChi0, Vpot_grid, &sumx, &sumy, &sumz)) continue;

                int Nog;

                for (Nog = 0; Nog < NumOLG[Mc_AN][h_AN]; Nog++) {

                    int Nc = GListTAtoms1[Mc_AN][h_AN][Nog];
                    int Nh = GListTAtoms2[Mc_AN][h_AN][Nog];

                    double** const ai_dorbs0 = dChi0[Nc];

                    /* set orbs1 */

                    const Type_Orbs_Grid* restrict orbs1_source;
                    if (G2ID[Gh_AN] == myid) {
                        orbs1_source = Orbs_Grid[Mh_AN][Nh];
                    } else {
                        orbs1_source = Orbs_Grid_FNAN[Mc_AN][h_AN][Nog];
                    }
                    int j;
#pragma omp simd
                    for (j = 0; j < NO1; j++) {
                        orbs1[j] = (double)orbs1_source[j];
                    }

                    int spin;
                    for (spin = 0; spin <= SpinP_switch; spin++) {
                        double** dm = DM[0][spin][Mc_AN][h_AN];

                        double tmpx = 0.0;
                        double tmpy = 0.0;
                        double tmpz = 0.0;

                        int i;
                        for (i = 0; i < NO0; i++) {
                            double tmp0 = 0.0;
                            const double* restrict dm_row = dm[i];
                            int j;
#pragma omp simd reduction(+:tmp0)
                            for (j = 0; j < NO1; j++) {
                                tmp0 += orbs1[j] * dm_row[j];
                            }

                            tmpx += ai_dorbs0[i][0] * tmp0;
                            tmpy += ai_dorbs0[i][1] * tmp0;
                            tmpz += ai_dorbs0[i][2] * tmp0;
                        }

                        /* due to difference in the definition between density matrix and density */
                        double Vpt = Vpot_grid[spin][Nc];
                        sumx += tmpx * Vpt;
                        sumy += tmpy * Vpt;
                        sumz += tmpz * Vpt;

                    } /* spin */
                } /* Nog */

            } /* h_AN, here omp barrier is called implicitly because of end of for loop  */
            } /* #pragma omp parallel */

    Gxyz[Gc_AN][17]+=sumx*GridVol;Gxyz[Gc_AN][18]+=sumy*GridVol;Gxyz[Gc_AN][19]+=sumz*GridVol;
}

/* Preserve the upstream float tables and float-product rounding, including
   with scf.fp32.enable=off; that option controls optional accelerated paths. */
/* The late route of Force3 on the host SIMD path: a rank whose batched trace
   failed after part 1 takes its atoms back. The grid potentials (and, with
   on-device derivatives, the displacements) come back from the device copies
   part 1 uploaded; the derivatives come from the Core's cosine kernel in
   blocks of points (Get_dOrbitals_work when its tables do not cover the
   basis, or the flat host derivatives without on-device derivatives); the
   contraction is the SIMD pair kernel. Local to the rank: no collectives. */
static void Force3_late_host(const OpenMXAtomicViews *atomic, const OpenMXElectronicViews *electronic,
    OpenMXSolverInvocation *scratch, int myid, double ***dChi0, double **Vpot_grid,
    double *vpot_stage, double *vpot_dev_full, const size_t *vpot_off,
    double *xyz_stage, double *xyz_dev_full, const size_t *xyz_off, int dorb,
    const double *dchi_all, const size_t *dchi_off)
{
    Force3Dpoints dp;
    const int mode = OpenMX_HostSimdMode();
    int mc;

    Force3_dpoints_create(&dp, atomic, mode, Cnt_switch, 0);
    for (mc = 1; mc <= Matomnum; mc++) {
        const int gc = M2G[mc], wan = WhatSpecies[gc];
        const int no = atomic->species.contracted_orbitals[wan], ng = GridN_Atom[gc];
        int spin;

#if OPENMX_GPU_HIP
        openmx_target_download(vpot_stage, vpot_dev_full + vpot_off[mc], (size_t)(SpinP_switch + 1) * (size_t)ng * sizeof(double));
#else
        Force_download(vpot_stage, vpot_dev_full + vpot_off[mc], (size_t)(SpinP_switch + 1) * (size_t)ng * sizeof(double));
#endif
        for (spin = 0; spin <= SpinP_switch; spin++)
            memcpy(Vpot_grid[spin], vpot_stage + (size_t)spin * (size_t)ng, (size_t)ng * sizeof(double));
        if (dorb) {
#if OPENMX_GPU_HIP
            openmx_target_download(xyz_stage, xyz_dev_full + xyz_off[mc], 3 * (size_t)ng * sizeof(double));
#else
            Force_download(xyz_stage, xyz_dev_full + xyz_off[mc], 3 * (size_t)ng * sizeof(double));
#endif
#pragma omp parallel
            {
                double **dorbs0 = OpenMX_Solver_AlignedRealMatrix(scratch, "Force3:orbitals", 4, List_YOUSO[7]);
                OpenMXOrbitalBuffers work;
                OpenMXOrbitalsDisplacement *in = dp.active
                    ? (OpenMXOrbitalsDisplacement*)OpenMX_Solver_Real(scratch, "Force3:dp-in",
                        (size_t)F3_DP_BLOCK * sizeof(OpenMXOrbitalsDisplacement) / sizeof(double) + 1) : NULL;
                double *out = dp.active ? OpenMX_Solver_Real(scratch, "Force3:dp-out", (size_t)F3_DP_BLOCK * (size_t)List_YOUSO[7] * 3) : NULL;
                int nc0;

                OpenMX_Solver_Orbitals(scratch, "Force3:orbital-sampler",
                    (int)atomic->orbitals.extent[1] - 1, (int)atomic->orbitals.extent[2], 1, &work);
#pragma omp for schedule(static)
                for (nc0 = 0; nc0 < ng; nc0 += F3_DP_BLOCK) {
                    const int count = nc0 + F3_DP_BLOCK < ng ? F3_DP_BLOCK : ng - nc0;
                    int k, i, axis;

                    if (dp.active) {
                        for (k = 0; k < count; k++) {
                            const double *x = xyz_stage + 3 * (size_t)(nc0 + k);
                            in[k].wan = wan;
                            in[k].no = no;
                            in[k].x = x[0];
                            in[k].y = x[1];
                            in[k].z = x[2];
                        }
                        Force3_dpoints_block(&dp, atomic, wan, no, nc0, count, in, out, mode, 0, NULL, NULL, mc,
                            dChi0, dorbs0, work);
                    } else {
                        for (k = 0; k < count; k++) {
                            const double *x = xyz_stage + 3 * (size_t)(nc0 + k);
                            Get_dOrbitals_work(atomic, wan, x[0], x[1], x[2], dorbs0, work);
                            for (i = 0; i < no; i++)
                                for (axis = 0; axis < 3; axis++) dChi0[nc0 + k][i][axis] = dorbs0[axis + 1][i];
                        }
                    }
                }
            }
        } else {
            int nc, i;
            for (nc = 0; nc < ng; nc++)
                for (i = 0; i < no; i++)
                    memcpy(dChi0[nc][i], dchi_all + dchi_off[mc] + 3 * ((size_t)nc * (size_t)no + (size_t)i), 3 * sizeof(double));
        }
        Force3_capacity_cpu(mc, myid, dChi0, Vpot_grid, electronic, scratch);
    }
    Force3_dpoints_destroy(&dp);
}

#if OPENMX_GPU_HIP
/* Preserve the upstream float tables and float-product rounding, including
   with scf.fp32.enable=off; that option controls optional accelerated paths. */
/* Host SIMD (OPENMX_HOST_SIMD) evaluation of the fused Force4B traces, the
   per-block form of the CUDA translation unit (its cache-tiled orders are not
   ported: the HIP Force4B lifetimes differ). The Core's projector kernel forms
   H_c[m][n] of one block with the legacy per-element arithmetic (lanes across
   n, upstream float products) and the trace keeps the legacy m/n
   order; legacy mode, no context (NULL) or a refused block keeps the loops.
   One instance per thread; legacy mode leaves every buffer NULL. */
#else
/* Host SIMD (OPENMX_HOST_SIMD) evaluation of the fused Force4B traces. The
   Core's force kernel forms H_c[m][n] of one projector block with the legacy
   per-element arithmetic, and the glue keeps the legacy accumulation order
   while reusing blocks from cache: a lane operand prepared once (the
   derivative blocks of k in case 1, the blocks of a few h in case 2) serves
   every block that shares it, and per-pair slots let the in-order sums
   follow. One instance per thread; legacy mode leaves every buffer NULL. */
/* defined below with the other derivative routines */
static void dHVNA(const OpenMXVnaMatrixViews *vna, int where_flag, int Mc_AN, int h_AN, int q_AN,
    Type_DS_VNA***** DS_VNA1,
    double***** TmpHVNA2, double***** TmpHVNA3,
    double** Hx, double** Hy, double** Hz);
#define F4B_HOST_TILE_MAX 4
#define F4B_HOST_LANE_BUDGET (768u * 1024u)
#endif
typedef struct {
#if OPENMX_GPU_HIP
    int mode, projectors;
    size_t stride, plane;
    void *scratch; size_t scratch_bytes;
    double *block;
#else
    int mode, projectors, tile, neighbour_cap;
    size_t stride, plane;                        /* List_YOUSO[7]; one component of a block */
    void *scratch; size_t scratch_bytes;         /* transposition scratch of an unprepared block */
    double *block;                               /* one H block (3 planes) */
    unsigned char *lanes; size_t lane_set_bytes; /* tile prepared lane sets of 4 planes */
    double *slots; int *slot_ok;                 /* case 2: tile*neighbour_cap blocks of a tile */
    int *q_list; double *q_force;                /* case 1, local: the fused q's and their sums */
#endif
} Force4BSimd;

static void Force4B_simd_prepare(OpenMXSolverInvocation *scratch, Force4BSimd *simd)
{
#if OPENMX_GPU_HIP
    memset(simd, 0, sizeof(*simd));
    simd->mode = OpenMX_HostSimdMode();
    simd->projectors = (List_YOUSO[35] + 1) * (List_YOUSO[35] + 1) * List_YOUSO[34];
    simd->stride = (size_t)List_YOUSO[7];
    simd->plane = simd->stride * simd->stride;
    if (simd->mode == OPENMX_HOST_SIMD_LEGACY) return;
    simd->scratch_bytes = openmx_core_force_vna_scratch(List_YOUSO[7], simd->projectors, 2, 0);
#else
    const int num_projectors = (List_YOUSO[35] + 1) * (List_YOUSO[35] + 1) * List_YOUSO[34];
    size_t sets;

    memset(simd, 0, sizeof(*simd));
    simd->mode = OpenMX_HostSimdMode();
    simd->projectors = num_projectors;
    simd->stride = (size_t)List_YOUSO[7];
    simd->plane = simd->stride * simd->stride;
    simd->neighbour_cap = List_YOUSO[8];
    simd->tile = 1;
    if (simd->mode == OPENMX_HOST_SIMD_LEGACY) return;
    simd->scratch_bytes = openmx_core_force_vna_scratch(List_YOUSO[7], num_projectors, 2, 0);
#endif
    simd->scratch = simd->scratch_bytes
        ? OpenMX_Solver_Real(scratch, "Force4B:simd", (simd->scratch_bytes + sizeof(double) - 1) / sizeof(double)) : NULL;
    simd->block = OpenMX_Solver_Real(scratch, "Force4B:simd-block", 3 * simd->plane);
#if OPENMX_GPU_HIP
}

/* H_c[m][n] of one block into simd->block (row stride simd->stride); 0 when
   the kernel refuses the request (the caller keeps its loop, same result). */
static int Force4B_simd_block(const Force4BSimd *simd, int terms, int rows, int columns,
    Type_DS_VNA **dx, Type_DS_VNA **dy, Type_DS_VNA **dz, Type_DS_VNA **row_value,
    Type_DS_VNA **value, Type_DS_VNA **cx, Type_DS_VNA **cy, Type_DS_VNA **cz)
{
    OpenMXForceVnaBlock b;
    int c;

    if (simd == NULL || simd->mode == OPENMX_HOST_SIMD_LEGACY || simd->block == NULL) return 0;
#else
    simd->lane_set_bytes = openmx_core_force_vna_lanes_bytes(List_YOUSO[7], num_projectors, 4);
    if (simd->lane_set_bytes) {
        sets = F4B_HOST_LANE_BUDGET / simd->lane_set_bytes;
        simd->tile = sets < 1 ? 1 : sets > F4B_HOST_TILE_MAX ? F4B_HOST_TILE_MAX : (int)sets;
        simd->lanes = (unsigned char*)OpenMX_Solver_Real(scratch, "Force4B:simd-lanes",
            (simd->lane_set_bytes * (size_t)simd->tile + sizeof(double) - 1) / sizeof(double));
    }
    simd->slots = OpenMX_Solver_Real(scratch, "Force4B:simd-slots",
        (size_t)simd->tile * (size_t)simd->neighbour_cap * 3 * simd->plane);
    simd->slot_ok = OpenMX_Solver_Int(scratch, "Force4B:simd-slot-ok", (size_t)simd->tile * (size_t)simd->neighbour_cap);
    simd->q_list = OpenMX_Solver_Int(scratch, "Force4B:simd-q", (size_t)simd->neighbour_cap);
    simd->q_force = OpenMX_Solver_Real(scratch, "Force4B:simd-force", 3 * (size_t)simd->neighbour_cap);
}

/* The lane operand of a block side, transposed once into lane set `set`
   (components row tables of count rows each); 0 when refused. */
static int Force4B_simd_lanes(const Force4BSimd *simd, int set,
    Type_DS_VNA **r0, Type_DS_VNA **r1, Type_DS_VNA **r2, Type_DS_VNA **r3,
    int components, int count, OpenMXForceVnaLanes *lanes)
{
    const float *const *tables[4];

    if (simd == NULL || simd->lanes == NULL || set < 0 || set >= simd->tile) return 0;
    tables[0] = (const float *const *)r0;
    tables[1] = (const float *const *)r1;
    tables[2] = (const float *const *)r2;
    tables[3] = (const float *const *)r3;
    return openmx_core_force_vna_lanes(tables, components, count, simd->projectors,
        simd->lanes + (size_t)set * simd->lane_set_bytes, simd->lane_set_bytes, lanes, simd->mode);
}

/* H_c[m][n] of one block into output (3 planes of simd->plane doubles, row
   stride simd->stride, [n][m] when lanes_rows); 0 when the kernel refuses the
   request (the caller keeps its loop, with the same result). */
static int Force4B_simd_block(const Force4BSimd *simd, int terms, int lanes_rows, const OpenMXForceVnaLanes *lanes,
    int rows, int columns,
    Type_DS_VNA **dx, Type_DS_VNA **dy, Type_DS_VNA **dz, Type_DS_VNA **row_value,
    Type_DS_VNA **value, Type_DS_VNA **cx, Type_DS_VNA **cy, Type_DS_VNA **cz, double *output)
{
    OpenMXForceVnaBlock b;
    int c;

    if (simd == NULL || simd->mode == OPENMX_HOST_SIMD_LEGACY || output == NULL) return 0;
#endif /* OPENMX_GPU_HIP */
    memset(&b, 0, sizeof(b));
    b.rows = rows;
    b.columns = columns;
    b.projectors = simd->projectors;
    b.terms = terms;
    b.fp32 = 1 /* Preserve upstream float projector products. */;
#if OPENMX_GPU_HIP
    b.lanes_rows = 0;
#else
    b.lanes_rows = lanes_rows;
    b.lanes = lanes;
#endif
    b.derivative[0] = (const float *const *)dx;
    b.derivative[1] = (const float *const *)dy;
    b.derivative[2] = (const float *const *)dz;
    b.row_value = (const float *const *)row_value;
    b.value = (const float *const *)value;
    b.column_derivative[0] = (const float *const *)cx;
    b.column_derivative[1] = (const float *const *)cy;
    b.column_derivative[2] = (const float *const *)cz;
#if OPENMX_GPU_HIP
    for (c = 0; c < 3; c++) b.output[c] = simd->block + (size_t)c * simd->plane;
    b.output_stride = simd->stride;
    return openmx_core_force_vna_block(&b, simd->scratch, simd->scratch_bytes, simd->mode);
}

/* Trace(CDM0*H) over the block in the legacy order (m outer, n inner). */
static void Force4B_simd_trace(const Force4BSimd *simd, int rows, int columns, double pref,
    double **cdm0, double **cdm1, double *fx, double *fy, double *fz)
{
    int m, n;

    for (m = 0; m < rows; m++) {
        const double *hx = simd->block + (size_t)m * simd->stride;
        const double *hy = hx + simd->plane;
        const double *hz = hy + simd->plane;
#else
    for (c = 0; c < 3; c++) b.output[c] = output + (size_t)c * simd->plane;
    b.output_stride = simd->stride;
    return openmx_core_force_vna_block(&b, lanes ? NULL : simd->scratch, lanes ? 0 : simd->scratch_bytes, simd->mode);
}

/* Trace(CDM0*H) over one block in the legacy order (m outer, n inner). */
static void Force4B_simd_trace(const Force4BSimd *simd, const double *block, int transposed, int rows, int columns,
    double pref, double **cdm0, double **cdm1, double *fx, double *fy, double *fz)
{
    const size_t plane = simd->plane, stride = simd->stride;
    int m, n;

    for (m = 0; m < rows; m++) {
#endif /* OPENMX_GPU_HIP */
        const double *cdm0_row = cdm0[m];
        const double *cdm1_row = cdm1 == NULL ? NULL : cdm1[m];
        for (n = 0; n < columns; n++) {
#if OPENMX_GPU_HIP
            const double cdm = cdm1_row == NULL ? cdm0_row[n] : cdm0_row[n] + cdm1_row[n];
            const double scale = pref * cdm;
            *fx += scale * hx[n];
            *fy += scale * hy[n];
            *fz += scale * hz[n];
#else
            const size_t at = transposed ? (size_t)n * stride + (size_t)m : (size_t)m * stride + (size_t)n;
            const double cdm = cdm1_row == NULL ? cdm0_row[n] : cdm0_row[n] + cdm1_row[n];
            const double scale = pref * cdm;
            *fx += scale * block[at];
            *fy += scale * block[plane + at];
            *fz += scale * block[2 * plane + at];
#endif
        }
    }
}

static void Force4B_case2_trace_fused(int Mc_AN, int Gc_AN,
    int h_AN, int q_AN, double***** CDM0, Type_DS_VNA***** DS_VNA,
    double* dEx, double* dEy, double* dEz, const Force4BSimd *simd)
{
    const int fp32 = 1 /* Preserve upstream float projector products. */;
    int m, n, l;
    const int Gh_AN = natn[Gc_AN][h_AN];
    const int Gq_AN = natn[Gc_AN][q_AN];
    const int Mh_AN = F_G2M[Gh_AN];
    const int Hwan = WhatSpecies[Gh_AN];
    const int Qwan = WhatSpecies[Gq_AN];
    const int ian = Spe_Total_CNO[Hwan];
    const int jan = Spe_Total_CNO[Qwan];
    const int kl = RMI1[Mc_AN][h_AN][q_AN];
    const int kl1 = RMI1[Mc_AN][0][h_AN];
    const int kl2 = RMI1[Mc_AN][0][q_AN];
    const int num_projectors = (List_YOUSO[35] + 1) * (List_YOUSO[35] + 1) * List_YOUSO[34];
    const double pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q_AN == h_AN)
        ? ((SpinP_switch == 0) ? 2.0 : 1.0)
        : ((SpinP_switch == 0) ? 4.0 : 2.0);
    const double rcut = Spe_Atom_Cut1[Hwan] + Spe_Atom_Cut1[Qwan];
    const double scale0 = pref * dampingF(rcut, Dis[Gh_AN][kl]);

#if OPENMX_GPU_HIP
    if (Force4B_simd_block(simd, 2, ian, jan,
#else
    if (Force4B_simd_block(simd, 2, 0, NULL, ian, jan,
#endif
            DS_VNA[1][Matomnum + 1][kl1], DS_VNA[2][Matomnum + 1][kl1], DS_VNA[3][Matomnum + 1][kl1],
            DS_VNA[0][Matomnum + 1][kl1],
            DS_VNA[0][Matomnum + 1][kl2], DS_VNA[1][Matomnum + 1][kl2], DS_VNA[2][Matomnum + 1][kl2],
#if OPENMX_GPU_HIP
            DS_VNA[3][Matomnum + 1][kl2])) {
        Force4B_simd_trace(simd, ian, jan, scale0, CDM0[0][Mh_AN][kl],
#else
            DS_VNA[3][Matomnum + 1][kl2], simd == NULL ? NULL : simd->block)) {
        Force4B_simd_trace(simd, simd->block, 0, ian, jan, scale0, CDM0[0][Mh_AN][kl],
#endif
            SpinP_switch == 0 ? NULL : CDM0[1][Mh_AN][kl], dEx, dEy, dEz);
        return;
    }

    for (m = 0; m < ian; m++) {
        const Type_DS_VNA* restrict h0 = DS_VNA[0][Matomnum + 1][kl1][m];
        const Type_DS_VNA* restrict hx = DS_VNA[1][Matomnum + 1][kl1][m];
        const Type_DS_VNA* restrict hy = DS_VNA[2][Matomnum + 1][kl1][m];
        const Type_DS_VNA* restrict hz = DS_VNA[3][Matomnum + 1][kl1][m];
        double* cdm0_row = CDM0[0][Mh_AN][kl][m];
        double* cdm1_row = (SpinP_switch == 0) ? NULL : CDM0[1][Mh_AN][kl][m];

        for (n = 0; n < jan; n++) {
            const Type_DS_VNA* restrict q0 = DS_VNA[0][Matomnum + 1][kl2][n];
            const Type_DS_VNA* restrict qx = DS_VNA[1][Matomnum + 1][kl2][n];
            const Type_DS_VNA* restrict qy = DS_VNA[2][Matomnum + 1][kl2][n];
            const Type_DS_VNA* restrict qz = DS_VNA[3][Matomnum + 1][kl2][n];
            double sumx = 0.0;
            double sumy = 0.0;
            double sumz = 0.0;

#pragma omp simd reduction(+:sumx, sumy, sumz)
            for (l = 0; l < num_projectors; l++) {
                sumx -= (fp32 ? (float)(hx[l] * q0[l]) : (double)hx[l] * (double)q0[l])
                      + (fp32 ? (float)(h0[l] * qx[l]) : (double)h0[l] * (double)qx[l]);
                sumy -= (fp32 ? (float)(hy[l] * q0[l]) : (double)hy[l] * (double)q0[l])
                      + (fp32 ? (float)(h0[l] * qy[l]) : (double)h0[l] * (double)qy[l]);
                sumz -= (fp32 ? (float)(hz[l] * q0[l]) : (double)hz[l] * (double)q0[l])
                      + (fp32 ? (float)(h0[l] * qz[l]) : (double)h0[l] * (double)qz[l]);
            }

            {
                const double cdm = (SpinP_switch == 0)
                    ? cdm0_row[n]
                    : cdm0_row[n] + cdm1_row[n];
                const double scale = scale0 * cdm;
                *dEx += scale * sumx;
                *dEy += scale * sumy;
                *dEz += scale * sumz;
            }
        }
    }
}

#if OPENMX_GPU_HIP
/* cached_q: the direction-0 rows of the q atom kept by a rank turn
   ((k,n) blocks of num_projectors), or NULL for the DS_VNA slot */
#else
/* One pair of the second case through dHVNA (h or q the centre, or h == q)
   with its legacy trace: the body of the untiled pair loop. */
static void Force4B_case2_pair_legacy(const OpenMXVnaMatrixViews *vna, int Mc_AN, int Gc_AN, int h_AN, int q_AN, int kl,
    double***** CDM0, Type_DS_VNA***** DS_VNA, double***** ActiveHVNA2, double***** ActiveHVNA3,
    double **HVNAx, double **HVNAy, double **HVNAz, double *dEx, double *dEy, double *dEz)
{
    const int Gh_AN = natn[Gc_AN][h_AN], Mh_AN = F_G2M[Gh_AN], Hwan = WhatSpecies[Gh_AN], ian = Spe_Total_CNO[Hwan];
    const int Gq_AN = natn[Gc_AN][q_AN], Qwan = WhatSpecies[Gq_AN], jan = Spe_Total_CNO[Qwan];
    double pref;
    int i, j;

    dHVNA(vna, 1, Mc_AN, h_AN, q_AN, DS_VNA, ActiveHVNA2, ActiveHVNA3, HVNAx, HVNAy, HVNAz);

    /* contribution of force = Trace(CDM0*dH) */

    if (SpinP_switch == 0) {

        pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q_AN == h_AN) ? 2.0 : 4.0;

        for (i = 0; i < ian; i++) {
            double* cdm0_row = CDM0[0][Mh_AN][kl][i];
            double* hvnax_row = HVNAx[i];
            double* hvnay_row = HVNAy[i];
            double* hvnaz_row = HVNAz[i];

            for (j = 0; j < jan; j++) {
                double cdm = pref * cdm0_row[j];
                *dEx += cdm * hvnax_row[j];
                *dEy += cdm * hvnay_row[j];
                *dEz += cdm * hvnaz_row[j];
            }
        }
    }

    else {

        pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q_AN == h_AN) ? 1.0 : 2.0;

        for (i = 0; i < ian; i++) {
            double* cdm0_row = CDM0[0][Mh_AN][kl][i];
            double* cdm1_row = CDM0[1][Mh_AN][kl][i];
            double* hvnax_row = HVNAx[i];
            double* hvnay_row = HVNAy[i];
            double* hvnaz_row = HVNAz[i];

            for (j = 0; j < jan; j++) {
                double cdm = pref * (cdm0_row[j] + cdm1_row[j]);
                *dEx += cdm * hvnax_row[j];
                *dEy += cdm * hvnay_row[j];
                *dEz += cdm * hvnaz_row[j];
            }
        }
    }
}

/* One tile of the second case: the blocks of the h of runs [first_run,
   last_run) of the pair list (runs of equal h) are prepared once, every q
   streams past them (q outer, into per-pair slots), then the tile's pairs are
   summed in the pair-list order, the dHVNA pairs where they stand. */
static void Force4B_case2_tiled(const OpenMXVnaMatrixViews *vna, int Mc_AN, int Gc_AN,
    double***** CDM0, Type_DS_VNA***** DS_VNA, double***** ActiveHVNA2, double***** ActiveHVNA3,
    double **HVNAx, double **HVNAy, double **HVNAz, const Force4BSimd *simd,
    const int *OneD2h_AN, const int *OneD2q_AN, const int *run_start, int first_run, int last_run,
    double *dEx, double *dEy, double *dEz)
{
    OpenMXForceVnaLanes lanes[F4B_HOST_TILE_MAX];
    int lanes_ok[F4B_HOST_TILE_MAX], cursor[F4B_HOST_TILE_MAX], run_h[F4B_HOST_TILE_MAX], run_ian[F4B_HOST_TILE_MAX];
    const int fan = FNAN[Gc_AN], begin = run_start[first_run], end = run_start[last_run];
    const int M1 = Matomnum + 1;
    int r, q, i;

    for (r = first_run; r < last_run; r++) {
        const int set = r - first_run, h_AN = OneD2h_AN[run_start[r]], kl1 = RMI1[Mc_AN][0][h_AN];

        run_h[set] = h_AN;
        cursor[set] = run_start[r];
        run_ian[set] = Spe_Total_CNO[WhatSpecies[natn[Gc_AN][h_AN]]];
        lanes_ok[set] = h_AN != 0 && 0 <= kl1 && Force4B_simd_lanes(simd, set,
            DS_VNA[1][M1][kl1], DS_VNA[2][M1][kl1], DS_VNA[3][M1][kl1], DS_VNA[0][M1][kl1], 4, run_ian[set], &lanes[set]);
    }
    for (i = begin; i < end; i++) simd->slot_ok[i - begin] = 0;

    /* every q streams once past the prepared h blocks of the tile */

    for (q = 0; q <= fan; q++) {
        for (r = first_run; r < last_run; r++) {
            const int set = r - first_run, run_end = run_start[r + 1];

            while (cursor[set] < run_end && OneD2q_AN[cursor[set]] < q) cursor[set]++;
            if (cursor[set] < run_end && OneD2q_AN[cursor[set]] == q) {
                const int h_AN = run_h[set], pair = cursor[set];

                if (lanes_ok[set] && q != 0 && h_AN != q) {
                    const int kl1 = RMI1[Mc_AN][0][h_AN], kl2 = RMI1[Mc_AN][0][q];
                    const int jan = Spe_Total_CNO[WhatSpecies[natn[Gc_AN][q]]];

                    simd->slot_ok[pair - begin] = 0 <= kl2 && Force4B_simd_block(simd, 2, 1, &lanes[set], run_ian[set], jan,
                        DS_VNA[1][M1][kl1], DS_VNA[2][M1][kl1], DS_VNA[3][M1][kl1], DS_VNA[0][M1][kl1],
                        DS_VNA[0][M1][kl2], DS_VNA[1][M1][kl2], DS_VNA[2][M1][kl2], DS_VNA[3][M1][kl2],
                        simd->slots + (size_t)(pair - begin) * 3 * simd->plane);
                }
                cursor[set]++;
            }
        }
    }

    /* the pairs of the tile in their list order */

    for (i = begin; i < end; i++) {
        const int h_AN = OneD2h_AN[i], q_AN = OneD2q_AN[i], kl = RMI1[Mc_AN][h_AN][q_AN];

        if (kl < 0) continue;
        if (h_AN != 0 && q_AN != 0 && h_AN != q_AN) {
            if (simd->slot_ok[i - begin]) {
                const int Gh_AN = natn[Gc_AN][h_AN], Mh_AN = F_G2M[Gh_AN], Hwan = WhatSpecies[Gh_AN], ian = Spe_Total_CNO[Hwan];
                const int Qwan = WhatSpecies[natn[Gc_AN][q_AN]], jan = Spe_Total_CNO[Qwan];
                const double pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q_AN == h_AN)
                    ? ((SpinP_switch == 0) ? 2.0 : 1.0)
                    : ((SpinP_switch == 0) ? 4.0 : 2.0);
                const double rcut = Spe_Atom_Cut1[Hwan] + Spe_Atom_Cut1[Qwan];
                const double scale0 = pref * dampingF(rcut, Dis[Gh_AN][kl]);

                Force4B_simd_trace(simd, simd->slots + (size_t)(i - begin) * 3 * simd->plane, 1, ian, jan, scale0,
                    CDM0[0][Mh_AN][kl], SpinP_switch == 0 ? NULL : CDM0[1][Mh_AN][kl], dEx, dEy, dEz);
            } else {
                Force4B_case2_trace_fused(Mc_AN, Gc_AN, h_AN, q_AN, CDM0, DS_VNA, dEx, dEy, dEz, simd);
            }
        } else {
            Force4B_case2_pair_legacy(vna, Mc_AN, Gc_AN, h_AN, q_AN, kl, CDM0, DS_VNA, ActiveHVNA2, ActiveHVNA3,
                HVNAx, HVNAy, HVNAz, dEx, dEy, dEz);
        }
    }
}

/* The tail of the legacy per-q trace of the first case: the damping, its
   derivative term, and the addition of the q's force to the atom's. */
static void Force4B_case1_finish(const OpenMXVnaMatrixViews *vna, int Mc_AN, int Gc_AN, int q_AN,
    double***** CDM0, const double force_in[3], double* dEx, double* dEy, double* dEz)
{
    int m, n;
    const int center_atom = natn[Gc_AN][0];
    const int q_atom = natn[Gc_AN][q_AN];
    const int center_local = F_G2M[center_atom];
    const int center_species = WhatSpecies[center_atom];
    const int q_species = WhatSpecies[q_atom];
    const int ian = Spe_Total_CNO[center_species];
    const int jan = Spe_Total_CNO[q_species];
    const int cdm_kl = RMI1[Mc_AN][0][q_AN];
    const double pref = (SpinP_switch == 0) ? 4.0 : 2.0;
    const double rcut = Spe_Atom_Cut1[center_species] + Spe_Atom_Cut1[q_species];
    const double distance = Dis[Gc_AN][q_AN];
    const double dmp = dampingF(rcut, distance);
    double force_x = force_in[0];
    double force_y = force_in[1];
    double force_z = force_in[2];

    force_x *= dmp;
    force_y *= dmp;
    force_z *= dmp;

    {
        double derivative_scale = 0.0;
        double r = distance;

        if (rcut > r) {
            derivative_scale = deri_dampingF(rcut, r) / dmp;
        }
        if (r < 1.0e-10) {
            r = 1.0e-10;
        }

        if (derivative_scale != 0.0) {
            double trace_hvna = 0.0;
            const int center_cell = ncn[Gc_AN][0];
            const int q_cell = ncn[Gc_AN][q_AN];

            for (m = 0; m < ian; m++) {
                double* cdm0_row = CDM0[0][center_local][cdm_kl][m];
                double* cdm1_row = (SpinP_switch == 0) ? NULL : CDM0[1][center_local][cdm_kl][m];
                for (n = 0; n < jan; n++) {
                    const double cdm = (SpinP_switch == 0)
                        ? cdm0_row[n]
                        : cdm0_row[n] + cdm1_row[n];
                    trace_hvna += pref * cdm * openmx_double_block_row(&vna->potential,0,Mc_AN,q_AN,m)[n];
                }
            }

            const double dx = derivative_scale
                * ((Gxyz[center_atom][1] + atv[center_cell][1])
                    - (Gxyz[q_atom][1] + atv[q_cell][1])) / r;
            const double dy = derivative_scale
                * ((Gxyz[center_atom][2] + atv[center_cell][2])
                    - (Gxyz[q_atom][2] + atv[q_cell][2])) / r;
            const double dz = derivative_scale
                * ((Gxyz[center_atom][3] + atv[center_cell][3])
                    - (Gxyz[q_atom][3] + atv[q_cell][3])) / r;
            force_x += trace_hvna * dx;
            force_y += trace_hvna * dy;
            force_z += trace_hvna * dz;
        }
    }

    *dEx += force_x;
    *dEy += force_y;
    *dEz += force_z;
}
#endif /* OPENMX_GPU_HIP */
static void Force4B_case1_trace_fused_rows(const OpenMXVnaMatrixViews *vna, int Mc_AN, int Gc_AN, int q_AN,
    double***** CDM0, Type_DS_VNA***** DS_VNA,
    const Type_DS_VNA* cached_q,
    double* dEx, double* dEy, double* dEz, const Force4BSimd *simd)
{
    const int fp32 = 1 /* Preserve upstream float projector products. */;
    int k, m, n, l;
    const int center_atom = natn[Gc_AN][0];
    const int q_atom = natn[Gc_AN][q_AN];
    const int center_local = F_G2M[center_atom];
    const int q_local = F_G2M[q_atom];
    const int q_storage = (q_local <= Matomnum) ? q_local : Matomnum + 1;
    const int center_species = WhatSpecies[center_atom];
    const int q_species = WhatSpecies[q_atom];
    const int ian = Spe_Total_CNO[center_species];
    const int jan = Spe_Total_CNO[q_species];
    const int cdm_kl = RMI1[Mc_AN][0][q_AN];
    const int num_projectors = (List_YOUSO[35] + 1) * (List_YOUSO[35] + 1) * List_YOUSO[34];
    const double pref = (SpinP_switch == 0) ? 4.0 : 2.0;
#if OPENMX_GPU_HIP
    const double rcut = Spe_Atom_Cut1[center_species] + Spe_Atom_Cut1[q_species];
    const double distance = Dis[Gc_AN][q_AN];
    const double dmp = dampingF(rcut, distance);
#else
    double force[3] = { 0.0, 0.0, 0.0 };
#endif
    double force_x = 0.0;
    double force_y = 0.0;
    double force_z = 0.0;

    for (k = 0; k <= FNAN[Gc_AN]; k++) {
        const int qk_kl = RMI1[Mc_AN][q_AN][k];
        if (qk_kl >= 0) {
#if OPENMX_GPU_HIP
            if (cached_q == NULL && Force4B_simd_block(simd, 1, ian, jan,
                    DS_VNA[1][Mc_AN][k], DS_VNA[2][Mc_AN][k], DS_VNA[3][Mc_AN][k], NULL,
                    DS_VNA[0][q_storage][qk_kl], NULL, NULL, NULL)) {
                Force4B_simd_trace(simd, ian, jan, pref, CDM0[0][center_local][cdm_kl],
#else
            if (cached_q == NULL && Force4B_simd_block(simd, 1, 0, NULL, ian, jan,
                    DS_VNA[1][Mc_AN][k], DS_VNA[2][Mc_AN][k], DS_VNA[3][Mc_AN][k], NULL,
                    DS_VNA[0][q_storage][qk_kl], NULL, NULL, NULL, simd == NULL ? NULL : simd->block)) {
                Force4B_simd_trace(simd, simd->block, 0, ian, jan, pref, CDM0[0][center_local][cdm_kl],
#endif
                    SpinP_switch == 0 ? NULL : CDM0[1][center_local][cdm_kl], &force_x, &force_y, &force_z);
                continue;
            }
            for (m = 0; m < ian; m++) {
                double* cdm0_row = CDM0[0][center_local][cdm_kl][m];
                double* cdm1_row = (SpinP_switch == 0) ? NULL : CDM0[1][center_local][cdm_kl][m];
                const Type_DS_VNA* restrict hx = DS_VNA[1][Mc_AN][k][m];
                const Type_DS_VNA* restrict hy = DS_VNA[2][Mc_AN][k][m];
                const Type_DS_VNA* restrict hz = DS_VNA[3][Mc_AN][k][m];

                for (n = 0; n < jan; n++) {
                    const Type_DS_VNA* restrict q0 = cached_q == NULL
                        ? DS_VNA[0][q_storage][qk_kl][n]
                        : cached_q + ((size_t)qk_kl * (size_t)jan + (size_t)n)
                            * (size_t)num_projectors;
                    double sumx = 0.0;
                    double sumy = 0.0;
                    double sumz = 0.0;

#pragma omp simd reduction(+:sumx, sumy, sumz)
                    for (l = 0; l < num_projectors; l++) {
                        sumx += (fp32 ? (float)(hx[l] * q0[l]) : (double)hx[l] * (double)q0[l]);
                        sumy += (fp32 ? (float)(hy[l] * q0[l]) : (double)hy[l] * (double)q0[l]);
                        sumz += (fp32 ? (float)(hz[l] * q0[l]) : (double)hz[l] * (double)q0[l]);
                    }

                    {
                        const double cdm = (SpinP_switch == 0)
                            ? cdm0_row[n]
                            : cdm0_row[n] + cdm1_row[n];
                        const double scale = pref * cdm;
                        force_x += scale * sumx;
                        force_y += scale * sumy;
                        force_z += scale * sumz;
                    }
                }
            }
        }
    }

#if OPENMX_GPU_HIP
    force_x *= dmp;
    force_y *= dmp;
    force_z *= dmp;

    {
        double derivative_scale = 0.0;
        double r = distance;

        if (rcut > r) {
            derivative_scale = deri_dampingF(rcut, r) / dmp;
        }
        if (r < 1.0e-10) {
            r = 1.0e-10;
        }

        if (derivative_scale != 0.0) {
            double trace_hvna = 0.0;
            const int center_cell = ncn[Gc_AN][0];
            const int q_cell = ncn[Gc_AN][q_AN];

            for (m = 0; m < ian; m++) {
                double* cdm0_row = CDM0[0][center_local][cdm_kl][m];
                double* cdm1_row = (SpinP_switch == 0) ? NULL : CDM0[1][center_local][cdm_kl][m];
                for (n = 0; n < jan; n++) {
                    const double cdm = (SpinP_switch == 0)
                        ? cdm0_row[n]
                        : cdm0_row[n] + cdm1_row[n];
                    trace_hvna += pref * cdm * openmx_double_block_row(&vna->potential,0,Mc_AN,q_AN,m)[n];
                }
            }

            const double dx = derivative_scale
                * ((Gxyz[center_atom][1] + atv[center_cell][1])
                    - (Gxyz[q_atom][1] + atv[q_cell][1])) / r;
            const double dy = derivative_scale
                * ((Gxyz[center_atom][2] + atv[center_cell][2])
                    - (Gxyz[q_atom][2] + atv[q_cell][2])) / r;
            const double dz = derivative_scale
                * ((Gxyz[center_atom][3] + atv[center_cell][3])
                    - (Gxyz[q_atom][3] + atv[q_cell][3])) / r;
            force_x += trace_hvna * dx;
            force_y += trace_hvna * dy;
            force_z += trace_hvna * dz;
        }
    }

    *dEx += force_x;
    *dEy += force_y;
    *dEz += force_z;
#else
    force[0] = force_x;
    force[1] = force_y;
    force[2] = force_z;
    Force4B_case1_finish(vna, Mc_AN, Gc_AN, q_AN, CDM0, force, dEx, dEy, dEz);
}

/* The fused local q's of one atom with k outer: the derivative blocks of k
   are prepared once and every q's block streams past them; each q sums its
   blocks in ascending k into q_force (the legacy order). Returns the number
   of q's in q_list (ascending), 0 when there is none, -1 when a kernel
   refused (the caller then runs the per-q path for every fused q). */
static int Force4B_case1_local_tiled(int Mc_AN, int Gc_AN, double***** CDM0, Type_DS_VNA***** DS_VNA, const Force4BSimd *simd)
{
    const int fan = FNAN[Gc_AN];
    const int center_atom = natn[Gc_AN][0];
    const int center_local = F_G2M[center_atom];
    const int ian = Spe_Total_CNO[WhatSpecies[center_atom]];
    const double pref = (SpinP_switch == 0) ? 4.0 : 2.0;
    OpenMXForceVnaLanes lanes;
    int nq = 0, k, i, q_AN;

    if (simd == NULL || simd->mode == OPENMX_HOST_SIMD_LEGACY || simd->lanes == NULL) return -1;
    for (q_AN = 1; q_AN <= fan; q_AN++) {
        if (F_G2M[natn[Gc_AN][q_AN]] <= Matomnum) simd->q_list[nq++] = q_AN;
    }
    if (nq == 0) return 0;
    for (i = 0; i < 3 * nq; i++) simd->q_force[i] = 0.0;

    for (k = 0; k <= fan; k++) {
        int any = 0;

        for (i = 0; i < nq && !any; i++) any = 0 <= RMI1[Mc_AN][simd->q_list[i]][k];
        if (!any) continue;
        if (!Force4B_simd_lanes(simd, 0, DS_VNA[1][Mc_AN][k], DS_VNA[2][Mc_AN][k], DS_VNA[3][Mc_AN][k], NULL, 3, ian, &lanes)) return -1;

        for (i = 0; i < nq; i++) {
            const int q = simd->q_list[i], qk_kl = RMI1[Mc_AN][q][k];
            int q_atom, q_storage, jan, cdm_kl;

            if (qk_kl < 0) continue;
            q_atom = natn[Gc_AN][q];
            q_storage = F_G2M[q_atom];
            jan = Spe_Total_CNO[WhatSpecies[q_atom]];
            cdm_kl = RMI1[Mc_AN][0][q];
            if (!Force4B_simd_block(simd, 1, 1, &lanes, ian, jan,
                    DS_VNA[1][Mc_AN][k], DS_VNA[2][Mc_AN][k], DS_VNA[3][Mc_AN][k], NULL,
                    DS_VNA[0][q_storage][qk_kl], NULL, NULL, NULL, simd->block)) return -1;
            Force4B_simd_trace(simd, simd->block, 1, ian, jan, pref, CDM0[0][center_local][cdm_kl],
                SpinP_switch == 0 ? NULL : CDM0[1][center_local][cdm_kl],
                simd->q_force + 3 * i, simd->q_force + 3 * i + 1, simd->q_force + 3 * i + 2);
        }
    }
    return nq;
#endif /* OPENMX_GPU_HIP */
}

static void Force4B_case1_trace_fused(const OpenMXVnaMatrixViews *vna, int Mc_AN, int Gc_AN, int q_AN,
    double***** CDM0, Type_DS_VNA***** DS_VNA,
    double* dEx, double* dEy, double* dEz, const Force4BSimd *simd)
{
    Force4B_case1_trace_fused_rows(vna, Mc_AN, Gc_AN, q_AN, CDM0, DS_VNA, NULL,
        dEx, dEy, dEz, simd);
}

#if !OPENMX_GPU_HIP
/* The first case for one received atom: every (atom, q = an image of the
   received atom, k) block, grouped by the received atom's neighbour index
   kl of k, so that each received block is prepared once and reused by every
   atom sharing it (phase A, any order, into per-(pair,k) slots); the atoms
   then sum their slots in ascending k (phase B, the legacy order). Slots
   exist for the valid k only, numbered pair by pair in ascending k; the
   plans of all received atoms share one grow-only arena of the Force4B call,
   so a received atom costs no allocation and its slots stay compact. */
typedef struct {
    int *ints; size_t int_capacity;
    double *slots; size_t slot_capacity;
} Force4BHaloArena;

static int Force4B_halo_reserve(void **buffer, size_t *capacity, size_t count, size_t element)
{
    size_t n;

    if (count <= *capacity) return 1;
    n = *capacity ? *capacity : 256;
    while (n < count) n *= 2;
    free(*buffer);
    *buffer = malloc(n * element);
    *capacity = *buffer != NULL ? n : 0;
    return *buffer != NULL;
}

static void Force4B_halo_arena_free(Force4BHaloArena *arena)
{
    free(arena->ints);
    free(arena->slots);
    memset(arena, 0, sizeof(*arena));
}

typedef struct {
    int valid, failed, kl_count, pair_count, triple_count, jan;
    int *bucket_start;                         /* [kl_count+1] */
    int *triple_pair, *triple_k, *triple_slot; /* [triple_count] */
    int *pair_mc, *pair_q, *pair_base;         /* [pair_count]: pair_base = its first slot */
    int *mc_first;                             /* [Matomnum+2]: the pairs of Mc_AN */
    double *slots;                             /* triple_count blocks of slot_values doubles */
    size_t slot_values;
} Force4BHaloPlan;

/* The plan borrows the arena; nothing to release per received atom. */
static void Force4B_halo_plan_free(Force4BHaloPlan *plan)
{
    memset(plan, 0, sizeof(*plan));
}

static void Force4B_halo_plan_build(Force4BHaloPlan *plan, Force4BHaloArena *arena, int Original_Mc_AN, int received, int active)
{
    int Mc_AN, j0, k, pairs = 0, triples = 0, at, kl, slot;
    int kl_count;
    size_t ints;
    int *cursor;

    memset(plan, 0, sizeof(*plan));
    if (!active || OpenMX_HostSimdMode() == OPENMX_HOST_SIMD_LEGACY) return;
    kl_count = FNAN[received] + 1;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        for (j0 = 1; j0 <= FNAN[Gc_AN]; j0++) {
            if (F_G2M[natn[Gc_AN][j0]] != Original_Mc_AN) continue;
            pairs++;
            for (k = 0; k <= FNAN[Gc_AN]; k++) {
                kl = RMI1[Mc_AN][j0][k];
                if (0 <= kl && kl < kl_count) triples++;
            }
        }
    }
    if (pairs == 0 || triples == 0) return;
    plan->kl_count = kl_count;
    plan->jan = Spe_Total_CNO[WhatSpecies[received]];
    plan->slot_values = 3 * (size_t)List_YOUSO[7] * (size_t)List_YOUSO[7];
    ints = 2 * ((size_t)kl_count + 1) + 3 * (size_t)triples + 3 * (size_t)pairs + (size_t)Matomnum + 2;
    if (!Force4B_halo_reserve((void**)&arena->ints, &arena->int_capacity, ints, sizeof(int)) ||
        !Force4B_halo_reserve((void**)&arena->slots, &arena->slot_capacity, plan->slot_values * (size_t)triples, sizeof(double))) {
        Force4B_halo_arena_free(arena);
        memset(plan, 0, sizeof(*plan));
        return;
    }
    plan->bucket_start = arena->ints;
    cursor = plan->bucket_start + kl_count + 1;
    plan->triple_pair = cursor + kl_count + 1;
    plan->triple_k = plan->triple_pair + triples;
    plan->triple_slot = plan->triple_k + triples;
    plan->pair_mc = plan->triple_slot + triples;
    plan->pair_q = plan->pair_mc + pairs;
    plan->pair_base = plan->pair_q + pairs;
    plan->mc_first = plan->pair_base + pairs;
    plan->slots = arena->slots;
    for (kl = 0; kl <= kl_count; kl++) plan->bucket_start[kl] = 0;
    pairs = 0;
    slot = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        plan->mc_first[Mc_AN] = pairs;
        for (j0 = 1; j0 <= FNAN[Gc_AN]; j0++) {
            if (F_G2M[natn[Gc_AN][j0]] != Original_Mc_AN) continue;
            plan->pair_mc[pairs] = Mc_AN;
            plan->pair_q[pairs] = j0;
            plan->pair_base[pairs] = slot;
            for (k = 0; k <= FNAN[Gc_AN]; k++) {
                kl = RMI1[Mc_AN][j0][k];
                if (0 <= kl && kl < kl_count) {
                    plan->bucket_start[kl + 1]++;
                    slot++;
                }
            }
            pairs++;
        }
    }
    plan->mc_first[Matomnum + 1] = pairs;
    for (kl = 0; kl < kl_count; kl++) plan->bucket_start[kl + 1] += plan->bucket_start[kl];
    memcpy(cursor, plan->bucket_start, sizeof(int) * (size_t)(kl_count + 1));
    /* the slots in pair order, ascending k: phase B reads them in this order */
    slot = 0;
    for (at = 0; at < pairs; at++) {
        const int mc = plan->pair_mc[at], q = plan->pair_q[at];
        for (k = 0; k <= FNAN[M2G[mc]]; k++) {
            kl = RMI1[mc][q][k];
            if (0 <= kl && kl < kl_count) {
                const int t = cursor[kl]++;
                plan->triple_pair[t] = at;
                plan->triple_k[t] = k;
                plan->triple_slot[t] = slot++;
            }
        }
    }
    plan->pair_count = pairs;
    plan->triple_count = plan->bucket_start[kl_count];
    plan->valid = 1;
}

/* Phase A for one received block kl: prepared once, then every (atom, k)
   derivative block of its bucket streams past it into the slot of (pair,k). */
static void Force4B_halo_bucket(Force4BHaloPlan *plan, int kl, Type_DS_VNA***** DS_VNA, const Force4BSimd *simd)
{
    OpenMXForceVnaLanes lanes;
    const int begin = plan->bucket_start[kl], end = plan->bucket_start[kl + 1];
    int t, failed = 0;

    if (begin == end) return;
    if (!Force4B_simd_lanes(simd, 0, DS_VNA[0][Matomnum + 1][kl], NULL, NULL, NULL, 1, plan->jan, &lanes)) failed = 1;
    for (t = begin; t < end && !failed; t++) {
        const int pair = plan->triple_pair[t], k = plan->triple_k[t], Mc_AN = plan->pair_mc[pair];
        const int ian = Spe_Total_CNO[WhatSpecies[natn[M2G[Mc_AN]][0]]];

        if (!Force4B_simd_block(simd, 1, 0, &lanes, ian, plan->jan,
                DS_VNA[1][Mc_AN][k], DS_VNA[2][Mc_AN][k], DS_VNA[3][Mc_AN][k], NULL,
                DS_VNA[0][Matomnum + 1][kl], NULL, NULL, NULL,
                plan->slots + (size_t)plan->triple_slot[t] * plan->slot_values)) failed = 1;
    }
    if (failed) {
#pragma omp atomic write
        plan->failed = 1;
    }
}

/* Phase B for one (atom, q): the slots in ascending k, then the legacy tail. */
static void Force4B_halo_trace(const Force4BHaloPlan *plan, const OpenMXVnaMatrixViews *vna, int Mc_AN, int Gc_AN, int q_AN,
    double***** CDM0, const Force4BSimd *simd, double* dEx, double* dEy, double* dEz)
{
    const int center_atom = natn[Gc_AN][0], center_local = F_G2M[center_atom];
    const int ian = Spe_Total_CNO[WhatSpecies[center_atom]], jan = plan->jan;
    const int cdm_kl = RMI1[Mc_AN][0][q_AN];
    const double pref = (SpinP_switch == 0) ? 4.0 : 2.0;
    double force[3] = { 0.0, 0.0, 0.0 };
    int at, k, base = -1;

    for (at = plan->mc_first[Mc_AN]; at < plan->mc_first[Mc_AN + 1]; at++) {
        if (plan->pair_q[at] == q_AN) { base = plan->pair_base[at]; break; }
    }
    if (base < 0) {
        /* not in the plan (never for a fused q): the per-q path */
        Force4B_case1_trace_fused(vna, Mc_AN, Gc_AN, q_AN, CDM0, NULL, dEx, dEy, dEz, simd);
        return;
    }
    for (k = 0; k <= FNAN[Gc_AN]; k++) {
        const int kl = RMI1[Mc_AN][q_AN][k];
        if (kl < 0 || kl >= plan->kl_count) continue;
        Force4B_simd_trace(simd, plan->slots + (size_t)(base++) * plan->slot_values, 0, ian, jan, pref,
            CDM0[0][center_local][cdm_kl], SpinP_switch == 0 ? NULL : CDM0[1][center_local][cdm_kl],
            &force[0], &force[1], &force[2]);
    }
    Force4B_case1_finish(vna, Mc_AN, Gc_AN, q_AN, CDM0, force, dEx, dEy, dEz);
}
#endif /* OPENMX_GPU_HIP */
static void dH_U_full(int Mc_AN, int h_AN, int q_AN,
    double***** OLP,
    double*** Hx, double*** Hy, double*** Hz, const OpenMXLocalBasisViews *local_basis,
    OpenMXLocalTensor3 scratch);

static void dH_U_NC_full(int Mc_AN, int h_AN, int q_AN,
    double***** OLP,
    dcomplex**** Hx, dcomplex**** Hy, dcomplex**** Hz, const OpenMXLocalBasisViews *local_basis);

static void dHNL(const OpenMXAtomicViews *atomic, const OpenMXProjectorForceView *projectors, int where_flag,
    int Mc_AN, int h_AN, int q_AN,
    double****** DS_NL1,
    dcomplex*** Hx, dcomplex*** Hy, dcomplex*** Hz, const OpenMXElectronicViews *electronic);

static void dHVNA(const OpenMXVnaMatrixViews *vna, int where_flag, int Mc_AN, int h_AN, int q_AN,
    Type_DS_VNA***** DS_VNA1,
    double***** TmpHVNA2, double***** TmpHVNA3,
    double** Hx, double** Hy, double** Hz);

static void dHNL_SO_rows(const OpenMXProjectorForceView *projectors,size_t species,
    double* sumx0r,
    double* sumy0r,
    double* sumz0r,
    double* sumx1r,
    double* sumy1r,
    double* sumz1r,
    double* sumx2r,
    double* sumy2r,
    double* sumz2r,
    double* sumx0i,
    double* sumy0i,
    double* sumz0i,
    double* sumx1i,
    double* sumy1i,
    double* sumz1i,
    double* sumx2i,
    double* sumy2i,
    double* sumz2i,
    double fugou,int reverse_energy,
    const double* restrict A0x, const double* restrict A0y, const double* restrict A0z,
    const double* restrict A1x, const double* restrict A1y, const double* restrict A1z,
    const double* restrict B0, const double* restrict B1);

static void dHCH(const OpenMXAtomicViews *atomic, const OpenMXCoreHoleView *hole, int where_flag,
    int Mc_AN, int h_AN, int q_AN,
    double***** OLP1,
    dcomplex*** Hx, dcomplex*** Hy, dcomplex*** Hz, const OpenMXElectronicViews *electronic);

static void dHCH_SO(double* sumx0r, double* sumx0i, double* sumy0r, double* sumy0i, double* sumz0r, double* sumz0i,
    double* sumx1r, double* sumx1i, double* sumy1r, double* sumy1i, double* sumz1r, double* sumz1i,
    double* sumx2r, double* sumx2i, double* sumy2r, double* sumy2i, double* sumz2r, double* sumz2i,
    double fugou,
    int Mc_AN, int k, int m,
    int Mj_AN, int kl, int n,
    int kg,
    double***** OLP1, const OpenMXCoreHoleView *hole, int reverse_penalty);

static void MPI_OLP(double***** OLP1, OpenMXSolverInvocation *scratch);
static void Force3(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *scratch);
static void Force4(const OpenMXAtomicViews *atomic);
static size_t Force4_OpenACC(const OpenMXAtomicViews *atomic, double* Fx, double* Fy, double* Fz, size_t* atom_terms);
static void Force4B(const OpenMXVnaMatrixViews *vna, const OpenMXReciprocalViews *reciprocal, double***** CDM0, const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *scratch);

static void Force_HNL(const OpenMXAtomicViews *atomic, double***** CDM0, double***** iDM0, const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *scratch);
typedef struct ForceHNLGpuContext ForceHNLGpuContext;
static int Force_HNL_GpuBegin(const OpenMXAtomicViews *atomic, double****** DS_NL, OpenMXSolverInvocation *scratch,ForceHNLGpuContext **output);
static void Force_HNL_GpuEnd(ForceHNLGpuContext *g);
static void Force_HNL_GpuArchiveHalo(ForceHNLGpuContext *g,double****** DS_NL, int Original_Mc_AN, int Gc_AN);
static void Force_HNL_GpuArchiveCase2(ForceHNLGpuContext *g,double****** DS_NL, int Mc_AN, int Gc_AN);
static void Force_HNL_GpuCase1Run(ForceHNLGpuContext *g,double***** CDM0, const OpenMXElectronicViews *electronic);
/* OPENMX_BAND_PROFILE=1: per-rank section lines of the force batches on
   stderr (no collective, unlike Force_profile_report) */
static int Force_PhaseProfileEnabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_BAND_PROFILE, 0);
}
static void Force_HNL_GpuCase2Run(ForceHNLGpuContext *g,double***** CDM0, const OpenMXElectronicViews *electronic);
static void Force_CoreHole(const OpenMXAtomicViews *atomic, double***** CDM0, double***** iDM0, const OpenMXElectronicViews *electronic, OpenMXSolverInvocation *scratch);
#include "openmx_force_stages.h"

typedef struct {
    OpenMXHamiltonianGpuState *hamiltonian_state;
    OpenMXDensityGpuState *density_state;
    const OpenMXAtomicViews *atomic;
    const OpenMXVnaMatrixViews *vna;
    const OpenMXReciprocalViews *reciprocal;
    double *****H0,******DS_NL,*****OLP,*****CDM,*****EDM;
    const OpenMXElectronicViews *electronic;
    const OpenMXLocalBasisViews *local_basis;
    const double *exact_exchange_gradient;
} ForceArguments;
static double Force_Impl(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXDensityGpuState *density_state, const OpenMXAtomicViews *atomic, const OpenMXVnaMatrixViews *vna, const OpenMXReciprocalViews *reciprocal, double***** H0,
    double****** DS_NL,
    double***** OLP,
    double***** CDM,
    double***** EDM, const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis,
    const double *exact_exchange_gradient, const OpenMXForceWorkspace *force_work);
static int Force_Operation(const OpenMXForceWorkspace *work,void *opaque,double *result)
{
    const ForceArguments *a=opaque;
    *result=Force_Impl(a->hamiltonian_state, a->density_state,a->atomic,a->vna,a->reciprocal,a->H0,a->DS_NL,a->OLP,a->CDM,a->EDM,
        a->electronic,a->local_basis,a->exact_exchange_gradient,work);
    return 1;
}
double Force(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXDensityGpuState *density_state, const OpenMXAtomicViews *atomic, const OpenMXVnaMatrixViews *vna, const OpenMXReciprocalViews *reciprocal, double***** H0,
    double****** DS_NL,
    double***** OLP,
    double***** CDM,
    double***** EDM, const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis,
    const double *exact_exchange_gradient)
{
    const int imaginary=(SO_switch==1 || (Hub_U_switch==1 && F_U_flag==1 && SpinP_switch==3)
        || Constraint_NCS_switch>=1 || Zeeman_NCS_switch==1 || Zeeman_NCO_switch==1);
    const OpenMXForceInput input={atomnum,Matomnum,MatomnumF,SpeciesNum,SpinP_switch,imaginary,
        F_M2G,WhatSpecies,atomic->species.contracted_orbitals,FNAN,natn};
    ForceArguments args={hamiltonian_state,density_state,atomic,vna,reciprocal,H0,DS_NL,OLP,CDM,EDM,electronic,local_basis,
        exact_exchange_gradient};
    double begin,end;
    dtime(&begin);
    (void)OpenMX_ForceRun(&input,Force_Operation,&args);
    dtime(&end);
    return end-begin;
}

static double Force_Impl(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXDensityGpuState *density_state, const OpenMXAtomicViews *atomic, const OpenMXVnaMatrixViews *vna, const OpenMXReciprocalViews *reciprocal, double***** H0,
    double****** DS_NL,
    double***** OLP,
    double***** CDM,
    double***** EDM, const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis,
    const double *exact_exchange_gradient, const OpenMXForceWorkspace *force_work)
{
    OpenMXSolverInvocation *scratch=force_work->scratch;

  double *****CntH0=electronic->CntH0;
  double *****CntOLP=electronic->CntOLP;
  double ******iDM=electronic->iDM;

    static int firsttime = 1;
    int Nc, GNc, GRc, Cwan, s1, s2, BN_AB;
    int Mc_AN, Gc_AN, MNc, start_q_AN;
    double x, y, z, dx, dy, dz, tmp0, tmp1, tmp2, tmp3;
    double xx, r2, tot_den;
    double sumx, sumy, sumz, r, dege, pref;
    int i, j, k, l, Hwan, Qwan, so, p0, q, q0;
    int h_AN, Gh_AN, q_AN, Gq_AN;
    int ian, jan, kl, spin, spinmax, al, be, p;
    size_t size_CDM0, size_iDM0;
    int tno0, tno1, tno2, Mh_AN, Mq_AN, n, num, size1, size2;
    int wanA, wanB, Gc_BN;
    int XC_P_switch;
    double time0;
    double dum = 0.0, dge;
    double dEx, dEy, dEz;
    double Cxyz[4];
    double *Fx, *Fy, *Fz;
    dcomplex*** Hx;
    dcomplex*** Hy;
    dcomplex*** Hz;
    double*** HUx = NULL;
    double*** HUy = NULL;
    double*** HUz = NULL;
    dcomplex**** NC_HUx = NULL;
    dcomplex**** NC_HUy = NULL;
    dcomplex**** NC_HUz = NULL;

    double***** CDM0;
    double***** iDM0 = NULL;
    double* tmp_array;
    double* tmp_array2;
    int *Snd_CDM0_Size = NULL, *Rcv_CDM0_Size = NULL;
    int *Snd_iDM0_Size = NULL, *Rcv_iDM0_Size = NULL;
    double TStime, TEtime;
    int numprocs, myid, tag = 999, ID, IDS, IDR;
    double Stime_atom, Etime_atom;
    double profile_stamp, profile_total_start;
    double***** Force2_source = NULL;
    double***** Force5_source = NULL;
    size_t* gpu_atom_terms = NULL;
    size_t gpu_total_terms;
    const int force_profile = openmx_env_flag_at(OPENMX_ENV_FORCE_PROFILE, 0);
    const int use_force_openacc = (scf_eigen_lib_flag == GPUSOLVER
#if OPENMX_GPU_HIP
        && openmx_env_flag_at(OPENMX_ENV_FORCE_GPU, Force_gpu_default_enabled()));
#else
        && openmx_env_flag_at(OPENMX_ENV_FORCE_GPU, 1));
#endif
    const int use_force4_openacc = (use_force_openacc
        && F_VNA_flag == 1
        && (ProExpn_VNA == 0 || ProExpn_VNA == 1));
    const int use_force2_openacc = (use_force_openacc
        && F_Kin_flag == 1
        && SO_switch == 0
        && Hub_U_switch == 0
        && Constraint_NCS_switch == 0
        && Zeeman_NCS_switch == 0
        && Zeeman_NCO_switch == 0);
    /* for OpenMP */
    int OMPID, Nthrds, Nprocs;
    double stime, etime;

    MPI_Status stat;
    MPI_Request request;

    /* MPI */
    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);

    const int use_iDM0 = (SO_switch == 1
        || (Hub_U_switch == 1 && F_U_flag == 1 && SpinP_switch == 3)
        || 1 <= Constraint_NCS_switch
        || Zeeman_NCS_switch == 1
        || Zeeman_NCO_switch == 1);

    MPI_Barrier(mpi_comm_level1);
    dtime(&TStime);
    profile_total_start = TStime;
    profile_stamp = TStime;

    /* the SCF-side device caches were released just before Force; return
       any blocks still parked in this rank's OpenACC freelist so the force
       batches (and the peer ranks) measure the true free device memory */
    if (use_force_openacc) {
#if OPENMX_GPU_HIP
        hipDeviceSynchronize();
#else
        acc_wait_all();
#endif
        Force_gpu_pool_flush();
    }

    /****************************************************
     allocation of arrays:
    ****************************************************/

    Fx=force_work->forces[0];Fy=force_work->forces[1];Fz=force_work->forces[2];
    CDM0=force_work->density_rows;iDM0=force_work->imaginary_rows;
    size_CDM0=force_work->density.layout.elements;
    size_iDM0=force_work->imaginary.layout.elements;
    Snd_CDM0_Size=OpenMX_Solver_Int(scratch,"Force:send-density-counts",numprocs);
    Rcv_CDM0_Size=OpenMX_Solver_Int(scratch,"Force:receive-density-counts",numprocs);
    if(use_iDM0){
        Snd_iDM0_Size=OpenMX_Solver_Int(scratch,"Force:send-imaginary-counts",numprocs);
        Rcv_iDM0_Size=OpenMX_Solver_Int(scratch,"Force:receive-imaginary-counts",numprocs);
    }

    /****************************************************
                        PrintMemory
    ****************************************************/

    if (firsttime) {
        PrintMemory("Force: Hx", sizeof(dcomplex) * List_YOUSO[7] * List_YOUSO[7], NULL);
        PrintMemory("Force: Hy", sizeof(dcomplex) * List_YOUSO[7] * List_YOUSO[7], NULL);
        PrintMemory("Force: Hz", sizeof(dcomplex) * List_YOUSO[7] * List_YOUSO[7], NULL);
        PrintMemory("Force: CDM0", sizeof(double) * size_CDM0, NULL);
        if (use_iDM0) {
            PrintMemory("Force: iDM0", sizeof(double) * size_iDM0, NULL);
        }
        firsttime = 0;
    }

    /****************************************************
      CDM to CDM0
    ****************************************************/

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

        Gc_AN = M2G[Mc_AN];
        Cwan = WhatSpecies[Gc_AN];
        tno1 = atomic->species.contracted_orbitals[Cwan];

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

            Gh_AN = natn[Gc_AN][h_AN];
            Hwan = WhatSpecies[Gh_AN];
            tno2 = atomic->species.contracted_orbitals[Hwan];

            for (spin = 0; spin <= SpinP_switch; spin++) {
                for (i = 0; i < tno1; i++) {
                    for (j = 0; j < tno2; j++) {
                        CDM0[spin][Mc_AN][h_AN][i][j] = CDM[spin][Mc_AN][h_AN][i][j];
                    }
                }
            }
        }
    }

    /****************************************************
      iDM to iDM0
    ****************************************************/

    if (use_iDM0) {

        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

            Gc_AN = M2G[Mc_AN];
            Cwan = WhatSpecies[Gc_AN];
            tno1 = atomic->species.contracted_orbitals[Cwan];

            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                Gh_AN = natn[Gc_AN][h_AN];
                Hwan = WhatSpecies[Gh_AN];
                tno2 = atomic->species.contracted_orbitals[Hwan];

                for (i = 0; i < tno1; i++) {
                    for (j = 0; j < tno2; j++) {
                        iDM0[0][Mc_AN][h_AN][i][j] = iDM[0][0][Mc_AN][h_AN][i][j];
                        iDM0[1][Mc_AN][h_AN][i][j] = iDM[0][1][Mc_AN][h_AN][i][j];
                    }
                }
            }
        }
    }

    /****************************************************
     MPI:

     CDM0
    ****************************************************/

    /***********************************
               set data size
    ************************************/

    for (ID = 0; ID < numprocs; ID++) {

        IDS = (myid + ID) % numprocs;
        IDR = (myid - ID + numprocs) % numprocs;

        if (ID != 0) {
            tag = 999;

            /* find data size to send block data */
            if (F_Snd_Num[IDS] != 0) {

                size1 = 0;
                for (spin = 0; spin <= SpinP_switch; spin++) {
                    for (n = 0; n < F_Snd_Num[IDS]; n++) {
                        Mc_AN = Snd_MAN[IDS][n];
                        Gc_AN = Snd_GAN[IDS][n];
                        Cwan = WhatSpecies[Gc_AN];
                        tno1 = atomic->species.contracted_orbitals[Cwan];
                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan = WhatSpecies[Gh_AN];
                            tno2 = atomic->species.contracted_orbitals[Hwan];
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    size1++;
                                }
                            }
                        }
                    }
                }

                Snd_CDM0_Size[IDS] = size1;
                MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);
            } else {
                Snd_CDM0_Size[IDS] = 0;
            }

            /* receiving of size of data */

            if (F_Rcv_Num[IDR] != 0) {
                MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
                Rcv_CDM0_Size[IDR] = size2;
            } else {
                Rcv_CDM0_Size[IDR] = 0;
            }

            if (F_Snd_Num[IDS] != 0)
                MPI_Wait(&request, &stat);

        } else {
            Snd_CDM0_Size[IDS] = 0;
            Rcv_CDM0_Size[IDR] = 0;
        }
    }

    /***********************************
               data transfer
    ************************************/

    tag = 999;
    for (ID = 0; ID < numprocs; ID++) {

        IDS = (myid + ID) % numprocs;
        IDR = (myid - ID + numprocs) % numprocs;

        if (ID != 0) {

            /*****************************
                    sending of data
            *****************************/

            if (F_Snd_Num[IDS] != 0) {

                size1 = Snd_CDM0_Size[IDS];

                /* allocation of array */

                tmp_array = OpenMX_Solver_Real(scratch,"Force:send-density",size1);

                /* multidimentional array to vector array */

                num = 0;
                for (spin = 0; spin <= SpinP_switch; spin++) {
                    for (n = 0; n < F_Snd_Num[IDS]; n++) {
                        Mc_AN = Snd_MAN[IDS][n];
                        Gc_AN = Snd_GAN[IDS][n];
                        Cwan = WhatSpecies[Gc_AN];
                        tno1 = atomic->species.contracted_orbitals[Cwan];
                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan = WhatSpecies[Gh_AN];
                            tno2 = atomic->species.contracted_orbitals[Hwan];
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    tmp_array[num] = CDM[spin][Mc_AN][h_AN][i][j];
                                    num++;
                                }
                            }
                        }
                    }
                }

                MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
            }

            /*****************************
               receiving of block data
            *****************************/

            if (F_Rcv_Num[IDR] != 0) {

                size2 = Rcv_CDM0_Size[IDR];

                /* allocation of array */
                tmp_array2 = OpenMX_Solver_Real(scratch,"Force:receive-density",size2);

                MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

                num = 0;
                for (spin = 0; spin <= SpinP_switch; spin++) {
                    Mc_AN = F_TopMAN[IDR] - 1;
                    for (n = 0; n < F_Rcv_Num[IDR]; n++) {
                        Mc_AN++;
                        Gc_AN = Rcv_GAN[IDR][n];
                        Cwan = WhatSpecies[Gc_AN];
                        tno1 = atomic->species.contracted_orbitals[Cwan];

                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan = WhatSpecies[Gh_AN];
                            tno2 = atomic->species.contracted_orbitals[Hwan];
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    CDM0[spin][Mc_AN][h_AN][i][j] = tmp_array2[num];
                                    num++;
                                }
                            }
                        }
                    }
                }

                /* freeing of array */

            }

            if (F_Snd_Num[IDS] != 0) {
                MPI_Wait(&request, &stat);

            }
        }
    }

    /****************************************************
     MPI:

     iDM0
    ****************************************************/

    if (use_iDM0) {

        /***********************************
                    set data size
        ************************************/

        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            if (ID != 0) {
                tag = 999;

                /* find data size to send block data */
                if (F_Snd_Num[IDS] != 0) {

                    size1 = 0;
                    for (so = 0; so < 2; so++) {
                        for (n = 0; n < F_Snd_Num[IDS]; n++) {
                            Mc_AN = Snd_MAN[IDS][n];
                            Gc_AN = Snd_GAN[IDS][n];
                            Cwan = WhatSpecies[Gc_AN];
                            tno1 = atomic->species.contracted_orbitals[Cwan];
                            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                                Gh_AN = natn[Gc_AN][h_AN];
                                Hwan = WhatSpecies[Gh_AN];
                                tno2 = atomic->species.contracted_orbitals[Hwan];
                                for (i = 0; i < tno1; i++) {
                                    for (j = 0; j < tno2; j++) {
                                        size1++;
                                    }
                                }
                            }
                        }
                    }

                    Snd_iDM0_Size[IDS] = size1;
                    MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);

                } else {
                    Snd_iDM0_Size[IDS] = 0;
                }

                /* receiving of size of data */

                if (F_Rcv_Num[IDR] != 0) {
                    MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
                    Rcv_iDM0_Size[IDR] = size2;
                } else {
                    Rcv_iDM0_Size[IDR] = 0;
                }

                if (F_Snd_Num[IDS] != 0)
                    MPI_Wait(&request, &stat);

            } else {
                Snd_iDM0_Size[IDS] = 0;
                Rcv_iDM0_Size[IDR] = 0;
            }
        }

        /***********************************
                   data transfer
        ************************************/

        tag = 999;
        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            if (ID != 0) {

                /*****************************
                      sending of data
                *****************************/

                if (F_Snd_Num[IDS] != 0) {

                    size1 = Snd_iDM0_Size[IDS];

                    /* allocation of array */

                    tmp_array = OpenMX_Solver_Real(scratch,"Force:send-density",size1);

                    /* multidimentional array to vector array */

                    num = 0;
                    for (so = 0; so < 2; so++) {
                        for (n = 0; n < F_Snd_Num[IDS]; n++) {
                            Mc_AN = Snd_MAN[IDS][n];
                            Gc_AN = Snd_GAN[IDS][n];
                            Cwan = WhatSpecies[Gc_AN];
                            tno1 = atomic->species.contracted_orbitals[Cwan];
                            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                                Gh_AN = natn[Gc_AN][h_AN];
                                Hwan = WhatSpecies[Gh_AN];
                                tno2 = atomic->species.contracted_orbitals[Hwan];
                                for (i = 0; i < tno1; i++) {
                                    for (j = 0; j < tno2; j++) {
                                        tmp_array[num] = iDM[0][so][Mc_AN][h_AN][i][j];
                                        num++;
                                    }
                                }
                            }
                        }
                    }

                    MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
                }

                /*****************************
                  receiving of block data
                *****************************/

                if (F_Rcv_Num[IDR] != 0) {

                    size2 = Rcv_iDM0_Size[IDR];

                    /* allocation of array */
                    tmp_array2 = OpenMX_Solver_Real(scratch,"Force:receive-density",size2);

                    MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

                    num = 0;
                    for (so = 0; so < 2; so++) {
                        Mc_AN = F_TopMAN[IDR] - 1;
                        for (n = 0; n < F_Rcv_Num[IDR]; n++) {
                            Mc_AN++;
                            Gc_AN = Rcv_GAN[IDR][n];
                            Cwan = WhatSpecies[Gc_AN];
                            tno1 = atomic->species.contracted_orbitals[Cwan];

                            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                                Gh_AN = natn[Gc_AN][h_AN];
                                Hwan = WhatSpecies[Gh_AN];
                                tno2 = atomic->species.contracted_orbitals[Hwan];
                                for (i = 0; i < tno1; i++) {
                                    for (j = 0; j < tno2; j++) {
                                        iDM0[so][Mc_AN][h_AN][i][j] = tmp_array2[num];
                                        num++;
                                    }
                                }
                            }
                        }
                    }

                    /* freeing of array */

                }

                if (F_Snd_Num[IDS] != 0) {
                    MPI_Wait(&request, &stat);

                }
            }
        }

    } /* if (use_iDM0) */

    if (force_profile) {
        double now;
        dtime(&now);
        Force_profile_report("setup+CDM", now - profile_stamp,
            mpi_comm_level1, myid, numprocs);
        profile_stamp = now;
    }

    /****************************************************
                        #1 of force

                -\int \delta V_H drho_a/dx dr
                           and
                  force induced from PCC
                +\int V_XC drho_pcc/dx dr
    ****************************************************/

    if (myid == Host_ID && 0 < level_stdout) {
        printf("  Force calculation #1\n");
        fflush(stdout);
    }

    dtime(&stime);

    /*********************************************************
     set RefVxc_Grid, where the CA-LDA exchange-correlation
     functional is alway used.
    *********************************************************/

    XC_P_switch = 1;
    for (BN_AB = 0; BN_AB < My_NumGridB_AB; BN_AB++) {
        tot_den = ADensity_Grid_B[BN_AB] + ADensity_Grid_B[BN_AB];
        if (PCC_switch == 1) {
            tot_den += PCCDensity_Grid_B[0][BN_AB] + PCCDensity_Grid_B[1][BN_AB];
        }
        RefVxc_Grid_B[BN_AB] = openmx_xc_ceperley_alder(tot_den, XC_P_switch);
    }

    Data_Grid_Copy_B2C_1(RefVxc_Grid_B, RefVxc_Grid);
    Data_Grid_Copy_B2C_1(dVHart_Grid_B, dVHart_Grid);
    Data_Grid_Copy_B2C_2(Vxc_Grid_B, Vxc_Grid);
    Data_Grid_Copy_B2C_2(Density_Grid_B, Density_Grid);

#pragma omp parallel shared(atomic,myid, time_per_atom, level_stdout, GridVol, Vxc_Grid, RefVxc_Grid, SpinP_switch, F_Vxc_flag, PCC_switch, dVHart_Grid, F_dVHart_flag, Gxyz, atv, MGridListAtom, CellListAtom, GridListAtom, GridN_Atom, WhatSpecies, M2G, Matomnum) private(OMPID, Nthrds, Nprocs, Mc_AN, Stime_atom, Etime_atom, Gc_AN, Cwan, sumx, sumy, sumz, Nc, GNc, GRc, MNc, Cxyz, x, y, z, dx, dy, dz, r, r2, tmp0, tmp1, tmp2, xx)
    {

        /* get info. on OpenMP */

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();
        Nprocs = omp_get_num_procs();

        for (Mc_AN = (OMPID * Matomnum / Nthrds + 1); Mc_AN < ((OMPID + 1) * Matomnum / Nthrds + 1); Mc_AN++) {

            dtime(&Stime_atom);

            Gc_AN = M2G[Mc_AN];
            Cwan = WhatSpecies[Gc_AN];

            sumx = 0.0;
            sumy = 0.0;
            sumz = 0.0;

            for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {

                GNc = GridListAtom[Mc_AN][Nc];
                GRc = CellListAtom[Mc_AN][Nc];
                MNc = MGridListAtom[Mc_AN][Nc];

                Get_Grid_XYZ(GNc, Cxyz);
                x = Cxyz[1] + atv[GRc][1];
                y = Cxyz[2] + atv[GRc][2];
                z = Cxyz[3] + atv[GRc][3];

                dx = Gxyz[Gc_AN][1] - x;
                dy = Gxyz[Gc_AN][2] - y;
                dz = Gxyz[Gc_AN][3] - z;
                r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < 1.0e-20)
                    r2 = 1.0e-20;
                r = sqrt(r2);
                xx = 0.5 * log(r2);

                /* for empty atoms */
                if (r < 1.0e-10)
                    r = 1.0e-10;

                if (1.0e-14 < r) {

                    tmp0 = Dr_KumoF(atomic->species.pao_mesh[Cwan], xx, r,
                        openmx_radial_row2(&atomic->pao_log_radii,Cwan), openmx_radial_row2(&atomic->pao_radii,Cwan), openmx_radial_row2(&atomic->density,Cwan));

                    tmp1 = dVHart_Grid[MNc] * tmp0 / r * F_dVHart_flag;
                    sumx += tmp1 * dx;
                    sumy += tmp1 * dy;
                    sumz += tmp1 * dz;

                    /* contribution of Exc^(0) */

                    tmp1 = RefVxc_Grid[MNc] * tmp0 / r * F_Vxc_flag;
                    sumx += tmp1 * dx;
                    sumy += tmp1 * dy;
                    sumz += tmp1 * dz;

                    /* partial core correction */
                    if (PCC_switch == 1) {

                        tmp0 = 0.5 * F_Vxc_flag * Dr_KumoF(atomic->species.vps_mesh[Cwan], xx, r, openmx_radial_row2(&atomic->vps_log_radii,Cwan), openmx_radial_row2(&atomic->vps_radii,Cwan), openmx_radial_row2(&atomic->partial_core_density,Cwan));

                        if (SpinP_switch == 0) {
                            tmp2 = 2.0 * Vxc_Grid[0][MNc];
                        } else {
                            if (atomic->species.open_core[Cwan] == 0) {
                                tmp2 = Vxc_Grid[0][MNc] + Vxc_Grid[1][MNc];
                            } else if (atomic->species.open_core[Cwan] == 1) {
                                tmp2 = 2.0 * Vxc_Grid[0][MNc];
                            } else if (atomic->species.open_core[Cwan] == -1) {
                                tmp2 = 2.0 * Vxc_Grid[1][MNc];
                            }
                        }

                        tmp1 = tmp2 * tmp0 / r;
                        sumx -= tmp1 * dx;
                        sumy -= tmp1 * dy;
                        sumz -= tmp1 * dz;

                        /* contribution of Exc^(0) */

                        tmp2 = 2.0 * RefVxc_Grid[MNc];
                        tmp1 = tmp2 * tmp0 / r;
                        sumx += tmp1 * dx;
                        sumy += tmp1 * dy;
                        sumz += tmp1 * dz;
                    }
                }
            }

            Gxyz[Gc_AN][17] = -sumx * GridVol;
            Gxyz[Gc_AN][18] = -sumy * GridVol;
            Gxyz[Gc_AN][19] = -sumz * GridVol;

            if (2 <= level_stdout) {
                printf("<Force>  force(1) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                    myid, Mc_AN, Gc_AN, -sumx * GridVol, -sumy * GridVol, -sumz * GridVol);
                fflush(stdout);
            }

            dtime(&Etime_atom);
            time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
        }

    } /* #pragma omp parallel */

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("force#1", etime - stime,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for force#1=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /****************************************************
       added by T.Ohwaki

                        #1' of force
       contribution from an artificial wall applied
       in the ESM method so that atoms cannot go beyond
       the boundary of the unit cell along the a-axis.
    ****************************************************/

    if (ESM_switch != 0) {

        double fx, xb, x0, x, a;

        /* modified by AdvanceSoft */
        xb = Grid_Origin[ESM_direction] + tv[1][ESM_direction];
        a = ESM_wall_height / pow(1.89, 3.0);

        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

            Gc_AN = M2G[Mc_AN];
            x = Gxyz[Gc_AN][ESM_direction];
            x0 = xb - ESM_wall_position;
            dx = x - x0;

            if (0.0 < dx) {
                fx = 3.0 * a * dx * dx;
            } else {
                fx = 0.0;
            }

            Gxyz[Gc_AN][16 + ESM_direction] += fx;

            /*
            printf("Gc_AN=%2d fx=%15.12f\n",Gc_AN,fx);fflush(stdout);
            */

            /* add an artifical force if required. */

            if (Arti_Force == 1) {
                if (Gc_AN == 1)
                    Gxyz[1][16 + ESM_direction] += Arti_Grad;
                if (myid == 0)
                    printf("    adding force at the proc. 'Force #1' \n");
            }
        }
    }

    /****************************************************
     contraction

     H0
     OLP
    ****************************************************/

    MPI_Barrier(mpi_comm_level1);

    if (Cnt_switch == 1) {

        Cont_Matrix0(H0[0], CntH0[0], local_basis);
        Cont_Matrix0(H0[1], CntH0[1], local_basis);
        Cont_Matrix0(H0[2], CntH0[2], local_basis);
        Cont_Matrix0(H0[3], CntH0[3], local_basis);

        Cont_Matrix0(OLP[0], CntOLP[0], local_basis);
        Cont_Matrix0(OLP[1], CntOLP[1], local_basis);
        Cont_Matrix0(OLP[2], CntOLP[2], local_basis);
        Cont_Matrix0(OLP[3], CntOLP[3], local_basis);
    }

    if (Hub_U_switch == 1 && Hub_U_occupation == 1) {
        MPI_OLP(OLP, scratch);
    }

    MPI_Barrier(mpi_comm_level1);

    /****************************************************
                        #2 of force

     kinetic operator and contribution from the Hubbard
     term with the full representation in calculating
     the occupation number
    ****************************************************/

    dtime(&stime);

    if (myid == Host_ID && 0 < level_stdout) {
        printf("  Force calculation #2%s\n", use_force2_openacc ? " (GPU reduction)" : "");
        fflush(stdout);
    }

    if (use_force2_openacc) {

        Force2_source = (Cnt_switch == 0) ? H0 : CntH0;
        gpu_atom_terms = OpenMX_Solver_Bytes(scratch,"Force:atom-terms",(size_t)Matomnum+1,sizeof(size_t));

        dtime(&Stime_atom);
        gpu_total_terms = Force2_Kinetic_OpenACC(Force2_source, CDM0, Fx, Fy, Fz, gpu_atom_terms);
        dtime(&Etime_atom);
        Force_accumulate_atom_time_from_terms(gpu_atom_terms, gpu_total_terms, Etime_atom - Stime_atom);

        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
            Gc_AN = M2G[Mc_AN];

            if (2 <= level_stdout) {
                printf("<Force>  force(2) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                    myid, Mc_AN, Gc_AN, Fx[Mc_AN], Fy[Mc_AN], Fz[Mc_AN]);
                fflush(stdout);
            }

            Gxyz[Gc_AN][17] += Fx[Mc_AN];
            Gxyz[Gc_AN][18] += Fy[Mc_AN];
            Gxyz[Gc_AN][19] += Fz[Mc_AN];
        }

        gpu_atom_terms = NULL;
    }

    else {
#pragma omp parallel shared(atomic,time_per_atom, Gxyz, myid, level_stdout, iDM0, CDM0, CntH0, H0, F_Kin_flag, local_basis, OLP, Hub_U_occupation, Cnt_switch, F_NL_flag, List_YOUSO, RMI1, Zeeman_NCO_switch, Zeeman_NCS_switch, Constraint_NCS_switch, F_U_flag, Hub_U_switch, SO_switch, SpinP_switch, F_G2M, natn, FNAN, WhatSpecies, M2G, Matomnum) private(OMPID, Nthrds, Nprocs, Mc_AN, Stime_atom, Etime_atom, Gc_AN, Cwan, dEx, dEy, dEz, h_AN, Gh_AN, Mh_AN, Hwan, ian, start_q_AN, q_AN, Gq_AN, Mq_AN, Qwan, jan, kl, so, i, j, k, Hx, Hy, Hz, HUx, HUy, HUz, NC_HUx, NC_HUy, NC_HUz, s1, s2, pref, spinmax, spin)
        {

        /* allocation of arrays */

        OpenMXLocalTensor3 hubbard_scratch={0};

        Hx = OpenMX_ForceComplexVolume(scratch,"Force:Hx",3,List_YOUSO[7],List_YOUSO[7]);

        Hy = OpenMX_ForceComplexVolume(scratch,"Force:Hy",3,List_YOUSO[7],List_YOUSO[7]);

        Hz = OpenMX_ForceComplexVolume(scratch,"Force:Hz",3,List_YOUSO[7],List_YOUSO[7]);

        if ((Hub_U_switch == 1 || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)
            && (Hub_U_occupation == 1 || Hub_U_occupation == 2)
            && SpinP_switch != 3) {

            HUx = OpenMX_Solver_AlignedRealVolume(scratch,"Force:HUx",3,List_YOUSO[7],List_YOUSO[7]);

            HUy = OpenMX_Solver_AlignedRealVolume(scratch,"Force:HUy",3,List_YOUSO[7],List_YOUSO[7]);

            HUz = OpenMX_Solver_AlignedRealVolume(scratch,"Force:HUz",3,List_YOUSO[7],List_YOUSO[7]);
            if(Hub_U_occupation==1)hubbard_scratch=OpenMX_ForceHubbardScratch(scratch,List_YOUSO[7]);
        }

        if ((Hub_U_switch == 1 || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)
            && (Hub_U_occupation == 1 || Hub_U_occupation == 2)
            && SpinP_switch == 3) {

            NC_HUx = OpenMX_ForceSpinorMatrix(scratch,"Force:NC_HUx",List_YOUSO[7]);

            NC_HUy = OpenMX_ForceSpinorMatrix(scratch,"Force:NC_HUy",List_YOUSO[7]);

            NC_HUz = OpenMX_ForceSpinorMatrix(scratch,"Force:NC_HUz",List_YOUSO[7]);
        }

        /* get info. on OpenMP */

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();
        Nprocs = omp_get_num_procs();

        for (Mc_AN = (OMPID * Matomnum / Nthrds + 1); Mc_AN < ((OMPID + 1) * Matomnum / Nthrds + 1); Mc_AN++) {

            dtime(&Stime_atom);

            Gc_AN = M2G[Mc_AN];
            Cwan = WhatSpecies[Gc_AN];

            dEx = 0.0;
            dEy = 0.0;
            dEz = 0.0;

            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                Gh_AN = natn[Gc_AN][h_AN];
                Mh_AN = F_G2M[Gh_AN];
                Hwan = WhatSpecies[Gh_AN];
                ian = atomic->species.contracted_orbitals[Hwan];

                if (SpinP_switch == 3 && (SO_switch == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1))
                    start_q_AN = 0;
                else
                    start_q_AN = h_AN;

                for (q_AN = start_q_AN; q_AN <= FNAN[Gc_AN]; q_AN++) {

                    Gq_AN = natn[Gc_AN][q_AN];
                    Mq_AN = F_G2M[Gq_AN];
                    Qwan = WhatSpecies[Gq_AN];
                    jan = atomic->species.contracted_orbitals[Qwan];
                    kl = RMI1[Mc_AN][h_AN][q_AN];

                    if (0 <= kl) {

                        for (so = 0; so < 3; so++) {
                            for (i = 0; i < List_YOUSO[7]; i++) {
                                for (j = 0; j < List_YOUSO[7]; j++) {
                                    Hx[so][i][j] = Complex(0.0, 0.0);
                                    Hy[so][i][j] = Complex(0.0, 0.0);
                                    Hz[so][i][j] = Complex(0.0, 0.0);
                                }
                            }
                        }

                        /****************************************************
                         Contribution from LDA+U with 'full'treatment for
                         counting the occupation number
                        ****************************************************/

                        if ((Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch
                            || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1) {

                            /* full treatment and collinear case */

                            if (Hub_U_occupation == 1 && SpinP_switch != 3) {

                                /* initialize HUx, HUy, and HUz */

                                for (so = 0; so < 3; so++) {
                                    for (i = 0; i < List_YOUSO[7]; i++) {
                                        for (j = 0; j < List_YOUSO[7]; j++) {
                                            HUx[so][i][j] = 0.0;
                                            HUy[so][i][j] = 0.0;
                                            HUz[so][i][j] = 0.0;
                                        }
                                    }
                                }

                                dH_U_full(Mc_AN, h_AN, q_AN, OLP, HUx, HUy, HUz, local_basis, hubbard_scratch);

                                /* add the contribution to Hx, Hy, and Hz */

                                if (SpinP_switch == 0)
                                    spinmax = 0;
                                else
                                    spinmax = 1;

                                for (spin = 0; spin <= spinmax; spin++) {
                                    for (i = 0; i < ian; i++) {
                                        for (j = 0; j < jan; j++) {
                                            Hx[spin][i][j].r += HUx[spin][i][j];
                                            Hy[spin][i][j].r += HUy[spin][i][j];
                                            Hz[spin][i][j].r += HUz[spin][i][j];
                                        }
                                    }
                                }
                            }

                            /* full treatment and non-collinear case */

                            else if (Hub_U_occupation == 1 && SpinP_switch == 3) {

                                /* initialize NC_HUx, NC_HUy, and NC_HUz */

                                for (s1 = 0; s1 < 2; s1++) {
                                    for (s2 = 0; s2 < 2; s2++) {
                                        for (i = 0; i < List_YOUSO[7]; i++) {
                                            for (j = 0; j < List_YOUSO[7]; j++) {
                                                NC_HUx[s1][s2][i][j] = Complex(0.0, 0.0);
                                                NC_HUy[s1][s2][i][j] = Complex(0.0, 0.0);
                                                NC_HUz[s1][s2][i][j] = Complex(0.0, 0.0);
                                            }
                                        }
                                    }
                                }

                                dH_U_NC_full(Mc_AN, h_AN, q_AN, OLP, NC_HUx, NC_HUy, NC_HUz, local_basis);

                                /******************************************************
                                       add the contribution to Hx, Hy, and Hz

                                       Hx[0] 00
                                       Hx[1] 11
                                       Hx[2] 01
                                ******************************************************/

                                for (i = 0; i < ian; i++) {
                                    for (j = 0; j < jan; j++) {

                                        Hx[0][i][j].r += NC_HUx[0][0][i][j].r;
                                        Hy[0][i][j].r += NC_HUy[0][0][i][j].r;
                                        Hz[0][i][j].r += NC_HUz[0][0][i][j].r;

                                        Hx[1][i][j].r += NC_HUx[1][1][i][j].r;
                                        Hy[1][i][j].r += NC_HUy[1][1][i][j].r;
                                        Hz[1][i][j].r += NC_HUz[1][1][i][j].r;

                                        Hx[2][i][j].r += NC_HUx[0][1][i][j].r;
                                        Hy[2][i][j].r += NC_HUy[0][1][i][j].r;
                                        Hz[2][i][j].r += NC_HUz[0][1][i][j].r;

                                        Hx[0][i][j].i += NC_HUx[0][0][i][j].i;
                                        Hy[0][i][j].i += NC_HUy[0][0][i][j].i;
                                        Hz[0][i][j].i += NC_HUz[0][0][i][j].i;

                                        Hx[1][i][j].i += NC_HUx[1][1][i][j].i;
                                        Hy[1][i][j].i += NC_HUy[1][1][i][j].i;
                                        Hz[1][i][j].i += NC_HUz[1][1][i][j].i;

                                        Hx[2][i][j].i += NC_HUx[0][1][i][j].i;
                                        Hy[2][i][j].i += NC_HUy[0][1][i][j].i;
                                        Hz[2][i][j].i += NC_HUz[0][1][i][j].i;
                                    }
                                }
                            }
                        }

                        /****************************************************
                                           H0 = dKinetic
                        ****************************************************/

                        if (F_Kin_flag == 1) {

                            /* in case of no obital optimization */

                            if (Cnt_switch == 0) {
                                if (h_AN == 0) {
                                    for (i = 0; i < ian; i++) {
                                        for (j = 0; j < jan; j++) {
                                            Hx[0][i][j].r += H0[1][Mc_AN][q_AN][i][j];
                                            Hy[0][i][j].r += H0[2][Mc_AN][q_AN][i][j];
                                            Hz[0][i][j].r += H0[3][Mc_AN][q_AN][i][j];

                                            Hx[1][i][j].r += H0[1][Mc_AN][q_AN][i][j];
                                            Hy[1][i][j].r += H0[2][Mc_AN][q_AN][i][j];
                                            Hz[1][i][j].r += H0[3][Mc_AN][q_AN][i][j];
                                        }
                                    }
                                }

                                else if (h_AN != 0 && q_AN == 0) {
                                    for (i = 0; i < ian; i++) {
                                        for (j = 0; j < jan; j++) {
                                            Hx[0][i][j].r += H0[1][Mc_AN][h_AN][j][i];
                                            Hy[0][i][j].r += H0[2][Mc_AN][h_AN][j][i];
                                            Hz[0][i][j].r += H0[3][Mc_AN][h_AN][j][i];

                                            Hx[1][i][j].r += H0[1][Mc_AN][h_AN][j][i];
                                            Hy[1][i][j].r += H0[2][Mc_AN][h_AN][j][i];
                                            Hz[1][i][j].r += H0[3][Mc_AN][h_AN][j][i];
                                        }
                                    }
                                }
                            }

                            /* in case of obital optimization */

                            else {

                                if (h_AN == 0) {
                                    for (i = 0; i < ian; i++) {
                                        for (j = 0; j < jan; j++) {

                                            Hx[0][i][j].r += CntH0[1][Mc_AN][q_AN][i][j];
                                            Hy[0][i][j].r += CntH0[2][Mc_AN][q_AN][i][j];
                                            Hz[0][i][j].r += CntH0[3][Mc_AN][q_AN][i][j];

                                            Hx[1][i][j].r += CntH0[1][Mc_AN][q_AN][i][j];
                                            Hy[1][i][j].r += CntH0[2][Mc_AN][q_AN][i][j];
                                            Hz[1][i][j].r += CntH0[3][Mc_AN][q_AN][i][j];
                                        }
                                    }
                                }

                                else if (h_AN != 0 && q_AN == 0) {
                                    for (i = 0; i < ian; i++) {
                                        for (j = 0; j < jan; j++) {

                                            Hx[0][i][j].r += CntH0[1][Mc_AN][h_AN][j][i];
                                            Hy[0][i][j].r += CntH0[2][Mc_AN][h_AN][j][i];
                                            Hz[0][i][j].r += CntH0[3][Mc_AN][h_AN][j][i];

                                            Hx[1][i][j].r += CntH0[1][Mc_AN][h_AN][j][i];
                                            Hy[1][i][j].r += CntH0[2][Mc_AN][h_AN][j][i];
                                            Hz[1][i][j].r += CntH0[3][Mc_AN][h_AN][j][i];
                                        }
                                    }
                                }
                            }

                        } /* if F_Kin_flag */

                        /****************************************************
                                          \sum rho*dH
                        ****************************************************/

                        /* non-spin polarization */

                        if (SpinP_switch == 0) {

                            if (q_AN == h_AN)
                                pref = 2.0;
                            else
                                pref = 4.0;

                            OpenMX_ForceSpinTrace(SpinP_switch,0,pref,
                                atomic->species.contracted_orbitals[Hwan],atomic->species.contracted_orbitals[Qwan],
                                CDM0,iDM0,Mh_AN,kl,Hx,Hy,Hz,List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                        }

                        /* collinear spin polarized or non-colliear without SO and LDA+U */

                        else if (SpinP_switch == 1 || (SpinP_switch == 3 && SO_switch == 0 && Hub_U_switch == 0 && Constraint_NCS_switch == 0 && Zeeman_NCS_switch == 0 && Zeeman_NCO_switch == 0)) {

                            if (q_AN == h_AN)
                                pref = 1.0;
                            else
                                pref = 2.0;

                            OpenMX_ForceSpinTrace(SpinP_switch,0,pref,
                                atomic->species.contracted_orbitals[Hwan],atomic->species.contracted_orbitals[Qwan],
                                CDM0,iDM0,Mh_AN,kl,Hx,Hy,Hz,List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                        }

                        /* spin collinear with spin-orbit coupling */

                        else if (SpinP_switch == 1 && SO_switch == 1) {
                            printf("Spin-orbit coupling is not supported for collinear DFT calculations.\n");
                            fflush(stdout);
                            MPI_Finalize();
                            exit(0);
                        }

                        /* spin non-collinear with spin-orbit coupling or with LDA+U */

                        else if (SpinP_switch == 3 && (SO_switch == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)) {

                            OpenMX_ForceSpinTrace(SpinP_switch,1,1.0,
                                atomic->species.contracted_orbitals[Hwan],atomic->species.contracted_orbitals[Qwan],
                                CDM0,iDM0,Mh_AN,kl,Hx,Hy,Hz,List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                        }

                    } /* if (0<=kl) */
                } /* q_AN */
            } /* h_AN */

            /****************************************************
                              #2 of Force
            ****************************************************/

            if (2 <= level_stdout) {
                printf("<Force>  force(2) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                    myid, Mc_AN, Gc_AN, dEx, dEy, dEz);
                fflush(stdout);
            }

            Gxyz[Gc_AN][17] += dEx;
            Gxyz[Gc_AN][18] += dEy;
            Gxyz[Gc_AN][19] += dEz;

            dtime(&Etime_atom);
            time_per_atom[Gc_AN] += Etime_atom - Stime_atom;

        } /* Mc_AN */

        /* freeing of arrays */

        } /* #pragma omp parallel */
    }

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("force#2", etime - stime,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for force#2=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /****************************************************
                        #3 of Force

                 dn/dx * (VNA + dVH + Vxc)
              or
                 dn/dx * (dVH + Vxc)
    ****************************************************/

    dtime(&stime);

    if (myid == Host_ID && 0 < level_stdout) {
        printf("  Force calculation #3%s\n",
#if OPENMX_GPU_HIP
            (scf_eigen_lib_flag == GPUSOLVER &&
             openmx_env_flag_at(OPENMX_ENV_FORCE3_GPU, Force_gpu_stage_default()))
#else
            (scf_eigen_lib_flag == GPUSOLVER && openmx_env_flag_at(OPENMX_ENV_FORCE3_GPU, Force_gpu_stage_default()))
#endif
                ? " (GPU-accelerated)" : "");
        fflush(stdout);
    }

    OpenMX_ForceGrid(hamiltonian_state,atomic,electronic,local_basis);

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("force#3", etime - stime,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for force#3=%18.5f\n", etime - stime);
        fflush(stdout);
    }

#if OPENMX_GPU_HIP
    /* Force3 is the last force-stage consumer of the shared orbital tables.
       In band runs their SCF copies can displace the VNA projector batches.
       Keep other solvers' existing admission behavior: promoting small
       DC-LNO force batches to the GPU can be slower than their CPU fallback.
       Drop the density cache first so its borrowed table view cannot outlive
       the matrix-elements cache.  OPENMX_FORCE_RELEASE_SCF_CACHES=0 keeps
       them (read collectively: every rank must reach the same barrier). */
#else
    /* Force3 is the last force-stage user of the shared orbital tables.
       In band runs, return their device memory before admitting the VNA
       batches.  Invalidate the density cache first: its local view can
       borrow those tables.  The packed H/S and host eigenvectors survive
       for later output; other solvers retain their existing admission. */
#endif
    if (scf_eigen_lib_flag == GPUSOLVER && Solver == 3 &&
        openmx_env_flag_at(OPENMX_ENV_FORCE_RELEASE_SCF_CACHES, 1)) {
        dtime(&stime);
        Set_Density_Grid_GPU_Invalidate(density_state);
#if OPENMX_GPU_HIP
        Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(hamiltonian_state);
        MPI_Barrier(mpi_comm_level1);
        dtime(&etime);
        if (force_profile)
            Force_profile_report("release-scf-caches", etime - stime,
                mpi_comm_level1, myid, numprocs);
#else
        Set_Hamiltonian_Release_OpenACC_DeviceCache(hamiltonian_state);
        MPI_Barrier(mpi_comm_level1);
        dtime(&etime);
        if (force_profile) {
            Force_profile_report("release-scf-caches", etime - stime,
                mpi_comm_level1, myid, numprocs);
        }
#endif
    }

    /****************************************************
                        #4 of Force

         Force4:   n * dVNA/dx
         Force4B:  from separable VNA projectors
    ****************************************************/

    dtime(&stime);

    if (myid == Host_ID && 0 < level_stdout) {
        printf("  Force calculation #4%s\n",
            (ProExpn_VNA == 0 && use_force4_openacc) ? " (GPU reduction)"
            : (ProExpn_VNA == 1 && F_VNA_flag == 1 && scf_eigen_lib_flag == GPUSOLVER &&
               openmx_env_flag_at(OPENMX_ENV_FORCE4B_GPU, Force_gpu_stage_default())) ? " (GPU-accelerated)" : "");
        fflush(stdout);
    }

    if (ProExpn_VNA == 0 && F_VNA_flag == 1) {
        if (use_force_openacc) {
            gpu_atom_terms = OpenMX_Solver_Bytes(scratch,"Force:atom-terms",(size_t)Matomnum+1,sizeof(size_t));

            dtime(&Stime_atom);
            gpu_total_terms = Force4_OpenACC(atomic, Fx, Fy, Fz, gpu_atom_terms);
            dtime(&Etime_atom);
            Force_accumulate_atom_time_from_terms(gpu_atom_terms, gpu_total_terms, Etime_atom - Stime_atom);

            for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
                Gc_AN = M2G[Mc_AN];
                Gxyz[Gc_AN][17] += Fx[Mc_AN];
                Gxyz[Gc_AN][18] += Fy[Mc_AN];
                Gxyz[Gc_AN][19] += Fz[Mc_AN];
            }

            gpu_atom_terms = NULL;
        } else {
            Force4(atomic);
        }
    } else if (ProExpn_VNA == 1 && F_VNA_flag == 1) {
        OpenMX_ForceVna(vna,reciprocal,CDM0,local_basis);
    }

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("force#4", etime - stime,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for force#4=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /****************************************************
                        #5 of Force

                 Contribution from overlap
    ****************************************************/

    dtime(&stime);

    if (myid == Host_ID && 0 < level_stdout) {
        printf("  Force calculation #5%s\n", use_force_openacc ? " (GPU reduction)" : "");
        fflush(stdout);
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Fx[Mc_AN] = 0.0;
        Fy[Mc_AN] = 0.0;
        Fz[Mc_AN] = 0.0;
    }
    if (use_force_openacc) {
        Force5_source = (Cnt_switch == 0) ? OLP : CntOLP;
        gpu_atom_terms = OpenMX_Solver_Bytes(scratch,"Force:atom-terms",(size_t)Matomnum+1,sizeof(size_t));

        dtime(&Stime_atom);
        gpu_total_terms = Force5_OpenACC(Force5_source, EDM, Fx, Fy, Fz, gpu_atom_terms);
        dtime(&Etime_atom);
        Force_accumulate_atom_time_from_terms(gpu_atom_terms, gpu_total_terms, Etime_atom - Stime_atom);

        gpu_atom_terms = NULL;
    }

    else {
    // comment out June 2nd, 2023 H. Kawai
#if OPENMX_GPU_HIP
#if !defined(__NVCOMPILER) || NVHPC_VERSION >= 250000
        #pragma omp parallel shared(atomic,Dis,time_per_atom,Fx,Fy,Fz,CntOLP,OLP,Cnt_switch,EDM,SpinP_switch,natn,FNAN,WhatSpecies,M2G,Matomnum) private(OMPID,Nthrds,Nprocs,Mc_AN,Stime_atom,Etime_atom,Gc_AN,Cwan,h_AN,Gh_AN,Hwan,i,j,dum,dx,dy,dz)
#endif
#else
#if NVHPC_VERSION >= 250000
        #pragma omp parallel shared(atomic,Dis,time_per_atom,Fx,Fy,Fz,CntOLP,OLP,Cnt_switch,EDM,SpinP_switch,natn,FNAN,WhatSpecies,M2G,Matomnum) private(OMPID,Nthrds,Nprocs,Mc_AN,Stime_atom,Etime_atom,Gc_AN,Cwan,h_AN,Gh_AN,Hwan,i,j,dum,dx,dy,dz)
#endif
#endif
        {

        /* get info. on OpenMP */

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();
        Nprocs = omp_get_num_procs();

        for (Mc_AN = (OMPID * Matomnum / Nthrds + 1); Mc_AN < ((OMPID + 1) * Matomnum / Nthrds + 1); Mc_AN++) {

            dtime(&Stime_atom);

            Gc_AN = M2G[Mc_AN];
            Cwan = WhatSpecies[Gc_AN];

            /* Canonical matrices have flat typed views. Keep the public C
               entry's explicit OLP/EDM arguments valid for borrowed callers. */
            if ((Cnt_switch!=0 || OLP==electronic->OLP) && EDM==electronic->EDM) {
                const OpenMXElectronicMatrixView *overlap_view=&electronic->fields[
                    Cnt_switch==0?OPENMX_ELECTRONIC_OVERLAP:OPENMX_ELECTRONIC_CONTRACTED_OVERLAP];
                double force[3]={Fx[Mc_AN],Fy[Mc_AN],Fz[Mc_AN]};
                char error[256];
                if(!openmx_core_force_overlap(overlap_view,&electronic->fields[OPENMX_ELECTRONIC_ENERGY_DENSITY],
                    SpinP_switch,Mc_AN,FNAN[Gc_AN],force,error,sizeof(error)))OpenMX_Solver_Failure(error);
                Fx[Mc_AN]=force[0];Fy[Mc_AN]=force[1];Fz[Mc_AN]=force[2];
            } else {
                double *****overlap=Cnt_switch==0?OLP:CntOLP;
                for(h_AN=1;h_AN<=FNAN[Gc_AN];++h_AN) {
                    Hwan=WhatSpecies[natn[Gc_AN][h_AN]];
                    for(i=0;i<atomic->species.contracted_orbitals[Cwan];++i)
                        for(j=0;j<atomic->species.contracted_orbitals[Hwan];++j) {
                            dum=SpinP_switch==0?2.0*EDM[0][Mc_AN][h_AN][i][j]:
                                EDM[0][Mc_AN][h_AN][i][j]+EDM[1][Mc_AN][h_AN][i][j];
                            dx=dum*overlap[1][Mc_AN][h_AN][i][j];
                            dy=dum*overlap[2][Mc_AN][h_AN][i][j];
                            dz=dum*overlap[3][Mc_AN][h_AN][i][j];
                            Fx[Mc_AN]=Fx[Mc_AN]-2.0*dx;
                            Fy[Mc_AN]=Fy[Mc_AN]-2.0*dy;
                            Fz[Mc_AN]=Fz[Mc_AN]-2.0*dz;
                        }
                }
            }

            dtime(&Etime_atom);
            time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
        }

        } /* #pragma omp parallel */
    }

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("force#5", etime - stime,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for force#5=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /****************************************************
                    add #5 of Force
    ****************************************************/

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

        Gc_AN = M2G[Mc_AN];

        Gxyz[Gc_AN][17] += Fx[Mc_AN];
        Gxyz[Gc_AN][18] += Fy[Mc_AN];
        Gxyz[Gc_AN][19] += Fz[Mc_AN];

        if (2 <= level_stdout) {
            printf("<Force>  force(5) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                myid, Mc_AN, Gc_AN, Fx[Mc_AN], Fy[Mc_AN], Fz[Mc_AN]);
            fflush(stdout);
        }
    }

    /****************************************************************
     In case that the dual representation is used for evaluation of
     the occupation number in the LDA+U method, the following force
     term is added.
    ****************************************************************/

    if ((Hub_U_switch == 1 || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)
        && (Hub_U_occupation == 1 || Hub_U_occupation == 2)
        && SpinP_switch != 3) {

        HUx = OpenMX_Solver_AlignedRealVolume(scratch,"Force:HUx",3,List_YOUSO[7],List_YOUSO[7]);

        HUy = OpenMX_Solver_AlignedRealVolume(scratch,"Force:HUy",3,List_YOUSO[7],List_YOUSO[7]);

        HUz = OpenMX_Solver_AlignedRealVolume(scratch,"Force:HUz",3,List_YOUSO[7],List_YOUSO[7]);
    }

    if ((Hub_U_switch == 1 || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)
        && F_U_flag == 1 && Hub_U_occupation == 2) {

        if (myid == Host_ID)
            printf("  Force calculation for LDA_U with dual\n");
        fflush(stdout);

        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
            Fx[Mc_AN] = 0.0;
            Fy[Mc_AN] = 0.0;
            Fz[Mc_AN] = 0.0;
        }

        /****************************************************
          if (SpinP_switch!=3)

          collinear case
        ****************************************************/

        if (SpinP_switch != 3) {

            if (SpinP_switch == 0) {
                spinmax = 0;
                dege = 2.0;
            } else {
                spinmax = 1;
                dege = 1.0;
            }

            for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

                dtime(&Stime_atom);

                Gc_AN = M2G[Mc_AN];
                Cwan = WhatSpecies[Gc_AN];

                for (spin = 0; spin <= spinmax; spin++) {

                    for (h_AN = 1; h_AN <= FNAN[Gc_AN]; h_AN++) {

                        Gh_AN = natn[Gc_AN][h_AN];
                        Mh_AN = F_G2M[Gh_AN];
                        Hwan = WhatSpecies[Gh_AN];

                        if (Cnt_switch!=0 && Cnt_switch!=1) continue;
                        const int rows=atomic->species.orbitals[Cwan], columns=atomic->species.orbitals[Hwan];
                        double **derivative[3]={OLP[1][Mc_AN][h_AN],OLP[2][Mc_AN][h_AN],OLP[3][Mc_AN][h_AN]};
                        double **hubbard[3]={HUx[0],HUy[0],HUz[0]};
                        OpenMX_HubbardDualReal(local_basis,spin,Mc_AN,Mh_AN,rows,columns,derivative,hubbard);

                        if (Cnt_switch == 0) {
                            for (i = 0; i < rows; i++) for (j = 0; j < columns; j++) {
                                const double cd = CDM[spin][Mc_AN][h_AN][i][j];
                                Fx[Mc_AN] += HUx[0][i][j] * dege * cd;
                                Fy[Mc_AN] += HUy[0][i][j] * dege * cd;
                                Fz[Mc_AN] += HUz[0][i][j] * dege * cd;
                            }
                        }
                        else {

                            /* contract HUx, HUy, HUz */

                            for (al = 0; al < atomic->species.contracted_orbitals[Cwan]; al++) {
                                for (be = 0; be < atomic->species.contracted_orbitals[Hwan]; be++) {

                                    tmp1 = 0.0;
                                    tmp2 = 0.0;
                                    tmp3 = 0.0;

                                    for (p = 0; p < Spe_Specified_Num[Cwan][al]; p++) {
                                        p0 = Spe_Trans_Orbital[Cwan][al][p];
                                        for (q = 0; q < Spe_Specified_Num[Hwan][be]; q++) {
                                            q0 = Spe_Trans_Orbital[Hwan][be][q];
                                            tmp0 = openmx_local_contraction_row(local_basis, Mc_AN, al)[p] * openmx_local_contraction_row(local_basis, Mh_AN, be)[q];
                                            tmp1 += tmp0 * HUx[0][p0][q0];
                                            tmp2 += tmp0 * HUy[0][p0][q0];
                                            tmp3 += tmp0 * HUz[0][p0][q0];
                                        }
                                    }

                                    dx = tmp1 * dege * CDM[spin][Mc_AN][h_AN][al][be];
                                    dy = tmp2 * dege * CDM[spin][Mc_AN][h_AN][al][be];
                                    dz = tmp3 * dege * CDM[spin][Mc_AN][h_AN][al][be];

                                    Fx[Mc_AN] += dx;
                                    Fy[Mc_AN] += dy;
                                    Fz[Mc_AN] += dz;
                                }
                            }
                        }
                    }
                }

                dtime(&Etime_atom);
                time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
            }

        }

        /****************************************************
          if (SpinP_switch==3)

          spin non-collinear
        ****************************************************/

        else {

            for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

                dtime(&Stime_atom);

                Gc_AN = M2G[Mc_AN];
                Cwan = WhatSpecies[Gc_AN];

                for (h_AN = 1; h_AN <= FNAN[Gc_AN]; h_AN++) {

                    Gh_AN = natn[Gc_AN][h_AN];
                    Mh_AN = F_G2M[Gh_AN];
                    Hwan = WhatSpecies[Gh_AN];

                    const int rows=atomic->species.orbitals[Cwan], columns=atomic->species.orbitals[Hwan];
                    if (rows==0 || columns==0) continue;
                    kl = RMI1[Mc_AN][h_AN][0];
                    OpenMXHubbardDualMatrices block;
                    for (int axis=0;axis<3;++axis) block.derivative[axis]=OLP[axis+1][Mc_AN][h_AN];
                    for (int s=0;s<4;++s) {
                        block.density[0][s]=CDM0[s][Mc_AN][h_AN];
                        block.density[1][s]=CDM0[s][Mh_AN][kl];
                    }
                    for (int s=0;s<2;++s) {
                        block.imaginary_density[0][s]=iDM0[s][Mc_AN][h_AN];
                        block.imaginary_density[1][s]=iDM0[s][Mh_AN][kl];
                    }
                    double *force[3]={&Fx[Mc_AN],&Fy[Mc_AN],&Fz[Mc_AN]};
                    OpenMX_HubbardDualNoncollinear(local_basis,Mc_AN,Mh_AN,rows,columns,&block,force);
                }

                dtime(&Etime_atom);
                time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
            }
        }

        /****************************************************
          add the contribution
        ****************************************************/

        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

            Gc_AN = M2G[Mc_AN];

            Gxyz[Gc_AN][17] += Fx[Mc_AN];
            Gxyz[Gc_AN][18] += Fy[Mc_AN];
            Gxyz[Gc_AN][19] += Fz[Mc_AN];

            if (2 <= level_stdout) {
                printf("<Force>  force(LDA_U_dual) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                    myid, Mc_AN, Gc_AN, Fx[Mc_AN], Fy[Mc_AN], Fz[Mc_AN]);
                fflush(stdout);
            }
        }

    } /* if ( (Hub_U_switch==1 || 1<=Constraint_NCS_switch || Zeeman_NCS_switch==1 || Zeeman_NCO_switch==1)
         && F_U_flag==1 && Hub_U_occupation==2) */

    /****************************************************
                   Force arising from HNL
    ****************************************************/

    dtime(&stime);
    OpenMX_ForceNonlocal(atomic,CDM0,iDM0,electronic,local_basis);
    dtime(&etime);
    if (force_profile) {
        Force_profile_report("force-HNL", etime - stime,
            mpi_comm_level1, myid, numprocs);
        profile_stamp = etime;
    }

    /****************************************************
          Force arising from the penalty functional
          to create a core hole
    ****************************************************/

    if (core_hole_state_flag == 1) {
        OpenMX_ForceCoreHole(atomic,CDM0,iDM0,electronic);
    }

    /****************************************************
      Force arising from the exact exchange of a hybrid
      functional: dE_x/dtau with the density matrix
      fixed, which Exact_Exchange_Gradient computed for
      all atoms. The response of the orbitals is in the
      term of the energy density matrix, whose
      Hamiltonian contains the exchange matrix.
    ****************************************************/

    if (exact_exchange_gradient != NULL) {
        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

            Gc_AN = M2G[Mc_AN];

            Gxyz[Gc_AN][17] += exact_exchange_gradient[3 * (Gc_AN - 1) + 0];
            Gxyz[Gc_AN][18] += exact_exchange_gradient[3 * (Gc_AN - 1) + 1];
            Gxyz[Gc_AN][19] += exact_exchange_gradient[3 * (Gc_AN - 1) + 2];

            if (3 <= level_stdout) {
                printf("<Force>  force(EXX) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                    myid, Mc_AN, Gc_AN, exact_exchange_gradient[3 * (Gc_AN - 1) + 0],
                    exact_exchange_gradient[3 * (Gc_AN - 1) + 1], exact_exchange_gradient[3 * (Gc_AN - 1) + 2]);
                fflush(stdout);
            }
        }
    }

    /****************************************************
     freeing of arrays:
    ****************************************************/

    /* Invocation-owned matrices and scratch are released after this callback. */

    /* for time */

    MPI_Barrier(mpi_comm_level1);
    dtime(&TEtime);
    time0 = TEtime - TStime;

    if (force_profile) {
        Force_profile_report("cleanup", TEtime - profile_stamp,
            mpi_comm_level1, myid, numprocs);
        Force_profile_report("total", TEtime - profile_total_start,
            mpi_comm_level1, myid, numprocs);
    }

    return time0;
}

/* OMP by A. Ito */

#ifndef f3omp
void Force3(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *scratch)
{
  double ******DM=electronic->DM;

    /****************************************************
          #3 of Force
          dn/dx * (VNA + dVH + Vxc)
          or
          dn/dx * (dVH + Vxc)
    ****************************************************/
    /* for OpenMP */

    /* MPI */
    int numprocs, myid;
    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);

    /**********************************************************
                main loop for calculation of force #3
    **********************************************************/
    /* shared memory for force */

    double **Vpot_grid = OpenMX_Solver_RealMatrix(scratch,"Force3:potential",SpinP_switch+1,Max_GridN_Atom);

    double ***dChi0 = OpenMX_Solver_RealVolume(scratch,"Force3:derivatives",Max_GridN_Atom,List_YOUSO[7],3);

    double sumx = 0.0; /* this must be defined out of parallel pragma */
    double sumy = 0.0;
    double sumz = 0.0;

    /* Batched device path for the part-2 trace: part 1 then writes the
       orbital derivatives and grid potentials of every atom into flat
       buffers, and one chunked kernel replaces the per-atom h_AN loops. */

    int use_gpu_trace = 0;
    int f3_dorb = 0;
    double* dchi_all = NULL;
    size_t* dchi_off = NULL;
    size_t* vpot_off = NULL;
    size_t* xyz_off = NULL;
    /* the per-spin grid potentials and grid coordinates are staged one
       atom at a time and live on the device only; a full host copy of
       either multiplies the node's host memory by the rank count */
    double* vpot_stage = NULL;
    double* xyz_stage = NULL;
    double* vpot_dev_full = NULL;
    double* xyz_dev_full = NULL;

    int f3_host = 0;
    size_t f3_chunk_budget = Force3_GpuChunkBudget(&f3_host);

    if (f3_chunk_budget != 0) {
        size_t dpos = 0, vpos = 0, xpos = 0, maxgrid = 0;
        int mc;

        f3_dorb = Force3_GpuDorbMode();

        dchi_off = (size_t*)Force_checked_malloc(sizeof(size_t) * (size_t)(Matomnum + 2),
            __FILE__, __LINE__);
        vpot_off = (size_t*)Force_checked_malloc(sizeof(size_t) * (size_t)(Matomnum + 2),
            __FILE__, __LINE__);
        xyz_off = (size_t*)Force_checked_malloc(sizeof(size_t) * (size_t)(Matomnum + 2),
            __FILE__, __LINE__);
        dchi_off[0] = 0;
        vpot_off[0] = 0;
        xyz_off[0] = 0;
        for (mc = 1; mc <= Matomnum; mc++) {
            int ga = M2G[mc];
            int no0 = atomic->species.contracted_orbitals[WhatSpecies[ga]];

            dchi_off[mc] = dpos;
            vpot_off[mc] = vpos;
            xyz_off[mc] = xpos;
            dpos += (size_t)GridN_Atom[ga] * (size_t)no0 * 3;
            vpos += (size_t)(SpinP_switch + 1) * (size_t)GridN_Atom[ga];
            xpos += (size_t)GridN_Atom[ga] * 3;
            if (maxgrid < (size_t)GridN_Atom[ga]) maxgrid = (size_t)GridN_Atom[ga];
        }
        dchi_off[Matomnum + 1] = dpos;
        vpot_off[Matomnum + 1] = vpos;
        xyz_off[Matomnum + 1] = xpos;

        /* with the on-device orbital derivatives only the grid coordinates
           travel to the device; otherwise part 1 fills the flat derivative
           buffer on the host */
        if (f3_dorb) {
            xyz_stage = (double*)Force_checked_malloc(
                sizeof(double) * 3 * (maxgrid == 0 ? 1 : maxgrid), __FILE__, __LINE__);
            xyz_dev_full = (double*)Force_gpu_arena_try(sizeof(double) * (xpos == 0 ? 1 : xpos));
        } else {
            dchi_all = (double*)Force_checked_malloc(sizeof(double) * (dpos == 0 ? 1 : dpos),
                __FILE__, __LINE__);
        }
        vpot_stage = (double*)Force_checked_malloc(
            sizeof(double) * (size_t)(SpinP_switch + 1) * (maxgrid == 0 ? 1 : maxgrid),
            __FILE__, __LINE__);
        vpot_dev_full = (double*)Force_gpu_arena_try(sizeof(double) * (vpos == 0 ? 1 : vpos));
        use_gpu_trace=vpot_dev_full && (!f3_dorb || xyz_dev_full);
#if OPENMX_GPU_HIP
        if(!use_gpu_trace){f3_dorb=0;if(xyz_dev_full)openmx_target_free(xyz_dev_full);if(vpot_dev_full)openmx_target_free(vpot_dev_full);xyz_dev_full=vpot_dev_full=NULL;}
#else
        if(!use_gpu_trace){f3_dorb=0;if(xyz_dev_full)acc_free(xyz_dev_full);if(vpot_dev_full)acc_free(vpot_dev_full);xyz_dev_full=vpot_dev_full=NULL;}
#endif
    }

    int capacity_enabled=scf_eigen_lib_flag==GPUSOLVER;
    MPI_Allreduce(MPI_IN_PLACE,&capacity_enabled,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    capacity_enabled=capacity_enabled && openmx_env_flag_at(OPENMX_ENV_FORCE3_GPU, Force_gpu_stage_default());
    /* Host SIMD policy (uniform on every rank): when the stage voted for the
       host, and in every non-legacy run, a rank without the batched trace
       (no admission, or its device buffers could not be allocated) runs the
       host SIMD quadrature below instead of the collective capacity tasks. */
    if (f3_host || OpenMX_HostSimdMode() != OPENMX_HOST_SIMD_LEGACY) capacity_enabled = 0;
    int recover=capacity_enabled && !use_gpu_trace,steps=Matomnum,recovered=0;
    MPI_Allreduce(MPI_IN_PLACE,&recover,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    if(recover)MPI_Allreduce(MPI_IN_PLACE,&steps,1,MPI_INT,MPI_MAX,mpi_comm_level1);

    /* host SIMD (OPENMX_HOST_SIMD): the point-major part-2 plan and the
       orbital tables of the derivative kernel of part 1 */
    Force3Points f3_points;
    Force3Dpoints f3_dp;
    const int f3_host_mode = OpenMX_HostSimdMode();
    int f3_points_ok = 0, f3_points_failed = 0;
    Force3_points_create(&f3_points, f3_host_mode);
    Force3_dpoints_create(&f3_dp, atomic, f3_host_mode, Cnt_switch, f3_dorb);

#pragma omp parallel
    {

        /* allocation of arrays */

        double **dorbs0 = OpenMX_Solver_AlignedRealMatrix(scratch,"Force3:orbitals",4,List_YOUSO[7]);
        double* orbs1 = OpenMX_Solver_Real(scratch,"Force3:neighbor-orbitals",List_YOUSO[7]);

        /* the Core's host kernel for the part-2 contraction (OPENMX_HOST_SIMD) */
        const int f3_simd_mode = OpenMX_HostSimdMode();
        const size_t f3_simd_bytes = f3_simd_mode == OPENMX_HOST_SIMD_LEGACY ? 0
            : openmx_core_force_grid_scratch(List_YOUSO[7], List_YOUSO[7], SpinP_switch + 1);
        void* f3_simd = f3_simd_bytes ? OpenMX_Solver_Real(scratch, "Force3:simd", (f3_simd_bytes + sizeof(double) - 1) / sizeof(double)) : NULL;
        OpenMXOrbitalsDisplacement* f3_dp_in = f3_dp.active
            ? (OpenMXOrbitalsDisplacement*)OpenMX_Solver_Real(scratch, "Force3:dp-in", (size_t)F3_DP_BLOCK * sizeof(OpenMXOrbitalsDisplacement) / sizeof(double) + 1) : NULL;
        double* f3_dp_out = f3_dp.active ? OpenMX_Solver_Real(scratch, "Force3:dp-out", (size_t)F3_DP_BLOCK * (size_t)List_YOUSO[7] * 3) : NULL;
        const size_t f3_points_scratch_bytes = f3_points.visit_pair ? openmx_core_force_grid_points_scratch(List_YOUSO[7]) : 0;
        void* f3_points_scratch = f3_points_scratch_bytes
            ? OpenMX_Solver_Real(scratch, "Force3:points", (f3_points_scratch_bytes + sizeof(double) - 1) / sizeof(double)) : NULL;

        OpenMXOrbitalBuffers work_dObs;
        OpenMX_Solver_Orbitals(scratch,"Force3:orbital-sampler",
            (int)atomic->orbitals.extent[1]-1,(int)atomic->orbitals.extent[2],1,&work_dObs);

#if measure_time
        double time1 = 0.0;
        double time2 = 0.0;
        double last_time;
        double current_time;
#endif

        int Mc_AN;
        for (Mc_AN = 1; Mc_AN <= steps; Mc_AN++) {

            if(Mc_AN<=Matomnum){

            int Gc_AN = M2G[Mc_AN];
            int Cwan = WhatSpecies[Gc_AN];
            int NO0 = atomic->species.contracted_orbitals[Cwan];

            /* part-1 write targets: the flat per-atom slices on the GPU
               path, the shared per-atom buffers on the CPU path */
            double* vpot_dst[4];
            {
                int s;
                for (s = 0; s <= SpinP_switch; s++) {
                    vpot_dst[s] = use_gpu_trace
                        ? (vpot_stage + (size_t)s * (size_t)GridN_Atom[Gc_AN])
                        : Vpot_grid[s];
                }
            }

            /***********************************
                         calc dOrb0
            ***********************************/
#pragma omp barrier /* wait until the previous atom's master update has completed */
#pragma omp master
            {
                sumx = 0.0;
                sumy = 0.0;
                sumz = 0.0;
            }
#pragma omp barrier
#if measure_time
            dtime(&last_time);
#endif

            int Nc, Nc0;
#pragma omp for
            for (Nc0 = 0; Nc0 < GridN_Atom[Gc_AN]; Nc0 += F3_DP_BLOCK) {
            const int Nc1 = Nc0 + F3_DP_BLOCK < GridN_Atom[Gc_AN] ? Nc0 + F3_DP_BLOCK : GridN_Atom[Gc_AN];
            int f3_dp_count = 0;
            for (Nc = Nc0; Nc < Nc1; Nc++) {

                int GNc = GridListAtom[Mc_AN][Nc];
                int GRc = CellListAtom[Mc_AN][Nc];
                int MNc = MGridListAtom[Mc_AN][Nc];

                double Cxyz[4];
                Get_Grid_XYZ(GNc, Cxyz);
                double x = Cxyz[1] + atv[GRc][1];
                double y = Cxyz[2] + atv[GRc][2];
                double z = Cxyz[3] + atv[GRc][3];
                double dx = x - Gxyz[Gc_AN][1];
                double dy = y - Gxyz[Gc_AN][2];
                double dz = z - Gxyz[Gc_AN][3];

                if (f3_dorb) {
                    /* the device kernel evaluates the derivatives itself */
                    size_t xb = (size_t)Nc * 3;

                    xyz_stage[xb + 0] = dx;
                    xyz_stage[xb + 1] = dy;
                    xyz_stage[xb + 2] = dz;
                }
                else if (f3_dp.active && Cnt_switch == 0) {
                    /* the block's derivatives come from the Core's kernel after the loop */
                    OpenMXOrbitalsDisplacement *d = f3_dp_in + f3_dp_count++;

                    d->wan = Cwan;
                    d->no = NO0;
                    d->x = dx;
                    d->y = dy;
                    d->z = dz;
                }
                else {

                if (Cnt_switch == 0) {
                    /* AITUNE201704 : Get_dOrbitals(Cwan, dx, dy, dz, dorbs0); */
                    /* Get_dOrbitals_work(Cwan, dx, dy, dz, dorbs0, work_dObs); */

                    /* start: direct inlining of Get_dOrbitals_work */

                    int wan = Cwan;
                    double x = dx, y = dy, z = dz;
                    int i, i1, i2, i3, i4, j, l, l1;
                    int po, L0, Mul0, M0;
                    int mp_min, mp_max, m;
                    double dum, dum1, dum2, dum3, dum4;
                    double siQ, coQ, siP, coP, a, b, c;
                    double dx, rm, tmp0, tmp1, id, d;
                    double drx, dry, drz, R, Q, P, Rmin;
                    double S_coordinate[3];
                    double *RF = work_dObs.RF;
                    double *dRF = work_dObs.dRF;
                    double *AF = work_dObs.AF;
                    double *dAFQ = work_dObs.dAFQ;
                    double *dAFP = work_dObs.dAFP;
                    double h1, h2, h3, f1, f2, f3, f4, dfx, dfx2;
                    double g1, g2, x1, x2, y1, y2, y12, y22, f, df, df2;
                    double dRx, dRy, dRz, dQx, dQy, dQz, dPx, dPy, dPz;
                    double dChiR, dChiQ, dChiP, h, sum0, sum1;
                    double SH[Supported_MaxL * 2 + 1][2];
                    double dSHt[Supported_MaxL * 2 + 1][2];
                    double dSHp[Supported_MaxL * 2 + 1][2];

                    /* start calc. */

                    Rmin = 10e-14;

                    xyz2spherical(x, y, z, 0.0, 0.0, 0.0, S_coordinate);
                    R = S_coordinate[0];
                    Q = S_coordinate[1];
                    P = S_coordinate[2];

                    if (R < Rmin) {
                        x = x + Rmin;
                        y = y + Rmin;
                        z = z + Rmin;
                        xyz2spherical(x, y, z, 0.0, 0.0, 0.0, S_coordinate);
                        R = S_coordinate[0];
                        Q = S_coordinate[1];
                        P = S_coordinate[2];
                    }

                    po = OpenMX_OrbitalRadial(atomic,wan,R,1,&work_dObs);

                    if (po == 0) {

                        /* Angular */
                        siQ = sin(Q);
                        coQ = cos(Q);
                        siP = sin(P);
                        coP = cos(P);
                        if (atomic->species.basis_lmax[wan] >= 4)
                          openmx_orbital_polar(x, y, z, R, &siQ, &coQ, &siP, &coP, &P);

                        dRx = siQ * coP;
                        dRy = siQ * siP;
                        dRz = coQ;

                        if (Rmin < R) {
                            dQx = coQ * coP / R;
                            dQy = coQ * siP / R;
                            dQz = -siQ / R;
                        } else {
                            dQx = 0.0;
                            dQy = 0.0;
                            dQz = 0.0;
                        }

                        /* RICS note 72P */

                        if (Rmin < R) {
                            dPx = -siP / R;
                            dPy = coP / R;
                            dPz = 0.0;
                        } else {
                            dPx = 0.0;
                            dPy = 0.0;
                            dPz = 0.0;
                        }

                        for (L0 = 0; L0 <= atomic->species.basis_lmax[wan]; L0++) {
                            if (L0 == 0) {
                                AF[(size_t)(0)*work_dObs.magnetic_capacity+(0)] = 0.282094791773878;
                                dAFQ[(size_t)(0)*work_dObs.magnetic_capacity+(0)] = 0.0;
                                dAFP[(size_t)(0)*work_dObs.magnetic_capacity+(0)] = 0.0;
                            } else if (L0 == 1) {
                                dum = 0.48860251190292 * siQ;

                                AF[(size_t)(1)*work_dObs.magnetic_capacity+(0)] = dum * coP;
                                AF[(size_t)(1)*work_dObs.magnetic_capacity+(1)] = dum * siP;
                                AF[(size_t)(1)*work_dObs.magnetic_capacity+(2)] = 0.48860251190292 * coQ;

                                dAFQ[(size_t)(1)*work_dObs.magnetic_capacity+(0)] = 0.48860251190292 * coQ * coP;
                                dAFQ[(size_t)(1)*work_dObs.magnetic_capacity+(1)] = 0.48860251190292 * coQ * siP;
                                dAFQ[(size_t)(1)*work_dObs.magnetic_capacity+(2)] = -0.48860251190292 * siQ;

                                dAFP[(size_t)(1)*work_dObs.magnetic_capacity+(0)] = -0.48860251190292 * siP;
                                dAFP[(size_t)(1)*work_dObs.magnetic_capacity+(1)] = 0.48860251190292 * coP;
                                dAFP[(size_t)(1)*work_dObs.magnetic_capacity+(2)] = 0.0;
                            } else if (L0 == 2) {

                                dum1 = siQ * siQ;
                                dum2 = 1.09254843059208 * siQ * coQ;
                                AF[(size_t)(2)*work_dObs.magnetic_capacity+(0)] = 0.94617469575756 * coQ * coQ - 0.31539156525252;
                                AF[(size_t)(2)*work_dObs.magnetic_capacity+(1)] = 0.54627421529604 * dum1 * (1.0 - 2.0 * siP * siP);
                                AF[(size_t)(2)*work_dObs.magnetic_capacity+(2)] = 1.09254843059208 * dum1 * siP * coP;
                                AF[(size_t)(2)*work_dObs.magnetic_capacity+(3)] = dum2 * coP;
                                AF[(size_t)(2)*work_dObs.magnetic_capacity+(4)] = dum2 * siP;

                                dAFQ[(size_t)(2)*work_dObs.magnetic_capacity+(0)] = -1.89234939151512 * siQ * coQ;
                                dAFQ[(size_t)(2)*work_dObs.magnetic_capacity+(1)] = 1.09254843059208 * siQ * coQ * (1.0 - 2.0 * siP * siP);
                                dAFQ[(size_t)(2)*work_dObs.magnetic_capacity+(2)] = 2.18509686118416 * siQ * coQ * siP * coP;
                                dAFQ[(size_t)(2)*work_dObs.magnetic_capacity+(3)] = 1.09254843059208 * (1.0 - 2.0 * siQ * siQ) * coP;
                                dAFQ[(size_t)(2)*work_dObs.magnetic_capacity+(4)] = 1.09254843059208 * (1.0 - 2.0 * siQ * siQ) * siP;

                                /* RICS note 72P */

                                dAFP[(size_t)(2)*work_dObs.magnetic_capacity+(0)] = 0.0;
                                dAFP[(size_t)(2)*work_dObs.magnetic_capacity+(1)] = -2.18509686118416 * siQ * siP * coP;
                                dAFP[(size_t)(2)*work_dObs.magnetic_capacity+(2)] = 1.09254843059208 * siQ * (1.0 - 2.0 * siP * siP);
                                dAFP[(size_t)(2)*work_dObs.magnetic_capacity+(3)] = -1.09254843059208 * coQ * siP;
                                dAFP[(size_t)(2)*work_dObs.magnetic_capacity+(4)] = 1.09254843059208 * coQ * coP;
                            }

                            else if (L0 == 3) {
                                AF[(size_t)(3)*work_dObs.magnetic_capacity+(0)] = 0.373176332590116 * (5.0 * coQ * coQ * coQ - 3.0 * coQ);
                                AF[(size_t)(3)*work_dObs.magnetic_capacity+(1)] = 0.457045799464466 * coP * siQ * (5.0 * coQ * coQ - 1.0);
                                AF[(size_t)(3)*work_dObs.magnetic_capacity+(2)] = 0.457045799464466 * siP * siQ * (5.0 * coQ * coQ - 1.0);
                                AF[(size_t)(3)*work_dObs.magnetic_capacity+(3)] = 1.44530572132028 * siQ * siQ * coQ * (coP * coP - siP * siP);
                                AF[(size_t)(3)*work_dObs.magnetic_capacity+(4)] = 2.89061144264055 * siQ * siQ * coQ * siP * coP;
                                AF[(size_t)(3)*work_dObs.magnetic_capacity+(5)] = 0.590043589926644 * siQ * siQ * siQ * (4.0 * coP * coP * coP - 3.0 * coP);
                                AF[(size_t)(3)*work_dObs.magnetic_capacity+(6)] = 0.590043589926644 * siQ * siQ * siQ * (3.0 * siP - 4.0 * siP * siP * siP);

                                dAFQ[(size_t)(3)*work_dObs.magnetic_capacity+(0)] = 0.373176332590116 * siQ * (-15.0 * coQ * coQ + 3.0);
                                dAFQ[(size_t)(3)*work_dObs.magnetic_capacity+(1)] = 0.457045799464466 * coP * coQ * (15.0 * coQ * coQ - 11.0);
                                dAFQ[(size_t)(3)*work_dObs.magnetic_capacity+(2)] = 0.457045799464466 * siP * coQ * (15.0 * coQ * coQ - 11.0);
                                dAFQ[(size_t)(3)*work_dObs.magnetic_capacity+(3)] = 1.44530572132028 * (coP * coP - siP * siP) * siQ * (2.0 * coQ * coQ - siQ * siQ);
                                dAFQ[(size_t)(3)*work_dObs.magnetic_capacity+(4)] = 2.89061144264055 * coP * siP * siQ * (2.0 * coQ * coQ - siQ * siQ);
                                dAFQ[(size_t)(3)*work_dObs.magnetic_capacity+(5)] = 1.770130769779932 * coP * coQ * siQ * siQ * (-3.0 + 4.0 * coP * coP);
                                dAFQ[(size_t)(3)*work_dObs.magnetic_capacity+(6)] = 1.770130769779932 * coQ * siP * siQ * siQ * (3.0 - 4.0 * siP * siP);

                                /* RICS note 72P */

                                dAFP[(size_t)(3)*work_dObs.magnetic_capacity+(0)] = 0.0;
                                dAFP[(size_t)(3)*work_dObs.magnetic_capacity+(1)] = 0.457045799464466 * siP * (-5.0 * coQ * coQ + 1.0);
                                dAFP[(size_t)(3)*work_dObs.magnetic_capacity+(2)] = 0.457045799464466 * coP * (5.0 * coQ * coQ - 1.0);
                                dAFP[(size_t)(3)*work_dObs.magnetic_capacity+(3)] = -5.781222885281120 * coP * coQ * siP * siQ;
                                dAFP[(size_t)(3)*work_dObs.magnetic_capacity+(4)] = 2.89061144264055 * coQ * siQ * (coP * coP - siP * siP);
                                dAFP[(size_t)(3)*work_dObs.magnetic_capacity+(5)] = 1.770130769779932 * siP * siQ * siQ * (1.0 - 4.0 * coP * coP);
                                dAFP[(size_t)(3)*work_dObs.magnetic_capacity+(6)] = 1.770130769779932 * coP * siQ * siQ * (1.0 - 4.0 * siP * siP);
                            }

                            else if (4 <= L0) {

                                /* calculation of complex spherical harmonics functions */
                                for (m = -L0; m <= L0; m++) {
                                    openmx_orbital_complex_sh(L0, m, siQ, coQ, P, SH[L0 + m], dSHt[L0 + m], dSHp[L0 + m]);
                                }

                                /* transformation of complex to real */
                                for (i = 0; i < (L0 * 2 + 1); i++) {

                                    sum0 = 0.0;
                                    sum1 = 0.0;
                                    for (j = 0; j < (L0 * 2 + 1); j++) {
                                        sum0 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r * SH[j][0] - openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i * SH[j][1];
                                        sum1 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r * SH[j][1] + openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i * SH[j][0];
                                    }
                                    AF[(size_t)(L0)*work_dObs.magnetic_capacity+(i)] = sum0 + sum1;

                                    sum0 = 0.0;
                                    sum1 = 0.0;
                                    for (j = 0; j < (L0 * 2 + 1); j++) {
                                        sum0 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r * dSHt[j][0] - openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i * dSHt[j][1];
                                        sum1 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r * dSHt[j][1] + openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i * dSHt[j][0];
                                    }
                                    dAFQ[(size_t)(L0)*work_dObs.magnetic_capacity+(i)] = sum0 + sum1;

                                    sum0 = 0.0;
                                    sum1 = 0.0;
                                    for (j = 0; j < (L0 * 2 + 1); j++) {
                                        sum0 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r * dSHp[j][0] - openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i * dSHp[j][1];
                                        sum1 += openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).r * dSHp[j][1] + openmx_real_harmonic_coefficient(&atomic->real_harmonics,L0,i,j).i * dSHp[j][0];
                                    }
                                    dAFP[(size_t)(L0)*work_dObs.magnetic_capacity+(i)] = sum0 + sum1;
                                }
                            }
                        }
                    }

                    /* Chi */
                    i1 = -1;
                    for (L0 = 0; L0 <= atomic->species.basis_lmax[wan]; L0++) {
                        for (Mul0 = 0; Mul0 < atomic->species.basis[(size_t)(wan)*atomic->species.angular_channels+(L0)]; Mul0++) {
                            for (M0 = 0; M0 <= 2 * L0; M0++) {

                                i1++;
                                if (po != 0) {
                                    dorbs0[1][i1] = dorbs0[2][i1] = dorbs0[3][i1] = 0.0;
                                    continue;
                                }

                                dChiR = dRF[(size_t)(L0)*work_dObs.multiplicity+(Mul0)] * AF[(size_t)(L0)*work_dObs.magnetic_capacity+(M0)];
                                dChiQ = RF[(size_t)(L0)*work_dObs.multiplicity+(Mul0)] * dAFQ[(size_t)(L0)*work_dObs.magnetic_capacity+(M0)];
                                dChiP = RF[(size_t)(L0)*work_dObs.multiplicity+(Mul0)] * dAFP[(size_t)(L0)*work_dObs.magnetic_capacity+(M0)];

                                dorbs0[1][i1] = -dRx * dChiR - dQx * dChiQ - dPx * dChiP;
                                dorbs0[2][i1] = -dRy * dChiR - dQy * dChiQ - dPy * dChiP;
                                dorbs0[3][i1] = -dRz * dChiR - dQz * dChiQ - dPz * dChiP;
                            }
                        }
                    }

                    /* end: direct inlining of Get_dOrbitals_work */

                } else {
                    Get_Cnt_dOrbitals(atomic, Mc_AN, dx, dy, dz, dorbs0, local_basis);
                }

                int i;
                for (i = 0; i < NO0; i++) {
                    double* dchi = use_gpu_trace
                        ? (dchi_all + dchi_off[Mc_AN] + ((size_t)Nc * (size_t)NO0 + (size_t)i) * 3)
                        : dChi0[Nc][i];
                    dchi[0] = dorbs0[1][i];
                    dchi[1] = dorbs0[2][i];
                    dchi[2] = dorbs0[3][i];
                }

                } /* if (f3_dorb) else */

                if (SpinP_switch == 0 || SpinP_switch == 1) {

                    int spin;
                    for (spin = 0; spin <= SpinP_switch; spin++) {

                        double Vpt;
                        if (0 <= MNc) {
                            if (E_Field_switch == 1) {

                                if (ProExpn_VNA == 0) {

                                    Vpt = F_dVHart_flag * dVHart_Grid[MNc]
                                        + F_Vxc_flag * Vxc_Grid[spin][MNc]
                                        + F_VNA_flag * VNA_Grid[MNc]
                                        + F_VEF_flag * VEF_Grid[MNc];

                                } else {

                                    Vpt = F_dVHart_flag * dVHart_Grid[MNc]
                                        + F_Vxc_flag * Vxc_Grid[spin][MNc]
                                        + F_VEF_flag * VEF_Grid[MNc];
                                }

                            } else {
                                if (ProExpn_VNA == 0) {

                                    Vpt = F_dVHart_flag * dVHart_Grid[MNc]
                                        + F_Vxc_flag * Vxc_Grid[spin][MNc]
                                        + F_VNA_flag * VNA_Grid[MNc];

                                } else {

                                    Vpt = F_dVHart_flag * dVHart_Grid[MNc]
                                        + F_Vxc_flag * Vxc_Grid[spin][MNc];
                                }
                            }
                        } else {
                            Vpt = 0.0;
                        }

                        if (SpinP_switch == 0) {
                            vpot_dst[0][Nc] = 4.0 * Vpt;
                        } else if (SpinP_switch == 1) {
                            vpot_dst[spin][Nc] = 2.0 * Vpt;
                        }
                    }
                }

                else if (SpinP_switch == 3) {

                    /* spin non-collinear */

                    double ReVpt11;
                    double ReVpt22;
                    double ReVpt21;
                    double ImVpt21;

                    if (0 <= MNc) {
                        if (E_Field_switch == 1) {

                            if (ProExpn_VNA == 0) {

                                ReVpt11 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[0][MNc]
                                    + F_VNA_flag * VNA_Grid[MNc]
                                    + F_VEF_flag * VEF_Grid[MNc];

                                ReVpt22 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[1][MNc]
                                    + F_VNA_flag * VNA_Grid[MNc]
                                    + F_VEF_flag * VEF_Grid[MNc];

                                ReVpt21 = F_Vxc_flag * Vxc_Grid[2][MNc];
                                ImVpt21 = -F_Vxc_flag * Vxc_Grid[3][MNc];
                            } else {

                                ReVpt11 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[0][MNc]
                                    + F_VEF_flag * VEF_Grid[MNc];

                                ReVpt22 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[1][MNc]
                                    + F_VEF_flag * VEF_Grid[MNc];

                                ReVpt21 = F_Vxc_flag * Vxc_Grid[2][MNc];
                                ImVpt21 = -F_Vxc_flag * Vxc_Grid[3][MNc];
                            }

                        } else {

                            if (ProExpn_VNA == 0) {

                                ReVpt11 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[0][MNc]
                                    + F_VNA_flag * VNA_Grid[MNc];

                                ReVpt22 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[1][MNc]
                                    + F_VNA_flag * VNA_Grid[MNc];

                                ReVpt21 = F_Vxc_flag * Vxc_Grid[2][MNc];
                                ImVpt21 = -F_Vxc_flag * Vxc_Grid[3][MNc];

                            } else {

                                ReVpt11 = F_dVHart_flag * dVHart_Grid[MNc] + F_Vxc_flag * Vxc_Grid[0][MNc];
                                ReVpt22 = F_dVHart_flag * dVHart_Grid[MNc] + F_Vxc_flag * Vxc_Grid[1][MNc];

                                ReVpt21 = F_Vxc_flag * Vxc_Grid[2][MNc];
                                ImVpt21 = -F_Vxc_flag * Vxc_Grid[3][MNc];
                            }
                        }
                    } else {
                        ReVpt11 = 0.0;
                        ReVpt22 = 0.0;
                        ReVpt21 = 0.0;
                        ImVpt21 = 0.0;
                    }

                    vpot_dst[0][Nc] = 2.0 * ReVpt11;
                    vpot_dst[1][Nc] = 2.0 * ReVpt22;
                    vpot_dst[2][Nc] = 4.0 * ReVpt21;
                    vpot_dst[3][Nc] = 4.0 * ImVpt21;
                }

            } /* Nc */
            if (f3_dp_count) {
                Force3_dpoints_block(&f3_dp, atomic, Cwan, NO0, Nc0, f3_dp_count, f3_dp_in, f3_dp_out, f3_host_mode,
                    use_gpu_trace, dchi_all, dchi_off, Mc_AN, dChi0, dorbs0, work_dObs);
            }
            } /* Nc0, here omp barrier is called implicitly because of end of for loop */

            if (use_gpu_trace) {
#pragma omp master
                {
                    if (0 < GridN_Atom[Gc_AN]) {
                        Force_upload(vpot_dev_full + vpot_off[Mc_AN], vpot_stage,
                            sizeof(double) * (size_t)(SpinP_switch + 1) * (size_t)GridN_Atom[Gc_AN]);
                        if (f3_dorb) {
                            Force_upload(xyz_dev_full + xyz_off[Mc_AN], xyz_stage,
                                sizeof(double) * 3 * (size_t)GridN_Atom[Gc_AN]);
                        }
                    }
                }
                /* no barrier needed here: the next atom's leading barrier keeps
                   the other threads from refilling the stage until the master
                   thread has finished the upload */
            }

#if measure_time
            dtime(&current_time);
            time1 += current_time - last_time;
            last_time = current_time;
#endif

            } /* real atom; empty ranks still enter the recovery phase */
            if(recover){
#pragma omp barrier
#pragma omp master
                {recovered=Force3_capacity_atom(!use_gpu_trace && Mc_AN<=Matomnum?Mc_AN:0,myid,dChi0,Vpot_grid,capacity_enabled, electronic);}
#pragma omp barrier
            }
            if(Mc_AN<=Matomnum){
            int Gc_AN=M2G[Mc_AN],NO0=atomic->species.contracted_orbitals[WhatSpecies[Gc_AN]];
            if (!use_gpu_trace && !recovered) {

            /* point-major host path: groups of pairs in h order, every grid
               point visited once per group, the slots summed in the legacy
               order by the master thread */
            int f3_done = 0;
            if (f3_points.visit_pair != NULL) {
                int h_begin = 0;

                f3_done = 1;
#pragma omp master
                {
                    f3_points.sum[0] = 0.0;
                    f3_points.sum[1] = 0.0;
                    f3_points.sum[2] = 0.0;
                }
                while (h_begin <= FNAN[Gc_AN]) {
                    /* Every thread must consume the previous group's h_end
                       and failure flag before the master replaces the plan. */
#pragma omp barrier
#pragma omp master
                    {
                        f3_points_failed = 0;
                        f3_points_ok = Force3_points_plan(&f3_points, Mc_AN, Gc_AN, NO0, myid, DM, dChi0, Vpot_grid, f3_host_mode, h_begin);
                    }
#pragma omp barrier
                    if (!f3_points_ok) { f3_done = 0; break; }
                    {
                        int first;
#pragma omp for schedule(static)
                        for (first = 0; first < GridN_Atom[Gc_AN]; first += F3_POINT_BLOCK) {
                            const int count = first + F3_POINT_BLOCK < GridN_Atom[Gc_AN] ? F3_POINT_BLOCK : GridN_Atom[Gc_AN] - first;
                            if (!openmx_core_force_grid_points(&f3_points.view, first, count, f3_points_scratch, f3_points_scratch_bytes, f3_host_mode)) {
#pragma omp atomic write
                                f3_points_failed = 1;
                            }
                        }
                    }
#pragma omp master
                    {
                        if (!f3_points_failed) Force3_points_sum(&f3_points, Mc_AN);
                    }
#pragma omp barrier
                    if (f3_points_failed) { f3_done = 0; break; }
                    h_begin = f3_points.h_end;
                }
                if (f3_done) {
#pragma omp master
                    {
                        sumx = 0.0 + f3_points.sum[0];
                        sumy = 0.0 + f3_points.sum[1];
                        sumz = 0.0 + f3_points.sum[2];
                    }
                } else {
#pragma omp master
                    {
                        sumx = 0.0;
                        sumy = 0.0;
                        sumz = 0.0;
                    }
                }
#pragma omp barrier
            }
            if (!f3_done) {

            int h_AN;
#pragma omp for schedule(static) reduction(+:sumx, sumy, sumz)
            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                int Gh_AN = natn[Gc_AN][h_AN];
                int Mh_AN = F_G2M[Gh_AN];
                int Hwan = WhatSpecies[Gh_AN];
                int NO1 = atomic->species.contracted_orbitals[Hwan];

                if (Force3_simd_pair(f3_simd_mode, f3_simd, f3_simd_bytes, myid, Mc_AN, h_AN, Mh_AN, Gh_AN, NO0, NO1,
                        DM, dChi0, Vpot_grid, &sumx, &sumy, &sumz)) continue;

                int Nog;

                for (Nog = 0; Nog < NumOLG[Mc_AN][h_AN]; Nog++) {

                    int Nc = GListTAtoms1[Mc_AN][h_AN][Nog];
                    int Nh = GListTAtoms2[Mc_AN][h_AN][Nog];

                    double** const ai_dorbs0 = dChi0[Nc];

                    /* set orbs1 */

                    const Type_Orbs_Grid* restrict orbs1_source;
                    if (G2ID[Gh_AN] == myid) {
                        orbs1_source = Orbs_Grid[Mh_AN][Nh];
                    } else {
                        orbs1_source = Orbs_Grid_FNAN[Mc_AN][h_AN][Nog];
                    }
                    int j;
#pragma omp simd
                    for (j = 0; j < NO1; j++) {
                        orbs1[j] = (double)orbs1_source[j];
                    }

                    int spin;
                    for (spin = 0; spin <= SpinP_switch; spin++) {
                        double** dm = DM[0][spin][Mc_AN][h_AN];

                        double tmpx = 0.0;
                        double tmpy = 0.0;
                        double tmpz = 0.0;

                        int i;
                        for (i = 0; i < NO0; i++) {
                            double tmp0 = 0.0;
                            const double* restrict dm_row = dm[i];
                            int j;
#pragma omp simd reduction(+:tmp0)
                            for (j = 0; j < NO1; j++) {
                                tmp0 += orbs1[j] * dm_row[j];
                            }

                            tmpx += ai_dorbs0[i][0] * tmp0;
                            tmpy += ai_dorbs0[i][1] * tmp0;
                            tmpz += ai_dorbs0[i][2] * tmp0;
                        }

                        /* due to difference in the definition between density matrix and density */
                        double Vpt = Vpot_grid[spin][Nc];
                        sumx += tmpx * Vpt;
                        sumy += tmpy * Vpt;
                        sumz += tmpz * Vpt;

                    } /* spin */
                } /* Nog */

            } /* h_AN, here omp barrier is called implicitly because of end of for loop  */
            } /* pair loop */

            /***********************************
                        calc force #3
            ***********************************/

#pragma omp master
            {
                Gxyz[Gc_AN][17] += sumx * GridVol;
                Gxyz[Gc_AN][18] += sumy * GridVol;
                Gxyz[Gc_AN][19] += sumz * GridVol;
            }

#if measure_time
            dtime(&current_time);
            time2 += current_time - last_time;
            last_time = current_time;
#endif

#pragma omp master
            if (2 <= level_stdout) {
                printf("<Force>  force(3) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                    myid, Mc_AN, Gc_AN, sumx * GridVol, sumy * GridVol, sumz * GridVol);
                fflush(stdout);

                /*
                printf("<Force>  force(3) myid=%2d  GridN_Atom[Gc_AN] = %d, FNAN[Gc_AN] = %d\n",
                       myid, GridN_Atom[Gc_AN], FNAN[Gc_AN]);
                */
            }

            } /* CPU recovery */
            } /* real atom */

        } /* Mc_AN */

#if measure_time
#pragma omp master
        printf("<Force>  force(3) myid=%2d  time1, 2 = %lf [s], %lf [s]\n", myid, time1, time2);
#endif

    } /* #pragma omp parallel */

    Force3_points_destroy(&f3_points);
    Force3_dpoints_destroy(&f3_dp);

    int late=use_gpu_trace && !Force3_GpuTrace(hamiltonian_state, atomic, dchi_all,dchi_off,vpot_dev_full,vpot_off,xyz_dev_full,xyz_off,f3_dorb,f3_chunk_budget, electronic);
    int late_any=late;MPI_Allreduce(MPI_IN_PLACE,&late_any,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    if(late_any && OpenMX_HostSimdMode()!=OPENMX_HOST_SIMD_LEGACY){
        /* the failed ranks redo their atoms on the host SIMD path; nothing
           collective follows, so the other ranks have nothing to join */
        if(late)Force3_late_host(atomic,electronic,scratch,myid,dChi0,Vpot_grid,vpot_stage,vpot_dev_full,vpot_off,
            xyz_stage,xyz_dev_full,xyz_off,f3_dorb,dchi_all,dchi_off);
    }
    else if(late_any){
        int max_atoms=Matomnum;MPI_Allreduce(MPI_IN_PLACE,&max_atoms,1,MPI_INT,MPI_MAX,mpi_comm_level1);
        for(int mc=1;mc<=max_atoms;mc++){
            if(late && mc<=Matomnum){
                int gc=M2G[mc],no=atomic->species.contracted_orbitals[WhatSpecies[gc]],ng=GridN_Atom[gc];
#if OPENMX_GPU_HIP
                openmx_target_download(vpot_stage,vpot_dev_full+vpot_off[mc],(size_t)(SpinP_switch+1)*ng*sizeof(double));
                for(int spin=0;spin<=SpinP_switch;spin++)memcpy(Vpot_grid[spin],vpot_stage+(size_t)spin*ng,(size_t)ng*sizeof(double));
                if(f3_dorb){
                    openmx_target_download(xyz_stage,xyz_dev_full+xyz_off[mc],3*(size_t)ng*sizeof(double));
#else
                Force_download(vpot_stage,vpot_dev_full+vpot_off[mc],(size_t)(SpinP_switch+1)*ng*sizeof(double));
                for(int spin=0;spin<=SpinP_switch;spin++)memcpy(Vpot_grid[spin],vpot_stage+(size_t)spin*ng,(size_t)ng*sizeof(double));
                if(f3_dorb){
                    Force_download(xyz_stage,xyz_dev_full+xyz_off[mc],3*(size_t)ng*sizeof(double));
#endif
#pragma omp parallel
                    {
                        OpenMXOrbitalBuffers work;
                        OpenMX_Solver_Orbitals(scratch,"Force3:orbital-sampler",
                            (int)atomic->orbitals.extent[1]-1,(int)atomic->orbitals.extent[2],1,&work);
                        double storage[4][List_YOUSO[7]],*dorbs[4]={storage[0],storage[1],storage[2],storage[3]};
#pragma omp for
                        for(int nc=0;nc<ng;nc++){
                            Get_dOrbitals_work(atomic, WhatSpecies[gc],xyz_stage[3*(size_t)nc],xyz_stage[3*(size_t)nc+1],xyz_stage[3*(size_t)nc+2],dorbs,work);
                            for(int i=0;i<no;i++)for(int axis=0;axis<3;axis++)dChi0[nc][i][axis]=dorbs[axis+1][i];
                        }

                    }
                }else for(int nc=0;nc<ng;nc++)for(int i=0;i<no;i++)memcpy(dChi0[nc][i],dchi_all+dchi_off[mc]+3*((size_t)nc*no+i),3*sizeof(double));
            }
            int mc_work=late && mc<=Matomnum?mc:0;
            if(!Force3_capacity_atom(mc_work,myid,dChi0,Vpot_grid,capacity_enabled, electronic) && mc_work)
                Force3_capacity_cpu(mc_work,myid,dChi0,Vpot_grid, electronic, scratch);
        }
    }

    /* free */
#if OPENMX_GPU_HIP
    if (xyz_dev_full != NULL) hipFree(xyz_dev_full);
    if (vpot_dev_full != NULL) hipFree(vpot_dev_full);
#else
    if (xyz_dev_full != NULL) acc_free(xyz_dev_full);
    if (vpot_dev_full != NULL) acc_free(vpot_dev_full);
#endif
    free(xyz_stage);
    free(vpot_stage);
    free(dchi_all);
    free(xyz_off);
    free(vpot_off);
    free(dchi_off);

}

/* OMP by Ozaki */

#else
void Force3(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *scratch)
{
  double ******DM=electronic->DM;

    /****************************************************
                        #3 of Force

                 dn/dx * (VNA + dVH + Vxc)
             or
                 dn/dx * (dVH + Vxc)
    ****************************************************/

    int Mc_AN, Gc_AN, Cwan, Hwan, NO0, NO1;
    int i, j, k, Nc, Nh, GNc, GRc, MNc, GNh, GRh;
    int h_AN, Gh_AN, Mh_AN, Rnh, spin, Nog;
    double*** dDen_Grid;
    double sum, tmp0, r, dx, dy, dz;
    double sumx, sumy, sumz;
    double x, y, z, x1, y1, z1, Vpt;
    double Cxyz[4];
    double **dorbs0, *orbs1, ***dChi0;
    double ReVpt11, ReVpt22, ReVpt21, ImVpt21;
    int numprocs, myid, tag = 999, ID, IDS, IDR;
    /* for OpenMP */
    int OMPID, Nthrds, Nprocs;

    /* MPI */
    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);

    /**********************************************************
                main loop for calculation of force #3
    **********************************************************/

#pragma omp parallel shared(Orbs_Grid_FNAN,G2ID,myid,level_stdout,GridVol,F_VEF_flag,VEF_Grid,F_VNA_flag,VNA_Grid,F_Vxc_flag,Vxc_Grid,dVHart_Grid,F_dVHart_flag,ProExpn_VNA,E_Field_switch,DM,Orbs_Grid,GListTAtoms2,GListTAtoms1,NumOLG,ncn,F_G2M,natn,FNAN,Max_GridN_Atom,SpinP_switch,List_YOUSO,Cnt_switch,Gxyz,atv,MGridListAtom,CellListAtom,GridListAtom,GridN_Atom,WhatSpecies,M2G,Matomnum,atomic) private(OMPID, Nthrds, Nprocs, Mc_AN, Gc_AN, Cwan, NO0, Nc, GNc, GRc, MNc, Cxyz, x, y, z, dx, dy, dz, dorbs0, orbs1, dDen_Grid, dChi0, i, k, h_AN, Gh_AN, Mh_AN, Rnh, Hwan, NO1, spin, Nog, Nh, j, sum, tmp0, sumx, sumy, sumz, Vpt, ReVpt11, ReVpt22, ReVpt21, ImVpt21)
    {

        /* allocation of arrays */

        dorbs0 = OpenMX_Solver_AlignedRealMatrix(scratch,"Force3:orbitals",4,List_YOUSO[7]);

        orbs1 = OpenMX_Solver_Real(scratch,"Force3:neighbor-orbitals",List_YOUSO[7]);

        dDen_Grid = OpenMX_Solver_RealVolume(scratch,"Force3:density-grid",SpinP_switch+1,3,Max_GridN_Atom);

        dChi0 = OpenMX_Solver_RealVolume(scratch,"Force3:derivatives",3,List_YOUSO[7],Max_GridN_Atom);

        /* get info. on OpenMP */

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();
        Nprocs = omp_get_num_procs();

        for (Mc_AN = (OMPID * Matomnum / Nthrds + 1); Mc_AN < ((OMPID + 1) * Matomnum / Nthrds + 1); Mc_AN++) {

            Gc_AN = M2G[Mc_AN];
            Cwan = WhatSpecies[Gc_AN];
            NO0 = atomic->species.contracted_orbitals[Cwan];

            /***********************************
                     calc dOrb0
            ***********************************/

            for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {

                GNc = GridListAtom[Mc_AN][Nc];
                GRc = CellListAtom[Mc_AN][Nc];
                MNc = MGridListAtom[Mc_AN][Nc];

                Get_Grid_XYZ(GNc, Cxyz);
                x = Cxyz[1] + atv[GRc][1];
                y = Cxyz[2] + atv[GRc][2];
                z = Cxyz[3] + atv[GRc][3];
                dx = x - Gxyz[Gc_AN][1];
                dy = y - Gxyz[Gc_AN][2];
                dz = z - Gxyz[Gc_AN][3];

                if (Cnt_switch == 0)
                    Get_dOrbitals(atomic, Cwan, dx, dy, dz, dorbs0);
                else
                    Get_Cnt_dOrbitals(atomic, Mc_AN, dx, dy, dz, dorbs0, local_basis);

                for (k = 0; k < 3; k++) {
                    for (i = 0; i < NO0; i++) {
                        dChi0[k][i][Nc] = dorbs0[k + 1][i];
                    }
                }
            }

            /***********************************
                    calc dDen_Grid
            ***********************************/

            /* initialize */
            for (i = 0; i <= SpinP_switch; i++) {
                for (k = 0; k < 3; k++) {
                    for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {
                        dDen_Grid[i][k][Nc] = 0.0;
                    }
                }
            }

            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                Gh_AN = natn[Gc_AN][h_AN];
                Mh_AN = F_G2M[Gh_AN];
                Rnh = ncn[Gc_AN][h_AN];
                Hwan = WhatSpecies[Gh_AN];
                NO1 = atomic->species.contracted_orbitals[Hwan];

                for (spin = 0; spin <= SpinP_switch; spin++) {
                    for (Nog = 0; Nog < NumOLG[Mc_AN][h_AN]; Nog++) {

                        Nc = GListTAtoms1[Mc_AN][h_AN][Nog];
                        Nh = GListTAtoms2[Mc_AN][h_AN][Nog];

                        for (k = 0; k < 3; k++) {
                            for (i = 0; i < NO0; i++) {
                                dorbs0[k][i] = dChi0[k][i][Nc];
                            }
                        }

                        /* set orbs1 */

                        if (G2ID[Gh_AN] == myid) {
                            for (j = 0; j < NO1; j++)
                                orbs1[j] = Orbs_Grid[Mh_AN][Nh][j]; /* AITUNE */
                        } else {
                            for (j = 0; j < NO1; j++)
                                orbs1[j] = Orbs_Grid_FNAN[Mc_AN][h_AN][Nog][j]; /* AITUNE */
                        }

                        for (k = 0; k < 3; k++) {
                            sum = 0.0;
                            for (i = 0; i < NO0; i++) {
                                tmp0 = 0.0;
                                for (j = 0; j < NO1; j++) {
                                    tmp0 += orbs1[j] * DM[0][spin][Mc_AN][h_AN][i][j];
                                }
                                sum += dorbs0[k][i] * tmp0;
                            }

                            /* due to difference in the definition between density matrix and density */
                            if (spin == 3)
                                dDen_Grid[spin][k][Nc] -= sum;
                            else
                                dDen_Grid[spin][k][Nc] += sum;
                        }
                    }
                }
            }

            /***********************************
                     calc force #3
            ***********************************/

            /* spin collinear */

            if (SpinP_switch == 0 || SpinP_switch == 1) {

                sumx = 0.0;
                sumy = 0.0;
                sumz = 0.0;

                for (spin = 0; spin <= SpinP_switch; spin++) {
                    for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {

                        MNc = MGridListAtom[Mc_AN][Nc];

                        if (0 <= MNc) {
                            if (E_Field_switch == 1) {

                                if (ProExpn_VNA == 0) {

                                    Vpt = F_dVHart_flag * dVHart_Grid[MNc]
                                        + F_Vxc_flag * Vxc_Grid[spin][MNc]
                                        + F_VNA_flag * VNA_Grid[MNc]
                                        + F_VEF_flag * VEF_Grid[MNc];

                                } else {

                                    Vpt = F_dVHart_flag * dVHart_Grid[MNc]
                                        + F_Vxc_flag * Vxc_Grid[spin][MNc]
                                        + F_VEF_flag * VEF_Grid[MNc];
                                }

                            } else {
                                if (ProExpn_VNA == 0) {

                                    Vpt = F_dVHart_flag * dVHart_Grid[MNc]
                                        + F_Vxc_flag * Vxc_Grid[spin][MNc]
                                        + F_VNA_flag * VNA_Grid[MNc];

                                } else {

                                    Vpt = F_dVHart_flag * dVHart_Grid[MNc]
                                        + F_Vxc_flag * Vxc_Grid[spin][MNc];
                                }
                            }
                        } else
                            Vpt = 0.0;

                        sumx += dDen_Grid[spin][0][Nc] * Vpt;
                        sumy += dDen_Grid[spin][1][Nc] * Vpt;
                        sumz += dDen_Grid[spin][2][Nc] * Vpt;
                    }
                }

                if (SpinP_switch == 0) {
                    sumx = 4.0 * sumx;
                    sumy = 4.0 * sumy;
                    sumz = 4.0 * sumz;
                } else if (SpinP_switch == 1) {
                    sumx = 2.0 * sumx;
                    sumy = 2.0 * sumy;
                    sumz = 2.0 * sumz;
                }
            }

            /* spin non-collinear */

            else if (SpinP_switch == 3) {

                sumx = 0.0;
                sumy = 0.0;
                sumz = 0.0;

                for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {

                    MNc = MGridListAtom[Mc_AN][Nc];

                    if (0 <= MNc) {
                        if (E_Field_switch == 1) {

                            if (ProExpn_VNA == 0) {

                                ReVpt11 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[0][MNc]
                                    + F_VNA_flag * VNA_Grid[MNc]
                                    + F_VEF_flag * VEF_Grid[MNc];

                                ReVpt22 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[1][MNc]
                                    + F_VNA_flag * VNA_Grid[MNc]
                                    + F_VEF_flag * VEF_Grid[MNc];

                                ReVpt21 = F_Vxc_flag * Vxc_Grid[2][MNc];
                                ImVpt21 = -F_Vxc_flag * Vxc_Grid[3][MNc];
                            } else {

                                ReVpt11 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[0][MNc]
                                    + F_VEF_flag * VEF_Grid[MNc];

                                ReVpt22 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[1][MNc]
                                    + F_VEF_flag * VEF_Grid[MNc];

                                ReVpt21 = F_Vxc_flag * Vxc_Grid[2][MNc];
                                ImVpt21 = -F_Vxc_flag * Vxc_Grid[3][MNc];
                            }

                        } else {

                            if (ProExpn_VNA == 0) {

                                ReVpt11 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[0][MNc]
                                    + F_VNA_flag * VNA_Grid[MNc];

                                ReVpt22 = F_dVHart_flag * dVHart_Grid[MNc]
                                    + F_Vxc_flag * Vxc_Grid[1][MNc]
                                    + F_VNA_flag * VNA_Grid[MNc];

                                ReVpt21 = F_Vxc_flag * Vxc_Grid[2][MNc];
                                ImVpt21 = -F_Vxc_flag * Vxc_Grid[3][MNc];
                            } else {

                                ReVpt11 = F_dVHart_flag * dVHart_Grid[MNc] + F_Vxc_flag * Vxc_Grid[0][MNc];
                                ReVpt22 = F_dVHart_flag * dVHart_Grid[MNc] + F_Vxc_flag * Vxc_Grid[1][MNc];

                                ReVpt21 = F_Vxc_flag * Vxc_Grid[2][MNc];
                                ImVpt21 = -F_Vxc_flag * Vxc_Grid[3][MNc];
                            }
                        }
                    } else {
                        ReVpt11 = 0.0;
                        ReVpt22 = 0.0;
                        ReVpt21 = 0.0;
                        ImVpt21 = 0.0;
                    }

                    sumx += dDen_Grid[0][0][Nc] * ReVpt11;
                    sumx += dDen_Grid[1][0][Nc] * ReVpt22;
                    sumx += 2.0 * dDen_Grid[2][0][Nc] * ReVpt21;
                    sumx += -2.0 * dDen_Grid[3][0][Nc] * ImVpt21;

                    sumy += dDen_Grid[0][1][Nc] * ReVpt11;
                    sumy += dDen_Grid[1][1][Nc] * ReVpt22;
                    sumy += 2.0 * dDen_Grid[2][1][Nc] * ReVpt21;
                    sumy += -2.0 * dDen_Grid[3][1][Nc] * ImVpt21;

                    sumz += dDen_Grid[0][2][Nc] * ReVpt11;
                    sumz += dDen_Grid[1][2][Nc] * ReVpt22;
                    sumz += 2.0 * dDen_Grid[2][2][Nc] * ReVpt21;
                    sumz += -2.0 * dDen_Grid[3][2][Nc] * ImVpt21;
                }

                sumx = 2.0 * sumx;
                sumy = 2.0 * sumy;
                sumz = 2.0 * sumz;
            }

            Gxyz[Gc_AN][17] += sumx * GridVol;
            Gxyz[Gc_AN][18] += sumy * GridVol;
            Gxyz[Gc_AN][19] += sumz * GridVol;

            if (2 <= level_stdout) {
                printf("<Force>  force(3) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                    myid, Mc_AN, Gc_AN, sumx * GridVol, sumy * GridVol, sumz * GridVol);
                fflush(stdout);
            }

        } /* Mc_AN */

        /* freeing of arrays */

    } /* #pragma omp parallel */
}
#endif

void Force4(const OpenMXAtomicViews *atomic)
{
    /****************************************************
                        #4 of Force

                        n * dVNA/dx
    ****************************************************/

    int Mc_AN, Gc_AN, Cwan, Hwan, NO0, NO1;
    int i, j, k, Nc, Nh, GNc, GRc, MNc;
    int h_AN, Gh_AN, Mh_AN, Rnh, spin, Nog;
    double sum, tmp0, r, dx, dy, dz;
    double dvx, dvy, dvz;
    double sumx, sumy, sumz;
    double x, y, z, den;
    double Cxyz[4];

    /**********************************************************
                main loop for calculation of force #4
    **********************************************************/

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

        Gc_AN = M2G[Mc_AN];
        Cwan = WhatSpecies[Gc_AN];
        NO0 = atomic->species.contracted_orbitals[Cwan];

        /***********************************
                     summation
        ***********************************/

        sumx = 0.0;
        sumy = 0.0;
        sumz = 0.0;

        for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {

            GNc = GridListAtom[Mc_AN][Nc];
            GRc = CellListAtom[Mc_AN][Nc];
            MNc = MGridListAtom[Mc_AN][Nc];

            Get_Grid_XYZ(GNc, Cxyz);
            x = Cxyz[1] + atv[GRc][1];
            y = Cxyz[2] + atv[GRc][2];
            z = Cxyz[3] + atv[GRc][3];
            dx = Gxyz[Gc_AN][1] - x;
            dy = Gxyz[Gc_AN][2] - y;
            dz = Gxyz[Gc_AN][3] - z;
            r = sqrt(dx * dx + dy * dy + dz * dz);

            /* for empty atoms or finite elemens basis */
            if (r < 1.0e-10)
                r = 1.0e-10;

            if (1.0e-14 < r) {
                tmp0 = Dr_VNAF(atomic, Cwan, r);
                dvx = tmp0 * dx / r;
                dvy = tmp0 * dy / r;
                dvz = tmp0 * dz / r;
            } else {
                dvx = 0.0;
                dvy = 0.0;
                dvz = 0.0;
            }

            den = Density_Grid[0][MNc] + Density_Grid[1][MNc];
            sumx += den * dvx;
            sumy += den * dvy;
            sumz += den * dvz;
        }

        Gxyz[Gc_AN][17] += sumx * GridVol;
        Gxyz[Gc_AN][18] += sumy * GridVol;
        Gxyz[Gc_AN][19] += sumz * GridVol;

        /*
        if (2<=level_stdout){
          printf("<Force>  force(4) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                  myid,Mc_AN,Gc_AN,sumx*GridVol,sumy*GridVol,sumz*GridVol);fflush(stdout);
        }
        */
    }
}

void Force_HNL(const OpenMXAtomicViews *atomic, double***** CDM0, double***** iDM0, const OpenMXElectronicViews *electronic, const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *scratch)
{
    ForceHNLGpuContext *fhnl_context=NULL;
    OpenMXProjectorForceView projectors;
    OpenMX_ForcePrepareProjectors(scratch,atomic,SpinP_switch,SO_switch,&projectors);

  double ******CntDS_NL=electronic->CntDS_NL;
  double ******DS_NL=electronic->DS_NL;

    /****************************************************
                    Force arising from HNL
    ****************************************************/

    int Mc_AN, Gc_AN, Cwan, i, j, h_AN, q_AN, Mq_AN, start_q_AN;
    int jan, kl, km, kl1, Qwan, Gq_AN, Gh_AN, Mh_AN, Hwan, ian;
    int l1, l2, l3, l, LL, Mul1, tno0, ncp, so;
    int tno1, tno2, size1, size2, n, kk, num, po, po1, po2;
    int numprocs, myid, tag = 999, ID, IDS, IDR;
    int **S_array, **R_array;
    int S_comm_flag, R_comm_flag;
    int SA_num, q, Sc_AN, GSc_AN, smul;
    int Sc_wan, Sh_AN, GSh_AN, Sh_wan;
    int Sh_AN2, fan, jg, j0, jg0, Mj_AN0;
    int Original_Mc_AN, max_ODNloop;

    double rcutA, rcutB, rcut;
    double dEx, dEy, dEz, ene, pref;
    double Stime_atom, Etime_atom;
    dcomplex ***Hx, ***Hy, ***Hz;
    dcomplex ***Hx0, ***Hy0, ***Hz0;
    dcomplex ***Hx1, ***Hy1, ***Hz1;
    int *Snd_DS_NL_Size, *Rcv_DS_NL_Size;
    int* Indicator;
    int fhnl_gpu = 0;
    double* tmp_array;
    double* tmp_array2;

    /* for OpenMP */
    int OMPID, Nthrds, Nthrds0, Nprocs, Nloop, ODNloop;
    int *OneD2h_AN, *OneD2q_AN;
    double* dEx_threads;
    double* dEy_threads;
    double* dEz_threads;
    double stime, etime;
    double stime1, etime1;

    MPI_Status stat;
    MPI_Request request;

    /* MPI */

    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);
  OpenMXProjectorTransfer projector_transfer = OpenMX_TransferBegin(mpi_comm_level1,numprocs,sizeof(double));
  int *send_progress=projector_transfer.buffers.sent;
  int *receive_progress=projector_transfer.buffers.received;

    dtime(&stime);

    /****************************
         allocation of arrays
    *****************************/

    Indicator = OpenMX_Solver_Int(scratch,"Force_HNL:Indicator",numprocs);

    S_array = OpenMX_ForceIntMatrix(scratch,"Force_HNL:S_array",numprocs,3);

    R_array = OpenMX_ForceIntMatrix(scratch,"Force_HNL:R_array",numprocs,3);

    Snd_DS_NL_Size = projector_transfer.buffers.send_sizes;
    Rcv_DS_NL_Size = projector_transfer.buffers.receive_sizes;

    /* initialize the temporal array storing the force contribution */

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = F_M2G[Mc_AN];
        Gxyz[Gc_AN][41] = 0.0;
        Gxyz[Gc_AN][42] = 0.0;
        Gxyz[Gc_AN][43] = 0.0;
    }

    /*************************************************************
                      contraction of DS_NL
       Note: DS_NL is overwritten by CntDS_NL in Cont_Matrix1().
    *************************************************************/

    if (Cnt_switch == 1) {
        for (so = 0; so < (projectors.spin_orbit + 1); so++) {
            Cont_Matrix1(atomic, DS_NL[so][0], CntDS_NL[so][0], local_basis);
            Cont_Matrix1(atomic, DS_NL[so][1], CntDS_NL[so][1], local_basis);
            Cont_Matrix1(atomic, DS_NL[so][2], CntDS_NL[so][2], local_basis);
            Cont_Matrix1(atomic, DS_NL[so][3], CntDS_NL[so][3], local_basis);
        }
    }

    /* batched device path for the scalar-relativistic traces */

    fhnl_gpu = Force_HNL_GpuBegin(atomic, DS_NL,scratch,&fhnl_context);

    /*****************************************}**********************
        THE FIRST CASE:
        In case of I=i or I=j
        for d [ \sum_k <i|k>ek<k|j> ]/dRI
    ****************************************************************/

    /*******************************************************
     *******************************************************
         multiplying overlap integrals WITH COMMUNICATION

         In case of I=i or I=j
         for d [ \sum_k <i|k>ek<k|j> ]/dRI
     *******************************************************
     *******************************************************/

    MPI_Barrier(mpi_comm_level1);
    dtime(&stime);

    Hx0 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hx0",3,List_YOUSO[7],List_YOUSO[7]);

    Hy0 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hy0",3,List_YOUSO[7],List_YOUSO[7]);

    Hz0 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hz0",3,List_YOUSO[7],List_YOUSO[7]);

    Hx1 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hx1",3,List_YOUSO[7],List_YOUSO[7]);

    Hy1 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hy1",3,List_YOUSO[7],List_YOUSO[7]);

    Hz1 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hz1",3,List_YOUSO[7],List_YOUSO[7]);

    for (ID = 0; ID < numprocs; ID++) {
        send_progress[ID] = 0;
        receive_progress[ID] = 0;
    }

    do {

        /***********************************
                set the size of data
        ************************************/

        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            /* find the data size to send the block data */

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS])) {

                size1 = 0;
                n = send_progress[IDS];

                Mc_AN = Snd_MAN[IDS][n];
                Gc_AN = Snd_GAN[IDS][n];
                Cwan = WhatSpecies[Gc_AN];
                tno1 = atomic->species.orbitals[Cwan];

                for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                    Gh_AN = natn[Gc_AN][h_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    tno2 = atomic->species.projector_components[Hwan];
                    size1 += (atomic->species.relativistic[Hwan] + 1) * tno1 * tno2;
                }

                Snd_DS_NL_Size[IDS] = size1;
                MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);
            } else {
                Snd_DS_NL_Size[IDS] = 0;
            }

            /* receiving of the size of the data */

            if (0 < (F_Rcv_Num[IDR] - receive_progress[IDR])) {
                MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
                Rcv_DS_NL_Size[IDR] = size2;
            } else {
                Rcv_DS_NL_Size[IDR] = 0;
            }

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS]))
                MPI_Wait(&request, &stat);

        } /* ID */

        /***********************************
                   data transfer
        ************************************/

        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            /******************************
                  sending of the data
            ******************************/

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS])) {

                size1 = Snd_DS_NL_Size[IDS];

                /* allocation of the array */

                tmp_array = OpenMX_TransferBuffer(&projector_transfer,OPENMX_EXCHANGE_SEND,size1);

                /* multidimentional array to the vector array */

                num = 0;
                n = send_progress[IDS];

                Mc_AN = Snd_MAN[IDS][n];
                Gc_AN = Snd_GAN[IDS][n];
                Cwan = WhatSpecies[Gc_AN];
                tno1 = atomic->species.orbitals[Cwan];

                for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                    Gh_AN = natn[Gc_AN][h_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    tno2 = atomic->species.projector_components[Hwan];

                    for (so = 0; so <= atomic->species.relativistic[Hwan]; so++) {
                        for (i = 0; i < tno1; i++) {
                            for (j = 0; j < tno2; j++) {
                                tmp_array[num] = DS_NL[so][0][Mc_AN][h_AN][i][j];
                                num++;
                            }
                        }
                    }
                }

                MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
            }

            /******************************
              receiving of the block data
            ******************************/

            if (0 < (F_Rcv_Num[IDR] - receive_progress[IDR])) {

                size2 = Rcv_DS_NL_Size[IDR];
                tmp_array2 = OpenMX_TransferBuffer(&projector_transfer,OPENMX_EXCHANGE_RECEIVE,size2);
                MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

                /* store */

                num = 0;
                n = receive_progress[IDR];
                Original_Mc_AN = F_TopMAN[IDR] + n;

                Gc_AN = Rcv_GAN[IDR][n];
                Cwan = WhatSpecies[Gc_AN];
                tno1 = atomic->species.orbitals[Cwan];
                for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                    Gh_AN = natn[Gc_AN][h_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    tno2 = atomic->species.projector_components[Hwan];

                    for (so = 0; so <= atomic->species.relativistic[Hwan]; so++) {
                        for (i = 0; i < tno1; i++) {
                            for (j = 0; j < tno2; j++) {
                                DS_NL[so][0][Matomnum + 1][h_AN][i][j] = tmp_array2[num];
                                num++;
                            }
                        }
                    }
                }

                /* free tmp_array2 */

                if (fhnl_gpu) {
                    Force_HNL_GpuArchiveHalo(fhnl_context,DS_NL, Original_Mc_AN, Gc_AN);
                }

                /*****************************************************************
                                   multiplying overlap integrals
                *****************************************************************/

                if (!fhnl_gpu) {

                for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

                    dtime(&Stime_atom);

                    dEx = 0.0;
                    dEy = 0.0;
                    dEz = 0.0;

                    Gc_AN = M2G[Mc_AN];
                    Cwan = WhatSpecies[Gc_AN];
                    fan = FNAN[Gc_AN];

                    h_AN = 0;
                    Gh_AN = natn[Gc_AN][h_AN];
                    Mh_AN = F_G2M[Gh_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    ian = atomic->species.contracted_orbitals[Hwan];

                    n = receive_progress[IDR];
                    jg = Rcv_GAN[IDR][n];

                    for (j0 = 0; j0 <= fan; j0++) {

                        jg0 = natn[Gc_AN][j0];
                        Mj_AN0 = F_G2M[jg0];

                        po2 = 0;
                        if (Original_Mc_AN == Mj_AN0) {
                            po2 = 1;
                            q_AN = j0;
                        }

                        if (po2 == 1) {

                            Gq_AN = natn[Gc_AN][q_AN];
                            Mq_AN = F_G2M[Gq_AN];
                            Qwan = WhatSpecies[Gq_AN];
                            jan = atomic->species.contracted_orbitals[Qwan];
                            kl = RMI1[Mc_AN][h_AN][q_AN];

                            dHNL(atomic, &projectors, 0, Mc_AN, h_AN, q_AN, DS_NL, Hx0, Hy0, Hz0, electronic);

                            /* contribution of force = Trace(CDM0*dH) */
                            /* spin non-polarization */

                            if (projectors.spin == 0) {

                                if (q_AN == h_AN)
                                    pref = 2.0;
                                else
                                    pref = 4.0;

                                OpenMX_ForceSpinTrace(projectors.spin,0,pref,
                                    ian,jan,CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                    List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                            }

                            /* collinear spin polarized or non-colliear without SO and LDA+U */

                            else if (projectors.spin == 1 || (projectors.spin == 3 && projectors.spin_orbit == 0 && Hub_U_switch == 0 && Constraint_NCS_switch == 0 && Zeeman_NCS_switch == 0 && Zeeman_NCO_switch == 0)) {

                                if (q_AN == h_AN)
                                    pref = 1.0;
                                else
                                    pref = 2.0;

                                OpenMX_ForceSpinTrace(projectors.spin,0,pref,
                                    atomic->species.contracted_orbitals[Hwan],atomic->species.contracted_orbitals[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                    List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                            }

                            /* spin non-collinear with spin-orbit coupling or with LDA+U */

                            else if (projectors.spin == 3 && (projectors.spin_orbit == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)) {

                                if (q_AN == h_AN) {

                                    OpenMX_ForceSpinTrace(projectors.spin,1,1.0,
                                        atomic->species.contracted_orbitals[Hwan],atomic->species.contracted_orbitals[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                        List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                                }

                                else {

                                    OpenMX_ForceSpinTrace(projectors.spin,1,1.0,
                                        atomic->species.contracted_orbitals[Hwan],atomic->species.contracted_orbitals[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                        List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz); /* i */

                                    dHNL(atomic, &projectors, 0, Mc_AN, q_AN, h_AN, DS_NL, Hx1, Hy1, Hz1, electronic);
                                    kl1 = RMI1[Mc_AN][q_AN][h_AN];

                                    OpenMX_ForceSpinTrace(projectors.spin,1,1.0,
                                        atomic->species.contracted_orbitals[Qwan],atomic->species.contracted_orbitals[Hwan],CDM0,iDM0,Mq_AN,kl1,Hx1,Hy1,Hz1,
                                        List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz); /* i */
                                }
                            }

                        } /* if (po2==1) */
                    } /* j0 */

                    /* force from #4B */

                    Gxyz[Gc_AN][41] += dEx;
                    Gxyz[Gc_AN][42] += dEy;
                    Gxyz[Gc_AN][43] += dEz;

                    /* timing */
                    dtime(&Etime_atom);
                    time_per_atom[Gc_AN] += Etime_atom - Stime_atom;

                } /* Mc_AN */

                } /* if (!fhnl_gpu) */

                /********************************************
                  increment of receive_progress[IDR]
                ********************************************/

                receive_progress[IDR]++;

            } /* if ( 0<(F_Snd_Num[IDS]-send_progress[IDS]) ) */

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS])) {

                MPI_Wait(&request, &stat);
                 /* freeing of array */

                /********************************************
                     increment of send_progress[IDS]
                ********************************************/

                send_progress[IDS]++;
            }

        } /* ID */

        /*****************************************************
          check whether all the communications have finished
        *****************************************************/

        po = 0;
        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS]))
                po += F_Snd_Num[IDS] - send_progress[IDS];
            if (0 < (F_Rcv_Num[IDR] - receive_progress[IDR]))
                po += F_Rcv_Num[IDR] - receive_progress[IDR];
        }

    } while (po != 0);

    dtime(&etime);
    if (myid == 0 && measure_time) {
        printf("Time for part1 of force_NL=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];

        if (2 <= level_stdout) {
            printf("<Force>  force(HNL1) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                myid, Mc_AN, Gc_AN, Gxyz[Gc_AN][41], Gxyz[Gc_AN][42], Gxyz[Gc_AN][43]);
            fflush(stdout);
        }
    }

    /*******************************************************
     *******************************************************
       THE FIRST CASE:
       multiplying overlap integrals WITHOUT COMMUNICATION

       In case of I=i or I=j
       for d [ \sum_k <i|k>ek<k|j> ]/dRI
     *******************************************************
     *******************************************************/

    dtime(&stime);

#pragma omp parallel shared(time_per_atom,Gxyz,CDM0,projectors,Hub_U_switch,F_U_flag,Constraint_NCS_switch,Zeeman_NCS_switch,Zeeman_NCO_switch,DS_NL,RMI1,FNAN,WhatSpecies,F_G2M,natn,M2G,Matomnum,List_YOUSO,F_NL_flag,atomic) private(Hx0, Hy0, Hz0, Hx1, Hy1, Hz1, OMPID, Nthrds, Nprocs, Mc_AN, Stime_atom, Etime_atom, dEx, dEy, dEz, Gc_AN, h_AN, Gh_AN, Mh_AN, Hwan, ian, q_AN, Gq_AN, Mq_AN, Qwan, jan, kl, kl1, i, j, kk, pref)
    {

        /* allocation of array */

        Hx0 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hx0",3,List_YOUSO[7],List_YOUSO[7]);

        Hy0 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hy0",3,List_YOUSO[7],List_YOUSO[7]);

        Hz0 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hz0",3,List_YOUSO[7],List_YOUSO[7]);

        Hx1 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hx1",3,List_YOUSO[7],List_YOUSO[7]);

        Hy1 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hy1",3,List_YOUSO[7],List_YOUSO[7]);

        Hz1 = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hz1",3,List_YOUSO[7],List_YOUSO[7]);

        /* get info. on OpenMP */

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();
        Nprocs = omp_get_num_procs();

        for (Mc_AN = (OMPID * Matomnum / Nthrds + 1); Mc_AN < ((OMPID + 1) * Matomnum / Nthrds + 1); Mc_AN++) {

            dtime(&Stime_atom);

            dEx = 0.0;
            dEy = 0.0;
            dEz = 0.0;

            Gc_AN = M2G[Mc_AN];
            h_AN = 0;
            Gh_AN = natn[Gc_AN][h_AN];
            Mh_AN = F_G2M[Gh_AN];
            Hwan = WhatSpecies[Gh_AN];
            ian = atomic->species.contracted_orbitals[Hwan];

            for (q_AN = 0; q_AN <= FNAN[Gc_AN]; q_AN++) {

                Gq_AN = natn[Gc_AN][q_AN];
                Mq_AN = F_G2M[Gq_AN];

                if (fhnl_gpu && q_AN != 0)
                    continue;

                if (Mq_AN <= Matomnum) {

                    Qwan = WhatSpecies[Gq_AN];
                    jan = atomic->species.contracted_orbitals[Qwan];
                    kl = RMI1[Mc_AN][h_AN][q_AN];

                    dHNL(atomic, &projectors, 0, Mc_AN, h_AN, q_AN, DS_NL, Hx0, Hy0, Hz0, electronic);

                    if (projectors.spin == 0) {

                        if (q_AN == h_AN)
                            pref = 2.0;
                        else
                            pref = 4.0;

                        OpenMX_ForceSpinTrace(projectors.spin,0,pref,
                            ian,jan,CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                            List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                    }

                    /* collinear spin polarized or non-colliear without SO and LDA+U */

                    else if (projectors.spin == 1 || (projectors.spin == 3 && projectors.spin_orbit == 0 && Hub_U_switch == 0 && Constraint_NCS_switch == 0 && Zeeman_NCS_switch == 0 && Zeeman_NCO_switch == 0)) {

                        if (q_AN == h_AN)
                            pref = 1.0;
                        else
                            pref = 2.0;

                        OpenMX_ForceSpinTrace(projectors.spin,0,pref,
                            ian,jan,CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                            List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                    }

                    /* spin non-collinear with spin-orbit coupling or with LDA+U */

                    else if (projectors.spin == 3 && (projectors.spin_orbit == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)) {

                        if (q_AN == h_AN) {

                            OpenMX_ForceSpinTrace(projectors.spin,1,1.0,
                                atomic->species.contracted_orbitals[Hwan],atomic->species.contracted_orbitals[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                        }

                        else {

                            OpenMX_ForceSpinTrace(projectors.spin,1,1.0,
                                atomic->species.contracted_orbitals[Hwan],atomic->species.contracted_orbitals[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz); /* i */

                            dHNL(atomic, &projectors, 0, Mc_AN, q_AN, h_AN, DS_NL, Hx1, Hy1, Hz1, electronic);

                            kl1 = RMI1[Mc_AN][q_AN][h_AN];
                            OpenMX_ForceSpinTrace(projectors.spin,1,1.0,
                                atomic->species.contracted_orbitals[Qwan],atomic->species.contracted_orbitals[Hwan],CDM0,iDM0,Mq_AN,kl1,Hx1,Hy1,Hz1,
                                List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz); /* i */
                        }
                    }
                }
            }

            /* force from #4B */

            if (F_NL_flag == 1) {
                Gxyz[Gc_AN][41] += dEx;
                Gxyz[Gc_AN][42] += dEy;
                Gxyz[Gc_AN][43] += dEz;
            }

            /* timing */
            dtime(&Etime_atom);
            time_per_atom[Gc_AN] += Etime_atom - Stime_atom;

        } /* Mc_AN */

        /* freeing of array */

    } /* #pragma omp parallel */

    if (fhnl_gpu) {
        Force_HNL_GpuCase1Run(fhnl_context,CDM0, electronic);
    }

    dtime(&etime);
    if (myid == 0 && measure_time) {
        printf("Time for part2 of force_NL=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];

        if (2 <= level_stdout) {
            printf("<Force>  force(HNL2) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                myid, Mc_AN, Gc_AN, Gxyz[Gc_AN][41], Gxyz[Gc_AN][42], Gxyz[Gc_AN][43]);
            fflush(stdout);
        }
    }

    /*************************************************************
       THE SECOND CASE:
       In case of I=k with I!=i and I!=j
       d [ \sum_k <i|k>ek<k|j> ]/dRI
    *************************************************************/

    /************************************************************
       MPI communication of DS_NL whose basis part is not located
       on own site but projector part is located on own site.
    ************************************************************/

    MPI_Barrier(mpi_comm_level1);
    dtime(&stime);

    for (ID = 0; ID < numprocs; ID++)
        Indicator[ID] = 0;

    max_ODNloop = 1;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];
        i = (FNAN[Gc_AN] + 1) * (FNAN[Gc_AN] + 2);
        if (max_ODNloop < i) {
            max_ODNloop = i;
        }
    }

    OneD2h_AN = OpenMX_Solver_Int(scratch,"Force_HNL:OneD2h_AN",max_ODNloop);
    OneD2q_AN = OpenMX_Solver_Int(scratch,"Force_HNL:OneD2q_AN",max_ODNloop);

    for (Mc_AN = 1; Mc_AN <= Max_Matomnum; Mc_AN++) {

        if (Mc_AN <= Matomnum)
            Gc_AN = M2G[Mc_AN];
        else
            Gc_AN = 0;

        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            i = Indicator[IDS];
            po = 0;

            Gh_AN = Pro_Snd_GAtom[IDS][i];

            if (Gh_AN != 0) {

                /* find the range with the same global atomic number */

                do {

                    i++;
                    if (Gh_AN != Pro_Snd_GAtom[IDS][i])
                        po = 1;
                } while (po == 0);

                i--;
                SA_num = i - Indicator[IDS] + 1;

                /* find the data size to send the block data */

                size1 = 0;
                for (q = Indicator[IDS]; q <= (Indicator[IDS] + SA_num - 1); q++) {

                    Sc_AN = Pro_Snd_MAtom[IDS][q];
                    GSc_AN = F_M2G[Sc_AN];
                    Sc_wan = WhatSpecies[GSc_AN];
                    tno1 = atomic->species.contracted_orbitals[Sc_wan];

                    Sh_AN = Pro_Snd_LAtom[IDS][q];
                    GSh_AN = natn[GSc_AN][Sh_AN];
                    Sh_wan = WhatSpecies[GSh_AN];
                    tno2 = atomic->species.projector_components[Sh_wan];
                    smul = (atomic->species.relativistic[Sh_wan] + 1);

                    size1 += smul * 4 * tno1 * tno2;
                    size1 += 3;
                }

            } /* if (Gh_AN!=0) */

            else {
                SA_num = 0;
                size1 = 0;
            }

            S_array[IDS][0] = Gh_AN;
            S_array[IDS][1] = SA_num;
            S_array[IDS][2] = size1;

            if (ID != 0) {
                MPI_Isend(&S_array[IDS][0], 3, MPI_INT, IDS, tag, mpi_comm_level1, &request);
                MPI_Recv(&R_array[IDR][0], 3, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
                MPI_Wait(&request, &stat);
            } else {
                R_array[myid][0] = S_array[myid][0];
                R_array[myid][1] = S_array[myid][1];
                R_array[myid][2] = S_array[myid][2];
            }

            if (R_array[IDR][0] == Gc_AN)
                R_comm_flag = 1;
            else
                R_comm_flag = 0;

            if (ID != 0) {
                MPI_Isend(&R_comm_flag, 1, MPI_INT, IDR, tag, mpi_comm_level1, &request);
                MPI_Recv(&S_comm_flag, 1, MPI_INT, IDS, tag, mpi_comm_level1, &stat);
                MPI_Wait(&request, &stat);
            } else {
                S_comm_flag = R_comm_flag;
            }

            /*****************************************
                          send the data
            *****************************************/

            /* if (S_comm_flag==1) then, send data to IDS */

            if (S_comm_flag == 1) {

                /* allocate tmp_array */

                tmp_array = OpenMX_TransferBuffer(&projector_transfer,OPENMX_EXCHANGE_SEND,size1);

                /* multidimentional array to vector array */

                num = 0;

                for (q = Indicator[IDS]; q <= (Indicator[IDS] + SA_num - 1); q++) {

                    Sc_AN = Pro_Snd_MAtom[IDS][q];
                    GSc_AN = F_M2G[Sc_AN];
                    Sc_wan = WhatSpecies[GSc_AN];
                    tno1 = atomic->species.contracted_orbitals[Sc_wan];

                    Sh_AN = Pro_Snd_LAtom[IDS][q];
                    GSh_AN = natn[GSc_AN][Sh_AN];
                    Sh_wan = WhatSpecies[GSh_AN];
                    tno2 = atomic->species.projector_components[Sh_wan];
                    Sh_AN2 = Pro_Snd_LAtom2[IDS][q];

                    tmp_array[num] = (double)Sc_AN;
                    num++;
                    tmp_array[num] = (double)Sh_AN;
                    num++;
                    tmp_array[num] = (double)Sh_AN2;
                    num++;

                    for (so = 0; so <= atomic->species.relativistic[Sh_wan]; so++) {
                        for (kk = 0; kk <= 3; kk++) {
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    tmp_array[num] = DS_NL[so][kk][Sc_AN][Sh_AN][i][j];
                                    num++;
                                }
                            }
                        }
                    }
                }

                if (ID != 0) {
                    MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
                }

                /* update Indicator[IDS] */

                Indicator[IDS] += SA_num;

            } /* if (S_comm_flag==1) */

            /*****************************************
                         receive the data
            *****************************************/

            /* if (R_comm_flag==1) then, receive the data from IDR */

            if (R_comm_flag == 1) {

                size2 = R_array[IDR][2];
                tmp_array2 = OpenMX_TransferBuffer(&projector_transfer,OPENMX_EXCHANGE_RECEIVE,size2);

                if (ID != 0) {
                    MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);
                } else {
                    for (i = 0; i < size2; i++)
                        tmp_array2[i] = tmp_array[i];
                }

                /* store */

                num = 0;

                for (n = 0; n < R_array[IDR][1]; n++) {

                    Sc_AN = (int)tmp_array2[num];
                    num++;
                    Sh_AN = (int)tmp_array2[num];
                    num++;
                    Sh_AN2 = (int)tmp_array2[num];
                    num++;

                    GSc_AN = natn[Gc_AN][Sh_AN2];
                    Sc_wan = WhatSpecies[GSc_AN];
                    tno1 = atomic->species.contracted_orbitals[Sc_wan];

                    GSh_AN = natn[GSc_AN][Sh_AN];
                    Sh_wan = WhatSpecies[GSh_AN];
                    tno2 = atomic->species.projector_components[Sh_wan];

                    for (so = 0; so <= atomic->species.relativistic[Sh_wan]; so++) {
                        for (kk = 0; kk <= 3; kk++) {
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    DS_NL[so][kk][Matomnum + 1][Sh_AN2][i][j] = tmp_array2[num];
                                    num++;
                                }
                            }
                        }
                    }
                }

                /* free tmp_array2 */

            } /* if (R_comm_flag==1) */

            if (S_comm_flag == 1) {
                if (ID != 0)
                    MPI_Wait(&request, &stat);
                 /* freeing of array */
            }

        } /* ID */

        if (Mc_AN <= Matomnum) {

            if (fhnl_gpu) {
                Force_HNL_GpuArchiveCase2(fhnl_context,DS_NL, Mc_AN, Gc_AN);
            }

            if (!fhnl_gpu) {

#if OPENMX_GPU_HIP
            /* Size the reduction arrays for any team the following parallel
               region may create.  Sampling a separate team's size is racy
               and OpenMP does not require two regions to use equal teams. */
            Nthrds0 = omp_get_max_threads();
            if (Nthrds0 < 1) Nthrds0 = 1;
#else
            /* Size per-thread buffers for any subsequent dynamic team. */
            Nthrds0 = omp_get_max_threads();
#endif

            /* allocation of arrays */
            dEx_threads = OpenMX_Solver_Real(scratch,"Force_HNL:dEx_threads",Nthrds0);
            dEy_threads = OpenMX_Solver_Real(scratch,"Force_HNL:dEy_threads",Nthrds0);
            dEz_threads = OpenMX_Solver_Real(scratch,"Force_HNL:dEz_threads",Nthrds0);

            for (Nloop = 0; Nloop < Nthrds0; Nloop++) {
                dEx_threads[Nloop] = 0.0;
                dEy_threads[Nloop] = 0.0;
                dEz_threads[Nloop] = 0.0;
            }

            /* one-dimensionalize the h_AN and q_AN loops */

            OneD2h_AN = OpenMX_Solver_Int(scratch,"Force_HNL:OneD2h_AN",(FNAN[Gc_AN] + 1) * (FNAN[Gc_AN] + 2));
            OneD2q_AN = OpenMX_Solver_Int(scratch,"Force_HNL:OneD2q_AN",(FNAN[Gc_AN] + 1) * (FNAN[Gc_AN] + 2));

            ODNloop = 0;
            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                if (projectors.spin == 3 && (projectors.spin_orbit == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)
                    || (Solver == 5 || Solver == 8 || Solver == 11))
                    start_q_AN = 0;
                else
                    start_q_AN = h_AN;

                for (q_AN = start_q_AN; q_AN <= FNAN[Gc_AN]; q_AN++) {

                    kl = RMI1[Mc_AN][h_AN][q_AN];

                    if (0 <= kl) {
                        OneD2h_AN[ODNloop] = h_AN;
                        OneD2q_AN[ODNloop] = q_AN;
                        ODNloop++;
                    }
                }
            }

#if OPENMX_GPU_HIP
            // comment out April 28th, 2023 H. Kawai
#if !defined(__NVCOMPILER) || NVHPC_VERSION >= 250000
            #pragma omp parallel shared(ODNloop,OneD2h_AN,OneD2q_AN,Mc_AN,Gc_AN,dEx_threads,dEy_threads,dEz_threads,CDM0,projectors,Hub_U_switch,Constraint_NCS_switch,Zeeman_NCS_switch,Zeeman_NCO_switch,DS_NL,RMI1,WhatSpecies,F_G2M,natn,FNAN,List_YOUSO,Solver,F_NL_flag,F_U_flag,atomic) private(OMPID,Nthrds,Nprocs,Hx,Hy,Hz,i,j,h_AN,Gh_AN,Mh_AN,Hwan,ian,q_AN,Gq_AN,Mq_AN,Qwan,jan,kl,km,Nloop,pref)
#endif
#else
            /* The refactored projector path uses invocation-owned, per-thread
               scratch. Older compilers retain their default workaround unless
               the site build explicitly validates this host-only region. */
#if NVHPC_VERSION >= 250000 || defined(OPENMX_FORCE_HNL_HOST_OPENMP)
            #pragma omp parallel shared(ODNloop,OneD2h_AN,OneD2q_AN,Mc_AN,Gc_AN,dEx_threads,dEy_threads,dEz_threads,CDM0,projectors,Hub_U_switch,Constraint_NCS_switch,Zeeman_NCS_switch,Zeeman_NCO_switch,DS_NL,RMI1,WhatSpecies,F_G2M,natn,FNAN,List_YOUSO,Solver,F_NL_flag,F_U_flag,atomic) private(OMPID,Nthrds,Nprocs,Hx,Hy,Hz,i,j,h_AN,Gh_AN,Mh_AN,Hwan,ian,q_AN,Gq_AN,Mq_AN,Qwan,jan,kl,km,Nloop,pref)
#endif
#endif
            {

                /* allocation of arrays */

                Hx = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hx",3,List_YOUSO[7],List_YOUSO[7]);

                Hy = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hy",3,List_YOUSO[7],List_YOUSO[7]);

                Hz = OpenMX_ForceComplexVolume(scratch,"Force_HNL:Hz",3,List_YOUSO[7],List_YOUSO[7]);

                /* get info. on OpenMP */

                OMPID = omp_get_thread_num();
                Nthrds = omp_get_num_threads();
                Nprocs = omp_get_num_procs();

                for (Nloop = OMPID * ODNloop / Nthrds; Nloop < (OMPID + 1) * ODNloop / Nthrds; Nloop++) {

                    /* get h_AN and q_AN */

                    h_AN = OneD2h_AN[Nloop];
                    q_AN = OneD2q_AN[Nloop];

                    /* set informations on h_AN */

                    Gh_AN = natn[Gc_AN][h_AN];
                    Mh_AN = F_G2M[Gh_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    ian = atomic->species.contracted_orbitals[Hwan];

                    /* set informations on q_AN */

                    Gq_AN = natn[Gc_AN][q_AN];
                    Mq_AN = F_G2M[Gq_AN];
                    Qwan = WhatSpecies[Gq_AN];
                    jan = atomic->species.contracted_orbitals[Qwan];
                    kl = RMI1[Mc_AN][h_AN][q_AN];
                    km = RMI1[Mc_AN][q_AN][h_AN];

                    if (0 <= kl) {

                        dHNL(atomic, &projectors, 1, Mc_AN, h_AN, q_AN, DS_NL, Hx, Hy, Hz, electronic);

                        /* contribution of force = Trace(CDM0*dH) */

                        /* spin non-polarization */

                        if (projectors.spin == 0) {

                            if (Solver == 5 || Solver == 8 || Solver == 11) {
                                pref = 2.0;
                            } else {
                                if (q_AN == h_AN)
                                    pref = 2.0;
                                else
                                    pref = 4.0;
                            }

                            OpenMX_ForceSpinTrace(projectors.spin,0,pref,
                                ian,jan,CDM0,iDM0,Mh_AN,kl,Hx,Hy,Hz,
                                List_YOUSO[7],List_YOUSO[7],&dEx_threads[OMPID],&dEy_threads[OMPID],&dEz_threads[OMPID]);

                        }

                        /* collinear spin polarized or non-colliear without SO and LDA+U */

                        else if (projectors.spin == 1 || (projectors.spin == 3 && projectors.spin_orbit == 0 && Hub_U_switch == 0 && Constraint_NCS_switch == 0 && Zeeman_NCS_switch == 0 && Zeeman_NCO_switch == 0)) {

                            if (Solver == 5 || Solver == 8 || Solver == 11) {
                                pref = 1.0;
                            } else {
                                if (q_AN == h_AN)
                                    pref = 1.0;
                                else
                                    pref = 2.0;
                            }

                            OpenMX_ForceSpinTrace(projectors.spin,0,pref,
                                ian,jan,CDM0,iDM0,Mh_AN,kl,Hx,Hy,Hz,
                                List_YOUSO[7],List_YOUSO[7],&dEx_threads[OMPID],&dEy_threads[OMPID],&dEz_threads[OMPID]);
                        }

                        /* spin non-collinear with spin-orbit coupling or with LDA+U */

                        else if (projectors.spin == 3 && (projectors.spin_orbit == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)) {

                            pref = 1.0;

                            OpenMX_ForceSpinTrace(projectors.spin,1,1.0,
                                ian,jan,CDM0,iDM0,Mh_AN,kl,Hx,Hy,Hz,
                                List_YOUSO[7],List_YOUSO[7],&dEx_threads[OMPID],&dEy_threads[OMPID],&dEz_threads[OMPID]);
                        }

                    } /* if (0<=kl) */
                } /* Nloop */

                /* freeing of arrays */

            } /* #pragma omp parallel */

            /* sum of dEx_threads */

            dEx = 0.0;
            dEy = 0.0;
            dEz = 0.0;

            if (F_NL_flag == 1) {
                for (Nloop = 0; Nloop < Nthrds0; Nloop++) {
                    dEx += dEx_threads[Nloop];
                    dEy += dEy_threads[Nloop];
                    dEz += dEz_threads[Nloop];
                }

                /* force from #4B */

                Gxyz[Gc_AN][41] += dEx;
                Gxyz[Gc_AN][42] += dEy;
                Gxyz[Gc_AN][43] += dEz;
            }

            if (2 <= level_stdout) {
                printf("<Force>  force(HNL3) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                    myid, Mc_AN, Gc_AN, dEx, dEy, dEz);
                fflush(stdout);
            }

            /* freeing of array */

            } /* if (!fhnl_gpu) */

        } /* if (Mc_AN<=Matomnum) */

    } /* Mc_AN */

    if (fhnl_gpu) {
        Force_HNL_GpuCase2Run(fhnl_context,CDM0, electronic);
        Force_HNL_GpuEnd(fhnl_context);
        fhnl_gpu = 0;
    }

    dtime(&etime);
    if (myid == 0 && measure_time) {
        printf("Time for part3 of force_NL=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /********************************************************
      adding Gxyz[Gc_AN][41,42,43] to Gxyz[Gc_AN][17,18,19]
    ********************************************************/

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];

        if (2 <= level_stdout) {
            printf("<Force>  force(HNL) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                myid, Mc_AN, Gc_AN, Gxyz[Gc_AN][41], Gxyz[Gc_AN][42], Gxyz[Gc_AN][43]);
            fflush(stdout);
        }

        Gxyz[Gc_AN][17] += Gxyz[Gc_AN][41];
        Gxyz[Gc_AN][18] += Gxyz[Gc_AN][42];
        Gxyz[Gc_AN][19] += Gxyz[Gc_AN][43];
    }

    /***********************************
              freeing of arrays
    ************************************/

  OpenMX_TransferEnd(&projector_transfer);
}

/* ------------------------------------------------------------------ */
#if OPENMX_GPU_HIP
/* Batched device evaluation of the heavy Force4B projector traces.

   The generic (fused) case-1 and case-2 traces are dot products over
   num_projectors of precomputed DS_VNA rows contracted with CDM; only
   they run on the device.  The special pairs (q_AN==0, h_AN==q_AN, ...)
   and the damping corrections stay on the unchanged host path.

   The MPI structure is untouched: the halo blocks received in the
   case-1 communication loop and the per-atom case-2 stagings are
   archived, and one batched kernel per case runs after the loops.

   In the resident path all archives live on the DEVICE only
   (Force_device_alloc); the case-2 archive is allocated after the local and
   halo case-1 archives are freed.  Each atom block is packed into a small
   host staging buffer and uploaded as it becomes available.  Host-resident
   copies of the archives used to add up to several GB per rank, which
   multiplied by the ranks sharing a node exhausted host memory on large
   systems.  A rank whose resident archives do not fit can use the bounded
   paths further below instead: cached-halo rank turns per physical GPU
   (only the received direction-0 rows are kept on the host, with a node
   RAM admission), per-source case-1 streaming and per-centre case-2
   streaming.  All GPU paths run the same two kernels.                 */
#else
/* Batched device evaluation of the heavy Force4B projector traces.

   The generic (fused) case-1 and case-2 traces are dot products over
   num_projectors of precomputed DS_VNA rows contracted with CDM; only
   they run on the device.  The special pairs (q_AN==0, h_AN==q_AN, ...)
   and the damping corrections stay on the unchanged host path.

   The MPI structure is untouched: the halo blocks received in the
   case-1 communication loop and the per-atom case-2 stagings are
   archived, and one batched kernel per case runs after the loops.

   In the resident path all archives live on the DEVICE (Force_device_alloc); the case-2
   archive is allocated after the local/halo case-1 archives are freed.
   Each atom block is packed into a small host staging buffer and uploaded as it
   becomes available.  Host-resident copies of the archives used to add
   up to several GB per rank, which multiplied by the ranks sharing a
   node exhausted host memory on large systems. The optional rank-turn
   fallback below caches only remote direction-0 rows on the host, with
   collective node RAM admission and no duplicate local host archive. */
#endif /* OPENMX_GPU_HIP */
/* ------------------------------------------------------------------ */

#include "openmx_force_gpu_resources.h"

static void Force4B_gpu_abort(const char* message)
{
    openmx_gpu_fatal(message, __FILE__, __LINE__);
}

#if OPENMX_GPU_HIP
/* Use the same physical-device admission as the GPU workers. Long target
   contractions on one shared GPU must finish before another rank enters.
   Release the guard before the capacity path makes any MPI collective. */
static void* Force4B_GpuKernelAdmit(void)
{
    int device = -1;
    if (OpenMXGpuGetDevice(&device) != OPENMX_GPU_SUCCESS)
        Force4B_gpu_abort("Force4B GPU: cannot query the contraction device.");
    void* admission = openmx_mgpu_admit_devices(&device, 1);
    if (!admission)
        Force4B_gpu_abort("Force4B GPU: cannot acquire device admission.");
    return admission;
}

/* per-item metadata of the batched case-1/case-2 kernels */

/* Host staging arenas of the bounded batches are page-locked when HIP can
   provide them, so their many atom-sized copies run at full PCIe speed;
   pageable (zeroed) memory is the fallback.  *pinned selects the free. */

/* AMD policy for the O(N) solvers (DC, Krylov, DC-LNO).  Their Force4B
   batches are many small items (case 2 visits every (h,q) pair) and on
   this consumer GPU, shared by many ranks, the device path measured slower
   than the host trace: CG15c-DC-LNO force#4 went from 2.24 s to 10.71 s
   when its batches were admitted (gpu_tuning_s_l_l2_20260923.txt).  In auto
   mode these solvers keep the earlier admission -- the resident batch only
   when all three archives plus 192 MiB fit the rank's share, no rank turns
   and no streaming -- so no batch moves to the device that did not before.
   OPENMX_FORCE4B_ORDERN_AUTO=1 gives them the general auto policy; explicit
   OPENMX_FORCE4B_CASE1_STREAM/_CASE1_TURNS/_CASE2_STREAM values always
   take effect.  Collective: Solver is the same on every rank. */
static int Force4B_GpuOrderNLegacy(void)
{
    if (Solver != 5 && Solver != 8 && Solver != 11) return 0;
    return !openmx_env_flag_at(OPENMX_ENV_FORCE4B_ORDERN_AUTO, 0);
}

/* AMD policy for a GPU whose FP64 rate is at most 1/8 of its FP32 rate
   (openmx_gpu_fp32_fp64_ratio() >= 8, e.g. RDNA).  Measured on an RX 9060
   XT shared by 16 ranks, the case-1 rank turns and the streamed case 2 ran
   Force4B slower than the host trace (sidia333 cluster: force#4 15.9 s
   against 11.5 s), and so did the resident batch of an O(N) solver once it
   was admitted (CG15c-DC-LNO: force#4 4.9 s against 1.7 s); the resident
   batch of the band runs was faster (sidia333 band, 8 ranks: Force 22.6 s
   to 17.7 s).  Auto mode therefore leaves the turns and streams off on
   such a GPU, and the O(N) solvers on the host trace;
   OPENMX_FORCE4B_WEAK_FP64_AUTO=1 restores the general auto policy, and
   explicit OPENMX_FORCE4B_CASE1_STREAM / _CASE1_TURNS / _CASE2_STREAM
   values always take effect.  Collective (rank 0 decides). */
static int Force4B_GpuWeakFP64(void)
{
    int rank, weak = 0;

    MPI_Comm_rank(mpi_comm_level1, &rank);
    if (rank == 0 && scf_eigen_lib_flag == GPUSOLVER) {
        weak = (8 <= openmx_gpu_fp32_fp64_ratio()) && !openmx_env_flag_at(OPENMX_ENV_FORCE4B_WEAK_FP64_AUTO, 0);
    }
    MPI_Bcast(&weak, 1, MPI_INT, 0, mpi_comm_level1);
    return weak;
}
#else
/* per-item metadata of the batched case-1/case-2 kernels */
#endif /* OPENMX_GPU_HIP */

/* Count the same packed buffers as Case1Run/Case2Run before admitting a
   rank.  Dense neighbour lists can make the CDM batch larger than the
   old fixed 192 MiB transient allowance. */
static void Force4B_GpuWorkspaceSizes(size_t* case1, size_t* case2)
{
    size_t items1 = 0, rows1 = 0, cdm1 = 0, items2 = 0, cdm2 = 0;
    int mc, q, k, h;

    for (mc = 1; mc <= Matomnum; mc++) {
        const int gc = M2G[mc];
        const int ian = Spe_Total_CNO[WhatSpecies[gc]];

        for (q = 1; q <= FNAN[gc]; q++) {
            const int jan = Spe_Total_CNO[WhatSpecies[natn[gc][q]]];
            items1++;
            cdm1 += (size_t)ian * (size_t)jan;
            for (k = 0; k <= FNAN[gc]; k++)
                if (0 <= RMI1[mc][q][k]) rows1++;
        }
        for (h = 1; h <= FNAN[gc]; h++) {
            const int start_q = (Solver == 5 || Solver == 8 || Solver == 11) ? 0 : h;
            const int no_h = Spe_Total_CNO[WhatSpecies[natn[gc][h]]];

            for (q = start_q; q <= FNAN[gc]; q++) {
                if (q == 0 || h == q || RMI1[mc][h][q] < 0) continue;
                items2++;
                cdm2 += (size_t)no_h
                    * (size_t)Spe_Total_CNO[WhatSpecies[natn[gc][q]]];
            }
        }
    }

    *case1 = 0;
    if (items1 != 0) {
        if (rows1 == 0) rows1 = 1;
        if (cdm1 == 0) cdm1 = 1;
        Force_gpu_arena_off(case1, sizeof(Force4BGpuItem) * items1);
        Force_gpu_arena_off(case1, sizeof(size_t) * rows1);
        Force_gpu_arena_off(case1, sizeof(size_t) * rows1);
        Force_gpu_arena_off(case1, sizeof(int) * rows1);
        Force_gpu_arena_off(case1, sizeof(double) * cdm1);
        Force_gpu_arena_off(case1, sizeof(double) * 3U * items1);
    }
    *case2 = 0;
    if (items2 != 0) {
        if (cdm2 == 0) cdm2 = 1;
        Force_gpu_arena_off(case2, sizeof(Force4BGpuItem) * items2);
        Force_gpu_arena_off(case2, sizeof(size_t) * items2);
        Force_gpu_arena_off(case2, sizeof(size_t) * items2);
        Force_gpu_arena_off(case2, sizeof(double) * cdm2);
        Force_gpu_arena_off(case2, sizeof(double) * 3U * items2);
    }
}

#if OPENMX_GPU_HIP
/* Resident admission, decided per rank.  stream_case1: case 1 is deferred
   to a rank turn or to streaming, so its archives are neither counted nor
   allocated; stream_case2: case 2 is forced to stream.  legacy_admission
   (O(N) solvers in auto mode) keeps the earlier summed bound. */
#else
#include "openmx_force_archive_lease.h"

static int Force4B_ArchiveGpuPreferred(int resident)
{
    int device;
    if(resident || openmx_gpu_capacity_test_recovery())return 1;
    {
        const int control=openmx_env_flag_at(OPENMX_ENV_FORCE4B_ARCHIVE_GPU,-1);
        if(0<=control)return control;
    }
    if(!gpu_rank_device_usable())return 1;
    if(cudaGetDevice(&device)!=cudaSuccess)return 1;
    return !openmx_gpu_device_weak_fp64(device);
}
#endif
static int Force4B_GpuBegin(OpenMXSolverInvocation *scratch, Force4BGpuContext **output, Type_DS_VNA***** DS_VNA, int stream_case1, int stream_case2,
#if OPENMX_GPU_HIP
    int legacy_admission,
#endif
    const OpenMXFloatBlockMatrix *projectors)
{
    int Mc_AN, k, node_ranks = 1, node_rank = 0;
    size_t pos = 0, slots = 0, halo_slots = 0, c2pos = 0, maxblk = 0;
    size_t free_bytes = 0, total_bytes = 0;

    int requested=scf_eigen_lib_flag==GPUSOLVER;
    MPI_Allreduce(MPI_IN_PLACE,&requested,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    if (!requested) return 0;
    if (!openmx_env_flag_at(OPENMX_ENV_FORCE4B_GPU, Force_gpu_stage_default())) return 0;
    if (stream_case1 && stream_case2) return 0;

    OpenMXNativeResources *resources;
    Force4BGpuContext *g=(Force4BGpuContext*)ForceGpu_State(scratch,"force4b-archives",sizeof(*g),&resources);
    g->resources=resources;
    Force4B_GpuEnd(g);
    *output=g;
    MPI_Comm *node_comm=ForceGpu_NodeComm(resources);
    g->num_proj = (List_YOUSO[35] + 1) * (List_YOUSO[35] + 1) * List_YOUSO[34];

    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, node_comm);
    ForceGpu_CommAdopt(resources,node_comm);
    MPI_Comm_size(*node_comm, &node_ranks);
    MPI_Comm_rank(*node_comm, &node_rank);
    if (node_ranks < 1) node_ranks = 1;

    /* return every rank's OpenACC freelist (e.g. the Force3 buffers) to CUDA
       before anyone measures the shared free memory */
#if OPENMX_GPU_HIP
    if(gpu_rank_device_usable()) openmx_target_wait();
    if (gpu_rank_device_usable() && hipDeviceSynchronize() == hipSuccess) {
        openmx_target_clear_freelists();
#else
    if(gpu_rank_device_usable()) acc_wait_all();
    if (gpu_rank_device_usable() && cudaDeviceSynchronize() == cudaSuccess) {
        acc_clear_freelists();
#endif
    }
    MPI_Barrier(*node_comm);
    ForceGpu_CommFree(resources,node_comm);

    /* size the flat local table (4 dirs) and the halo/case-2 archives;
       also find the largest one-direction atom block for the staging
       buffer */

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        size_t blk = (size_t)(FNAN[Gc_AN] + 1) * (size_t)Spe_Total_CNO[WhatSpecies[Gc_AN]]
            * (size_t)g->num_proj;
        size_t c2blk = 0;

        slots += (size_t)(FNAN[Gc_AN] + 1);
        pos += blk;
        if (maxblk < blk) maxblk = blk;
        for (k = 0; k <= FNAN[Gc_AN]; k++) {
            c2blk += (size_t)Spe_Total_CNO[WhatSpecies[natn[Gc_AN][k]]] * (size_t)g->num_proj;
        }
        c2pos += c2blk;
        if (maxblk < c2blk) maxblk = c2blk;
    }
    g->flat_stride = pos;
    g->c2_stride = c2pos;

    for (Mc_AN = Matomnum + 1; Mc_AN <= Matomnum + MatomnumF; Mc_AN++) {
        int Gc_AN = F_M2G[Mc_AN];
        size_t blk = (size_t)(FNAN[Gc_AN] + 1) * (size_t)Spe_Total_CNO[WhatSpecies[Gc_AN]]
            * (size_t)g->num_proj;

        halo_slots += (size_t)(FNAN[Gc_AN] + 1);
        g->halo_count += blk;
        if (maxblk < blk) maxblk = blk;
    }

    /* feasibility against the device memory shared by the node ranks */

    int resident=!openmx_gpu_capacity_test_recovery() && gpu_rank_device_usable() && OpenMX_GpuMemGetInfo(&free_bytes,&total_bytes)==OPENMX_GPU_SUCCESS;
    {
        const size_t reserve = Force_gpu_node_reserve(node_ranks);
        /* WorkspaceSizes counts both complete aligned device workspaces.
           Keep a 64 MiB minimum for small batches and the separate node
           reserve; the former 192 MiB floor rejected fitting ranks. */
        const size_t transients = (size_t)64 * 1024 * 1024;
        size_t work1, work2, case1_bytes, case2_bytes, need;

        Force4B_GpuWorkspaceSizes(&work1, &work2);
        if (work1 < transients) work1 = transients;
        if (work2 < transients) work2 = transients;
        case1_bytes = ((g->flat_stride == 0 ? 4 : 4U * g->flat_stride)
            + (g->halo_count == 0 ? 1 : g->halo_count)) * sizeof(float) + work1;
        case2_bytes = (g->c2_stride == 0 ? 4 : 4U * g->c2_stride) * sizeof(float) + work2;
        /* Case 2 starts only after this rank has released both case-1
           archives.  Reserve the larger lifetime, not their sum. */
        if (stream_case1) case1_bytes = 0;
        need = (!stream_case2 && case1_bytes < case2_bytes ? case2_bytes : case1_bytes);
#if OPENMX_GPU_HIP
        if (legacy_admission) {
            /* never admit a rank the earlier summed bound rejected */
            const size_t legacy = (4U * g->flat_stride + g->halo_count + 4U * g->c2_stride)
                * sizeof(float) + (size_t)192 * 1024 * 1024;

            if (need < legacy) need = legacy;
        }

        /* Host SIMD policy (every rank reaches this point; f4b_host_only is
           uniform): need = the case lifetime above, budget = the per-rank
           share of the free memory above the node reserve that the residency
           test uses. A host vote keeps the fused CPU traces on every rank (no
           archives, no recovery packets). The capacity test forces the archive
           recovery: it does not vote. */
#else
        /* Host SIMD policy (every rank reaches this point): need = the case
           lifetime above, budget = the per-rank share of the free memory above
           the node reserve that the residency test uses. A host vote keeps the
           fused CPU traces on every rank (no archives, no recovery packets).
           The capacity test forces the archive recovery: it does not vote. */
#endif
        {
            const size_t budget = resident && free_bytes > reserve ? (free_bytes - reserve) / (size_t)node_ranks : 0;
            if (OpenMX_HostSimdStageOnHost("Force4B", openmx_gpu_capacity_test_recovery() ? 0 : need, budget)) return 0;
        }

        resident=resident && free_bytes>reserve && (free_bytes-reserve)/(size_t)node_ranks>need;
#if !OPENMX_GPU_HIP
        /* Large archives serialize uploads and displace useful cache data on
           weak-FP64 GPUs. Keep the fused CPU trace when the complete shared
           lifetime does not fit; native-FP64 A100/H100 retain GPU recovery.
           Resolve this collectively before allocating or exchanging archives. */
        int selected=Force4B_ArchiveGpuPreferred(resident),all_selected;
        MPI_Allreduce(&selected,&all_selected,1,MPI_INT,MPI_MIN,mpi_comm_level1);
        if(!all_selected)return 0;
#endif
        size_t archive1=(4U*g->flat_stride+g->halo_count)*sizeof(float),archive2=4U*g->c2_stride*sizeof(float);
        unsigned long long room=openmx_host_mem_available();
        int fit=resident || !room || (archive1>archive2?archive1:archive2)<=room/(2ULL*node_ranks),all_fit;
        MPI_Allreduce(&fit,&all_fit,1,MPI_INT,MPI_MIN,mpi_comm_level1);if(!all_fit)return 0;
    }

    g->mck_base = (int*)ForceGpu_RequiredHost(g->resources,sizeof(int) * (size_t)(Matomnum + 2));
    g->mck_off = (size_t*)ForceGpu_RequiredHost(g->resources,sizeof(size_t) * (slots == 0 ? 1 : slots));
    g->halo_base = (int*)ForceGpu_RequiredHost(g->resources,sizeof(int) * (size_t)(MatomnumF + 2));
    g->halo_off = (size_t*)ForceGpu_RequiredHost(g->resources,sizeof(size_t) * (halo_slots == 0 ? 1 : halo_slots));
    g->c2_off = (size_t*)ForceGpu_RequiredHost(g->resources,sizeof(size_t) * (slots == 0 ? 1 : slots));
    g->stage_len = (maxblk == 0 ? 1 : maxblk);
    g->stage = (float*)ForceGpu_RequiredHost(g->resources,sizeof(float) * g->stage_len);

    pos = 0;
    slots = 0;
    c2pos = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        int no0 = Spe_Total_CNO[WhatSpecies[Gc_AN]];

        g->mck_base[Mc_AN] = (int)slots;
        for (k = 0; k <= FNAN[Gc_AN]; k++) {
            int nok = Spe_Total_CNO[WhatSpecies[natn[Gc_AN][k]]];

            g->mck_off[slots] = pos;
            g->c2_off[slots] = c2pos;
            pos += (size_t)no0 * (size_t)g->num_proj;
            c2pos += (size_t)nok * (size_t)g->num_proj;
            slots++;
        }
    }

    halo_slots = 0;
    pos = 0;
    for (Mc_AN = Matomnum + 1; Mc_AN <= Matomnum + MatomnumF; Mc_AN++) {
        int Gc_AN = F_M2G[Mc_AN];
        int no0 = Spe_Total_CNO[WhatSpecies[Gc_AN]];

        g->halo_base[Mc_AN - Matomnum] = (int)halo_slots;
        for (k = 0; k <= FNAN[Gc_AN]; k++) {
            g->halo_off[halo_slots] = pos;
            pos += (size_t)no0 * (size_t)g->num_proj;
            halo_slots++;
        }
    }

    /* Case-1 device archives.  Case 2 does not receive any rows until
       Force4B_GpuCase1Run has completed, so do not allocate it yet. */

    if(resident && !stream_case1){
        g->flat_dev=(float*)ForceGpu_Arena(g->resources,(g->flat_stride?4U*g->flat_stride:4)*sizeof(float));
        g->halo_dev=(float*)ForceGpu_Arena(g->resources,(g->halo_count?g->halo_count:1)*sizeof(float));
    }
    int allocated=1,all_allocated;
    if(!stream_case1 && (!g->flat_dev || !g->halo_dev)){
        if(g->flat_dev)ForceGpu_ArenaFree(g->resources,g->flat_dev);if(g->halo_dev)ForceGpu_ArenaFree(g->resources,g->halo_dev);g->flat_dev=g->halo_dev=NULL;
        g->flat_host=(float*)ForceGpu_Host(g->resources,1,(g->flat_stride?4U*g->flat_stride:4)*sizeof(float),0);
        g->halo_host=(float*)ForceGpu_Host(g->resources,1,(g->halo_count?g->halo_count:1)*sizeof(float),0);
        allocated=g->flat_host && g->halo_host;
    }
    MPI_Allreduce(&allocated,&all_allocated,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    if(!all_allocated){Force4B_GpuEnd(g);return 0;}

    /* The ordinary projector layout can be uploaded a direction at a time.
       Contracted rows use the compact staging block when their stride differs. */
    if (!stream_case1 && g->flat_stride != 0) {
        const float *local = openmx_force_vna_atom_span(projectors, 1, Matomnum + 1, g->flat_stride);
        for (int direction = 0; direction < 4; ++direction) {
            float *target = g->flat_host ? g->flat_host : g->flat_dev;
            target += (size_t)direction * g->flat_stride;
            if (local) {
                const float *source = local + (size_t)direction * projectors->layout.stride;
                const size_t bytes = g->flat_stride * sizeof(float);
                if (g->flat_host) memcpy(target, source, bytes);
#if OPENMX_GPU_HIP
                else openmx_target_upload(target, source, bytes);
#else
                else Force_upload(target, source, bytes);
#endif
                continue;
            }
            for (int mc = 1; mc <= Matomnum; ++mc) {
                const int gc = M2G[mc], no = Spe_Total_CNO[WhatSpecies[gc]];
                const size_t bytes = ((size_t)FNAN[gc] + 1) * no * g->num_proj * sizeof(float);
                if (bytes == 0) continue;
                const size_t base = g->mck_off[g->mck_base[mc]];
                openmx_force_vna_pack_atom(g->stage, DS_VNA[direction][mc], FNAN[gc], no, g->num_proj);
                if (g->flat_host) memcpy(target + base, g->stage, bytes);
#if OPENMX_GPU_HIP
                else openmx_target_upload(target + base, g->stage, bytes);
#else
                else Force_upload(target + base, g->stage, bytes);
#endif
            }
        }
    }

    g->enabled = 1;
    return 1;
}

/* End the first archive lifetime before claiming the second.  In
   particular, a rank with no case-1 pairs returns early from Case1Run
   and can still own its initial archives here. */
static int Force4B_GpuCase2Begin(Force4BGpuContext *g, int full_batch)
{
    if(!g->enabled)return 0;
    if(g->flat_dev)ForceGpu_ArenaFree(g->resources,g->flat_dev);if(g->halo_dev)ForceGpu_ArenaFree(g->resources,g->halo_dev);g->flat_dev=g->halo_dev=NULL;
    openmx_core_native_free(g->resources,g->flat_host);openmx_core_native_free(g->resources,g->halo_host);g->flat_host=g->halo_host=NULL;
    if(gpu_rank_device_usable())Force_gpu_pool_flush();
#if OPENMX_GPU_HIP
    if(!full_batch)return 0;
#else
    if(!full_batch)return 1;
#endif
    size_t bytes=(g->c2_stride?4U*g->c2_stride:4)*sizeof(float);
    if(!openmx_gpu_capacity_test_recovery() && gpu_rank_device_usable())g->c2_dev=(float*)ForceGpu_Arena(g->resources,bytes);
    if(!g->c2_dev)g->c2_host=(float*)ForceGpu_Host(g->resources,1,bytes,0);
    int allocated=g->c2_dev || g->c2_host,all_allocated;
    MPI_Allreduce(&allocated,&all_allocated,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    if(!all_allocated){Force4B_GpuEnd(g);return 0;}
    return 1;
}

/* Store the received direction-zero blocks in the device/host archive.
   The receive buffer is reused after this synchronous copy. */
static void Force4B_GpuArchiveHalo(Force4BGpuContext *g, const Type_DS_VNA *received,
                                    int wire_orbitals, int Original_Mc_AN, int Gc_AN)
{
    const int no = Spe_Total_CNO[WhatSpecies[Gc_AN]];
    const int halo = Original_Mc_AN - Matomnum;
    if (halo < 1 || MatomnumF < halo || wire_orbitals < no)
        Force4B_gpu_abort("Force4B GPU: invalid packed halo.");
    const size_t base = g->halo_off[g->halo_base[halo]];
    const size_t neighbours = (size_t)FNAN[Gc_AN] + 1;
    const size_t active = (size_t)no * g->num_proj;
    const size_t stride = (size_t)wire_orbitals * g->num_proj;
    const size_t bytes = neighbours * active * sizeof(float);
    if (bytes == 0) return;
    if (g->halo_host) {
        openmx_force_vna_copy_halo(g->halo_host + base, received, neighbours, stride, active);
    } else {
        const float *upload = received;
        if (stride != active) {
            openmx_force_vna_copy_halo(g->stage, received, neighbours, stride, active);
            upload = g->stage;
        }
#if OPENMX_GPU_HIP
        openmx_target_upload(g->halo_dev + base, upload, bytes);
#else
        Force_upload(g->halo_dev + base, upload, bytes);
#endif
    }
}

/* archive the staged 4-direction slot of the case-2 centre atom Mc_AN */
static void Force4B_GpuArchiveCase2(Force4BGpuContext *g, Type_DS_VNA***** DS_VNA, int Mc_AN, int Gc_AN)
{
    size_t base = g->c2_off[g->mck_base[Mc_AN]];
    size_t blk = 0;
    int k, kk;

    for (k = 0; k <= FNAN[Gc_AN]; k++) {
        blk += (size_t)Spe_Total_CNO[WhatSpecies[natn[Gc_AN][k]]] * (size_t)g->num_proj;
    }

    for (kk = 0; kk <= 3; kk++) {

#pragma omp parallel for schedule(dynamic)
        for (k = 0; k <= FNAN[Gc_AN]; k++) {
            int Gk_AN = natn[Gc_AN][k];
            int nok = Spe_Total_CNO[WhatSpecies[Gk_AN]];
            size_t off = g->c2_off[g->mck_base[Mc_AN] + k] - base;
            int i, l;

            for (i = 0; i < nok; i++) {
                const Type_DS_VNA* src = DS_VNA[kk][Matomnum + 1][k][i];
                float* dst = g->stage + off + (size_t)i * (size_t)g->num_proj;

                for (l = 0; l < g->num_proj; l++) dst[l] = (float)src[l];
            }
        }

        if (blk != 0) {
            if(g->c2_host)memcpy(g->c2_host+(size_t)kk*g->c2_stride+base,g->stage,sizeof(float)*blk);
#if OPENMX_GPU_HIP
            else openmx_target_upload(g->c2_dev + (size_t)kk * g->c2_stride + base,
#else
            else Force_upload(g->c2_dev + (size_t)kk * g->c2_stride + base,
#endif
                g->stage, sizeof(float) * blk);
        }
    }
}

/* Shared by the resident and bounded case-1 batches. */
static void Force4B_GpuCase1Kernel_Single(int num_proj, float* flat, float* halo,
    size_t flat_stride, int nitems_c, const Force4BGpuItem* items,
    const size_t* krowA, const size_t* krowB, const int* krow_halo,
    const double* cdm_pref, double* item_f)
{
    const int fp32 = 1 /* Preserve upstream float projector products. */;
#if OPENMX_GPU_HIP
#pragma omp target teams distribute thread_limit(128) firstprivate(fp32) is_device_ptr(flat, halo, items, krowA, krowB, krow_halo, cdm_pref, item_f)
#else
#pragma acc parallel loop gang vector_length(128) \
    firstprivate(fp32) deviceptr(flat, halo, items, krowA, krowB, krow_halo, cdm_pref, item_f)
#endif
    for (int pp = 0; pp < nitems_c; pp++) {
        const int ian = items[pp].ian;
        const int jan = items[pp].jan;
        const int k_off = items[pp].k_off;
        const int k_n = items[pp].k_n;
        const size_t cdm_off = items[pp].cdm_off;
        const int mn = ian * jan;
        double fx = 0.0, fy = 0.0, fz = 0.0;

#if OPENMX_GPU_HIP
#pragma omp parallel for reduction(+:fx,fy,fz)
#else
#pragma acc loop vector reduction(+:fx, fy, fz)
#endif
        for (int idx = 0; idx < mn; idx++) {
            const int m = idx / jan;
            const int n = idx - m * jan;
            const double w = cdm_pref[cdm_off + (size_t)idx];
            double sx = 0.0, sy = 0.0, sz = 0.0;

            for (int kk = 0; kk < k_n; kk++) {
                const size_t abase = krowA[k_off + kk] + (size_t)m * (size_t)num_proj;
                const float* bx = (krow_halo[k_off + kk]
                    ? (halo + krowB[k_off + kk])
                    : (flat + krowB[k_off + kk])) + (size_t)n * (size_t)num_proj;
                const float* a1 = flat + flat_stride + abase;
                const float* a2 = flat + 2U * flat_stride + abase;
                const float* a3 = flat + 3U * flat_stride + abase;
                double tx = 0.0, ty = 0.0, tz = 0.0;

                for (int l = 0; l < num_proj; l++) {
                    tx += (fp32 ? (float)(a1[l] * bx[l]) : (double)a1[l] * (double)bx[l]);
                    ty += (fp32 ? (float)(a2[l] * bx[l]) : (double)a2[l] * (double)bx[l]);
                    tz += (fp32 ? (float)(a3[l] * bx[l]) : (double)a3[l] * (double)bx[l]);
                }
                sx += tx;
                sy += ty;
                sz += tz;
            }

            fx += w * sx;
            fy += w * sy;
            fz += w * sz;
        }

        item_f[3 * (size_t)pp + 0] = fx;
        item_f[3 * (size_t)pp + 1] = fy;
        item_f[3 * (size_t)pp + 2] = fz;
    }
}

static void Force4B_GpuCase2Kernel_Single(int num_proj, float* c2,
    size_t flat_stride, int nitems_c, const Force4BGpuItem* items,
    const size_t* pair_h_off, const size_t* pair_q_off,
    const double* cdm_scale, double* item_f);

typedef struct {
    OpenMXGpuWorkers workers;
    int kind,num_proj;
    size_t stride;
    const void *source[7];
    size_t bytes[7];
    double *output;
    OpenMXGpuReadView views[OPENMX_GPU_WORKERS_MAX][7];
    double *private_output[OPENMX_GPU_WORKERS_MAX];
} Force4B_PairWork;

static int Force4B_PairWorker(void *opaque,int worker,int phase)
{
    Force4B_PairWork *work=(Force4B_PairWork*)opaque;
    const int first=(int)openmx_gpu_worker_cut(work->workers.items,worker,work->workers.count);
    const int last=(int)openmx_gpu_worker_cut(work->workers.items,worker+1,work->workers.count);
    OpenMXGpuReadView *v=work->views[worker];
    if (phase==OPENMX_GPU_WORKER_PREPARE) {
        for (int i=0;i<7;i++) if (!openmx_gpu_read_view(v+i,work->source[i],work->bytes[i])) return 0;
        if (OpenMXGpuMalloc((void**)&work->private_output[worker],3*(size_t)(last-first)*sizeof(double))!=OPENMX_GPU_SUCCESS) {
            (void)OpenMXGpuGetLastError();return 0;
        }
    } else if (phase==OPENMX_GPU_WORKER_EXECUTE) {
        if (work->kind==1)
            Force4B_GpuCase1Kernel_Single(work->num_proj,(float*)v[0].pointer,(float*)v[1].pointer,
                work->stride,last-first,(const Force4BGpuItem*)v[2].pointer+first,
                (const size_t*)v[3].pointer,(const size_t*)v[4].pointer,(const int*)v[5].pointer,
                (const double*)v[6].pointer,work->private_output[worker]);
        else
            Force4B_GpuCase2Kernel_Single(work->num_proj,(float*)v[0].pointer,work->stride,last-first,
                (const Force4BGpuItem*)v[2].pointer+first,(const size_t*)v[3].pointer+first,
                (const size_t*)v[4].pointer+first,(const double*)v[6].pointer,work->private_output[worker]);
    } else if (phase==OPENMX_GPU_WORKER_COMMIT) {
        return openmx_gpu_copy_device(work->output+3*(size_t)first,work->private_output[worker],
                                      3*(size_t)(last-first)*sizeof(double));
    } else if (phase==OPENMX_GPU_WORKER_RELEASE) {
        if (work->private_output[worker]) (void)OpenMXGpuFree(work->private_output[worker]);
        for (int i=0;i<7;i++) openmx_gpu_read_view_release(v+i);
    }
    return 1;
}

/* The same splitter covers resident, streamed and rank-turn batches. All
   inputs are read-only peer views or device copies; each worker contracts
   disjoint items into private outputs. Existing host accumulation keeps its
   original order after every worker completes, including atom collisions. */
static int Force4B_PairDistribute(int kind,int num_proj,float *flat,float *halo,size_t stride,
    int nitems,const Force4BGpuItem *items,const size_t *a,const size_t *b,const int *is_halo,
    const double *cdm,double *output)
{
    Force4B_PairWork work={0};
    openmx_gpu_workers_local(&work.workers,(size_t)nitems);
    if (work.workers.count<2) return 0;
    Force4BGpuItem *host=(Force4BGpuItem*)malloc((size_t)nitems*sizeof(*host));
    size_t *row_b=NULL,rows=kind==2?(size_t)nitems:0,cdm_count=0,halo_count=0;
    int *row_halo=NULL,ok=0;
    if (!host || OpenMXGpuDeviceSynchronize()!=OPENMX_GPU_SUCCESS ||
        OpenMXGpuMemcpy(host,items,(size_t)nitems*sizeof(*host),OPENMX_GPU_COPY_DEVICE_TO_HOST)!=OPENMX_GPU_SUCCESS) goto cleanup;
    for (int i=0;i<nitems;i++) {
        const size_t end=host[i].cdm_off+(size_t)host[i].ian*(size_t)host[i].jan;
        if (end>cdm_count) cdm_count=end;
        if (kind==1) {
            const size_t r=(size_t)host[i].k_off+(size_t)host[i].k_n;
            if (r>rows) rows=r;
        }
    }
    if (kind==1 && rows) {
        row_b=(size_t*)malloc(rows*sizeof(size_t));row_halo=(int*)malloc(rows*sizeof(int));
        if (!row_b || !row_halo || OpenMXGpuMemcpy(row_b,b,rows*sizeof(size_t),OPENMX_GPU_COPY_DEVICE_TO_HOST)!=OPENMX_GPU_SUCCESS ||
            OpenMXGpuMemcpy(row_halo,is_halo,rows*sizeof(int),OPENMX_GPU_COPY_DEVICE_TO_HOST)!=OPENMX_GPU_SUCCESS) goto cleanup;
        for (int i=0;i<nitems;i++) for (int k=0;k<host[i].k_n;k++) {
            const int r=host[i].k_off+k;
            if (row_halo[r]) {
                const size_t end=row_b[r]+(size_t)host[i].jan*(size_t)num_proj;
                if (end>halo_count) halo_count=end;
            }
        }
    }
    work.kind=kind;work.num_proj=num_proj;work.stride=stride;work.output=output;
    work.source[0]=flat;work.bytes[0]=4*stride*sizeof(float);
    work.source[1]=halo;work.bytes[1]=halo_count*sizeof(float);
    work.source[2]=items;work.bytes[2]=(size_t)nitems*sizeof(*items);
    work.source[3]=a;work.bytes[3]=rows*sizeof(size_t);
    work.source[4]=b;work.bytes[4]=rows*sizeof(size_t);
    work.source[5]=is_halo;work.bytes[5]=kind==1?rows*sizeof(int):0;
    work.source[6]=cdm;work.bytes[6]=cdm_count*sizeof(double);
    ok=openmx_gpu_workers_run(&work.workers,Force4B_PairWorker,&work,
                              kind==1?"force-VNA-pairs-1":"force-VNA-pairs-2");
cleanup:
    free(host);free(row_b);free(row_halo);
    return ok;
}

static void Force4B_GpuCase1Kernel(int num_proj, float* flat, float* halo,
    size_t flat_stride, int nitems_c, const Force4BGpuItem* items,
    const size_t* krowA, const size_t* krowB, const int* krow_halo,
    const double* cdm_pref, double* item_f)
{
#if OPENMX_GPU_HIP
    void* admission = Force4B_GpuKernelAdmit();
    Force4B_GpuCase1Kernel_Single(num_proj,flat,halo,flat_stride,nitems_c,items,krowA,krowB,krow_halo,cdm_pref,item_f);
    openmx_mgpu_release_devices(admission);
#else
        Force4B_GpuCase1Kernel_Single(num_proj,flat,halo,flat_stride,nitems_c,items,krowA,krowB,krow_halo,cdm_pref,item_f);
#endif
}

/* Apply each completed item in the same mc/q order for either GPU path. */
static void Force4B_GpuCase1Accumulate(const OpenMXVnaMatrixViews *vna, double***** CDM0, int mc, int q_AN,
    int ian, int jan, const double* force)
{
    int Gc_AN = M2G[mc];
    int Gq_AN = natn[Gc_AN][q_AN];
    int cdm_kl = RMI1[mc][0][q_AN];
    const double pref = (SpinP_switch == 0) ? 4.0 : 2.0;
    const double rcut = Spe_Atom_Cut1[WhatSpecies[Gc_AN]] + Spe_Atom_Cut1[WhatSpecies[Gq_AN]];
    double r = Dis[Gc_AN][q_AN];
    const double dmp = dampingF(rcut, r);
    double fx = force[0] * dmp;
    double fy = force[1] * dmp;
    double fz = force[2] * dmp;
    double derivative_scale = 0.0;

    if (rcut > r) {
        derivative_scale = deri_dampingF(rcut, r) / dmp;
    }
    if (r < 1.0e-10) {
        r = 1.0e-10;
    }

    if (derivative_scale != 0.0) {
        double trace_hvna = 0.0;
        const int center_cell = ncn[Gc_AN][0];
        const int q_cell = ncn[Gc_AN][q_AN];
        int m, n;

        for (m = 0; m < ian; m++) {
            const double* c0 = CDM0[0][mc][cdm_kl][m];
            const double* c1 = (SpinP_switch == 0) ? NULL : CDM0[1][mc][cdm_kl][m];

            for (n = 0; n < jan; n++) {
                const double cdm = (c1 == NULL) ? c0[n] : (c0[n] + c1[n]);

                trace_hvna += pref * cdm * openmx_double_block_row(&vna->potential,0,mc,q_AN,m)[n];
            }
        }

        {
            const double dx = derivative_scale
                * ((Gxyz[Gc_AN][1] + atv[center_cell][1])
                    - (Gxyz[Gq_AN][1] + atv[q_cell][1])) / r;
            const double dy = derivative_scale
                * ((Gxyz[Gc_AN][2] + atv[center_cell][2])
                    - (Gxyz[Gq_AN][2] + atv[q_cell][2])) / r;
            const double dz = derivative_scale
                * ((Gxyz[Gc_AN][3] + atv[center_cell][3])
                    - (Gxyz[Gq_AN][3] + atv[q_cell][3])) / r;

            fx += trace_hvna * dx;
            fy += trace_hvna * dy;
            fz += trace_hvna * dz;
        }
    }

    Gxyz[Gc_AN][41] += fx;
    Gxyz[Gc_AN][42] += fy;
    Gxyz[Gc_AN][43] += fz;
}

#if OPENMX_GPU_HIP
/* ------------------------------------------------------------------ */
/* Bounded case-1 streaming: a rank whose resident archives do not fit
   evaluates the (mc,q) pairs of each source atom (a received halo atom or
   a local atom) as soon as its direction-0 rows are available, in one
   fixed device arena of at most OPENMX_FORCE4B_CASE1_STREAM_MB.  Only
   three doubles per pair survive until the mc,q-ordered accumulation.  */
/* ------------------------------------------------------------------ */

/* OPENMX_FORCE4B_CASE1_STREAM: unset, empty or "auto" (-1) streams case 1
   only when neither the resident batch nor a rank turn is admitted; 0
   disables it; 1 forces it (no resident case-1 archives, no rank turns).
   Read on rank 0 and broadcast: it steers collective calls. */
#endif
static int Force4B_GpuCase1StreamMode(void)
{
#if !OPENMX_GPU_HIP
    /* -1: auto */
#endif
    return openmx_env_flag_at(OPENMX_ENV_FORCE4B_CASE1_STREAM, -1);
}

/* SIZE_MAX denotes a batch that cannot be represented.  Admission then
   falls back to the CPU; a larger source can still be split into batches. */
static size_t Force4B_GpuCase1SizeAdd(size_t a, size_t b)
{
    return a > SIZE_MAX - b ? SIZE_MAX : a + b;
}

static size_t Force4B_GpuCase1SizeMul(size_t a, size_t b)
{
    if (a == SIZE_MAX || b == SIZE_MAX || (a != 0 && b > SIZE_MAX / a)) return SIZE_MAX;
    return a * b;
}

static size_t Force4B_GpuCase1ArenaOff(size_t* pos, size_t count, size_t width)
{
    const size_t off = *pos;
    const size_t end = Force4B_GpuCase1SizeAdd(off, Force4B_GpuCase1SizeMul(count, width));

    if (end > SIZE_MAX - 511U) {
        *pos = SIZE_MAX;
        return SIZE_MAX;
    }
    *pos = (end + 511U) & ~(size_t)511U;
    return off;
}

#if OPENMX_GPU_HIP
/* floats of every direction-0 row of atom gq: (FNAN+1) x CNO x num_proj */
#endif
static size_t Force4B_GpuCase1HaloCount(int gq, int num_proj)
{
    const int neighbors = FNAN[gq];
    const int orbitals = Spe_Total_CNO[WhatSpecies[gq]];

    if (neighbors < 0 || neighbors == INT_MAX || orbitals <= 0 || num_proj <= 0)
        return SIZE_MAX;
    return Force4B_GpuCase1SizeMul(
        Force4B_GpuCase1SizeMul((size_t)neighbors + 1U, (size_t)orbitals), (size_t)num_proj);
}

static void Force4B_GpuCase1Layout(Force4BCase1Plan* plan)
{
    if (plan->bytes == SIZE_MAX || plan->nitems < 0 || plan->rows > INT_MAX) {
        plan->bytes = SIZE_MAX;
        return;
    }
    plan->bytes = 0;
    if (plan->nitems == 0) return;
    /* Direction 0 of flat is unused: all B rows use the halo pointer.
       Keeping its address space permits the unchanged resident kernel. */
    plan->flat = Force4B_GpuCase1ArenaOff(&plan->bytes, plan->flat_stride, 4U * sizeof(float));
    plan->halo = Force4B_GpuCase1ArenaOff(&plan->bytes, plan->halo_count, sizeof(float));
    plan->items = Force4B_GpuCase1ArenaOff(&plan->bytes, (size_t)plan->nitems, sizeof(Force4BGpuItem));
    plan->row_a = Force4B_GpuCase1ArenaOff(&plan->bytes, plan->rows, sizeof(size_t));
    plan->row_b = Force4B_GpuCase1ArenaOff(&plan->bytes, plan->rows, sizeof(size_t));
    plan->row_halo = Force4B_GpuCase1ArenaOff(&plan->bytes, plan->rows, sizeof(int));
    plan->cdm = Force4B_GpuCase1ArenaOff(&plan->bytes, plan->cdm_count, sizeof(double));
    plan->item_f = Force4B_GpuCase1ArenaOff(&plan->bytes, (size_t)plan->nitems, 3U * sizeof(double));
}

static void Force4B_GpuCase1PlanAdd(Force4BCase1Stream *g, Force4BCase1Plan* plan, int pair)
{
    const int gc = M2G[g->pair_mc[pair]];
    const int gq = natn[gc][g->pair_q[pair]];
    const int ian = Spe_Total_CNO[WhatSpecies[gc]];
    const int jan = Spe_Total_CNO[WhatSpecies[gq]];
    size_t rows, row_values, cdm_values;

    if (plan->bytes == SIZE_MAX || plan->nitems < 0 || plan->nitems == INT_MAX
        || g->pair_rows[pair] < 0 || ian <= 0 || jan <= 0 || g->num_proj <= 0) {
        plan->bytes = SIZE_MAX;
        return;
    }
    rows = Force4B_GpuCase1SizeAdd(plan->rows, (size_t)g->pair_rows[pair]);
    cdm_values = Force4B_GpuCase1SizeMul((size_t)ian, (size_t)jan);
    /* The kernel stores k_off/k_n and ian*jan in int metadata. */
    if (rows > INT_MAX || cdm_values > INT_MAX) {
        plan->bytes = SIZE_MAX;
        return;
    }
    row_values = Force4B_GpuCase1SizeMul((size_t)g->pair_rows[pair],
        Force4B_GpuCase1SizeMul((size_t)ian, (size_t)g->num_proj));

    plan->nitems++;
    plan->rows = rows;
    plan->flat_stride = Force4B_GpuCase1SizeAdd(plan->flat_stride, row_values);
    plan->cdm_count = Force4B_GpuCase1SizeAdd(plan->cdm_count, cdm_values);
    Force4B_GpuCase1Layout(plan);
}

#if OPENMX_GPU_HIP
/* All allocations and collectives finish before the MPI receive loop.
   Received direction-0 rows are consumed before their staging slot can
   be overwritten; only three doubles per pair survive until accumulation.
   The decision is per rank: a rank that is not admitted keeps the CPU
   fused trace, and the node reductions only feed the report line. */
#else
/* All allocations and collectives finish before the MPI receive loop.
   Received direction-0 rows are consumed before their staging slot can
   be overwritten; only three doubles per pair survive until accumulation. */
#endif
static int Force4B_GpuCase1StreamBegin(OpenMXSolverInvocation *scratch, Force4BCase1Stream **output, int full_batch, int mode)
{
    int node_rank, node_ranks, rank, mc, q, source, p = 0;
    int enabled = 0, enabled_ranks, wanted = 0, wanted_ranks;
    int sources = 0;
    size_t reserve = 0;
    size_t count = 0, max_source = 0, max_single = 0, capacity = 0;
    size_t free_bytes = 0, total_bytes = 0;
    unsigned long long cap_mb = 1024, reported, max_reported;

    if(*output)Force4B_GpuCase1StreamEnd(*output);
    if (scf_eigen_lib_flag != GPUSOLVER) return 0;
    if (!openmx_env_flag_at(OPENMX_ENV_FORCE4B_GPU, Force_gpu_stage_default())) return 0;
    if (mode == 0) return 0;

    MPI_Comm_rank(mpi_comm_level1, &rank);
    cap_mb = openmx_env_ulong_at(OPENMX_ENV_FORCE4B_CASE1_STREAM_MB, cap_mb);
    OpenMXNativeResources *resources;
    Force4BCase1Stream *g=(Force4BCase1Stream*)ForceGpu_State(scratch,"force4b-case1-stream",sizeof(*g),&resources);
    g->resources=resources;
    Force4B_GpuCase1StreamEnd(g);
    *output=g;
    MPI_Comm *node_comm=ForceGpu_NodeComm(resources);

    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, node_comm);
    ForceGpu_CommAdopt(resources,node_comm);
    MPI_Comm_rank(*node_comm, &node_rank);
    MPI_Comm_size(*node_comm, &node_ranks);
#if OPENMX_GPU_HIP
    if (node_ranks < 1) node_ranks = 1;
#endif
    reserve = Force_gpu_node_reserve(node_ranks);
    const int device_usable = gpu_rank_device_usable();
    if (device_usable) Force_gpu_pool_flush();
    MPI_Barrier(*node_comm);

    if (full_batch || !device_usable) goto report;
    if (Matomnum < 0 || MatomnumF < 0 || Matomnum >= INT_MAX - MatomnumF) goto report;
    sources = Matomnum + MatomnumF;
    for (mc = 1; mc <= Matomnum; mc++) {
        const int neighbors = FNAN[M2G[mc]];
        if (neighbors < 0 || neighbors == INT_MAX) goto report;
        count = Force4B_GpuCase1SizeAdd(count, (size_t)neighbors);
    }
    if (count == 0) goto report;
    wanted = 1;
    if (count > INT_MAX || count > SIZE_MAX / (3U * sizeof(double)) || sources <= 0) goto report;
    g->pair_count = count;
    if (List_YOUSO[35] < 0 || List_YOUSO[34] <= 0) goto report;
    {
        const size_t angular = (size_t)List_YOUSO[35] + 1U;
        const size_t projectors = Force4B_GpuCase1SizeMul(
            Force4B_GpuCase1SizeMul(angular, angular), (size_t)List_YOUSO[34]);
        if (projectors > INT_MAX) goto report;
        g->num_proj = (int)projectors;
    }
    g->source_head = (int*)ForceGpu_Host(g->resources,(size_t)sources + 1, sizeof(int),1);
    g->pair_next = (int*)ForceGpu_Host(g->resources,count, sizeof(int),1);
    g->pair_mc = (int*)ForceGpu_Host(g->resources,count, sizeof(int),1);
    g->pair_q = (int*)ForceGpu_Host(g->resources,count, sizeof(int),1);
    g->pair_rows = (int*)ForceGpu_Host(g->resources,count, sizeof(int),1);
    g->forces = (double*)ForceGpu_Host(g->resources,3U * count, sizeof(double),1);
    g->done = (unsigned char*)ForceGpu_Host(g->resources,count, sizeof(unsigned char),1);
    if (g->source_head == NULL || g->pair_next == NULL || g->pair_mc == NULL
        || g->pair_q == NULL || g->pair_rows == NULL || g->forces == NULL || g->done == NULL)
        goto report;
    for (source = 0; source <= sources; source++) g->source_head[source] = -1;
    for (mc = 1; mc <= Matomnum; mc++) {
        const int gc = M2G[mc];
        for (q = 1; q <= FNAN[gc]; q++) {
            int k;
            source = F_G2M[natn[gc][q]];
            if (source < 1 || sources < source) goto report;
            g->pair_mc[p] = mc;
            g->pair_q[p] = q;
            g->pair_next[p] = g->source_head[source];
            g->source_head[source] = p;
            for (k = 0; k <= FNAN[gc]; k++)
                if (0 <= RMI1[mc][q][k]) g->pair_rows[p]++;
            p++;
        }
    }
    for (source = 1; source <= sources; source++) {
        Force4BCase1Plan plan = { 0 };
        const int gq = source <= Matomnum ? M2G[source] : F_M2G[source];
        if (g->source_head[source] < 0) continue;
        plan.halo_count = Force4B_GpuCase1HaloCount(gq, g->num_proj);
        for (p = g->source_head[source]; p >= 0; p = g->pair_next[p]) {
            Force4BCase1Plan single = { 0 };
            single.halo_count = plan.halo_count;
            Force4B_GpuCase1PlanAdd(g, &single, p);
            if (max_single < single.bytes) max_single = single.bytes;
            Force4B_GpuCase1PlanAdd(g, &plan, p);
        }
        if (max_source < plan.bytes) max_source = plan.bytes;
    }
    if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != OPENMX_GPU_SUCCESS || free_bytes <= reserve)
        goto report;
    capacity = (free_bytes - reserve) / (size_t)node_ranks;
    if (cap_mb <= SIZE_MAX / (1024U * 1024U)
        && cap_mb * (1024U * 1024U) < capacity)
        capacity = (size_t)cap_mb * (1024U * 1024U);
    if (max_source < capacity) capacity = max_source;
    if (max_single == SIZE_MAX || capacity < max_single || capacity == 0) goto report;
    g->device = (char*)ForceGpu_Arena(g->resources,capacity);
    if (g->device == NULL) goto report;
#if OPENMX_GPU_HIP
    g->host = (char*)ForceGpu_PinnedHost(g->resources,capacity, &g->host_pinned);
#else
    g->host = (char*)ForceGpu_Host(g->resources,1, capacity,1);
#endif
    if (g->host == NULL) goto report;
    g->capacity = capacity;
    enabled = 1;

report:
    if (!enabled) Force4B_GpuCase1StreamEnd(g);
    reported = (unsigned long long)(enabled ? capacity : max_single);
    MPI_Reduce(&reported, &max_reported, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, (*node_comm));
    MPI_Reduce(&enabled, &enabled_ranks, 1, MPI_INT, MPI_SUM, 0, (*node_comm));
    MPI_Reduce(&wanted, &wanted_ranks, 1, MPI_INT, MPI_SUM, 0, (*node_comm));
    if (node_rank == 0 && wanted_ranks != 0 && 2 <= level_stdout) {
        fprintf(stderr,
            "Force4B GPU: streamed case 1 on %d/%d rank(s), %.1f MiB maximum arena/minimum failed item; "
            "CPU fallback on %d rank(s).\n",
            enabled_ranks, wanted_ranks, (double)max_reported / (1024.0 * 1024.0),
            wanted_ranks - enabled_ranks);
        fflush(stderr);
    }
    ForceGpu_CommFree(resources,node_comm);
    return enabled;
}

#if OPENMX_GPU_HIP
/* Called inside the MPI receive loop (and for the local sources after it):
   no MPI collective may appear here. */
#endif
static void Force4B_GpuCase1StreamSource(Force4BCase1Stream *g, int source, double***** CDM0, Type_DS_VNA***** DS_VNA)
{
    const int gq = source <= Matomnum ? M2G[source] : F_M2G[source];
    const int storage = source <= Matomnum ? source : Matomnum + 1;
    const int jan = Spe_Total_CNO[WhatSpecies[gq]];
    const size_t halo_count = Force4B_GpuCase1HaloCount(gq, g->num_proj);
    int first = g->source_head[source];

    while (first >= 0) {
        Force4BCase1Plan plan = { 0 };
        int stop = first, pair, item = 0, k, i, j, l, direction;
        size_t apos = 0, cpos = 0, kpos = 0;
        float *flat, *halo;
        Force4BGpuItem* items;
        size_t *row_a, *row_b;
        int* row_halo;
        double *cdm, *forces;

        plan.halo_count = halo_count;
        while (stop >= 0) {
            Force4BCase1Plan next = plan;
            Force4B_GpuCase1PlanAdd(g, &next, stop);
            if (next.bytes == SIZE_MAX || next.bytes > g->capacity) break;
            plan = next;
            stop = g->pair_next[stop];
        }
        if (plan.nitems == 0)
            Force4B_gpu_abort("Force4B GPU: streamed case-1 item exceeds its initial bound.");
        flat = (float*)(void*)(g->host + plan.flat);
        halo = (float*)(void*)(g->host + plan.halo);
        items = (Force4BGpuItem*)(void*)(g->host + plan.items);
        row_a = (size_t*)(void*)(g->host + plan.row_a);
        row_b = (size_t*)(void*)(g->host + plan.row_b);
        row_halo = (int*)(void*)(g->host + plan.row_halo);
        cdm = (double*)(void*)(g->host + plan.cdm);
        forces = (double*)(void*)(g->host + plan.item_f);
        for (k = 0; k <= FNAN[gq]; k++) {
            for (j = 0; j < jan; j++) {
                const Type_DS_VNA* src = DS_VNA[0][storage][k][j];
                float* dst = halo + ((size_t)k * (size_t)jan + (size_t)j) * (size_t)g->num_proj;
                for (l = 0; l < g->num_proj; l++) dst[l] = (float)src[l];
            }
        }
        for (pair = first; pair != stop; pair = g->pair_next[pair]) {
            const int mc = g->pair_mc[pair], q = g->pair_q[pair];
            const int gc = M2G[mc];
            const int ian = Spe_Total_CNO[WhatSpecies[gc]];
            const int kl = RMI1[mc][0][q];
            const double pref = SpinP_switch == 0 ? 4.0 : 2.0;

            if (g->done[pair]) Force4B_gpu_abort("Force4B GPU: duplicate streamed case-1 pair.");
            items[item].cdm_off = cpos;
            items[item].k_off = (int)kpos;
            items[item].k_n = g->pair_rows[pair];
            items[item].ian = ian;
            items[item].jan = jan;
            for (i = 0; i < ian; i++) {
                const double* c0 = CDM0[0][mc][kl][i];
                const double* c1 = SpinP_switch == 0 ? NULL : CDM0[1][mc][kl][i];
                for (j = 0; j < jan; j++) cdm[cpos++] = pref * (c1 == NULL ? c0[j] : c0[j] + c1[j]);
            }
            for (k = 0; k <= FNAN[gc]; k++) {
                const int qk = RMI1[mc][q][k];
                if (qk < 0) continue;
                row_a[kpos] = apos;
                row_b[kpos] = (size_t)qk * (size_t)jan * (size_t)g->num_proj;
                row_halo[kpos++] = 1;
                for (direction = 1; direction <= 3; direction++) {
                    for (i = 0; i < ian; i++) {
                        const Type_DS_VNA* src = DS_VNA[direction][mc][k][i];
                        float* dst = flat + (size_t)direction * plan.flat_stride
                            + apos + (size_t)i * (size_t)g->num_proj;
                        for (l = 0; l < g->num_proj; l++) dst[l] = (float)src[l];
                    }
                }
                apos += (size_t)ian * (size_t)g->num_proj;
            }
            item++;
        }
        if (item != plan.nitems || apos != plan.flat_stride || kpos != plan.rows || cpos != plan.cdm_count)
            Force4B_gpu_abort("Force4B GPU: inconsistent streamed case-1 batch.");

        /* Skip unused flat direction 0 and the output when uploading. */
        {
            const size_t start = plan.flat + plan.flat_stride * sizeof(float);
            Force_upload(g->device + start, g->host + start, plan.item_f - start);
        }
        Force4B_GpuCase1Kernel(g->num_proj, (float*)(void*)(g->device + plan.flat),
            (float*)(void*)(g->device + plan.halo), plan.flat_stride, plan.nitems,
            (const Force4BGpuItem*)(const void*)(g->device + plan.items),
            (const size_t*)(const void*)(g->device + plan.row_a),
            (const size_t*)(const void*)(g->device + plan.row_b),
            (const int*)(const void*)(g->device + plan.row_halo),
            (const double*)(const void*)(g->device + plan.cdm),
            (double*)(void*)(g->device + plan.item_f));
        Force_download(forces, g->device + plan.item_f, 3U * (size_t)plan.nitems * sizeof(double));
        item = 0;
        for (pair = first; pair != stop; pair = g->pair_next[pair]) {
            memcpy(g->forces + 3U * (size_t)pair, forces + 3U * (size_t)item, 3U * sizeof(double));
            g->done[pair] = 1;
            item++;
        }
        first = stop;
    }
}

static void Force4B_GpuCase1StreamAccumulate(Force4BCase1Stream *g, const OpenMXVnaMatrixViews *vna, double***** CDM0)
{
    size_t pair;

    for (pair = 0; pair < g->pair_count; pair++) {
        const int mc = g->pair_mc[pair], q = g->pair_q[pair];
        const int gc = M2G[mc];
        if (!g->done[pair]) Force4B_gpu_abort("Force4B GPU: missing streamed case-1 pair.");
        Force4B_GpuCase1Accumulate(vna, CDM0, mc, q, Spe_Total_CNO[WhatSpecies[gc]],
            Spe_Total_CNO[WhatSpecies[natn[gc][q]]], g->forces + 3U * pair);
    }
}

#if OPENMX_GPU_HIP
/* ------------------------------------------------------------------ */
/* Cached-halo rank turns.  A rank whose complete case-1 arena fits the
   free memory of its physical GPU (not divided by the ranks sharing it)
   retains only the received direction-0 rows on the host.  Local rows
   remain in DS_VNA and are uploaded in atom-sized blocks when this rank
   owns the device; the ranks of one GPU take bounded waves in turn and
   run the resident kernel.  All host resources precede the receive loop
   (with a node RAM admission); a failed one-shot device allocation still
   uses the original CPU contraction with these cached rows.            */
/* ------------------------------------------------------------------ */

/* a rank's GPU, identified by its PCI bus id as in the EH0 grouping */
#else
/* A rank turn retains only received direction-0 rows on the host. Local
   rows remain in DS_VNA and are uploaded when this rank owns its device.
   All host resources precede the receive loop;
   a failed one-shot device allocation can still use the original CPU
   contraction with these cached rows. */
#endif
typedef struct {
    int valid;
#if OPENMX_GPU_HIP
    char bus[32];
} Force4BCase1Device;

/* OPENMX_FORCE4B_CASE1_TURNS: auto (-1) tries rank turns when the resident
   batch is not admitted; 0 disables them; 1 skips the resident case-1
   archives and tries the turns first.  OPENMX_FORCE4B_CASE1_STREAM=1 takes
   precedence.  Read on rank 0 and broadcast. */
#else
    unsigned char uuid[16];
} Force4BCase1Device;
#endif
static int Force4B_GpuCase1TurnsMode(void)
{
#if OPENMX_GPU_HIP
    return openmx_env_flag_at(OPENMX_ENV_FORCE4B_CASE1_TURNS, -1);
}

/* MemAvailable of /proc/meminfo in bytes; 0 when it cannot be read, which
   admits no rank turn (the host budget limit is then 0). */
#else
    /* -1: auto */
    return openmx_env_flag_at(OPENMX_ENV_FORCE4B_CASE1_TURNS, -1);
}
#endif
static size_t Force4B_GpuCase1HostAvailable(void)
{
    unsigned long long kib = 0;
    char line[256];
    FILE* file = fopen("/proc/meminfo", "r");
    if (file == NULL) return 0;
    while (fgets(line, sizeof(line), file) != NULL)
        if (sscanf(line, "MemAvailable: %llu kB", &kib) == 1) break;
    fclose(file);
    return kib > SIZE_MAX / 1024U ? SIZE_MAX : (size_t)kib * 1024U;
}

#if OPENMX_GPU_HIP
/* node host budget of the turn archives: min(available - 32 GiB, 3/4) */
#endif
static size_t Force4B_GpuCase1HostLimit(size_t available)
{
    const size_t reserve = (size_t)32 * 1024 * 1024 * 1024;
    size_t limit, fraction;
    if (available <= reserve) return 0;
    limit = available - reserve;
    fraction = available - available / 4U - (available % 4U != 0);
    return limit < fraction ? limit : fraction;
}

/* Counts every persistent host buffer and the complete one-rank device
   arena without allocating either. Saturated counts decline admission. */
static int Force4B_GpuCase1TurnsPlan(Force4BCase1Turns* g)
{
    Force4BCase1Plan* plan = &g->plan;
    size_t angular, projectors, host, local_slots, halo_slots;
    int mc, q, k;

    if (Matomnum < 0 || MatomnumF < 0 || Matomnum >= INT_MAX - MatomnumF
        || List_YOUSO[35] < 0 || List_YOUSO[34] <= 0) return 0;
    angular = (size_t)List_YOUSO[35] + 1U;
    projectors = Force4B_GpuCase1SizeMul(
        Force4B_GpuCase1SizeMul(angular, angular), (size_t)List_YOUSO[34]);
    if (projectors > INT_MAX) return 0;
    g->num_proj = (int)projectors;
    for (mc = 1; mc <= Matomnum; mc++) {
        const int gc = M2G[mc];
        const int ian = Spe_Total_CNO[WhatSpecies[gc]];
        const size_t count = Force4B_GpuCase1HaloCount(gc, g->num_proj);
        if (count == SIZE_MAX) return 0;
        plan->flat_stride = Force4B_GpuCase1SizeAdd(plan->flat_stride, count);
        if (g->stage_count < count) g->stage_count = count;
        for (q = 1; q <= FNAN[gc]; q++) {
            const int source = F_G2M[natn[gc][q]];
            const int jan = Spe_Total_CNO[WhatSpecies[natn[gc][q]]];
            const size_t cdm_count = Force4B_GpuCase1SizeMul((size_t)ian, (size_t)jan);
            if (source < 1 || source > Matomnum + MatomnumF || jan <= 0
                || cdm_count > INT_MAX || plan->nitems == INT_MAX) return 0;
            plan->nitems++;
            plan->cdm_count = Force4B_GpuCase1SizeAdd(plan->cdm_count, cdm_count);
            for (k = 0; k <= FNAN[gc]; k++)
                if (RMI1[mc][q][k] >= 0)
                    plan->rows = Force4B_GpuCase1SizeAdd(plan->rows, 1U);
        }
    }
    for (mc = 1; mc <= MatomnumF; mc++) {
        const size_t count = Force4B_GpuCase1HaloCount(F_M2G[Matomnum + mc], g->num_proj);
        if (count == SIZE_MAX) return 0;
        plan->halo_count = Force4B_GpuCase1SizeAdd(plan->halo_count, count);
        if (g->stage_count < count) g->stage_count = count;
    }
    Force4B_GpuCase1Layout(plan);
    if (plan->bytes == SIZE_MAX || plan->bytes == 0) return 0;
    local_slots = (size_t)Matomnum + 2U;
    halo_slots = (size_t)MatomnumF + 2U;
    host = Force4B_GpuCase1SizeMul(plan->halo_count == 0 ? 1 : plan->halo_count, sizeof(Type_DS_VNA));
    host = Force4B_GpuCase1SizeAdd(host, plan->bytes - plan->items);
    host = Force4B_GpuCase1SizeAdd(host, Force4B_GpuCase1SizeMul(g->stage_count, sizeof(float)));
    host = Force4B_GpuCase1SizeAdd(host, Force4B_GpuCase1SizeMul(local_slots, sizeof(size_t)));
    host = Force4B_GpuCase1SizeAdd(host, Force4B_GpuCase1SizeMul(halo_slots, sizeof(size_t) + 1U));
    if (host == SIZE_MAX) return 0;
    g->host_bytes = host;
    return 1;
}

#if OPENMX_GPU_HIP
/* The persistent host buffers, with the items/rows/CDM metadata packed
   now: CDM0 must not change between TurnsBegin and TurnsRun. */
#endif
static int Force4B_GpuCase1TurnsAllocate(Force4BCase1Turns *g, double***** CDM0)
{
    const Force4BCase1Plan* plan = &g->plan;
    Force4BGpuItem* items;
    size_t *row_a, *row_b, apos = 0, hpos = 0, cpos = 0, kpos = 0;
    int *row_halo, item = 0, mc, q, k, i, j;
    double* cdm;

    g->local_off = (size_t*)ForceGpu_Host(g->resources,(size_t)Matomnum + 2U, sizeof(size_t),1);
    g->halo_off = (size_t*)ForceGpu_Host(g->resources,(size_t)MatomnumF + 2U, sizeof(size_t),1);
    g->seen = (unsigned char*)ForceGpu_Host(g->resources,(size_t)MatomnumF + 2U, 1U,1);
    g->halo_host = (Type_DS_VNA*)ForceGpu_Host(g->resources,plan->halo_count == 0 ? 1 : plan->halo_count, sizeof(Type_DS_VNA),1);
#if OPENMX_GPU_HIP
    g->stage = (float*)ForceGpu_PinnedHost(g->resources,
        (g->stage_count == 0 ? 1 : g->stage_count) * sizeof(float), &g->stage_pinned);
#else
    g->stage = (float*)ForceGpu_Host(g->resources,g->stage_count == 0 ? 1 : g->stage_count, sizeof(float),1);
#endif
    g->metadata = (char*)ForceGpu_Host(g->resources,1, plan->bytes - plan->items,1);
    if (g->local_off == NULL || g->halo_off == NULL || g->seen == NULL
        || g->halo_host == NULL || g->stage == NULL || g->metadata == NULL) return 0;
    /* Touch the buffers while admission can still choose the original CPU
       path. The node headroom is checked before these simultaneous claims. */
    for (size_t offset = 0; offset < plan->halo_count; offset += 4096U / sizeof(Type_DS_VNA))
        ((volatile Type_DS_VNA*)g->halo_host)[offset] = 0;
    for (size_t offset = 0; offset < g->stage_count; offset += 4096U / sizeof(float))
        ((volatile float*)g->stage)[offset] = 0;
    for (size_t offset = 0; offset < plan->bytes - plan->items; offset += 4096U)
        ((volatile char*)g->metadata)[offset] = 0;
    for (mc = 1; mc <= Matomnum; mc++) {
        g->local_off[mc] = apos;
        apos += Force4B_GpuCase1HaloCount(M2G[mc], g->num_proj);
    }
    for (mc = 1; mc <= MatomnumF; mc++) {
        g->halo_off[mc] = hpos;
        hpos += Force4B_GpuCase1HaloCount(F_M2G[Matomnum + mc], g->num_proj);
    }
    items = (Force4BGpuItem*)(void*)g->metadata;
    row_a = (size_t*)(void*)(g->metadata + (plan->row_a - plan->items));
    row_b = (size_t*)(void*)(g->metadata + (plan->row_b - plan->items));
    row_halo = (int*)(void*)(g->metadata + (plan->row_halo - plan->items));
    cdm = (double*)(void*)(g->metadata + (plan->cdm - plan->items));
    for (mc = 1; mc <= Matomnum; mc++) {
        const int gc = M2G[mc], ian = Spe_Total_CNO[WhatSpecies[gc]];
        for (q = 1; q <= FNAN[gc]; q++) {
            const int gq = natn[gc][q], source = F_G2M[gq];
            const int jan = Spe_Total_CNO[WhatSpecies[gq]], kl = RMI1[mc][0][q];
            const double pref = SpinP_switch == 0 ? 4.0 : 2.0;
            items[item].ian = ian;
            items[item].jan = jan;
            items[item].k_off = (int)kpos;
            items[item].cdm_off = cpos;
            for (i = 0; i < ian; i++) {
                const double* c0 = CDM0[0][mc][kl][i];
                const double* c1 = SpinP_switch == 0 ? NULL : CDM0[1][mc][kl][i];
                for (j = 0; j < jan; j++) cdm[cpos++] = pref * (c1 == NULL ? c0[j] : c0[j] + c1[j]);
            }
            for (k = 0; k <= FNAN[gc]; k++) {
                const int qk = RMI1[mc][q][k];
                if (qk < 0) continue;
                row_a[kpos] = g->local_off[mc] + (size_t)k * (size_t)ian * (size_t)g->num_proj;
                row_halo[kpos] = source > Matomnum;
                row_b[kpos] = (source <= Matomnum ? g->local_off[source] : g->halo_off[source - Matomnum])
                    + (size_t)qk * (size_t)jan * (size_t)g->num_proj;
                kpos++;
            }
            items[item].k_n = (int)kpos - items[item].k_off;
            item++;
        }
    }
    return apos == plan->flat_stride && hpos == plan->halo_count
        && item == plan->nitems && kpos == plan->rows && cpos == plan->cdm_count;
}

#if OPENMX_GPU_HIP
/* Collective on the node: every fused rank calls it, whatever its own
   resident decision.  device_comm groups the ranks of one physical GPU;
   ranks without a device take MPI_UNDEFINED. */
#endif
static int Force4B_GpuCase1TurnsBegin(OpenMXSolverInvocation *scratch, Force4BCase1Turns **output, int full_batch, int stream_mode, int mode, double***** CDM0)
{
#if OPENMX_GPU_HIP
    Force4BCase1Device local, *devices = NULL;
    int rank, ranks, hip_device, hip_ok = 0, candidate = 0, allocated = 1;
#else
    Force4BCase1Device local = { 0 }, *devices = NULL;
    int rank, ranks, cuda_device, cuda_ok = 0, candidate = 0, allocated = 1;
#endif
    int all_allocated, wanted = 0, enabled_ranks, wanted_ranks, color = MPI_UNDEFINED;
    size_t free_bytes = 0, total_bytes = 0;
    unsigned long long available, min_available, host_need, host_max, host_sum = 0;
    unsigned long long device_free, min_device_free = 0, device_need, max_device_need = 0;
    size_t reserve = 0;

#if OPENMX_GPU_HIP
    memset(&local, 0, sizeof(local));
#endif
    if(*output)Force4B_GpuCase1TurnsEnd(*output);
    if (scf_eigen_lib_flag != GPUSOLVER) return 0;
    if (!openmx_env_flag_at(OPENMX_ENV_FORCE4B_GPU, Force_gpu_stage_default())) return 0;
    if (stream_mode == 1 || mode == 0) return 0;
    OpenMXNativeResources *resources;
    Force4BCase1Turns *g=(Force4BCase1Turns*)ForceGpu_State(scratch,"force4b-case1-turns",sizeof(*g),&resources);
    if(!g->resources)g->device_comm=MPI_COMM_NULL;
    g->resources=resources;
    Force4B_GpuCase1TurnsEnd(g);
    *output=g;
    MPI_Comm *node_comm=ForceGpu_NodeComm(resources);

    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, node_comm);
    ForceGpu_CommAdopt(resources,node_comm);
    MPI_Comm_rank(*node_comm, &rank);
    MPI_Comm_size(*node_comm, &ranks);
    devices = (Force4BCase1Device*)ForceGpu_Host(g->resources,(size_t)ranks, sizeof(*devices),1);
    allocated = devices != NULL;
    MPI_Allreduce(&allocated, &all_allocated, 1, MPI_INT, MPI_MIN, (*node_comm));
    if (!all_allocated) goto finish;
#if OPENMX_GPU_HIP
    if (gpu_rank_device_usable()
        && hipGetDevice(&hip_device) == hipSuccess
        && hipDeviceGetPCIBusId(local.bus, (int)sizeof(local.bus), hip_device) == hipSuccess) {
        local.bus[sizeof(local.bus) - 1] = '\0';
        local.valid = hip_ok = 1;
    } else {
        (void)hipGetLastError(); /* no turns on this rank; keep no sticky error */
    }
    MPI_Allgather(&local, (int)sizeof(local), MPI_BYTE,
        devices, (int)sizeof(local), MPI_BYTE, (*node_comm));
    if (hip_ok) {
        for (int peer = 0; peer < ranks; peer++) {
            if (devices[peer].valid && strncmp(local.bus, devices[peer].bus, sizeof(local.bus)) == 0) {
#else
    {
        struct cudaDeviceProp prop;
        if (gpu_rank_device_usable()
            && cudaGetDevice(&cuda_device) == cudaSuccess
            && cudaGetDeviceProperties(&prop, cuda_device) == cudaSuccess) {
            local.valid = cuda_ok = 1;
            memcpy(local.uuid, prop.uuid.bytes, sizeof(local.uuid));
        }
    }
    MPI_Allgather(&local, (int)sizeof(local), MPI_BYTE,
        devices, (int)sizeof(local), MPI_BYTE, (*node_comm));
    if (cuda_ok) {
        for (int peer = 0; peer < ranks; peer++) {
            if (devices[peer].valid && memcmp(local.uuid, devices[peer].uuid, sizeof(local.uuid)) == 0) {
#endif /* OPENMX_GPU_HIP */
                color = peer;
                break;
            }
        }
    }
    MPI_Comm_split(*node_comm, color, rank, &g->device_comm);
    ForceGpu_CommAdopt(g->resources,&g->device_comm);
#if OPENMX_GPU_HIP
    if (hip_ok) Force_gpu_pool_flush();
#else
    if (cuda_ok) Force_gpu_pool_flush();
#endif
    MPI_Barrier(*node_comm);
    if (g->device_comm != MPI_COMM_NULL) {
        MPI_Comm_rank(g->device_comm, &g->device_rank);
        MPI_Comm_size(g->device_comm, &g->device_ranks);
        reserve = Force_gpu_node_reserve(g->device_ranks);
        if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != OPENMX_GPU_SUCCESS) free_bytes = 0;
        device_free = (unsigned long long)free_bytes;
        MPI_Allreduce(&device_free, &min_device_free, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, g->device_comm);
        wanted = !full_batch && Matomnum > 0;
        candidate = wanted && Force4B_GpuCase1TurnsPlan(g)
            && min_device_free > reserve && g->plan.bytes <= min_device_free - reserve;
    }
    available = (unsigned long long)Force4B_GpuCase1HostAvailable();
    MPI_Allreduce(&available, &min_available, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, (*node_comm));
    host_need = candidate ? (unsigned long long)g->host_bytes : 0;
    MPI_Allreduce(&host_need, &host_max, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, (*node_comm));
    if (host_max <= ULLONG_MAX / (unsigned)ranks)
        MPI_Allreduce(&host_need, &host_sum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, (*node_comm));
    else
        host_sum = ULLONG_MAX;
    if (host_sum > Force4B_GpuCase1HostLimit((size_t)min_available)) candidate = 0;
    allocated = !candidate || Force4B_GpuCase1TurnsAllocate(g, CDM0);
    MPI_Allreduce(&allocated, &all_allocated, 1, MPI_INT, MPI_MIN, (*node_comm));
    g->enabled = candidate && all_allocated;
    if (g->device_comm != MPI_COMM_NULL) {
        int device_enabled = 0;
        MPI_Allreduce(&g->enabled, &device_enabled, 1, MPI_INT, MPI_SUM, g->device_comm);
        if (device_enabled == 0) ForceGpu_CommFree(g->resources,&g->device_comm);
    }
    device_need = g->enabled ? (unsigned long long)g->plan.bytes : 0;
    MPI_Reduce(&device_need, &max_device_need, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, (*node_comm));
    MPI_Reduce(&g->enabled, &enabled_ranks, 1, MPI_INT, MPI_SUM, 0, (*node_comm));
    MPI_Reduce(&wanted, &wanted_ranks, 1, MPI_INT, MPI_SUM, 0, (*node_comm));
    if (rank == 0 && wanted_ranks != 0 && 2 <= level_stdout) {
        fprintf(stderr, "Force4B GPU: case-1 rank turns on %d/%d rank(s), "
            "%.3f GiB host budget claim/node, %.3f GiB maximum device arena; "
            "bounded rank waves per physical GPU.\n",
            enabled_ranks, wanted_ranks, (double)host_sum / 1073741824.0,
            (double)max_device_need / 1073741824.0);
        fflush(stderr);
    }
finish:
    openmx_core_native_free(g->resources,devices);
    ForceGpu_CommFree(resources,node_comm);
    /* Keep the communicator on noncandidate ranks: they must attend the
       same turn barriers as their admitted device peers. */
    if (!all_allocated) Force4B_GpuCase1TurnsEnd(g);
    return g->enabled;
}

#if OPENMX_GPU_HIP
/* inside the receive loop: copy the received direction-0 rows of one halo
   atom to the host cache before the slot is overwritten (no MPI here) */
#endif
static void Force4B_GpuCase1TurnsArchive(Force4BCase1Turns *g, const Type_DS_VNA *received,
                                        int wire_orbitals, int source)
{
    const int halo = source - Matomnum;
    if (halo < 1 || halo > MatomnumF || g->seen[halo])
        Force4B_gpu_abort("Force4B GPU: invalid or duplicate rank-turn halo.");
    const int gc = F_M2G[source], no = Spe_Total_CNO[WhatSpecies[gc]];
    if (wire_orbitals < no) Force4B_gpu_abort("Force4B GPU: invalid packed rank-turn halo.");
    openmx_force_vna_copy_halo(g->halo_host + g->halo_off[halo], received, (size_t)FNAN[gc] + 1,
                               (size_t)wire_orbitals * g->num_proj, (size_t)no * g->num_proj);
    g->seen[halo] = 1;
}

#if OPENMX_GPU_HIP
/* This rank's turn: one-shot arena, local rows and cached halo rows
   uploaded through the stage buffer, the shared kernel, the results back
   into the host metadata.  0 when the arena cannot be allocated. */
#endif
static int Force4B_GpuCase1TurnsDevice(Force4BCase1Turns *g, Type_DS_VNA***** DS_VNA,
    const OpenMXFloatBlockMatrix *projectors)
{
    const Force4BCase1Plan* p = &g->plan;
    char* arena = (char*)ForceGpu_Arena(g->resources,p->bytes);
    if (arena == NULL) return 0;
    const float *local = openmx_force_vna_atom_span(projectors, 1, Matomnum + 1, p->flat_stride);
    for (int direction = 0; direction < 4; ++direction) {
        char *target = arena + p->flat + (size_t)direction * p->flat_stride * sizeof(float);
        if (local) {
            Force_upload(target, local + (size_t)direction * projectors->layout.stride,
                p->flat_stride * sizeof(float));
            continue;
        }
        for (int mc = 1; mc <= Matomnum; ++mc) {
            const int gc = M2G[mc], no = Spe_Total_CNO[WhatSpecies[gc]];
            const size_t count = Force4B_GpuCase1HaloCount(gc, g->num_proj);
            if (count == 0) continue;
            openmx_force_vna_pack_atom(g->stage, DS_VNA[direction][mc], FNAN[gc], no, g->num_proj);
            Force_upload(target + g->local_off[mc] * sizeof(float), g->stage, count * sizeof(float));
        }
    }
    if (p->halo_count != 0)
        Force_upload(arena + p->halo, g->halo_host, p->halo_count * sizeof(float));
    Force_upload(arena + p->items, g->metadata, p->item_f - p->items);
    Force4B_GpuCase1Kernel(g->num_proj, (float*)(void*)(arena + p->flat),
        (float*)(void*)(arena + p->halo), p->flat_stride, p->nitems,
        (const Force4BGpuItem*)(const void*)(arena + p->items),
        (const size_t*)(const void*)(arena + p->row_a),
        (const size_t*)(const void*)(arena + p->row_b),
        (const int*)(const void*)(arena + p->row_halo),
        (const double*)(const void*)(arena + p->cdm), (double*)(void*)(arena + p->item_f));
    Force_download(g->metadata + (p->item_f - p->items), arena + p->item_f,
        3U * (size_t)p->nitems * sizeof(double));
    ForceGpu_ArenaFree(g->resources,arena);
    Force_gpu_pool_flush();
    return 1;
}

#if OPENMX_GPU_HIP
/* GPU results in mc,q order, or the CPU trace over the cached halo rows
   (the receive slot has been overwritten since) */
#endif
static void Force4B_GpuCase1TurnsAccumulate(Force4BCase1Turns *g, const OpenMXVnaMatrixViews *vna, double***** CDM0, Type_DS_VNA***** DS_VNA, int on_device)
{
    const double* forces = (const double*)(const void*)(g->metadata + (g->plan.item_f - g->plan.items));
    int mc, q, item = 0;
    for (mc = 1; mc <= Matomnum; mc++) {
        const int gc = M2G[mc], ian = Spe_Total_CNO[WhatSpecies[gc]];
        for (q = 1; q <= FNAN[gc]; q++) {
            const int gq = natn[gc][q], source = F_G2M[gq];
            if (on_device) {
                Force4B_GpuCase1Accumulate(vna, CDM0, mc, q, ian,
                    Spe_Total_CNO[WhatSpecies[gq]], forces + 3U * (size_t)item);
            } else {
                double force[3] = { 0.0, 0.0, 0.0 };
                const Type_DS_VNA* cached_q = source <= Matomnum ? NULL
                    : g->halo_host + g->halo_off[source - Matomnum];
                Force4B_case1_trace_fused_rows(vna, mc, gc, q, CDM0, DS_VNA, cached_q,
                    &force[0], &force[1], &force[2], NULL);
                Gxyz[gc][41] += force[0];
                Gxyz[gc][42] += force[1];
                Gxyz[gc][43] += force[2];
            }
            item++;
        }
    }
}

#if OPENMX_GPU_HIP
/* wave width: as many complete arenas (+64 MiB each) as fit the GPU's
   free memory less 256 MiB, within 1..ranks and the requested limit */
#endif
static int Force4B_GpuCase1TurnsConcurrency(size_t free_bytes, size_t max_arena,
    int ranks, int requested)
{
    const size_t reserve = Force_gpu_node_reserve(ranks);
    const size_t overhead = (size_t)64 * 1024 * 1024;
    size_t fit;
    if (ranks < 1 || max_arena == 0 || max_arena > SIZE_MAX - overhead
        || free_bytes <= reserve) return 1;
    fit = (free_bytes - reserve) / (max_arena + overhead);
    if (fit < 1) fit = 1; /* A failed allocation still uses the cached CPU trace. */
    if (fit > (size_t)ranks) fit = (size_t)ranks;
    if (requested > 0 && fit > (size_t)requested) fit = (size_t)requested;
    return (int)fit;
}

#if OPENMX_GPU_HIP
/* Collective on device_comm: every fused rank calls it after the resident
   and streamed peers have released their case-1 arenas. */
#endif
static void Force4B_GpuCase1TurnsRun(Force4BCase1Turns *g, const OpenMXVnaMatrixViews *vna, double***** CDM0, Type_DS_VNA***** DS_VNA)
{
    int on_device = 0, concurrency, local_concurrency, requested = 0;
    size_t free_bytes = 0, total_bytes = 0;
    unsigned long long local_free, min_free, local_arena, max_arena;
    if (!g || g->device_comm == MPI_COMM_NULL) return;
    if (g->enabled) {
        for (int mc = 1; mc <= Matomnum; mc++)
            for (int q = 1; q <= FNAN[M2G[mc]]; q++) {
                const int source = F_G2M[natn[M2G[mc]][q]];
                if (source > Matomnum && !g->seen[source - Matomnum])
                    Force4B_gpu_abort("Force4B GPU: missing rank-turn halo.");
            }
    }
    /* Resident/streamed peers release their case-1 arenas before arriving
       here. Case-2 allocation cannot begin until these barriers finish. */
    MPI_Barrier(g->device_comm);
    if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != OPENMX_GPU_SUCCESS) free_bytes = 0;
    local_free = (unsigned long long)free_bytes;
    local_arena = g->enabled ? (unsigned long long)g->plan.bytes : 0;
    MPI_Allreduce(&local_free, &min_free, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, g->device_comm);
    MPI_Allreduce(&local_arena, &max_arena, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, g->device_comm);
#if OPENMX_GPU_HIP
    long value = openmx_env_long_at(OPENMX_ENV_FORCE4B_CASE1_TURN_MAX_RANKS, 0);
    if (value > 0 && value <= INT_MAX) requested = (int)value;
#else
    {
        long value = openmx_env_long_at(OPENMX_ENV_FORCE4B_CASE1_TURN_MAX_RANKS, 0);
        if (value > 0 && value <= INT_MAX) requested = (int)value;
    }
#endif
    local_concurrency = Force4B_GpuCase1TurnsConcurrency((size_t)min_free,
        (size_t)max_arena, g->device_ranks, requested);
    /* Rank-local overrides must not change collective participation. */
    MPI_Allreduce(&local_concurrency, &concurrency, 1, MPI_INT, MPI_MIN, g->device_comm);
    if (g->device_rank == 0 && 2 <= level_stdout) {
        fprintf(stderr, "Force4B GPU: case-1 rank-turn concurrency=%d/%d, "
            "free=%.3f GiB, maximum arena=%.3f GiB.\n", concurrency, g->device_ranks,
            (double)min_free / 1073741824.0, (double)max_arena / 1073741824.0);
        fflush(stderr);
    }
    for (int turn = 0; turn < g->device_ranks;) {
        const int count = g->device_ranks - turn < concurrency
            ? g->device_ranks - turn : concurrency;
        if (g->enabled && g->device_rank >= turn && g->device_rank - turn < count)
            on_device = Force4B_GpuCase1TurnsDevice(g, DS_VNA, &vna->projectors);
        MPI_Barrier(g->device_comm);
        turn += count;
    }
    if (g->enabled) {
        if (!on_device) {
            if (2 <= level_stdout) {
                fprintf(stderr, "Force4B GPU: rank-turn device allocation failed; using cached-halo CPU trace.\n");
                fflush(stderr);
            }
        }
        Force4B_GpuCase1TurnsAccumulate(g, vna, CDM0, DS_VNA, on_device);
    }
    Force4B_GpuCase1TurnsEnd(g);
}

/* the unified case-1 batch: for every local atom, all q_AN != 0 pairs
   (local q reads the flat table, halo q reads the halo archive) */
typedef struct {int kind,num_proj,fp32;} Force4BCapacityParameters;
static void Force4B_capacity_kernel(size_t first,size_t count,const void *parameters,void *const v[],int gpu)
{
    const Force4BCapacityParameters *p=parameters;const int kind=p->kind,np=p->num_proj,fp32=p->fp32;
    const Force4BGpuItem *items=v[0];const size_t *offset=v[1],*cdm_off=v[2];
    const float *packed=openmx_gpu_task_ragged_data(v[1],count);const double *cdm=openmx_gpu_task_ragged_data(v[2],count);double *out=v[3];
    (void)first;
#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for thread_limit(128) is_device_ptr(items,offset,cdm_off,packed,cdm,out) if(gpu)
    for(size_t row=0;row<count;row++){
        Force4BGpuItem pr=items[row];const float *data=packed+offset[row];double fx=0,fy=0,fz=0;
#else
#pragma acc parallel loop gang vector_length(128) deviceptr(items,offset,cdm_off,packed,cdm,out) if(gpu)
    for(size_t row=0;row<count;row++){
        Force4BGpuItem pr=items[row];const float *data=packed+offset[row];double fx=0,fy=0,fz=0;
#pragma acc loop vector reduction(+:fx,fy,fz)
#endif
        for(int idx=0;idx<pr.ian*pr.jan;idx++){
            int m=idx/pr.jan,n=idx%pr.jan;double sx=0,sy=0,sz=0;
            if(kind==1){
                for(int k=0;k<pr.k_n;k++){
                    const float *a1=data+(size_t)k*np*(3*pr.ian+pr.jan)+(size_t)m*np,*a2=a1+(size_t)pr.ian*np,*a3=a2+(size_t)pr.ian*np;
                    const float *b=data+(size_t)k*np*(3*pr.ian+pr.jan)+3*(size_t)pr.ian*np+(size_t)n*np;
                    double tx=0,ty=0,tz=0;
                    for(int l=0;l<np;l++){tx+=fp32?(float)(a1[l]*b[l]):(double)a1[l]*b[l];ty+=fp32?(float)(a2[l]*b[l]):(double)a2[l]*b[l];tz+=fp32?(float)(a3[l]*b[l]):(double)a3[l]*b[l];}
                    sx+=tx;sy+=ty;sz+=tz;
                }
            }else{
                const float *a0=data+(size_t)m*np,*a1=a0+(size_t)pr.ian*np,*a2=a1+(size_t)pr.ian*np,*a3=a2+(size_t)pr.ian*np;
                const float *b0=data+4*(size_t)pr.ian*np+(size_t)n*np,*b1=b0+(size_t)pr.jan*np,*b2=b1+(size_t)pr.jan*np,*b3=b2+(size_t)pr.jan*np;
                for(int l=0;l<np;l++){
                    sx-=(fp32?(float)(a1[l]*b0[l]):(double)a1[l]*b0[l])+(fp32?(float)(a0[l]*b1[l]):(double)a0[l]*b1[l]);
                    sy-=(fp32?(float)(a2[l]*b0[l]):(double)a2[l]*b0[l])+(fp32?(float)(a0[l]*b2[l]):(double)a0[l]*b2[l]);
                    sz-=(fp32?(float)(a3[l]*b0[l]):(double)a3[l]*b0[l])+(fp32?(float)(a0[l]*b3[l]):(double)a0[l]*b3[l]);
                }
            }
            double w=cdm[cdm_off[row]+idx];fx+=w*sx;fy+=w*sy;fz+=w*sz;
        }
        out[3*row]=fx;out[3*row+1]=fy;out[3*row+2]=fz;
    }
}
static void Force4B_capacity(int kind,Force4BGpuContext *g,int nitems,Force4BGpuItem *items,
    size_t *a,size_t *b,int *halo,double *cdm,double *output,int done);

static void Force4B_GpuCase1Run(Force4BGpuContext *g, const OpenMXVnaMatrixViews *vna, double***** CDM0)
{
    const int num_proj = g->num_proj;
    int Mc_AN, q_AN, k;
    int nitems = 0, kslots = 0;
    size_t cdm_count = 0;
    Force4BGpuItem* items;
    int* item_atom;
    int* item_q;
    size_t* krowA;
    size_t* krowB;
    int* krow_halo;
    double* cdm_pref;
    double* item_f;
    int p;
    size_t cpos = 0;
    int kpos = 0;

    /* count */
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        int ian = Spe_Total_CNO[WhatSpecies[Gc_AN]];

        for (q_AN = 1; q_AN <= FNAN[Gc_AN]; q_AN++) {
            int jan = Spe_Total_CNO[WhatSpecies[natn[Gc_AN][q_AN]]];

            nitems++;
            cdm_count += (size_t)ian * (size_t)jan;
            for (k = 0; k <= FNAN[Gc_AN]; k++) {
                if (0 <= RMI1[Mc_AN][q_AN][k]) kslots++;
            }
        }
    }

    int gpu_done=nitems==0;

    items = (Force4BGpuItem*)ForceGpu_RequiredHost(g->resources,sizeof(Force4BGpuItem) * (size_t)nitems);
    item_atom = (int*)ForceGpu_RequiredHost(g->resources,sizeof(int) * (size_t)nitems);
    item_q = (int*)ForceGpu_RequiredHost(g->resources,sizeof(int) * (size_t)nitems);
    krowA = (size_t*)ForceGpu_RequiredHost(g->resources,sizeof(size_t) * (kslots == 0 ? 1 : (size_t)kslots));
    krowB = (size_t*)ForceGpu_RequiredHost(g->resources,sizeof(size_t) * (kslots == 0 ? 1 : (size_t)kslots));
    krow_halo = (int*)ForceGpu_RequiredHost(g->resources,sizeof(int) * (kslots == 0 ? 1 : (size_t)kslots));
    cdm_pref = (double*)ForceGpu_RequiredHost(g->resources,sizeof(double) * (cdm_count == 0 ? 1 : cdm_count));
    item_f = (double*)ForceGpu_RequiredHost(g->resources,sizeof(double) * 3U * (size_t)nitems);

    /* build */
    p = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];
        int ian = Spe_Total_CNO[WhatSpecies[Gc_AN]];

        for (q_AN = 1; q_AN <= FNAN[Gc_AN]; q_AN++) {
            int Gq_AN = natn[Gc_AN][q_AN];
            int Mq_AN = F_G2M[Gq_AN];
            int jan = Spe_Total_CNO[WhatSpecies[Gq_AN]];
            int cdm_kl = RMI1[Mc_AN][0][q_AN];
            const double pref = (SpinP_switch == 0) ? 4.0 : 2.0;
            int i, j;

            items[p].cdm_off = cpos;
            items[p].k_off = kpos;
            items[p].ian = ian;
            items[p].jan = jan;
            item_atom[p] = Mc_AN;
            item_q[p] = q_AN;

            for (i = 0; i < ian; i++) {
                const double* c0 = CDM0[0][Mc_AN][cdm_kl][i];
                const double* c1 = (SpinP_switch == 0) ? NULL : CDM0[1][Mc_AN][cdm_kl][i];

                for (j = 0; j < jan; j++) {
                    cdm_pref[cpos++] = pref * ((c1 == NULL) ? c0[j] : (c0[j] + c1[j]));
                }
            }

            for (k = 0; k <= FNAN[Gc_AN]; k++) {
                int qk_kl = RMI1[Mc_AN][q_AN][k];

                if (qk_kl < 0) continue;
                krowA[kpos] = g->mck_off[g->mck_base[Mc_AN] + k];
                if (Mq_AN <= Matomnum) {
                    krowB[kpos] = g->mck_off[g->mck_base[Mq_AN] + qk_kl];
                    krow_halo[kpos] = 0;
                } else {
                    krowB[kpos] = g->halo_off[g->halo_base[Mq_AN - Matomnum] + qk_kl];
                    krow_halo[kpos] = 1;
                }
                kpos++;
            }
            items[p].k_n = kpos - items[p].k_off;
            p++;
        }
    }

    if (p != nitems || kpos != kslots || cpos != cdm_count) {
        Force4B_gpu_abort("Force4B GPU: inconsistent case-1 batch.");
    }

#if OPENMX_GPU_HIP
    if(nitems && g->flat_dev && g->halo_dev){
        float* flat = g->flat_dev;
        float* halo = g->halo_dev;
#else
    Force4BArchiveLease *archive = NULL;
    if (nitems) Force4B_ArchiveBegin(g, 1, &archive);
    float* flat = archive ? archive->first : g->flat_dev;
    float* halo = archive ? archive->second : g->halo_dev;
    if(nitems && flat && halo){
#endif
        size_t flat_stride = g->flat_stride;
        const int nitems_c = nitems;
        const size_t kslots_c = (kslots == 0 ? 1 : (size_t)kslots);
        const size_t cdm_c = (cdm_count == 0 ? 1 : cdm_count);
        size_t asz = 0;
        const size_t o_items = Force_gpu_arena_off(&asz, sizeof(Force4BGpuItem) * (size_t)nitems_c);
        const size_t o_krowA = Force_gpu_arena_off(&asz, sizeof(size_t) * kslots_c);
        const size_t o_krowB = Force_gpu_arena_off(&asz, sizeof(size_t) * kslots_c);
        const size_t o_khalo = Force_gpu_arena_off(&asz, sizeof(int) * kslots_c);
        const size_t o_cdm = Force_gpu_arena_off(&asz, sizeof(double) * cdm_c);
        const size_t o_itemf = Force_gpu_arena_off(&asz, sizeof(double) * 3U * (size_t)nitems_c);
        char* arena = (char*)ForceGpu_Arena(g->resources,asz);

        if(!arena)goto f4b_capacity;
#if OPENMX_GPU_HIP
        openmx_target_upload(arena + o_items, items, sizeof(Force4BGpuItem) * (size_t)nitems_c);
        openmx_target_upload(arena + o_krowA, krowA, sizeof(size_t) * kslots_c);
        openmx_target_upload(arena + o_krowB, krowB, sizeof(size_t) * kslots_c);
        openmx_target_upload(arena + o_khalo, krow_halo, sizeof(int) * kslots_c);
        openmx_target_upload(arena + o_cdm, cdm_pref, sizeof(double) * cdm_c);
#else
        Force_upload(arena + o_items, items, sizeof(Force4BGpuItem) * (size_t)nitems_c);
        Force_upload(arena + o_krowA, krowA, sizeof(size_t) * kslots_c);
        Force_upload(arena + o_krowB, krowB, sizeof(size_t) * kslots_c);
        Force_upload(arena + o_khalo, krow_halo, sizeof(int) * kslots_c);
        Force_upload(arena + o_cdm, cdm_pref, sizeof(double) * cdm_c);
#endif

        {
            const Force4BGpuItem* items = (const Force4BGpuItem*)(void*)(arena + o_items);
            const size_t* krowA = (const size_t*)(void*)(arena + o_krowA);
            const size_t* krowB = (const size_t*)(void*)(arena + o_krowB);
            const int* krow_halo = (const int*)(void*)(arena + o_khalo);
            const double* cdm_pref = (const double*)(void*)(arena + o_cdm);
            double* item_f = (double*)(void*)(arena + o_itemf);

            Force4B_GpuCase1Kernel(num_proj, flat, halo, flat_stride, nitems_c,
                items, krowA, krowB, krow_halo, cdm_pref, item_f);
        }

#if OPENMX_GPU_HIP
        openmx_target_download(item_f, arena + o_itemf, sizeof(double) * 3U * (size_t)nitems_c);
#else
        Force_download(item_f, arena + o_itemf, sizeof(double) * 3U * (size_t)nitems_c);
#endif
        gpu_done=1;
        ForceGpu_ArenaFree(g->resources,arena);
        Force_gpu_pool_flush();
    }

    /* damping tail and accumulation (host, same math as the fused trace) */

f4b_capacity:
#if !OPENMX_GPU_HIP
    /* Release admission before the recovery collectives, including on OOM. */
    Force4B_ArchiveEnd(archive);
#endif
    Force4B_capacity(1,g,nitems,items,krowA,krowB,krow_halo,cdm_pref,item_f,gpu_done);

    for (p = 0; p < nitems; p++) {
        Force4B_GpuCase1Accumulate(vna, CDM0, item_atom[p], item_q[p],
            items[p].ian, items[p].jan, item_f + 3U * (size_t)p);
    }

    openmx_core_native_free(g->resources,item_f);
    openmx_core_native_free(g->resources,cdm_pref);
    openmx_core_native_free(g->resources,krow_halo);
    openmx_core_native_free(g->resources,krowB);
    openmx_core_native_free(g->resources,krowA);
    openmx_core_native_free(g->resources,item_q);
    openmx_core_native_free(g->resources,item_atom);
    openmx_core_native_free(g->resources,items);

    /* Force4B_GpuCase2Begin releases both archives before allocating
       the case-2 storage, also when the zero-item path above returns. */
}

/* Both full and one-centre batches use this identical contraction. */
static void Force4B_GpuCase2Kernel_Single(int num_proj, float* c2,
    size_t flat_stride, int nitems_c, const Force4BGpuItem* items,
    const size_t* pair_h_off, const size_t* pair_q_off,
    const double* cdm_scale, double* item_f)
{
    const int fp32 = 1 /* Preserve upstream float projector products. */;
#if OPENMX_GPU_HIP
#pragma omp target teams distribute thread_limit(128) firstprivate(fp32) is_device_ptr(c2, items, pair_h_off, pair_q_off, cdm_scale, item_f)
#else
#pragma acc parallel loop gang vector_length(128) \
    firstprivate(fp32) deviceptr(c2, items, pair_h_off, pair_q_off, cdm_scale, item_f)
#endif
    for (int pp = 0; pp < nitems_c; pp++) {
        const int ian = items[pp].ian;
        const int jan = items[pp].jan;
        const size_t cdm_off = items[pp].cdm_off;
        const size_t hb = pair_h_off[pp];
        const size_t qb = pair_q_off[pp];
        const int mn = ian * jan;
        double fx = 0.0, fy = 0.0, fz = 0.0;

#if OPENMX_GPU_HIP
#pragma omp parallel for reduction(+:fx,fy,fz)
#else
#pragma acc loop vector reduction(+:fx, fy, fz)
#endif
        for (int idx = 0; idx < mn; idx++) {
            const int m = idx / jan;
            const int n = idx - m * jan;
            const double w = cdm_scale[cdm_off + (size_t)idx];
            const float* h0 = c2 + hb + (size_t)m * (size_t)num_proj;
            const float* hx = c2 + flat_stride + hb + (size_t)m * (size_t)num_proj;
            const float* hy = c2 + 2U * flat_stride + hb + (size_t)m * (size_t)num_proj;
            const float* hz = c2 + 3U * flat_stride + hb + (size_t)m * (size_t)num_proj;
            const float* q0 = c2 + qb + (size_t)n * (size_t)num_proj;
            const float* qx = c2 + flat_stride + qb + (size_t)n * (size_t)num_proj;
            const float* qy = c2 + 2U * flat_stride + qb + (size_t)n * (size_t)num_proj;
            const float* qz = c2 + 3U * flat_stride + qb + (size_t)n * (size_t)num_proj;
            double sx = 0.0, sy = 0.0, sz = 0.0;

            for (int l = 0; l < num_proj; l++) {
                sx -= (fp32 ? (float)(hx[l] * q0[l]) : (double)hx[l] * (double)q0[l]) + (fp32 ? (float)(h0[l] * qx[l]) : (double)h0[l] * (double)qx[l]);
                sy -= (fp32 ? (float)(hy[l] * q0[l]) : (double)hy[l] * (double)q0[l]) + (fp32 ? (float)(h0[l] * qy[l]) : (double)h0[l] * (double)qy[l]);
                sz -= (fp32 ? (float)(hz[l] * q0[l]) : (double)hz[l] * (double)q0[l]) + (fp32 ? (float)(h0[l] * qz[l]) : (double)h0[l] * (double)qz[l]);
            }

            fx += w * sx;
            fy += w * sy;
            fz += w * sz;
        }

        item_f[3 * (size_t)pp + 0] = fx;
        item_f[3 * (size_t)pp + 1] = fy;
        item_f[3 * (size_t)pp + 2] = fz;
    }
}

static void Force4B_GpuCase2Kernel(int num_proj, float* c2,
    size_t flat_stride, int nitems_c, const Force4BGpuItem* items,
    const size_t* pair_h_off, const size_t* pair_q_off,
    const double* cdm_scale, double* item_f)
{
#if OPENMX_GPU_HIP
    void* admission = Force4B_GpuKernelAdmit();
    Force4B_GpuCase2Kernel_Single(num_proj,c2,flat_stride,nitems_c,items,pair_h_off,pair_q_off,cdm_scale,item_f);
    openmx_mgpu_release_devices(admission);
}

/* OPENMX_FORCE4B_CASE2_STREAM: auto/unset (-1) streams when the case-2
   archive is not resident; 0 disables streaming; 1 forces it for case 2.
   The parent OPENMX_FORCE4B_GPU switch always takes precedence.  Read on
   rank 0 and broadcast. */
#else
        Force4B_GpuCase2Kernel_Single(num_proj,c2,flat_stride,nitems_c,items,pair_h_off,pair_q_off,cdm_scale,item_f);
}

/* auto/unset: use streaming when the full batch does not fit;
   0: disable streaming; 1: force streaming for case 2.  The parent
   OPENMX_FORCE4B_GPU switch always takes precedence. */
#endif
static int Force4B_GpuCase2StreamMode(void)
{
#if OPENMX_GPU_HIP
    return openmx_env_flag_at(OPENMX_ENV_FORCE4B_CASE2_STREAM, -1);
}

/* centre mc: 4-direction stride, fused pairs, CDM count and arena layout */
#else
    /* -1: auto */
    return openmx_env_flag_at(OPENMX_ENV_FORCE4B_CASE2_STREAM, -1);
}
#endif
static void Force4B_GpuCase2Plan(int mc, Force4BCase2Plan* plan, size_t* row_off)
{
    const int gc = M2G[mc];
    const size_t num_proj = (size_t)(List_YOUSO[35] + 1)
        * (size_t)(List_YOUSO[35] + 1) * (size_t)List_YOUSO[34];
    int h, q, k;

    memset(plan, 0, sizeof(*plan));
    for (k = 0; k <= FNAN[gc]; k++) {
        if (row_off != NULL) row_off[k] = plan->stride;
        plan->stride += (size_t)Spe_Total_CNO[WhatSpecies[natn[gc][k]]] * num_proj;
    }
    for (h = 1; h <= FNAN[gc]; h++) {
        const int start_q = (Solver == 5 || Solver == 8 || Solver == 11) ? 0 : h;
        const int ian = Spe_Total_CNO[WhatSpecies[natn[gc][h]]];

        for (q = start_q; q <= FNAN[gc]; q++) {
            if (q == 0 || h == q || RMI1[mc][h][q] < 0) continue;
            plan->nitems++;
            plan->cdm_count += (size_t)ian
                * (size_t)Spe_Total_CNO[WhatSpecies[natn[gc][q]]];
        }
    }
    if (plan->nitems == 0) return;

    plan->c2 = Force_gpu_arena_off(&plan->bytes, 4U * plan->stride * sizeof(float));
    plan->items = Force_gpu_arena_off(&plan->bytes,
        (size_t)plan->nitems * sizeof(Force4BGpuItem));
    plan->hoff = Force_gpu_arena_off(&plan->bytes, (size_t)plan->nitems * sizeof(size_t));
    plan->qoff = Force_gpu_arena_off(&plan->bytes, (size_t)plan->nitems * sizeof(size_t));
    plan->cdm = Force_gpu_arena_off(&plan->bytes, plan->cdm_count * sizeof(double));
    plan->item_f = Force_gpu_arena_off(&plan->bytes, 3U * (size_t)plan->nitems * sizeof(double));
}

/* Called collectively after case 1.  The full batch is retained when it
   fits; otherwise each rank independently tries one fixed-size arena for
   its largest centre.  No allocation or MPI collective is needed inside
   the per-centre communication loop. */
static int Force4B_GpuCase2StreamBegin(OpenMXSolverInvocation *scratch, Force4BCase2Stream **output, int full_batch, int mode)
{
    int node_rank, node_ranks, mc, max_neighbors = 0, enabled = 0, enabled_ranks;
    int wanted = 0, wanted_ranks;
    size_t free_bytes = 0, total_bytes = 0, need = 0;
    unsigned long long reported, max_reported;
    size_t reserve = 0;

    if(*output)Force4B_GpuCase2StreamEnd(*output);
    if (scf_eigen_lib_flag != GPUSOLVER) return 0;
    if (!openmx_env_flag_at(OPENMX_ENV_FORCE4B_GPU, Force_gpu_stage_default())) return 0;
    if (mode == 0) return 0;

    OpenMXNativeResources *resources;
    Force4BCase2Stream *g=(Force4BCase2Stream*)ForceGpu_State(scratch,"force4b-case2-stream",sizeof(*g),&resources);
    g->resources=resources;
    Force4B_GpuCase2StreamEnd(g);
    *output=g;
    MPI_Comm *node_comm=ForceGpu_NodeComm(resources);

    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, node_comm);
    ForceGpu_CommAdopt(resources,node_comm);
    MPI_Comm_rank(*node_comm, &node_rank);
    MPI_Comm_size(*node_comm, &node_ranks);
#if OPENMX_GPU_HIP
    if (node_ranks < 1) node_ranks = 1;
#endif
    reserve = Force_gpu_node_reserve(node_ranks);
    Force_gpu_pool_flush();
    MPI_Barrier(*node_comm);

    if (!full_batch) {
        for (mc = 1; mc <= Matomnum; mc++) {
            Force4BCase2Plan plan;
            const int neighbors = FNAN[M2G[mc]] + 1;

            Force4B_GpuCase2Plan(mc, &plan, NULL);
            if (need < plan.bytes) need = plan.bytes;
            if (max_neighbors < neighbors) max_neighbors = neighbors;
        }
        wanted = need != 0;
        if (need != 0 && OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) == OPENMX_GPU_SUCCESS
            && free_bytes > reserve
            && need <= (free_bytes - reserve) / (size_t)node_ranks) {
            /* Unlike the mandatory full-batch allocations, a failed
               streaming claim still has the unchanged CPU path. */
            g->device = (char*)ForceGpu_Arena(g->resources,need);
            if (g->device != NULL) {
#if OPENMX_GPU_HIP
                g->host = (char*)ForceGpu_PinnedHost(g->resources,need, &g->host_pinned);
#else
                g->host = (char*)ForceGpu_Host(g->resources,1, need,1);
#endif
                g->row_off = (size_t*)ForceGpu_Host(g->resources,(size_t)max_neighbors, sizeof(size_t),1);
                if (g->host != NULL && g->row_off != NULL) {
                    g->capacity = need;
                    g->num_proj = (List_YOUSO[35] + 1) * (List_YOUSO[35] + 1) * List_YOUSO[34];
                    enabled = 1;
                } else {
                    Force4B_GpuCase2StreamEnd(g);
                }
            }
        }
    }
    reported = (unsigned long long)need;
    MPI_Reduce(&reported, &max_reported, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, (*node_comm));
    MPI_Reduce(&enabled, &enabled_ranks, 1, MPI_INT, MPI_SUM, 0, (*node_comm));
    MPI_Reduce(&wanted, &wanted_ranks, 1, MPI_INT, MPI_SUM, 0, (*node_comm));
    if (node_rank == 0 && wanted_ranks != 0 && 2 <= level_stdout) {
        fprintf(stderr,
            "Force4B GPU: streamed case 2 on %d/%d rank(s), %.1f MiB maximum per rank; "
            "CPU fallback on %d rank(s).\n",
            enabled_ranks, wanted_ranks, (double)max_reported / (1024.0 * 1024.0),
            wanted_ranks - enabled_ranks);
        fflush(stderr);
    }
    ForceGpu_CommFree(resources,node_comm);
    return enabled;
}

#if OPENMX_GPU_HIP
/* Prepare/evaluate one centre, but leave accumulation until the host has
   added its special pairs, matching the order of the full GPU batch.
   Returns 0 when this centre must use the CPU fused trace.  Called inside
   the case-2 communication loop: no MPI collective may appear here. */
#else
/* Prepare/evaluate one centre, but leave accumulation until the host has
   added its special pairs, matching the order of the full GPU batch. */
#endif
static int Force4B_GpuCase2StreamRun(Force4BCase2Stream *g, int mc, double***** CDM0, Type_DS_VNA***** DS_VNA)
{
    Force4BCase2Plan plan;
    const int gc = M2G[mc];
    Force4BGpuItem* items;
    size_t *hoff, *qoff;
    double* cdm;
    float* archive;
    int k, kk, h, q, p = 0;
    size_t cpos = 0;

    g->pending_items = 0;
    if (g->device == NULL) return 0;
    Force4B_GpuCase2Plan(mc, &plan, g->row_off);
    if (plan.nitems == 0) return 1;
    if (plan.bytes > g->capacity) return 0;

    archive = (float*)(void*)(g->host + plan.c2);
    items = (Force4BGpuItem*)(void*)(g->host + plan.items);
    hoff = (size_t*)(void*)(g->host + plan.hoff);
    qoff = (size_t*)(void*)(g->host + plan.qoff);
    cdm = (double*)(void*)(g->host + plan.cdm);
    for (kk = 0; kk <= 3; kk++) {
        for (k = 0; k <= FNAN[gc]; k++) {
            const int no = Spe_Total_CNO[WhatSpecies[natn[gc][k]]];
            int i, l;

            for (i = 0; i < no; i++) {
                const Type_DS_VNA* src = DS_VNA[kk][Matomnum + 1][k][i];
                float* dst = archive + (size_t)kk * plan.stride + g->row_off[k]
                    + (size_t)i * (size_t)g->num_proj;
                for (l = 0; l < g->num_proj; l++) dst[l] = (float)src[l];
            }
        }
    }
    for (h = 1; h <= FNAN[gc]; h++) {
        const int start_q = (Solver == 5 || Solver == 8 || Solver == 11) ? 0 : h;
        const int gh = natn[gc][h];
        const int mh = F_G2M[gh];
        const int hwan = WhatSpecies[gh];
        const int ian = Spe_Total_CNO[hwan];

        for (q = start_q; q <= FNAN[gc]; q++) {
            int gq, qwan, jan, kl, kl1, kl2, i, j;
            double pref, rcut, scale0;

            if (q == 0 || h == q) continue;
            kl = RMI1[mc][h][q];
            if (kl < 0) continue;
            gq = natn[gc][q];
            qwan = WhatSpecies[gq];
            jan = Spe_Total_CNO[qwan];
            kl1 = RMI1[mc][0][h];
            kl2 = RMI1[mc][0][q];
            pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q == h)
                ? ((SpinP_switch == 0) ? 2.0 : 1.0)
                : ((SpinP_switch == 0) ? 4.0 : 2.0);
            rcut = Spe_Atom_Cut1[hwan] + Spe_Atom_Cut1[qwan];
            scale0 = pref * dampingF(rcut, Dis[gh][kl]);
            items[p].cdm_off = cpos;
            items[p].k_off = 0;
            items[p].k_n = 0;
            items[p].ian = ian;
            items[p].jan = jan;
            hoff[p] = g->row_off[kl1];
            qoff[p] = g->row_off[kl2];
            for (i = 0; i < ian; i++) {
                const double* c0 = CDM0[0][mh][kl][i];
                const double* c1 = (SpinP_switch == 0) ? NULL : CDM0[1][mh][kl][i];
                for (j = 0; j < jan; j++)
                    cdm[cpos++] = scale0 * ((c1 == NULL) ? c0[j] : (c0[j] + c1[j]));
            }
            p++;
        }
    }
    if (p != plan.nitems || cpos != plan.cdm_count)
        Force4B_gpu_abort("Force4B GPU: inconsistent streamed case-2 batch.");

    /* The result is the last arena region and need not be uploaded. */
    Force_upload(g->device, g->host, plan.item_f);
    Force4B_GpuCase2Kernel(g->num_proj, (float*)(void*)(g->device + plan.c2),
        plan.stride, plan.nitems,
        (const Force4BGpuItem*)(const void*)(g->device + plan.items),
        (const size_t*)(const void*)(g->device + plan.hoff),
        (const size_t*)(const void*)(g->device + plan.qoff),
        (const double*)(const void*)(g->device + plan.cdm),
        (double*)(void*)(g->device + plan.item_f));
    Force_download(g->host + plan.item_f, g->device + plan.item_f,
        sizeof(double) * 3U * (size_t)plan.nitems);
    g->pending_items = plan.nitems;
    g->pending_f = plan.item_f;
    return 1;
}

#if OPENMX_GPU_HIP
/* right after the host dE of centre gc: prev + dE_host + item_f[0] + ...,
   the same addition order as the resident Case2Run */
#endif
static void Force4B_GpuCase2StreamAccumulate(Force4BCase2Stream *g, int gc)
{
    const double* item_f;
    int p;

    if (g->pending_items == 0) return;
    item_f = (const double*)(const void*)(g->host + g->pending_f);
    for (p = 0; p < g->pending_items; p++) {
        Gxyz[gc][41] += item_f[3U * (size_t)p + 0];
        Gxyz[gc][42] += item_f[3U * (size_t)p + 1];
        Gxyz[gc][43] += item_f[3U * (size_t)p + 2];
    }
    g->pending_items = 0;
}

/* the case-2 batch: all fused-eligible (h,q) pairs of every centre,
   reading the archived 4-direction stagings */
static void Force4B_GpuCase2Run(Force4BGpuContext *g, double***** CDM0)
{
    const int num_proj = g->num_proj;
    int Mc_AN, h_AN, q_AN;
    int nitems = 0;
    size_t cdm_count = 0;
    Force4BGpuItem* items;
    size_t* pair_h_off;
    size_t* pair_q_off;
    int* item_atom;
    double* cdm_scale;
    double* item_f;
    int p;
    size_t cpos = 0;

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];

        for (h_AN = 1; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int start_q_AN = (Solver == 5 || Solver == 8 || Solver == 11) ? 0 : h_AN;
            int ian = Spe_Total_CNO[WhatSpecies[natn[Gc_AN][h_AN]]];

            for (q_AN = start_q_AN; q_AN <= FNAN[Gc_AN]; q_AN++) {
                if (q_AN == 0 || h_AN == q_AN) continue;
                if (RMI1[Mc_AN][h_AN][q_AN] < 0) continue;
                nitems++;
                cdm_count += (size_t)ian * (size_t)Spe_Total_CNO[WhatSpecies[natn[Gc_AN][q_AN]]];
            }
        }
    }

    int gpu_done=nitems==0;

    items = (Force4BGpuItem*)ForceGpu_RequiredHost(g->resources,sizeof(Force4BGpuItem) * (size_t)nitems);
    pair_h_off = (size_t*)ForceGpu_RequiredHost(g->resources,sizeof(size_t) * (size_t)nitems);
    pair_q_off = (size_t*)ForceGpu_RequiredHost(g->resources,sizeof(size_t) * (size_t)nitems);
    item_atom = (int*)ForceGpu_RequiredHost(g->resources,sizeof(int) * (size_t)nitems);
    cdm_scale = (double*)ForceGpu_RequiredHost(g->resources,sizeof(double) * (cdm_count == 0 ? 1 : cdm_count));
    item_f = (double*)ForceGpu_RequiredHost(g->resources,sizeof(double) * 3U * (size_t)nitems);

    p = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        int Gc_AN = M2G[Mc_AN];

        for (h_AN = 1; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int start_q_AN = (Solver == 5 || Solver == 8 || Solver == 11) ? 0 : h_AN;
            int Gh_AN = natn[Gc_AN][h_AN];
            int Mh_AN = F_G2M[Gh_AN];
            int Hwan = WhatSpecies[Gh_AN];
            int ian = Spe_Total_CNO[Hwan];

            for (q_AN = start_q_AN; q_AN <= FNAN[Gc_AN]; q_AN++) {
                int Gq_AN, Qwan, jan, kl, kl1, kl2, i, j;
                double pref, rcut, scale0;

                if (q_AN == 0 || h_AN == q_AN) continue;
                kl = RMI1[Mc_AN][h_AN][q_AN];
                if (kl < 0) continue;

                Gq_AN = natn[Gc_AN][q_AN];
                Qwan = WhatSpecies[Gq_AN];
                jan = Spe_Total_CNO[Qwan];
                kl1 = RMI1[Mc_AN][0][h_AN];
                kl2 = RMI1[Mc_AN][0][q_AN];

                pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q_AN == h_AN)
                    ? ((SpinP_switch == 0) ? 2.0 : 1.0)
                    : ((SpinP_switch == 0) ? 4.0 : 2.0);
                rcut = Spe_Atom_Cut1[Hwan] + Spe_Atom_Cut1[Qwan];
                scale0 = pref * dampingF(rcut, Dis[Gh_AN][kl]);

                items[p].cdm_off = cpos;
                items[p].k_off = 0;
                items[p].k_n = 0;
                items[p].ian = ian;
                items[p].jan = jan;
                pair_h_off[p] = g->c2_off[g->mck_base[Mc_AN] + kl1];
                pair_q_off[p] = g->c2_off[g->mck_base[Mc_AN] + kl2];
                item_atom[p] = Mc_AN;

                for (i = 0; i < ian; i++) {
                    const double* c0 = CDM0[0][Mh_AN][kl][i];
                    const double* c1 = (SpinP_switch == 0) ? NULL : CDM0[1][Mh_AN][kl][i];

                    for (j = 0; j < jan; j++) {
                        cdm_scale[cpos++] = scale0 * ((c1 == NULL) ? c0[j] : (c0[j] + c1[j]));
                    }
                }
                p++;
            }
        }
    }

    if (p != nitems || cpos != cdm_count) {
        Force4B_gpu_abort("Force4B GPU: inconsistent case-2 batch.");
    }

#if OPENMX_GPU_HIP
    if(nitems && g->c2_dev){
        float* c2 = g->c2_dev;
#else
    Force4BArchiveLease *archive = NULL;
    if (nitems) Force4B_ArchiveBegin(g, 2, &archive);
    float* c2 = archive ? archive->first : g->c2_dev;
    if(nitems && c2){
#endif
        size_t flat_stride = g->c2_stride;
        const int nitems_c = nitems;
        const size_t cdm_c = (cdm_count == 0 ? 1 : cdm_count);
        size_t asz = 0;
        const size_t o_items = Force_gpu_arena_off(&asz, sizeof(Force4BGpuItem) * (size_t)nitems_c);
        const size_t o_hoff = Force_gpu_arena_off(&asz, sizeof(size_t) * (size_t)nitems_c);
        const size_t o_qoff = Force_gpu_arena_off(&asz, sizeof(size_t) * (size_t)nitems_c);
        const size_t o_cdm = Force_gpu_arena_off(&asz, sizeof(double) * cdm_c);
        const size_t o_itemf = Force_gpu_arena_off(&asz, sizeof(double) * 3U * (size_t)nitems_c);
        char* arena = (char*)ForceGpu_Arena(g->resources,asz);

        if(!arena)goto f4b_capacity;
#if OPENMX_GPU_HIP
        openmx_target_upload(arena + o_items, items, sizeof(Force4BGpuItem) * (size_t)nitems_c);
        openmx_target_upload(arena + o_hoff, pair_h_off, sizeof(size_t) * (size_t)nitems_c);
        openmx_target_upload(arena + o_qoff, pair_q_off, sizeof(size_t) * (size_t)nitems_c);
        openmx_target_upload(arena + o_cdm, cdm_scale, sizeof(double) * cdm_c);

        Force4B_GpuCase2Kernel(num_proj, g->c2_dev, g->c2_stride, nitems_c,
            (const Force4BGpuItem*)(const void*)(arena + o_items),
            (const size_t*)(const void*)(arena + o_hoff),
            (const size_t*)(const void*)(arena + o_qoff),
            (const double*)(const void*)(arena + o_cdm),
            (double*)(void*)(arena + o_itemf));

        openmx_target_download(item_f, arena + o_itemf, sizeof(double) * 3U * (size_t)nitems_c);
#else
        Force_upload(arena + o_items, items, sizeof(Force4BGpuItem) * (size_t)nitems_c);
        Force_upload(arena + o_hoff, pair_h_off, sizeof(size_t) * (size_t)nitems_c);
        Force_upload(arena + o_qoff, pair_q_off, sizeof(size_t) * (size_t)nitems_c);
        Force_upload(arena + o_cdm, cdm_scale, sizeof(double) * cdm_c);

        {
            const Force4BGpuItem* items = (const Force4BGpuItem*)(void*)(arena + o_items);
            const size_t* pair_h_off = (const size_t*)(void*)(arena + o_hoff);
            const size_t* pair_q_off = (const size_t*)(void*)(arena + o_qoff);
            const double* cdm_scale = (const double*)(void*)(arena + o_cdm);
            double* item_f = (double*)(void*)(arena + o_itemf);

            Force4B_GpuCase2Kernel(num_proj, c2, flat_stride, nitems_c,
                items, pair_h_off, pair_q_off, cdm_scale, item_f);
        }

        Force_download(item_f, arena + o_itemf, sizeof(double) * 3U * (size_t)nitems_c);
#endif /* OPENMX_GPU_HIP */
        gpu_done=1;
        ForceGpu_ArenaFree(g->resources,arena);
        Force_gpu_pool_flush();
    }

f4b_capacity:
#if !OPENMX_GPU_HIP
    Force4B_ArchiveEnd(archive);
#endif
    Force4B_capacity(2,g,nitems,items,pair_h_off,pair_q_off,NULL,cdm_scale,item_f,gpu_done);

    for (p = 0; p < nitems; p++) {
        int Gc_AN = M2G[item_atom[p]];

        Gxyz[Gc_AN][41] += item_f[3 * (size_t)p + 0];
        Gxyz[Gc_AN][42] += item_f[3 * (size_t)p + 1];
        Gxyz[Gc_AN][43] += item_f[3 * (size_t)p + 2];
    }

    openmx_core_native_free(g->resources,item_f);
    openmx_core_native_free(g->resources,cdm_scale);
    openmx_core_native_free(g->resources,item_atom);
    openmx_core_native_free(g->resources,pair_q_off);
    openmx_core_native_free(g->resources,pair_h_off);
    openmx_core_native_free(g->resources,items);
}

/* ------------------------------------------------------------------ */
/* Batched device evaluation of the scalar-relativistic Force_HNL
   traces.

   When every species is j-averaged (VPS_j_dependency==0) and no
   spin-orbit / LDA+U / constraint terms are active, both dHNL cases
   reduce to energy-weighted dot products over the nonlocal projector
   rows -- the same shape as the Force4B traces.  The q_AN==0 pairs of
   the first case and the damping corrections stay on the host.

   The MPI structure is untouched: the halo blocks received in the
   first-case communication loop and the per-atom second-case stagings
   are archived, and one batched kernel per case runs after the loops. */
/* ------------------------------------------------------------------ */

#include "openmx_force_hnl_gpu.h"

typedef OpenMXForceHnlRecoveryItem ForceHNLCapacityItem;
static void Force_HNL_capacity_kernel(size_t first,size_t count,const void *parameters,void *const v[],int gpu)
{
    const ForceHNLCapacityItem *items=v[0];const size_t *offset=v[1],*nlp_offset=v[2];
    const double *packed=openmx_gpu_task_ragged_data(v[1],count);
    const int *nlps=openmx_gpu_task_ragged_data(v[2],count);double *out=v[3];
    (void)first;(void)parameters;
#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for thread_limit(128) is_device_ptr(items,offset,nlp_offset,packed,nlps,out) if(gpu)
#else
#pragma acc parallel loop gang vector_length(128) deviceptr(items,offset,nlp_offset,packed,nlps,out) if(gpu)
#endif
    for(size_t row=0;row<count;row++){
        ForceHNLCapacityItem pr=items[row];const int mn=pr.ian*pr.jan;
        const double *data=packed+offset[row];double fx=0,fy=0,fz=0;
#if !OPENMX_GPU_HIP
#pragma acc loop vector reduction(+:fx,fy,fz)
#endif
        for(int idx=0;idx<mn;idx++){
            const int m=idx/pr.jan,n=idx%pr.jan;size_t at=mn;
            double sx=0,sy=0,sz=0;
            if(pr.kind==1){
                for(int k=0;k<pr.kn;k++){
                    int np=nlps[nlp_offset[row]+k];const double *ene=data+at;
                    const double *a1=ene+np+(size_t)m*np,*a2=a1+(size_t)pr.ian*np,*a3=a2+(size_t)pr.ian*np;
                    const double *b=ene+np+3*(size_t)pr.ian*np+(size_t)n*np;
                    double tx=0,ty=0,tz=0;
                    for(int l=0;l<np;l++){tx+=ene[l]*a1[l]*b[l];ty+=ene[l]*a2[l]*b[l];tz+=ene[l]*a3[l]*b[l];}
                    sx+=tx;sy+=ty;sz+=tz;at+=(size_t)np*(1+3*pr.ian+pr.jan);
                }
            }else{
                const int np=pr.nlp;const double *ene=data+at;
                const double *a0=ene+np+(size_t)m*np,*a1=a0+(size_t)pr.ian*np,*a2=a1+(size_t)pr.ian*np,*a3=a2+(size_t)pr.ian*np;
                const double *b0=ene+np+4*(size_t)pr.ian*np+(size_t)n*np,*b1=b0+(size_t)pr.jan*np,*b2=b1+(size_t)pr.jan*np,*b3=b2+(size_t)pr.jan*np;
                if(pr.h0==1){for(int l=0;l<np;l++){sx-=ene[l]*a0[l]*b1[l];sy-=ene[l]*a0[l]*b2[l];sz-=ene[l]*a0[l]*b3[l];}}
                else{
                    for(int l=0;l<np;l++){sx-=ene[l]*a1[l]*b0[l];sy-=ene[l]*a2[l]*b0[l];sz-=ene[l]*a3[l]*b0[l];}
                    if(pr.h0==0)for(int l=0;l<np;l++){sx-=ene[l]*a0[l]*b1[l];sy-=ene[l]*a0[l]*b2[l];sz-=ene[l]*a0[l]*b3[l];}
                }
            }
            fx+=data[idx]*sx;fy+=data[idx]*sy;fz+=data[idx]*sz;
        }
        out[3*row]=fx;out[3*row+1]=fy;out[3*row+2]=fz;
    }
}

#include "openmx_force_recovery.h"

#include "openmx_force_hnl_batch.h"

static int Force_HNL_GpuCase1Dispatch(ForceHnlBatchWork *work,const OpenMXForceHnlBatchView *view)
{
    ForceHNLGpuContext *g=work->g;
    const int nitems_c = (int)view->items;
    double *item_f = view->force;

    const double* flat = g->flat_dev;
    size_t halo_len = (g->halo_count == 0 ? 1 : g->halo_count);
    size_t ene_len = (work->energy_values == 0 ? 1 : work->energy_values);
    size_t flat_stride = g->flat_stride;
    size_t asz = 0;
    const size_t o_input = Force_gpu_arena_off(&asz, view->device_input_bytes);
    const size_t o_halo = Force_gpu_arena_off(&asz, sizeof(double) * halo_len);
    const size_t o_ene = Force_gpu_arena_off(&asz, sizeof(double) * ene_len);
    const size_t o_itemf = Force_gpu_arena_off(&asz, sizeof(double) * 3U * (size_t)nitems_c);
    char* arena = Force_HNL_BatchArena(work,asz);

    if(!arena)return 0;
    char *device_input = arena + o_input;
#if OPENMX_GPU_HIP
    openmx_target_upload(device_input, view->device_input, view->device_input_bytes);
    openmx_target_upload(arena + o_halo, g->halo, sizeof(double) * halo_len);
    openmx_target_upload(arena + o_ene, g->ene, sizeof(double) * ene_len);
#else
    Force_upload(device_input, view->device_input, view->device_input_bytes);
    Force_upload(arena + o_halo, g->halo, sizeof(double) * halo_len);
    Force_upload(arena + o_ene, g->ene, sizeof(double) * ene_len);
#endif

    {
        const Force4BGpuItem* items = (const Force4BGpuItem*)Force_HNL_BatchDeviceField(view, device_input, view->item);
        const size_t* krowA = (const size_t*)Force_HNL_BatchDeviceField(view, device_input, view->a);
        const size_t* krowB = (const size_t*)Force_HNL_BatchDeviceField(view, device_input, view->b);
        const int* krow_halo = (const int*)Force_HNL_BatchDeviceField(view, device_input, view->row_kind);
        const int* krow_ene = (const int*)Force_HNL_BatchDeviceField(view, device_input, view->energy);
        const int* krow_nlp = (const int*)Force_HNL_BatchDeviceField(view, device_input, view->projectors);
        const double* cdm_pref = (const double*)Force_HNL_BatchDeviceField(view, device_input, view->density);
        const double* halo = (const double*)(void*)(arena + o_halo);
        const double* ene = (const double*)(void*)(arena + o_ene);
        double* item_f = (double*)(void*)(arena + o_itemf);

#if OPENMX_GPU_HIP
#pragma omp target teams distribute thread_limit(128) is_device_ptr(items, krowA, krowB, krow_halo, krow_ene, krow_nlp, cdm_pref, halo, ene, item_f, flat)
#else
#pragma acc parallel loop gang vector_length(128) \
    deviceptr(items, krowA, krowB, krow_halo, krow_ene, krow_nlp, cdm_pref, halo, ene, item_f, flat)
#endif
        for (int pp = 0; pp < nitems_c; pp++) {
            const int ian = items[pp].ian;
            const int jan = items[pp].jan;
            const int k_off = items[pp].k_off;
            const int k_n = items[pp].k_n;
            const size_t cdm_off = items[pp].cdm_off;
            const int mn = ian * jan;
            double fx = 0.0, fy = 0.0, fz = 0.0;

#if OPENMX_GPU_HIP
            /* A team owns one atom pair; distribute orbital products
               across its lanes instead of serializing them in a lane. */
#pragma omp parallel for reduction(+:fx,fy,fz)
#else
#pragma acc loop vector reduction(+:fx, fy, fz)
#endif
            for (int idx = 0; idx < mn; idx++) {
                const int m = idx / jan;
                const int n = idx - m * jan;
                const double w = cdm_pref[cdm_off + (size_t)idx];
                double sx = 0.0, sy = 0.0, sz = 0.0;

                for (int kk = 0; kk < k_n; kk++) {
                    const int nlp = krow_nlp[k_off + kk];
                    const size_t abase = krowA[k_off + kk] + (size_t)m * (size_t)nlp;
                    const double* b0 = (krow_halo[k_off + kk]
                        ? (halo + krowB[k_off + kk])
                        : (flat + krowB[k_off + kk])) + (size_t)n * (size_t)nlp;
                    const double* a1 = flat + flat_stride + abase;
                    const double* a2 = flat + 2U * flat_stride + abase;
                    const double* a3 = flat + 3U * flat_stride + abase;
                    const double* el = ene + krow_ene[k_off + kk];
                    double tx = 0.0, ty = 0.0, tz = 0.0;

                    for (int l = 0; l < nlp; l++) {
                        tx += el[l] * a1[l] * b0[l];
                        ty += el[l] * a2[l] * b0[l];
                        tz += el[l] * a3[l] * b0[l];
                    }
                    sx += tx;
                    sy += ty;
                    sz += tz;
                }

                fx += w * sx;
                fy += w * sy;
                fz += w * sz;
            }

            item_f[3 * (size_t)pp + 0] = fx;
            item_f[3 * (size_t)pp + 1] = fy;
            item_f[3 * (size_t)pp + 2] = fz;
        }
    }

#if OPENMX_GPU_HIP
    openmx_target_download(item_f, arena + o_itemf, sizeof(double) * 3U * (size_t)nitems_c);
#else
    Force_download(item_f, arena + o_itemf, sizeof(double) * 3U * (size_t)nitems_c);
#endif
    Force_HNL_BatchRelease(work);

    return 1;
}

static int Force_HNL_GpuCase2Dispatch(ForceHnlBatchWork *work,const OpenMXForceHnlBatchView *view)
{
    ForceHNLGpuContext *g=work->g;
    const int nitems_c = (int)view->items;
    double *item_f = view->force;

    const double* flat = g->flat_dev;
    size_t c2_len = (g->c2_stride == 0 ? 4 : 4U * g->c2_stride);
    size_t ene_len = (work->energy_values == 0 ? 1 : work->energy_values);
    size_t c2_stride = g->c2_stride;
    size_t asz = 0;
    const size_t o_input = Force_gpu_arena_off(&asz, view->device_input_bytes);
    const size_t o_c2 = Force_gpu_arena_off(&asz, sizeof(double) * c2_len);
    const size_t o_ene = Force_gpu_arena_off(&asz, sizeof(double) * ene_len);
    const size_t o_itemf = Force_gpu_arena_off(&asz, sizeof(double) * 3U * (size_t)nitems_c);
    char* arena = Force_HNL_BatchArena(work,asz);

    if(!arena)return 0;
    char *device_input = arena + o_input;
#if OPENMX_GPU_HIP
    openmx_target_upload(device_input, view->device_input, view->device_input_bytes);
    openmx_target_upload(arena + o_c2, g->c2, sizeof(double) * c2_len);
    openmx_target_upload(arena + o_ene, g->ene, sizeof(double) * ene_len);
#else
    Force_upload(device_input, view->device_input, view->device_input_bytes);
    Force_upload(arena + o_c2, g->c2, sizeof(double) * c2_len);
    Force_upload(arena + o_ene, g->ene, sizeof(double) * ene_len);
#endif

    {
        const Force4BGpuItem* items = (const Force4BGpuItem*)Force_HNL_BatchDeviceField(view, device_input, view->item);
        const int* item_h0 = (const int*)Force_HNL_BatchDeviceField(view, device_input, view->row_kind);
        const int* item_nlp = (const int*)Force_HNL_BatchDeviceField(view, device_input, view->projectors);
        const int* item_ene = (const int*)Force_HNL_BatchDeviceField(view, device_input, view->energy);
        const size_t* item_a = (const size_t*)Force_HNL_BatchDeviceField(view, device_input, view->a);
        const size_t* item_b = (const size_t*)Force_HNL_BatchDeviceField(view, device_input, view->b);
        const double* cdm_pref = (const double*)Force_HNL_BatchDeviceField(view, device_input, view->density);
        const double* c2 = (const double*)(void*)(arena + o_c2);
        const double* ene = (const double*)(void*)(arena + o_ene);
        double* item_f = (double*)(void*)(arena + o_itemf);

#if OPENMX_GPU_HIP
#pragma omp target teams distribute thread_limit(128) is_device_ptr(items, item_h0, item_nlp, item_ene, item_a, item_b, cdm_pref, c2, ene, item_f, flat)
#else
#pragma acc parallel loop gang vector_length(128) \
    deviceptr(items, item_h0, item_nlp, item_ene, item_a, item_b, cdm_pref, c2, ene, item_f, flat)
#endif
        for (int pp = 0; pp < nitems_c; pp++) {
            const int ian = items[pp].ian;
            const int jan = items[pp].jan;
            const size_t cdm_off = items[pp].cdm_off;
            const int h0 = item_h0[pp];
            const int nlp = item_nlp[pp];
            const size_t a_off = item_a[pp];
            const size_t b_off = item_b[pp];
            const double* el = ene + item_ene[pp];
            const int mn = ian * jan;
            double fx = 0.0, fy = 0.0, fz = 0.0;

#if OPENMX_GPU_HIP
#pragma omp parallel for reduction(+:fx,fy,fz)
#else
#pragma acc loop vector reduction(+:fx, fy, fz)
#endif
            for (int idx = 0; idx < mn; idx++) {
                const int m = idx / jan;
                const int n = idx - m * jan;
                const double w = cdm_pref[cdm_off + (size_t)idx];
                double sx = 0.0, sy = 0.0, sz = 0.0;

                if (h0 == 1) {
                    /* -sum_l ene * <i|k>(0) * d<j|k>(dir) */
                    const double* a0 = flat + a_off + (size_t)m * (size_t)nlp;
                    const double* b1 = c2 + c2_stride + b_off + (size_t)n * (size_t)nlp;
                    const double* b2 = c2 + 2U * c2_stride + b_off + (size_t)n * (size_t)nlp;
                    const double* b3 = c2 + 3U * c2_stride + b_off + (size_t)n * (size_t)nlp;

                    for (int l = 0; l < nlp; l++) {
                        sx -= el[l] * a0[l] * b1[l];
                        sy -= el[l] * a0[l] * b2[l];
                        sz -= el[l] * a0[l] * b3[l];
                    }
                } else {
                    /* -sum_l ene * d<i|k>(dir) * <j|k>(0) */
                    const double* a1 = c2 + c2_stride + a_off + (size_t)m * (size_t)nlp;
                    const double* a2 = c2 + 2U * c2_stride + a_off + (size_t)m * (size_t)nlp;
                    const double* a3 = c2 + 3U * c2_stride + a_off + (size_t)m * (size_t)nlp;
                    const double* b0 = c2 + b_off + (size_t)n * (size_t)nlp;

                    for (int l = 0; l < nlp; l++) {
                        sx -= el[l] * a1[l] * b0[l];
                        sy -= el[l] * a2[l] * b0[l];
                        sz -= el[l] * a3[l] * b0[l];
                    }

                    if (h0 == 0) {
                        /* -sum_l ene * <i|k>(0) * d<j|k>(dir) */
                        const double* a0 = c2 + a_off + (size_t)m * (size_t)nlp;
                        const double* b1 = c2 + c2_stride + b_off + (size_t)n * (size_t)nlp;
                        const double* b2 = c2 + 2U * c2_stride + b_off + (size_t)n * (size_t)nlp;
                        const double* b3 = c2 + 3U * c2_stride + b_off + (size_t)n * (size_t)nlp;

                        for (int l = 0; l < nlp; l++) {
                            sx -= el[l] * a0[l] * b1[l];
                            sy -= el[l] * a0[l] * b2[l];
                            sz -= el[l] * a0[l] * b3[l];
                        }
                    }
                }

                fx += w * sx;
                fy += w * sy;
                fz += w * sz;
            }

            item_f[3 * (size_t)pp + 0] = fx;
            item_f[3 * (size_t)pp + 1] = fy;
            item_f[3 * (size_t)pp + 2] = fz;
        }
    }

    Force_download(item_f, arena + o_itemf, sizeof(double) * 3U * (size_t)nitems_c);
    if (work->profile) dtime(&work->time[2]);
    Force_HNL_BatchRelease(work);

    return 1;
}

static void Force_HNL_GpuCase1Run(ForceHNLGpuContext *g,double *****CDM0, const OpenMXElectronicViews *electronic)
{
    int rank;MPI_Comm_rank(mpi_comm_level1,&rank);
    Force_HNL_GpuCase1Run_Part(1,Matomnum+1,g,NULL,rank,CDM0, electronic);
}
static void Force_HNL_GpuCase2Run(ForceHNLGpuContext *g,double *****CDM0, const OpenMXElectronicViews *electronic)
{
    int rank;MPI_Comm_rank(mpi_comm_level1,&rank);
    Force_HNL_GpuCase2Run_Part(1,Matomnum+1,g,NULL,rank,CDM0, electronic);
}

void Force4B(const OpenMXVnaMatrixViews *vna, const OpenMXReciprocalViews *reciprocal, double***** CDM0, const OpenMXLocalBasisViews *local_basis, OpenMXSolverInvocation *scratch)
{
  double *****HVNA2=vna->HVNA2;
  double *****HVNA3=vna->HVNA3;
  double *****CntHVNA2=vna->CntHVNA2;
  double *****CntHVNA3=vna->CntHVNA3;
  Type_DS_VNA *****DS_VNA=vna->DS_VNA;
  Type_DS_VNA *****CntDS_VNA=vna->CntDS_VNA;
    /****************************************************
                        #4 of Force

              by the projector expansion of VNA
    ****************************************************/

    int Mc_AN, Gc_AN, Cwan, i, j, h_AN, q_AN, start_q_AN, Mq_AN;
    int jan, kl, Qwan, Gq_AN, Gh_AN, Mh_AN, Hwan, ian;
    int l1, l2, l3, l, LL, Mul1, Num_RVNA, tno0, ncp;
    int tno1, tno2, size1, size2, n, kk, po;
    int numprocs, myid, tag = 999, ID, IDS, IDR;
    int fan, jg, j0, jg0, Mj_AN0;
    int Original_Mc_AN, max_ODNloop;

    double rcutA, rcutB, rcut;
    double dEx, dEy, dEz, ene, pref;
    double Stime_atom, Etime_atom;
    double **HVNAx, **HVNAy, **HVNAz;
    double *****ActiveHVNA2, *****ActiveHVNA3;
    int* VNA_List;
    int* VNA_List2;
    Type_DS_VNA* tmp_array2;

    /* for OpenMP */
    int OMPID, Nthrds, Nprocs, Nloop, ODNloop;
    int *OneD2h_AN, *OneD2q_AN;
    double stime, etime;
    double stime1, etime1;

    MPI_Status stat;
    MPI_Request request;

    const int force_profile = openmx_env_flag_at(OPENMX_ENV_FORCE_PROFILE, 0);

    /* MPI */

    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);
  OpenMXProjectorTransfer projector_transfer = OpenMX_TransferBegin(mpi_comm_level1,numprocs,sizeof(Type_DS_VNA));
  int *send_progress=projector_transfer.buffers.sent;
  int *receive_progress=projector_transfer.buffers.received;

    dtime(&stime);

    /****************************
         allocation of arrays
    *****************************/

    VNA_List = OpenMX_Solver_Int(scratch,"Force4B:VNA_List",(List_YOUSO[34] * (List_YOUSO[35] + 1) + 2));
    VNA_List2 = OpenMX_Solver_Int(scratch,"Force4B:VNA_List2",(List_YOUSO[34] * (List_YOUSO[35] + 1) + 2));

    /* initialize the temporal array storing the force contribution */

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = F_M2G[Mc_AN];
        Gxyz[Gc_AN][41] = 0.0;
        Gxyz[Gc_AN][42] = 0.0;
        Gxyz[Gc_AN][43] = 0.0;
    }

    /*************************************************************
                   contraction of DS_VNA and HVNA2
    *************************************************************/

    if (Cnt_switch == 1 && ProExpn_VNA == 1) {

        Cont_Matrix2(DS_VNA[0], CntDS_VNA[0], local_basis);
        Cont_Matrix2(DS_VNA[1], CntDS_VNA[1], local_basis);
        Cont_Matrix2(DS_VNA[2], CntDS_VNA[2], local_basis);
        Cont_Matrix2(DS_VNA[3], CntDS_VNA[3], local_basis);

        Cont_Matrix3(HVNA2[1], CntHVNA2[1], local_basis);
        Cont_Matrix3(HVNA2[2], CntHVNA2[2], local_basis);
        Cont_Matrix3(HVNA2[3], CntHVNA2[3], local_basis);

        Cont_Matrix4(HVNA3[1], CntHVNA3[1], local_basis);
        Cont_Matrix4(HVNA3[2], CntHVNA3[2], local_basis);
        Cont_Matrix4(HVNA3[3], CntHVNA3[3], local_basis);
    }

    /*************************************************************
                    make VNA_List and VNA_List2
    *************************************************************/

    l = 0;
    for (i = 0; i <= List_YOUSO[35]; i++) { /* max L */
        for (j = 0; j < List_YOUSO[34]; j++) { /* # of radial projectors */
            VNA_List[l] = i;
            VNA_List2[l] = j;
            l++;
        }
    }

    Num_RVNA = List_YOUSO[34] * (List_YOUSO[35] + 1);
    tno2 = (List_YOUSO[35] + 1) * (List_YOUSO[35] + 1) * List_YOUSO[34];
    ActiveHVNA2 = (Cnt_switch == 0) ? HVNA2 : CntHVNA2;
    ActiveHVNA3 = (Cnt_switch == 0) ? HVNA3 : CntHVNA3;
    /*
     * The OpenACC Force4B path packs host-side dHVNA products into large
     * temporary arrays and copies them to the device for a scalar reduction.
     * In DC-LNO/GPUSOLVER runs many MPI ranks can share one GPU while GPUSOLVER
     * still owns most device memory, so these transient copies can exhaust
     * device memory.  Keep Force4B on the CPU trace path, which avoids those
     * device buffers and matches the original contraction.
     */
    const int use_force4b_fused = openmx_env_flag_at(OPENMX_ENV_FORCE4B_FUSED, 1);
#if !OPENMX_GPU_HIP
    Force4BHaloArena f4b_halo_arena = { NULL, 0, NULL, 0 };
#endif
    Force4BGpuContext *f4b_context=NULL;
    Force4BCase1Stream *f4b_case1_stream=NULL;
    Force4BCase1Turns *f4b_case1_turns=NULL;
    Force4BCase2Stream *f4b_case2_stream=NULL;
    int f4b_gpu = 0;
    int f4b_gpu_case1 = 0;
    int f4b_stream_case1 = 0;
    int f4b_turns_case1 = 0;
#if OPENMX_GPU_HIP
    int f4b_stream = 0;
    int f4b_gpu_case2 = 0;
    int f4b_case2_resident = 0;
    /* path modes, read collectively (auto = -1); in auto mode the O(N)
       solvers keep the earlier admission (Force4B_GpuOrderNLegacy) */
    const int f4b_ordern_legacy = Force4B_GpuOrderNLegacy();
    const int f4b_weak_fp64 = Force4B_GpuWeakFP64();
    int f4b_stream1_mode = Force4B_GpuCase1StreamMode();
    int f4b_turns1_mode = Force4B_GpuCase1TurnsMode();
    int f4b_stream_mode = Force4B_GpuCase2StreamMode();
    /* an O(N) solver on an FP64-weak GPU in auto mode: host trace only */
    const int f4b_host_only = f4b_ordern_legacy && f4b_weak_fp64 &&
        f4b_stream1_mode < 0 && f4b_turns1_mode < 0 && f4b_stream_mode < 0;

    if (f4b_ordern_legacy || f4b_weak_fp64) {
        if (f4b_stream1_mode < 0) f4b_stream1_mode = 0;
        if (f4b_turns1_mode < 0) f4b_turns1_mode = 0;
        if (f4b_stream_mode < 0) f4b_stream_mode = 0;
    }
#else
    const int stream_requested = Force4B_GpuCase1StreamMode() == 1;
    const int turns_requested = !stream_requested && Force4B_GpuCase1TurnsMode() == 1;
    int f4b_stream = 0;
    int f4b_gpu_case2 = 0;
    const int f4b_stream1_mode = 0;
    const int f4b_turns1_mode = 0;
    const int f4b_stream_mode = 0;
#endif /* OPENMX_GPU_HIP */

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("f4b-setup", etime - stime,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for part1 of force#4=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /*****************************************************
     if orbital optimization
     copy CntDS_VNA[0] into DS_VNA[0]
    *****************************************************/

    if (Cnt_switch == 1) {

        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

            Gc_AN = F_M2G[Mc_AN];
            Cwan = WhatSpecies[Gc_AN];
            tno0 = Spe_Total_CNO[Cwan];

            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                Gh_AN = natn[Gc_AN][h_AN];
                Hwan = WhatSpecies[Gh_AN];

                for (i = 0; i < tno0; i++) {

                    l = 0;
                    for (l1 = 0; l1 < Num_RVNA; l1++) {

                        l2 = 2 * VNA_List[l1];
                        for (l3 = 0; l3 <= l2; l3++) {
                            DS_VNA[0][Mc_AN][h_AN][i][l] = CntDS_VNA[0][Mc_AN][h_AN][i][l];
                            l++;
                        }
                    }
                }
            }
        }
    }

    /*****************************************************
       (1) pre-multiplying DS_VNA[kk] with ene
       (2) copy DS_VNA[kk] or CntDS_VNA[kk] into DS_VNA[kk]
    *****************************************************/

    dtime(&stime);

#pragma omp parallel shared(CntDS_VNA, DS_VNA, Cnt_switch, reciprocal, VNA_List2, VNA_List, Num_RVNA, natn, FNAN, Spe_Total_CNO, WhatSpecies, F_M2G, Matomnum) private(kk, OMPID, Nthrds, Nprocs, Gc_AN, Cwan, tno0, Mc_AN, h_AN, Gh_AN, Hwan, i, l, l1, LL, Mul1, ene, l2, l3)
    {

        /* get info. on OpenMP */

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();
        Nprocs = omp_get_num_procs();

        for (kk = 1; kk <= 3; kk++) {
            for (Mc_AN = (OMPID * Matomnum / Nthrds + 1); Mc_AN < ((OMPID + 1) * Matomnum / Nthrds + 1); Mc_AN++) {

                Gc_AN = F_M2G[Mc_AN];
                Cwan = WhatSpecies[Gc_AN];
                tno0 = Spe_Total_CNO[Cwan];

                for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                    Gh_AN = natn[Gc_AN][h_AN];
                    Hwan = WhatSpecies[Gh_AN];

                    for (i = 0; i < tno0; i++) {

                        l = 0;
                        for (l1 = 0; l1 < Num_RVNA; l1++) {

                            LL = VNA_List[l1];
                            Mul1 = VNA_List2[l1];

                            ene = openmx_radial_value3(&reciprocal->neutral_energies,Hwan,LL,Mul1);
                            l2 = 2 * VNA_List[l1];

                            if (Cnt_switch == 0) {
                                for (l3 = 0; l3 <= l2; l3++) {
                                    DS_VNA[kk][Mc_AN][h_AN][i][l] = ene * DS_VNA[kk][Mc_AN][h_AN][i][l];
                                    l++;
                                }
                            }

                            else {
                                for (l3 = 0; l3 <= l2; l3++) {
                                    DS_VNA[kk][Mc_AN][h_AN][i][l] = ene * CntDS_VNA[kk][Mc_AN][h_AN][i][l];
                                    l++;
                                }
                            }
                        }
                    }

                } /* h_AN */
            } /* Mc_AN */
        } /* kk */

    } /* #pragma omp parallel */

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("f4b-premul", etime - stime,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for part2 of force#4=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /* Batched device path for the fused case-1/case-2 traces: the halo
       blocks and case-2 stagings are archived during the unchanged MPI
       loops, and one kernel per case runs afterwards. */

    if (use_force4b_fused) {
#if OPENMX_GPU_HIP
        /* Auto priorities: case 1 resident > rank turns > streaming > CPU.
           Device residency is per rank, so TurnsBegin and StreamBegin
           (collective) run on every fused rank. */
        const int force_case1_deferred = f4b_stream1_mode == 1 || f4b_turns1_mode == 1;
        f4b_gpu = f4b_host_only ? 0 : Force4B_GpuBegin(scratch, &f4b_context, DS_VNA, force_case1_deferred, f4b_stream_mode == 1,
            f4b_ordern_legacy && !force_case1_deferred && f4b_stream_mode != 1, &vna->projectors);
        f4b_gpu_case1 = f4b_gpu && !force_case1_deferred;
        f4b_turns_case1 = Force4B_GpuCase1TurnsBegin(scratch, &f4b_case1_turns, f4b_gpu_case1,
            f4b_stream1_mode, f4b_turns1_mode, CDM0);
        f4b_stream_case1 = Force4B_GpuCase1StreamBegin(scratch, &f4b_case1_stream,
            f4b_gpu_case1 || f4b_turns_case1, f4b_stream1_mode);
#else
        const int defer_case1 = stream_requested || turns_requested;
        f4b_gpu = Force4B_GpuBegin(scratch, &f4b_context, DS_VNA, defer_case1, 0, &vna->projectors);
        f4b_gpu_case1 = f4b_gpu && !defer_case1;
        if (stream_requested)
            f4b_stream_case1 = Force4B_GpuCase1StreamBegin(scratch, &f4b_case1_stream, 0, 1);
        if (turns_requested)
            f4b_turns_case1 = Force4B_GpuCase1TurnsBegin(scratch, &f4b_case1_turns, 0, 0, 1, CDM0);
#endif
    }

    /*****************************************}**********************
        THE FIRST CASE:
        In case of I=i or I=j
        for d [ \sum_k <i|k>ek<k|j> ]/dRI
    ****************************************************************/

    /*******************************************************
     *******************************************************
        multiplying overlap integrals WITH COMMUNICATION
     *******************************************************
     *******************************************************/

    MPI_Barrier(mpi_comm_level1);
    dtime(&stime);

    for (ID = 0; ID < numprocs; ID++) {
        send_progress[ID] = 0;
        receive_progress[ID] = 0;
    }

    const int wire_projectors = (List_YOUSO[35] + 1) * (List_YOUSO[35] + 1) * List_YOUSO[34];
    do {

        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            /******************************
                   sending of the data
            ******************************/

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS])) {

                n = send_progress[IDS];
                Mc_AN = Snd_MAN[IDS][n];
                Gc_AN = Snd_GAN[IDS][n];
                tno1 = Spe_Total_NO[WhatSpecies[Gc_AN]];
                size1 = openmx_force_vna_halo_count(FNAN[Gc_AN], tno1, wire_projectors);
                if (size1 < 0) Force4B_gpu_abort("Force4B: halo exceeds the MPI count range.");
                const float *send = openmx_force_vna_atom_span(&vna->projectors,
                    Mc_AN, Mc_AN + 1, (size_t)size1);
                if (!send && size1 != 0) Force4B_gpu_abort("Force4B: invalid local projector span.");
                MPI_Isend(send, size1, MPI_Type_DS_VNA, IDS, tag, mpi_comm_level1, &request);
            }

            /******************************
                receiving of the block data
            ******************************/

            if (0 < (F_Rcv_Num[IDR] - receive_progress[IDR])) {

                n = receive_progress[IDR];
                Original_Mc_AN = F_TopMAN[IDR] + n;
                Gc_AN = Rcv_GAN[IDR][n];
                tno1 = Spe_Total_NO[WhatSpecies[Gc_AN]];
                size2 = openmx_force_vna_halo_count(FNAN[Gc_AN], tno1, wire_projectors);
                if (size2 < 0) Force4B_gpu_abort("Force4B: halo exceeds the MPI count range.");
                tmp_array2 = NULL;
                const int halo = Original_Mc_AN - Matomnum;
                if (size2 != 0 && halo >= 1 && halo <= MatomnumF && tno1 == Spe_Total_CNO[WhatSpecies[Gc_AN]]) {
                    if (f4b_turns_case1)
                        tmp_array2 = f4b_case1_turns->halo_host + f4b_case1_turns->halo_off[halo];
                    else if (f4b_gpu_case1 && f4b_context->halo_host)
                        tmp_array2 = f4b_context->halo_host + f4b_context->halo_off[f4b_context->halo_base[halo]];
                }
                if (!tmp_array2)
                    tmp_array2 = OpenMX_TransferBuffer(&projector_transfer, OPENMX_EXCHANGE_RECEIVE, size2);
                MPI_Recv(tmp_array2, size2, MPI_Type_DS_VNA, IDR, tag, mpi_comm_level1, &stat);
                int received = 0;
                MPI_Get_count(&stat, MPI_Type_DS_VNA, &received);
                if (received != size2) Force4B_gpu_abort("Force4B: inconsistent packed halo size.");

                if (f4b_gpu_case1) {
                    Force4B_GpuArchiveHalo(f4b_context, tmp_array2, tno1, Original_Mc_AN, Gc_AN);
                } else if (f4b_turns_case1) {
                    Force4B_GpuCase1TurnsArchive(f4b_case1_turns, tmp_array2, tno1, Original_Mc_AN);
                } else {
                    size_t offset = 0;
                    for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                        for (i = 0; i < tno1; i++) {
                            memcpy(DS_VNA[0][Matomnum + 1][h_AN][i], tmp_array2 + offset,
                                   (size_t)wire_projectors * sizeof(*tmp_array2));
                            offset += (size_t)wire_projectors;
                        }
                    }
                    if (f4b_stream_case1)
                        Force4B_GpuCase1StreamSource(f4b_case1_stream, Original_Mc_AN, CDM0, DS_VNA);
                }

                /* A remote atom is always a non-self pair. The batch paths
                   own its contribution, including their CPU recovery. */
                if (!f4b_gpu_case1 && !f4b_turns_case1 && !f4b_stream_case1) {
#if !OPENMX_GPU_HIP
                    Force4BHaloPlan f4b_plan;
                    Force4B_halo_plan_build(&f4b_plan, &f4b_halo_arena, Original_Mc_AN, Gc_AN, use_force4b_fused);
#endif
#pragma omp parallel shared(use_force4b_fused, List_YOUSO, time_per_atom, Gxyz, CDM0, SpinP_switch, DS_VNA, RMI1, Original_Mc_AN, IDR, Rcv_GAN, receive_progress, Spe_Total_CNO, F_G2M, natn, FNAN, WhatSpecies, M2G, Matomnum, ActiveHVNA2, ActiveHVNA3) private(Stime_atom, Etime_atom, dEx, dEy, dEz, Gc_AN, Mc_AN, Cwan, fan, h_AN, Gh_AN, Mh_AN, Hwan, ian, n, jg, j0, jg0, Mj_AN0, q_AN, Gq_AN, Mq_AN, Qwan, jan, kl, HVNAx, HVNAy, HVNAz, i, j, pref)
                    {

                        /* allocation of array */

                        HVNAx = OpenMX_Solver_AlignedRealMatrix(scratch,"Force4B:HVNAx",List_YOUSO[7],List_YOUSO[7]);
                        HVNAy = OpenMX_Solver_AlignedRealMatrix(scratch,"Force4B:HVNAy",List_YOUSO[7],List_YOUSO[7]);
                        HVNAz = OpenMX_Solver_AlignedRealMatrix(scratch,"Force4B:HVNAz",List_YOUSO[7],List_YOUSO[7]);
                        Force4BSimd f4b_simd;
                        Force4B_simd_prepare(scratch, &f4b_simd);

#if !OPENMX_GPU_HIP
                        /* phase A of the host path: the received blocks, each
                           prepared once, against every atom's derivative blocks */
                        if (f4b_plan.valid) {
                            int kl;
#pragma omp for schedule(dynamic,1)
                            for (kl = 0; kl < f4b_plan.kl_count; kl++) {
                                Force4B_halo_bucket(&f4b_plan, kl, DS_VNA, &f4b_simd);
                            }
                        }
#endif
#pragma omp for schedule(static)
                        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

                            dtime(&Stime_atom);

                            dEx = 0.0;
                            dEy = 0.0;
                            dEz = 0.0;

                            Gc_AN = M2G[Mc_AN];
                            Cwan = WhatSpecies[Gc_AN];
                            fan = FNAN[Gc_AN];

                            h_AN = 0;
                            Gh_AN = natn[Gc_AN][h_AN];
                            Mh_AN = F_G2M[Gh_AN];
                            Hwan = WhatSpecies[Gh_AN];
                            ian = Spe_Total_CNO[Hwan];

                            n = receive_progress[IDR];
                            jg = Rcv_GAN[IDR][n];

                            for (j0 = 0; j0 <= fan; j0++) {

                                jg0 = natn[Gc_AN][j0];
                                Mj_AN0 = F_G2M[jg0];

                                if (Original_Mc_AN != Mj_AN0) {
                                    continue;
                                }

                                q_AN = j0;
                                Gq_AN = natn[Gc_AN][q_AN];
                                Mq_AN = F_G2M[Gq_AN];
                                Qwan = WhatSpecies[Gq_AN];
                                jan = Spe_Total_CNO[Qwan];
                                kl = RMI1[Mc_AN][h_AN][q_AN];

                                if (use_force4b_fused && q_AN != 0) {
#if OPENMX_GPU_HIP
                                    Force4B_case1_trace_fused(vna, Mc_AN, Gc_AN, q_AN,
                                        CDM0, DS_VNA, &dEx, &dEy, &dEz, &f4b_simd);
#else
                                    if (f4b_plan.valid && !f4b_plan.failed) {
                                        Force4B_halo_trace(&f4b_plan, vna, Mc_AN, Gc_AN, q_AN, CDM0, &f4b_simd, &dEx, &dEy, &dEz);
                                    } else {
                                        Force4B_case1_trace_fused(vna, Mc_AN, Gc_AN, q_AN,
                                            CDM0, DS_VNA, &dEx, &dEy, &dEz, &f4b_simd);
                                    }
#endif
                                    continue;
                                }

                                dHVNA(vna, 0, Mc_AN, h_AN, q_AN, DS_VNA, ActiveHVNA2, ActiveHVNA3, HVNAx, HVNAy, HVNAz);

                                /* contribution of force = Trace(CDM0*dH) */

                                if (SpinP_switch == 0) {

                                    pref = (q_AN == h_AN) ? 2.0 : 4.0;

                                    for (i = 0; i < ian; i++) {
                                        double* cdm0_row = CDM0[0][Mh_AN][kl][i];
                                        double* hvnax_row = HVNAx[i];
                                        double* hvnay_row = HVNAy[i];
                                        double* hvnaz_row = HVNAz[i];

                                        for (j = 0; j < jan; j++) {
                                            double cdm = pref * cdm0_row[j];
                                            dEx += cdm * hvnax_row[j];
                                            dEy += cdm * hvnay_row[j];
                                            dEz += cdm * hvnaz_row[j];
                                        }
                                    }
                                }

                                else {

                                    pref = (q_AN == h_AN) ? 1.0 : 2.0;

                                    for (i = 0; i < ian; i++) {
                                        double* cdm0_row = CDM0[0][Mh_AN][kl][i];
                                        double* cdm1_row = CDM0[1][Mh_AN][kl][i];
                                        double* hvnax_row = HVNAx[i];
                                        double* hvnay_row = HVNAy[i];
                                        double* hvnaz_row = HVNAz[i];

                                        for (j = 0; j < jan; j++) {
                                            double cdm = pref * (cdm0_row[j] + cdm1_row[j]);
                                            dEx += cdm * hvnax_row[j];
                                            dEy += cdm * hvnay_row[j];
                                            dEz += cdm * hvnaz_row[j];
                                        }
                                    }
                                }
                            } /* j0 */

                            /* force from #4B */

                            Gxyz[Gc_AN][41] += dEx;
                            Gxyz[Gc_AN][42] += dEy;
                            Gxyz[Gc_AN][43] += dEz;

                            /* timing */
                            dtime(&Etime_atom);
                            time_per_atom[Gc_AN] += Etime_atom - Stime_atom;

                        } /* Mc_AN */

                        /* freeing of array */

                    } /* #pragma omp parallel */
#if !OPENMX_GPU_HIP
                    Force4B_halo_plan_free(&f4b_plan);
#endif
                }

                /********************************************
                  increment of receive_progress[IDR]
                ********************************************/

                receive_progress[IDR]++;

            } /* if ( 0<(F_Snd_Num[IDS]-send_progress[IDS]) ) */

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS])) {

                MPI_Wait(&request, &stat);
                 /* freeing of array */

                /********************************************
                     increment of send_progress[IDS]
                ********************************************/

                send_progress[IDS]++;
            }

        } /* ID */

        /*****************************************************
          check whether all the communications have finished
        *****************************************************/

        po = 0;
        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS]))
                po += F_Snd_Num[IDS] - send_progress[IDS];
            if (0 < (F_Rcv_Num[IDR] - receive_progress[IDR]))
                po += F_Rcv_Num[IDR] - receive_progress[IDR];
        }

    } while (po != 0);

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("f4b-case1-r", etime - stime,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for part3 of force#4=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /*******************************************************
     *******************************************************
        THE FIRST CASE:
        multiplying overlap integrals WITHOUT COMMUNICATION
     *******************************************************
     *******************************************************/

    dtime(&stime);

    if (f4b_stream_case1) {
        for (int source = 1; source <= Matomnum; source++)
            Force4B_GpuCase1StreamSource(f4b_case1_stream, source, CDM0, DS_VNA);
    }

    {
#pragma omp parallel shared(use_force4b_fused, time_per_atom, Gxyz, CDM0, SpinP_switch, DS_VNA, RMI1, FNAN, Spe_Total_CNO, WhatSpecies, F_G2M, natn, M2G, Matomnum, List_YOUSO, ActiveHVNA2, ActiveHVNA3) private(HVNAx, HVNAy, HVNAz, Mc_AN, Stime_atom, Etime_atom, dEx, dEy, dEz, Gc_AN, h_AN, Gh_AN, Mh_AN, Hwan, ian, q_AN, Gq_AN, Mq_AN, Qwan, jan, kl, i, j, pref)
        {

            /* allocation of array */

            HVNAx = OpenMX_Solver_AlignedRealMatrix(scratch,"Force4B:HVNAx",List_YOUSO[7],List_YOUSO[7]);
            HVNAy = OpenMX_Solver_AlignedRealMatrix(scratch,"Force4B:HVNAy",List_YOUSO[7],List_YOUSO[7]);
            HVNAz = OpenMX_Solver_AlignedRealMatrix(scratch,"Force4B:HVNAz",List_YOUSO[7],List_YOUSO[7]);
            Force4BSimd f4b_simd;
            Force4B_simd_prepare(scratch, &f4b_simd);

#pragma omp for schedule(static)
            for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

                dtime(&Stime_atom);

                dEx = 0.0;
                dEy = 0.0;
                dEz = 0.0;

                Gc_AN = M2G[Mc_AN];
                h_AN = 0;
                Gh_AN = natn[Gc_AN][h_AN];
                Mh_AN = F_G2M[Gh_AN];
                Hwan = WhatSpecies[Gh_AN];
                ian = Spe_Total_CNO[Hwan];

#if !OPENMX_GPU_HIP
                /* host path: every fused local q of this atom shares each k block */
                int f4b_tiled_q = 0, f4b_qi = 0;
                if (use_force4b_fused && !f4b_gpu_case1 && !f4b_stream_case1 && !f4b_turns_case1)
                    f4b_tiled_q = Force4B_case1_local_tiled(Mc_AN, Gc_AN, CDM0, DS_VNA, &f4b_simd);
#endif
                for (q_AN = h_AN; q_AN <= FNAN[Gc_AN]; q_AN++) {

                    Gq_AN = natn[Gc_AN][q_AN];
                    Mq_AN = F_G2M[Gq_AN];

                    if (Mq_AN <= Matomnum) {

                        Qwan = WhatSpecies[Gq_AN];
                        jan = Spe_Total_CNO[Qwan];
                        kl = RMI1[Mc_AN][h_AN][q_AN];

                        if (use_force4b_fused && q_AN != 0) {
                            if (!f4b_gpu_case1 && !f4b_stream_case1 && !f4b_turns_case1) {
#if OPENMX_GPU_HIP
                                Force4B_case1_trace_fused(vna, Mc_AN, Gc_AN, q_AN,
                                    CDM0, DS_VNA, &dEx, &dEy, &dEz, &f4b_simd);
#else
                                if (f4b_tiled_q > 0) {
                                    Force4B_case1_finish(vna, Mc_AN, Gc_AN, q_AN, CDM0, f4b_simd.q_force + 3 * f4b_qi, &dEx, &dEy, &dEz);
                                    f4b_qi++;
                                } else {
                                    Force4B_case1_trace_fused(vna, Mc_AN, Gc_AN, q_AN,
                                        CDM0, DS_VNA, &dEx, &dEy, &dEz, &f4b_simd);
                                }
#endif
                            }
                            continue;
                        }

                        dHVNA(vna, 0, Mc_AN, h_AN, q_AN, DS_VNA, ActiveHVNA2, ActiveHVNA3, HVNAx, HVNAy, HVNAz);

                        if (SpinP_switch == 0) {

                            pref = (q_AN == h_AN) ? 2.0 : 4.0;

                            for (i = 0; i < ian; i++) {
                                double* cdm0_row = CDM0[0][Mh_AN][kl][i];
                                double* hvnax_row = HVNAx[i];
                                double* hvnay_row = HVNAy[i];
                                double* hvnaz_row = HVNAz[i];

                                for (j = 0; j < jan; j++) {
                                    double cdm = pref * cdm0_row[j];
                                    dEx += cdm * hvnax_row[j];
                                    dEy += cdm * hvnay_row[j];
                                    dEz += cdm * hvnaz_row[j];
                                }
                            }
                        }

                        /* else */

                        else {

                            pref = (q_AN == h_AN) ? 1.0 : 2.0;

                            for (i = 0; i < ian; i++) {
                                double* cdm0_row = CDM0[0][Mh_AN][kl][i];
                                double* cdm1_row = CDM0[1][Mh_AN][kl][i];
                                double* hvnax_row = HVNAx[i];
                                double* hvnay_row = HVNAy[i];
                                double* hvnaz_row = HVNAz[i];

                                for (j = 0; j < jan; j++) {
                                    double cdm = pref * (cdm0_row[j] + cdm1_row[j]);
                                    dEx += cdm * hvnax_row[j];
                                    dEy += cdm * hvnay_row[j];
                                    dEz += cdm * hvnaz_row[j];
                                }
                            }
                        }
                    }
                }

                /* force from #4B */

                Gxyz[Gc_AN][41] += dEx;
                Gxyz[Gc_AN][42] += dEy;
                Gxyz[Gc_AN][43] += dEz;

                /* timing */
                dtime(&Etime_atom);
                time_per_atom[Gc_AN] += Etime_atom - Stime_atom;

            } /* Mc_AN */

            /* freeing of array */

        } /* #pragma omp parallel */
    }

    /* batched device evaluation of every skipped fused case-1 trace */
    if (f4b_gpu_case1) {
        Force4B_GpuCase1Run(f4b_context, vna, CDM0);
    }
    if (f4b_stream_case1) {
        Force4B_GpuCase1StreamAccumulate(f4b_case1_stream, vna, CDM0);
        Force4B_GpuCase1StreamEnd(f4b_case1_stream);
    }
#if OPENMX_GPU_HIP
    /* Release every concurrent case-1 allocation before admitting a
       cached-halo rank turn, and keep case 2 out of the turn lifetime.
       TurnsRun is collective on the ranks of one GPU, so every fused rank
       calls it whatever its own resident decision was. */
    if (f4b_gpu) Force4B_GpuCase2Begin(f4b_context, 0);
    if (use_force4b_fused) Force4B_GpuCase1TurnsRun(f4b_case1_turns, vna, CDM0, DS_VNA);
    if (f4b_gpu) {
        f4b_case2_resident = Force4B_GpuCase2Begin(f4b_context, f4b_stream_mode != 1);
    }
#else
    /* Every participant waits for its wave, including ranks using the CPU.
       The case-2 device archive starts after the rank turns are finished. */
    if (turns_requested) Force4B_GpuCase1TurnsRun(f4b_case1_turns, vna, CDM0, DS_VNA);
    if (f4b_gpu) f4b_gpu = Force4B_GpuCase2Begin(f4b_context, 1);
    int *f4b_run_start = NULL, f4b_run_count = 0;
#endif

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("f4b-case1-l", etime - stime,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for part4 of force#4=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /*************************************************************
       THE SECOND CASE:
       In case of I=k with I!=i and I!=j
       d [ \sum_k <i|k>ek<k|j> ]/dRI
    *************************************************************/

    /************************************************************
       MPI communication of DS_VNA whose basis part is not located
       on own site but projector part is located on own site.
    ************************************************************/

    MPI_Barrier(mpi_comm_level1);
    dtime(&stime);

    OpenMXVnaCase2Exchange case2 = {
        .topology = {
            .local_count = Matomnum,
            .neighbour_capacity = List_YOUSO[8] + 1,
            .local_atom = M2G,
            .force_index = F_G2M,
            .species = WhatSpecies,
            .orbitals = Spe_Total_CNO,
            .neighbour_count = FNAN,
            .neighbours = natn,
            .sent_atoms = F_Snd_Num,
            .received_atoms = F_Rcv_Num,
            .receive_start = F_TopMAN,
            .sent_local = Snd_MAN,
            .centre = Pro_Snd_GAtom,
            .source_atom = Pro_Snd_MAtom,
            .source_neighbour = Pro_Snd_LAtom,
            .target_neighbour = Pro_Snd_LAtom2
        },
        .transfer = &projector_transfer,
        .datatype = MPI_Type_DS_VNA,
        .rank = myid,
        .peers = numprocs,
        .tag = tag,
        .projectors = wire_projectors
    };
    OpenMX_VnaCase2Begin(&case2, scratch);
    double case2_exchange_time = 0.0;
    if (force_profile) {
        dtime(&etime1);
        case2_exchange_time = etime1 - stime;
    }

    max_ODNloop = 1;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];
        i = (FNAN[Gc_AN] + 1) * (FNAN[Gc_AN] + 2);
        if (max_ODNloop < i) {
            max_ODNloop = i;
        }
    }

#if OPENMX_GPU_HIP
    if (use_force4b_fused) {
        f4b_stream = Force4B_GpuCase2StreamBegin(scratch, &f4b_case2_stream, f4b_case2_resident, f4b_stream_mode);
    }
#endif
    OneD2h_AN = OpenMX_Solver_Int(scratch,"Force4B:OneD2h_AN",max_ODNloop);
    OneD2q_AN = OpenMX_Solver_Int(scratch,"Force4B:OneD2q_AN",max_ODNloop);

    for (Mc_AN = 1; Mc_AN <= Max_Matomnum; Mc_AN++) {

        dtime(&Stime_atom);

        dtime(&stime1);

        if (Mc_AN <= Matomnum)
            Gc_AN = M2G[Mc_AN];
        else
            Gc_AN = 0;

        OpenMX_VnaCase2Stage(&case2, Mc_AN, &vna->projectors);

        dtime(&etime1);
        if (force_profile) case2_exchange_time += etime1 - stime1;
        if (myid == 0 && measure_time) {
            printf("Time for part5A of force#4=%18.5f\n", etime1 - stime1);
            fflush(stdout);
        }

        dtime(&stime1);

        if (Mc_AN <= Matomnum) {

#if OPENMX_GPU_HIP
            f4b_gpu_case2 = f4b_case2_resident;
#else
            f4b_gpu_case2 = f4b_gpu && f4b_stream_mode != 1;
#endif
            if (f4b_gpu_case2) {
                Force4B_GpuArchiveCase2(f4b_context, DS_VNA, Mc_AN, Gc_AN);
            } else if (f4b_stream) {
                f4b_gpu_case2 = Force4B_GpuCase2StreamRun(f4b_case2_stream, Mc_AN, CDM0, DS_VNA);
            }

            /* one-dimensionalize the h_AN and q_AN loops */

#if !OPENMX_GPU_HIP
            if (f4b_run_start == NULL) f4b_run_start = OpenMX_Solver_Int(scratch, "Force4B:runs", (size_t)List_YOUSO[8] + 2);
#endif
            ODNloop = 0;
            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                if (Solver == 5 || Solver == 8 || Solver == 11)
                    start_q_AN = 0;
                else
                    start_q_AN = h_AN;

                for (q_AN = start_q_AN; q_AN <= FNAN[Gc_AN]; q_AN++) {

                    kl = RMI1[Mc_AN][h_AN][q_AN];

                    if (0 <= kl) {
                        OneD2h_AN[ODNloop] = h_AN;
                        OneD2q_AN[ODNloop] = q_AN;
                        ODNloop++;
                    }
                }
            }

#if !OPENMX_GPU_HIP
            /* the runs of equal h_AN of the pair list: the tiles of the host path */
            f4b_run_count = 0;
            for (Nloop = 0; Nloop < ODNloop; Nloop++) {
                if (Nloop == 0 || OneD2h_AN[Nloop] != OneD2h_AN[Nloop - 1]) f4b_run_start[f4b_run_count++] = Nloop;
            }
            f4b_run_start[f4b_run_count] = ODNloop;
#endif
            dEx = 0.0;
            dEy = 0.0;
            dEz = 0.0;

            {
#if OPENMX_GPU_HIP
#if !defined(__NVCOMPILER) || NVHPC_VERSION >= 250000
                #pragma omp parallel shared(use_force4b_fused,ODNloop,OneD2h_AN,OneD2q_AN,Mc_AN,Gc_AN,CDM0,SpinP_switch,DS_VNA,RMI1,Spe_Total_CNO,WhatSpecies,F_G2M,natn,FNAN,List_YOUSO,Solver,ActiveHVNA2,ActiveHVNA3) private(HVNAx,HVNAy,HVNAz,i,j,h_AN,Gh_AN,Mh_AN,Hwan,ian,q_AN,Gq_AN,Mq_AN,Qwan,jan,kl,Nloop,pref) reduction(+:dEx,dEy,dEz)
#endif
#else
#if NVHPC_VERSION >= 250000
                #pragma omp parallel shared(use_force4b_fused,ODNloop,OneD2h_AN,OneD2q_AN,Mc_AN,Gc_AN,CDM0,SpinP_switch,DS_VNA,RMI1,Spe_Total_CNO,WhatSpecies,F_G2M,natn,FNAN,List_YOUSO,Solver,ActiveHVNA2,ActiveHVNA3) private(HVNAx,HVNAy,HVNAz,i,j,h_AN,Gh_AN,Mh_AN,Hwan,ian,q_AN,Gq_AN,Mq_AN,Qwan,jan,kl,Nloop,pref) reduction(+:dEx,dEy,dEz)
#endif
#endif
                {

                    /* allocation of arrays */

                    HVNAx = OpenMX_Solver_AlignedRealMatrix(scratch,"Force4B:HVNAx",List_YOUSO[7],List_YOUSO[7]);
                    HVNAy = OpenMX_Solver_AlignedRealMatrix(scratch,"Force4B:HVNAy",List_YOUSO[7],List_YOUSO[7]);
                    HVNAz = OpenMX_Solver_AlignedRealMatrix(scratch,"Force4B:HVNAz",List_YOUSO[7],List_YOUSO[7]);
                    Force4BSimd f4b_simd;
                    Force4B_simd_prepare(scratch, &f4b_simd);

#if OPENMX_GPU_HIP
#pragma omp for schedule(static)
                    for (Nloop = 0; Nloop < ODNloop; Nloop++) {

                        /* get h_AN and q_AN */

                        h_AN = OneD2h_AN[Nloop];
                        q_AN = OneD2q_AN[Nloop];

                        /* set informations on h_AN */

                        Gh_AN = natn[Gc_AN][h_AN];
                        Mh_AN = F_G2M[Gh_AN];
                        Hwan = WhatSpecies[Gh_AN];
                        ian = Spe_Total_CNO[Hwan];

                        /* set informations on q_AN */

                        Gq_AN = natn[Gc_AN][q_AN];
                        Mq_AN = F_G2M[Gq_AN];
                        Qwan = WhatSpecies[Gq_AN];
                        jan = Spe_Total_CNO[Qwan];
                        kl = RMI1[Mc_AN][h_AN][q_AN];

                        if (0 <= kl) {

                            if (use_force4b_fused && h_AN != 0 && q_AN != 0 && h_AN != q_AN) {
                                if (!f4b_gpu_case2) {
                                    Force4B_case2_trace_fused(Mc_AN, Gc_AN, h_AN, q_AN,
                                        CDM0, DS_VNA, &dEx, &dEy, &dEz, &f4b_simd);
                                }
                                continue;
                            }

                            dHVNA(vna, 1, Mc_AN, h_AN, q_AN, DS_VNA, ActiveHVNA2, ActiveHVNA3, HVNAx, HVNAy, HVNAz);

                            /* contribution of force = Trace(CDM0*dH) */

                            /* spin non-polarization */

                            if (SpinP_switch == 0) {

                                pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q_AN == h_AN) ? 2.0 : 4.0;

                                for (i = 0; i < ian; i++) {
                                    double* cdm0_row = CDM0[0][Mh_AN][kl][i];
                                    double* hvnax_row = HVNAx[i];
                                    double* hvnay_row = HVNAy[i];
                                    double* hvnaz_row = HVNAz[i];

                                    for (j = 0; j < jan; j++) {
                                        double cdm = pref * cdm0_row[j];
                                        dEx += cdm * hvnax_row[j];
                                        dEy += cdm * hvnay_row[j];
                                        dEz += cdm * hvnaz_row[j];
                                    }
                                }
                            }

                            /* else */

                            else {

                                pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q_AN == h_AN) ? 1.0 : 2.0;

                                for (i = 0; i < ian; i++) {
                                    double* cdm0_row = CDM0[0][Mh_AN][kl][i];
                                    double* cdm1_row = CDM0[1][Mh_AN][kl][i];
                                    double* hvnax_row = HVNAx[i];
                                    double* hvnay_row = HVNAy[i];
                                    double* hvnaz_row = HVNAz[i];

                                    for (j = 0; j < jan; j++) {
                                        double cdm = pref * (cdm0_row[j] + cdm1_row[j]);
                                        dEx += cdm * hvnax_row[j];
                                        dEy += cdm * hvnay_row[j];
                                        dEz += cdm * hvnaz_row[j];
                                    }
                                }
                            }

                        } /* if (0<=kl) */

                    } /* Nloop */
#else
                    const int f4b_tiled = f4b_simd.mode != OPENMX_HOST_SIMD_LEGACY && f4b_simd.lanes != NULL
                        && use_force4b_fused && !f4b_gpu_case2;
                    if (f4b_tiled) {
                        const int tile = f4b_simd.tile, tiles = (f4b_run_count + tile - 1) / tile;
                        int t;
#pragma omp for schedule(dynamic,1)
                        for (t = 0; t < tiles; t++) {
                            const int first_run = t * tile;
                            Force4B_case2_tiled(vna, Mc_AN, Gc_AN, CDM0, DS_VNA, ActiveHVNA2, ActiveHVNA3, HVNAx, HVNAy, HVNAz,
                                &f4b_simd, OneD2h_AN, OneD2q_AN, f4b_run_start, first_run,
                                first_run + tile < f4b_run_count ? first_run + tile : f4b_run_count, &dEx, &dEy, &dEz);
                        }
                    } else {
#pragma omp for schedule(static)
                    for (Nloop = 0; Nloop < ODNloop; Nloop++) {

                        /* get h_AN and q_AN */

                        h_AN = OneD2h_AN[Nloop];
                        q_AN = OneD2q_AN[Nloop];

                        /* set informations on h_AN */

                        Gh_AN = natn[Gc_AN][h_AN];
                        Mh_AN = F_G2M[Gh_AN];
                        Hwan = WhatSpecies[Gh_AN];
                        ian = Spe_Total_CNO[Hwan];

                        /* set informations on q_AN */

                        Gq_AN = natn[Gc_AN][q_AN];
                        Mq_AN = F_G2M[Gq_AN];
                        Qwan = WhatSpecies[Gq_AN];
                        jan = Spe_Total_CNO[Qwan];
                        kl = RMI1[Mc_AN][h_AN][q_AN];

                        if (0 <= kl) {

                            if (use_force4b_fused && h_AN != 0 && q_AN != 0 && h_AN != q_AN) {
                                if (!f4b_gpu_case2) {
                                    Force4B_case2_trace_fused(Mc_AN, Gc_AN, h_AN, q_AN,
                                        CDM0, DS_VNA, &dEx, &dEy, &dEz, &f4b_simd);
                                }
                                continue;
                            }

                            dHVNA(vna, 1, Mc_AN, h_AN, q_AN, DS_VNA, ActiveHVNA2, ActiveHVNA3, HVNAx, HVNAy, HVNAz);

                            /* contribution of force = Trace(CDM0*dH) */

                            /* spin non-polarization */

                            if (SpinP_switch == 0) {

                                pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q_AN == h_AN) ? 2.0 : 4.0;

                                for (i = 0; i < ian; i++) {
                                    double* cdm0_row = CDM0[0][Mh_AN][kl][i];
                                    double* hvnax_row = HVNAx[i];
                                    double* hvnay_row = HVNAy[i];
                                    double* hvnaz_row = HVNAz[i];

                                    for (j = 0; j < jan; j++) {
                                        double cdm = pref * cdm0_row[j];
                                        dEx += cdm * hvnax_row[j];
                                        dEy += cdm * hvnay_row[j];
                                        dEz += cdm * hvnaz_row[j];
                                    }
                                }
                            }

                            /* else */

                            else {

                                pref = ((Solver == 5 || Solver == 8 || Solver == 11) || q_AN == h_AN) ? 1.0 : 2.0;

                                for (i = 0; i < ian; i++) {
                                    double* cdm0_row = CDM0[0][Mh_AN][kl][i];
                                    double* cdm1_row = CDM0[1][Mh_AN][kl][i];
                                    double* hvnax_row = HVNAx[i];
                                    double* hvnay_row = HVNAy[i];
                                    double* hvnaz_row = HVNAz[i];

                                    for (j = 0; j < jan; j++) {
                                        double cdm = pref * (cdm0_row[j] + cdm1_row[j]);
                                        dEx += cdm * hvnax_row[j];
                                        dEy += cdm * hvnay_row[j];
                                        dEz += cdm * hvnaz_row[j];
                                    }
                                }
                            }

                        } /* if (0<=kl) */

                    } /* Nloop */
                    } /* untiled */
#endif /* OPENMX_GPU_HIP */

                    /* freeing of arrays */

                } /* #pragma omp parallel */
            }

            /* force from #4B */

            Gxyz[Gc_AN][41] += dEx;
            Gxyz[Gc_AN][42] += dEy;
            Gxyz[Gc_AN][43] += dEz;
            if (f4b_stream && f4b_gpu_case2) {
                Force4B_GpuCase2StreamAccumulate(f4b_case2_stream, Gc_AN);
            }

            /* timing */
            dtime(&Etime_atom);
            time_per_atom[Gc_AN] += Etime_atom - Stime_atom;

        } /* if (Mc_AN<=Matomnum) */

        dtime(&etime1);
        if (myid == 0 && measure_time) {
            printf("Time for part5B of force#4=%18.5f\n", etime1 - stime1);
            fflush(stdout);
        }

    } /* Mc_AN */

    /* batched device evaluation of every skipped fused case-2 trace */
    if (f4b_gpu) {
#if OPENMX_GPU_HIP
        if (f4b_case2_resident) Force4B_GpuCase2Run(f4b_context, CDM0);
#else
        if (f4b_stream_mode != 1) Force4B_GpuCase2Run(f4b_context, CDM0);
#endif
        Force4B_GpuEnd(f4b_context);
    }
    Force4B_GpuCase2StreamEnd(f4b_case2_stream);

    if (2 <= level_stdout) {
        for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
            Gc_AN = M2G[Mc_AN];
            printf("<Force>  force(4B) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                myid, Mc_AN, Gc_AN, Gxyz[Gc_AN][41], Gxyz[Gc_AN][42], Gxyz[Gc_AN][43]);
            fflush(stdout);
        }
    }

    dtime(&etime);
    if (force_profile) {
        Force_profile_report("f4b-case2", etime - stime,
            mpi_comm_level1, myid, numprocs);
        Force_profile_report("f4b-case2-x", case2_exchange_time,
            mpi_comm_level1, myid, numprocs);
    }
    if (myid == 0 && measure_time) {
        printf("Time for part5 of force#4=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];

        if (2 <= level_stdout) {
            printf("<Force>  force(4B) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                myid, Mc_AN, Gc_AN, Gxyz[Gc_AN][41], Gxyz[Gc_AN][42], Gxyz[Gc_AN][43]);
            fflush(stdout);
        }

        Gxyz[Gc_AN][17] += Gxyz[Gc_AN][41];
        Gxyz[Gc_AN][18] += Gxyz[Gc_AN][42];
        Gxyz[Gc_AN][19] += Gxyz[Gc_AN][43];
    }

    /***********************************
              freeing of arrays
    ************************************/

#if !OPENMX_GPU_HIP
  Force4B_halo_arena_free(&f4b_halo_arena);
#endif
  OpenMX_TransferEnd(&projector_transfer);
}

#include "openmx_force_projectors.h"

void dHVNA(const OpenMXVnaMatrixViews *vna, int where_flag, int Mc_AN, int h_AN, int q_AN,
    Type_DS_VNA***** DS_VNA1,
    double***** TmpHVNA2, double***** TmpHVNA3,
    double** Hx, double** Hy, double** Hz)
{
    const int fp32 = 1 /* Preserve upstream float projector products. */;
    int i, j, k, m, n, l, kg, kan, so, deri_kind;
    int ig, ian, jg, jan, kl, kl1, kl2, Rni, Rnj;
    int wakg, l1, l2, l3, Gc_AN, Mi_AN, Mj_AN, Mj_AN2, num_projectors;
    double sumx, sumy, sumz, ene, rcuti, rcutj, rcut;
    double tmpx, tmpy, tmpz, dmp, deri_dmp, tmp;
    double dx, dy, dz, x0, y0, z0, x1, y1, z1, r;
    double PFp, PFm, ene_p, ene_m;
    double sumx0, sumy0, sumz0;
    double sumx1, sumy1, sumz1;
    double sumx2, sumy2, sumz2;
    int L, LL, Mul1, Num_RVNA;

    Num_RVNA = List_YOUSO[34] * (List_YOUSO[35] + 1);
    num_projectors = (List_YOUSO[35] + 1) * (List_YOUSO[35] + 1) * List_YOUSO[34];

    /****************************************************
     start calc.
    ****************************************************/

    Gc_AN = M2G[Mc_AN];
    ig = natn[Gc_AN][h_AN];
    Rni = ncn[Gc_AN][h_AN];
    Mi_AN = F_G2M[ig];
    ian = Spe_Total_CNO[WhatSpecies[ig]];
    rcuti = Spe_Atom_Cut1[WhatSpecies[ig]];

    jg = natn[Gc_AN][q_AN];
    Rnj = ncn[Gc_AN][q_AN];
    Mj_AN = F_G2M[jg];
    jan = Spe_Total_CNO[WhatSpecies[jg]];
    rcutj = Spe_Atom_Cut1[WhatSpecies[jg]];

    rcut = rcuti + rcutj;
    kl = RMI1[Mc_AN][h_AN][q_AN];
    dmp = dampingF(rcut, Dis[ig][kl]);

    for (m = 0; m < ian; m++) {
        for (n = 0; n < jan; n++) {
            Hx[m][n] = 0.0;
            Hy[m][n] = 0.0;
            Hz[m][n] = 0.0;
        }
    }

    /****************************************************
      two-center integral with orbitals on one-center

      in case of h_AN==0 && q_AN==0
    ****************************************************/

    if (h_AN == 0 && q_AN == 0 && where_flag == 0) {

// #pragma acc kernels
// #pragma acc loop independent
        for (k = 1; k <= FNAN[Gc_AN]; k++) {
// #pragma acc loop independent
            for (m = 0; m < ian; m++) {
// #pragma acc loop independent
                for (n = 0; n < jan; n++) {
// #pragma acc atomic update
                    Hx[m][n] += TmpHVNA2[1][Mc_AN][k][m][n];
// #pragma acc atomic update
                    Hy[m][n] += TmpHVNA2[2][Mc_AN][k][m][n];
// #pragma acc atomic update
                    Hz[m][n] += TmpHVNA2[3][Mc_AN][k][m][n];
                }
            }
        }
    }

    /****************************************************
      two-center integral with orbitals on one-center

      in case of h_AN==q_AN && h_AN!=0
    ****************************************************/

    else if (h_AN == q_AN && h_AN != 0) {

        kl = RMI1[Mc_AN][h_AN][0];

        for (m = 0; m < ian; m++) {
            for (n = 0; n < jan; n++) {

                Hx[m][n] = -TmpHVNA3[1][Mc_AN][h_AN][m][n];
                Hy[m][n] = -TmpHVNA3[2][Mc_AN][h_AN][m][n];
                Hz[m][n] = -TmpHVNA3[3][Mc_AN][h_AN][m][n];
            }
        }
    }

    /****************************************************
               two and three center integrals
               with orbitals on two-center
    ****************************************************/

    else {

        if (h_AN == 0) {

            /****************************************************
                                 dH*ep*H
            ****************************************************/

            for (k = 0; k <= FNAN[Gc_AN]; k++) {

                kg = natn[Gc_AN][k];
                wakg = WhatSpecies[kg];
                kl = RMI1[Mc_AN][q_AN][k];

                /****************************************************
                                     non-local part
                ****************************************************/

                if (0 <= kl && where_flag == 0) {

                    if (Mj_AN <= Matomnum)
                        Mj_AN2 = Mj_AN;
                    else
                        Mj_AN2 = Matomnum + 1;
// #pragma acc kernels
// #pragma acc loop independent
                    for (m = 0; m < ian; m++) {
// #pragma acc loop independent
                        for (n = 0; n < jan; n++) {

                            sumx = 0.0;
                            sumy = 0.0;
                            sumz = 0.0;

// #pragma acc loop reduction(+:sumx) reduction(+:sumy) reduction(+:sumz)
                            for (l = 0; l < num_projectors; l++) {
                                sumx += fp32 ? (float)(DS_VNA1[1][Mc_AN][k][m][l] * DS_VNA1[0][Mj_AN2][kl][n][l])
                                                 : (double)DS_VNA1[1][Mc_AN][k][m][l] * (double)DS_VNA1[0][Mj_AN2][kl][n][l];
                                sumy += fp32 ? (float)(DS_VNA1[2][Mc_AN][k][m][l] * DS_VNA1[0][Mj_AN2][kl][n][l])
                                                 : (double)DS_VNA1[2][Mc_AN][k][m][l] * (double)DS_VNA1[0][Mj_AN2][kl][n][l];
                                sumz += fp32 ? (float)(DS_VNA1[3][Mc_AN][k][m][l] * DS_VNA1[0][Mj_AN2][kl][n][l])
                                                 : (double)DS_VNA1[3][Mc_AN][k][m][l] * (double)DS_VNA1[0][Mj_AN2][kl][n][l];
                            }

// #pragma acc atomic update
                            Hx[m][n] += sumx;
// #pragma acc atomic update
                            Hy[m][n] += sumy;
// #pragma acc atomic update
                            Hz[m][n] += sumz;

                        } /* n */
                    } /* m */

                } /* if */

            } /* k */

            /****************************************************
                                   H*ep*dH
            ****************************************************/

            /* non-local part */

            if (q_AN == 0) {

// #pragma acc kernels
// #pragma acc loop independent
                for (m = 0; m < ian; m++) {
// #pragma acc loop independent
                    for (n = m; n < jan; n++) {

                        tmpx = Hx[m][n] + Hx[n][m];
                        Hx[m][n] = tmpx;
                        Hx[n][m] = tmpx;

                        tmpy = Hy[m][n] + Hy[n][m];
                        Hy[m][n] = tmpy;
                        Hy[n][m] = tmpy;

                        tmpz = Hz[m][n] + Hz[n][m];
                        Hz[m][n] = tmpz;
                        Hz[n][m] = tmpz;
                    }
                }

            }

            else if (where_flag == 1) {

                kg = natn[Gc_AN][0];
                wakg = WhatSpecies[kg];

                /****************************************************
                                     non-local part
                ****************************************************/
// #pragma acc kernels
// #pragma acc loop independent
                for (m = 0; m < ian; m++) {
// #pragma acc loop independent
                    for (n = 0; n < jan; n++) {

                        sumx = 0.0;
                        sumy = 0.0;
                        sumz = 0.0;

                        if (Mj_AN <= Matomnum) {
                            Mj_AN2 = Mj_AN;
                            kl = RMI1[Mc_AN][q_AN][0];
                        } else {
                            Mj_AN2 = Matomnum + 1;
                            kl = RMI1[Mc_AN][0][q_AN];
                        }

// #pragma acc loop reduction(-:sumx) reduction(-:sumy) reduction(-:sumz)
                        for (l = 0; l < num_projectors; l++) {
                            sumx -= fp32 ? (float)(DS_VNA1[0][Mc_AN][0][m][l] * DS_VNA1[1][Mj_AN2][kl][n][l])
                                             : (double)DS_VNA1[0][Mc_AN][0][m][l] * (double)DS_VNA1[1][Mj_AN2][kl][n][l];
                            sumy -= fp32 ? (float)(DS_VNA1[0][Mc_AN][0][m][l] * DS_VNA1[2][Mj_AN2][kl][n][l])
                                             : (double)DS_VNA1[0][Mc_AN][0][m][l] * (double)DS_VNA1[2][Mj_AN2][kl][n][l];
                            sumz -= fp32 ? (float)(DS_VNA1[0][Mc_AN][0][m][l] * DS_VNA1[3][Mj_AN2][kl][n][l])
                                             : (double)DS_VNA1[0][Mc_AN][0][m][l] * (double)DS_VNA1[3][Mj_AN2][kl][n][l];
                        }

// #pragma acc atomic update
                        Hx[m][n] += sumx;
// #pragma acc atomic update
                        Hy[m][n] += sumy;
// #pragma acc atomic update
                        Hz[m][n] += sumz;
                    }
                }
            }

        } /* if (h_AN==0) */

        else {

            /****************************************************
                                 dH*ep*H
            ****************************************************/

            kg = natn[Gc_AN][0];
            wakg = WhatSpecies[kg];
            kl1 = RMI1[Mc_AN][0][h_AN];
            kl2 = RMI1[Mc_AN][0][q_AN];

            /****************************************************
                               non-local part
            ****************************************************/
// #pragma acc kernels
// #pragma acc loop independent
            for (m = 0; m < ian; m++) {
// #pragma acc loop independent
                for (n = 0; n < jan; n++) {

                    sumx = 0.0;
                    sumy = 0.0;
                    sumz = 0.0;
// #pragma acc loop reduction(-:sumx) reduction(-:sumy) reduction(-:sumz)
                    for (l = 0; l < num_projectors; l++) {
                        sumx -= fp32 ? (float)(DS_VNA1[1][Matomnum + 1][kl1][m][l] * DS_VNA1[0][Matomnum + 1][kl2][n][l])
                                         : (double)DS_VNA1[1][Matomnum + 1][kl1][m][l] * (double)DS_VNA1[0][Matomnum + 1][kl2][n][l];
                        sumy -= fp32 ? (float)(DS_VNA1[2][Matomnum + 1][kl1][m][l] * DS_VNA1[0][Matomnum + 1][kl2][n][l])
                                         : (double)DS_VNA1[2][Matomnum + 1][kl1][m][l] * (double)DS_VNA1[0][Matomnum + 1][kl2][n][l];
                        sumz -= fp32 ? (float)(DS_VNA1[3][Matomnum + 1][kl1][m][l] * DS_VNA1[0][Matomnum + 1][kl2][n][l])
                                         : (double)DS_VNA1[3][Matomnum + 1][kl1][m][l] * (double)DS_VNA1[0][Matomnum + 1][kl2][n][l];
                    }

                    Hx[m][n] = sumx;
                    Hy[m][n] = sumy;
                    Hz[m][n] = sumz;
                }
            }

            /****************************************************
                                 H*ep*dH
            ****************************************************/

            if (q_AN != 0) {

                kg = natn[Gc_AN][0];
                wakg = WhatSpecies[kg];
                kl1 = RMI1[Mc_AN][0][h_AN];
                kl2 = RMI1[Mc_AN][0][q_AN];

                /****************************************************
                                    non-local part
                ****************************************************/
// #pragma acc kernels
// #pragma acc loop independent
                for (m = 0; m < ian; m++) {
// #pragma acc loop independent
                    for (n = 0; n < jan; n++) {

                        sumx = 0.0;
                        sumy = 0.0;
                        sumz = 0.0;
// #pragma acc loop reduction(-:sumx) reduction(-:sumy) reduction(-:sumz)
                        for (l = 0; l < num_projectors; l++) {
                            sumx -= fp32 ? (float)(DS_VNA1[0][Matomnum + 1][kl1][m][l] * DS_VNA1[1][Matomnum + 1][kl2][n][l])
                                             : (double)DS_VNA1[0][Matomnum + 1][kl1][m][l] * (double)DS_VNA1[1][Matomnum + 1][kl2][n][l];
                            sumy -= fp32 ? (float)(DS_VNA1[0][Matomnum + 1][kl1][m][l] * DS_VNA1[2][Matomnum + 1][kl2][n][l])
                                             : (double)DS_VNA1[0][Matomnum + 1][kl1][m][l] * (double)DS_VNA1[2][Matomnum + 1][kl2][n][l];
                            sumz -= fp32 ? (float)(DS_VNA1[0][Matomnum + 1][kl1][m][l] * DS_VNA1[3][Matomnum + 1][kl2][n][l])
                                             : (double)DS_VNA1[0][Matomnum + 1][kl1][m][l] * (double)DS_VNA1[3][Matomnum + 1][kl2][n][l];
                        }
// #pragma acc atomic update
                        Hx[m][n] += sumx;
// #pragma acc atomic update
                        Hy[m][n] += sumy;
// #pragma acc atomic update
                        Hz[m][n] += sumz;
                    }
                }
            }
        }
    }

    /****************************************************
                  contribution by dampingF
    ****************************************************/

    /* Qij * dH/dx  */

    for (m = 0; m < ian; m++) {
        for (n = 0; n < jan; n++) {
            Hx[m][n] = dmp * Hx[m][n];
            Hy[m][n] = dmp * Hy[m][n];
            Hz[m][n] = dmp * Hz[m][n];
        }
    }

    /* dQij/dx * H */

    if ((h_AN == 0 && q_AN != 0) || (h_AN != 0 && q_AN == 0)) {

        if (h_AN == 0)
            kl = q_AN;
        else if (q_AN == 0)
            kl = h_AN;

        r = Dis[Gc_AN][kl];

        if (rcut <= r) {
            deri_dmp = 0.0;
            tmp = 0.0;
        } else {
            deri_dmp = deri_dampingF(rcut, r);
            tmp = deri_dmp / dmp;
        }

        x0 = Gxyz[ig][1] + atv[Rni][1];
        x1 = Gxyz[jg][1] + atv[Rnj][1];

        y0 = Gxyz[ig][2] + atv[Rni][2];
        y1 = Gxyz[jg][2] + atv[Rnj][2];

        z0 = Gxyz[ig][3] + atv[Rni][3];
        z1 = Gxyz[jg][3] + atv[Rnj][3];

        /* for empty atoms or finite elemens basis */
        if (r < 1.0e-10)
            r = 1.0e-10;

        if (h_AN == 0) {
            dx = tmp * (x0 - x1) / r;
            dy = tmp * (y0 - y1) / r;
            dz = tmp * (z0 - z1) / r;
        }

        else if (q_AN == 0) {
            dx = tmp * (x1 - x0) / r;
            dy = tmp * (y1 - y0) / r;
            dz = tmp * (z1 - z0) / r;
        }

        if (h_AN == 0) {
            for (m = 0; m < ian; m++) {
                for (n = 0; n < jan; n++) {
                    Hx[m][n] += openmx_double_block_row(&vna->potential,0,Mc_AN,kl,m)[n] * dx;
                    Hy[m][n] += openmx_double_block_row(&vna->potential,0,Mc_AN,kl,m)[n] * dy;
                    Hz[m][n] += openmx_double_block_row(&vna->potential,0,Mc_AN,kl,m)[n] * dz;
                }
            }
        }

        else if (q_AN == 0) {
            for (m = 0; m < ian; m++) {
                for (n = 0; n < jan; n++) {
                    Hx[m][n] += openmx_double_block_row(&vna->potential,0,Mc_AN,kl,n)[m] * dx;
                    Hy[m][n] += openmx_double_block_row(&vna->potential,0,Mc_AN,kl,n)[m] * dy;
                    Hz[m][n] += openmx_double_block_row(&vna->potential,0,Mc_AN,kl,n)[m] * dz;
                }
            }
        }
    }
}

#include "openmx_hubbard_force.h"

void MPI_OLP(double***** OLP1, OpenMXSolverInvocation *scratch)
{
    int i, j, h_AN, Gh_AN, Hwan, n;
    int tno1, tno2, Mc_AN, Gc_AN, Cwan;
    int num, k, size1, size2;
    double* tmp_array;
    double* tmp_array2;
    int *Snd_S_Size, *Rcv_S_Size;
    int numprocs, myid, ID, IDS, IDR, tag = 999;

    MPI_Status stat;
    MPI_Request request;

    /* MPI */
    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);

    /****************************************************
      allocation of arrays:
    ****************************************************/

    Snd_S_Size = OpenMX_Solver_Int(scratch,"MPI_OLP:Snd_S_Size",numprocs);
    Rcv_S_Size = OpenMX_Solver_Int(scratch,"MPI_OLP:Rcv_S_Size",numprocs);

    /******************************************************************
     MPI

     OLP1[1], OLP1[2], and OLP1[3]

     note:

     OLP is used in DC and GDC method, where overlap integrals
     of Matomnum+MatomnumF+MatomnumS+1 are stored.
     However, overlap integrals of Matomnum+MatomnumF+1 are
     stored in Force.c. So, F_TopMAN should be used to refer
     overlap integrals in Force.c, while S_TopMAN should be
     used in DC and GDC routines.

     Although OLP is used in Eff_Hub_Pot.c, the usage is
     consistent with that of DC and GDC routines by the following
     reason:

     DC or GDC:      OLP + Spe_Total_NO   if no orbital optimization
                  CntOLP + Spe_Total_CNO  if orbital optimization

     Eff_Hub_Pot:    OLP + Spe_Total_NO   always since the U-potential
                                          affects to primitive orbital

     If no orbital optimization, both the usages are consistent.
     If orbital optimization, CntOLP and OLP are used in DC(GDC) and
     Eff_Hub_Pot.c, respectively. Therefore, there is no conflict.
    *******************************************************************/

    /***********************************
               set data size
    ************************************/

    for (ID = 0; ID < numprocs; ID++) {

        IDS = (myid + ID) % numprocs;
        IDR = (myid - ID + numprocs) % numprocs;

        if (ID != 0) {
            tag = 999;

            /* find data size to send block data */
            if (F_Snd_Num[IDS] != 0) {
                size1 = 0;
                for (n = 0; n < F_Snd_Num[IDS]; n++) {
                    Mc_AN = Snd_MAN[IDS][n];
                    Gc_AN = Snd_GAN[IDS][n];
                    Cwan = WhatSpecies[Gc_AN];
                    tno1 = Spe_Total_NO[Cwan];
                    for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                        Gh_AN = natn[Gc_AN][h_AN];
                        Hwan = WhatSpecies[Gh_AN];
                        tno2 = Spe_Total_NO[Hwan];
                        size1 += 4 * tno1 * tno2;
                    }
                }

                Snd_S_Size[IDS] = size1;
                MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);
            } else {
                Snd_S_Size[IDS] = 0;
            }

            /* receiving of size of data */

            if (F_Rcv_Num[IDR] != 0) {
                MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
                Rcv_S_Size[IDR] = size2;
            } else {
                Rcv_S_Size[IDR] = 0;
            }

            if (F_Snd_Num[IDS] != 0)
                MPI_Wait(&request, &stat);
        } else {
            Snd_S_Size[IDS] = 0;
            Rcv_S_Size[IDR] = 0;
        }
    }

    /***********************************
                 data transfer
    ************************************/

    tag = 999;
    for (ID = 0; ID < numprocs; ID++) {

        IDS = (myid + ID) % numprocs;
        IDR = (myid - ID + numprocs) % numprocs;

        if (ID != 0) {

            /*****************************
                      sending of data
            *****************************/

            if (F_Snd_Num[IDS] != 0) {

                size1 = Snd_S_Size[IDS];

                /* allocation of array */

                tmp_array = OpenMX_Solver_Real(scratch,"MPI_OLP:tmp_array",size1);

                /* multidimentional array to vector array */

                num = 0;

                for (k = 0; k <= 3; k++) {
                    for (n = 0; n < F_Snd_Num[IDS]; n++) {
                        Mc_AN = Snd_MAN[IDS][n];
                        Gc_AN = Snd_GAN[IDS][n];
                        Cwan = WhatSpecies[Gc_AN];
                        tno1 = Spe_Total_NO[Cwan];
                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan = WhatSpecies[Gh_AN];
                            tno2 = Spe_Total_NO[Hwan];
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    tmp_array[num] = OLP1[k][Mc_AN][h_AN][i][j];
                                    num++;
                                }
                            }
                        }
                    }
                }

                MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
            }

            /*****************************
                 receiving of block data
            *****************************/

            if (F_Rcv_Num[IDR] != 0) {

                size2 = Rcv_S_Size[IDR];

                /* allocation of array */
                tmp_array2 = OpenMX_Solver_Real(scratch,"MPI_OLP:tmp_array2",size2);

                MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

                num = 0;

                for (k = 0; k <= 3; k++) {
                    Mc_AN = F_TopMAN[IDR] - 1; /* F_TopMAN should be used. */
                    for (n = 0; n < F_Rcv_Num[IDR]; n++) {
                        Mc_AN++;
                        Gc_AN = Rcv_GAN[IDR][n];
                        Cwan = WhatSpecies[Gc_AN];
                        tno1 = Spe_Total_NO[Cwan];

                        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                            Gh_AN = natn[Gc_AN][h_AN];
                            Hwan = WhatSpecies[Gh_AN];
                            tno2 = Spe_Total_NO[Hwan];
                            for (i = 0; i < tno1; i++) {
                                for (j = 0; j < tno2; j++) {
                                    OLP1[k][Mc_AN][h_AN][i][j] = tmp_array2[num];
                                    num++;
                                }
                            }
                        }
                    }
                }

                /* freeing of array */

            }

            if (F_Snd_Num[IDS] != 0) {
                MPI_Wait(&request, &stat);

            }
        }
    }

    /****************************************************
      freeing of arrays:
    ****************************************************/

}

void Force_CoreHole(const OpenMXAtomicViews *atomic, double***** CDM0, double***** iDM0, const OpenMXElectronicViews *electronic, OpenMXSolverInvocation *scratch)
{
    OpenMXCoreHoleView core_hole;
    OpenMX_ForcePrepareCoreHole(scratch,atomic,Core_Hole_Atom,WhatSpecies[Core_Hole_Atom],
        Core_Hole_Orbital,Core_Hole_J,SpinP_switch,SO_switch,
        base_core_hole_penalty_value-core_hole_state_ev,&core_hole);

  double *****OLP_CH=electronic->OLP_CH;

    /****************************************************
          Force arising from the penalty functional
          to create a core hole
    ****************************************************/

    int Mc_AN, Gc_AN, Cwan, i, j, h_AN, q_AN, Mq_AN, start_q_AN;
    int jan, kl, km, kl1, Qwan, Gq_AN, Gh_AN, Mh_AN, Hwan, ian;
    int l1, l2, l3, l, LL, Mul1, tno0, ncp, so;
    int tno1, tno2, size1, size2, n, kk, num, po, po1, po2;
    int numprocs, myid, tag = 999, ID, IDS, IDR;
    int **S_array, **R_array;
    int S_comm_flag, R_comm_flag;
    int SA_num, q, Sc_AN, GSc_AN, smul;
    int Sc_wan, Sh_AN, GSh_AN, Sh_wan;
    int Sh_AN2, fan, jg, j0, jg0, Mj_AN0;
    int Original_Mc_AN;

    double rcutA, rcutB, rcut;
    double dEx, dEy, dEz, ene, pref;
    double Stime_atom, Etime_atom;
    dcomplex ***Hx, ***Hy, ***Hz;
    dcomplex ***Hx0, ***Hy0, ***Hz0;
    dcomplex ***Hx1, ***Hy1, ***Hz1;
    int *Snd_OLP_Size, *Rcv_OLP_Size;
    int* Indicator;
    double* tmp_array;
    double* tmp_array2;

    /* for OpenMP */
    int OMPID, Nthrds, Nthrds0, Nprocs, Nloop, ODNloop;
    int *OneD2h_AN, *OneD2q_AN;
    double* dEx_threads;
    double* dEy_threads;
    double* dEz_threads;
    double stime, etime;
    double stime1, etime1;

    MPI_Status stat;
    MPI_Request request;

    /* MPI */

    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);
  OpenMXProjectorTransfer projector_transfer = OpenMX_TransferBegin(mpi_comm_level1,numprocs,sizeof(double));
  int *send_progress=projector_transfer.buffers.sent;
  int *receive_progress=projector_transfer.buffers.received;

    dtime(&stime);

    /****************************
         allocation of arrays
    *****************************/

    Indicator = OpenMX_Solver_Int(scratch,"Force_CoreHole:Indicator",numprocs);

    S_array = OpenMX_ForceIntMatrix(scratch,"Force_CoreHole:S_array",numprocs,3);

    R_array = OpenMX_ForceIntMatrix(scratch,"Force_CoreHole:R_array",numprocs,3);

    Snd_OLP_Size = projector_transfer.buffers.send_sizes;
    Rcv_OLP_Size = projector_transfer.buffers.receive_sizes;

    /* initialize the temporal array storing the force contribution */

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = F_M2G[Mc_AN];
        Gxyz[Gc_AN][41] = 0.0;
        Gxyz[Gc_AN][42] = 0.0;
        Gxyz[Gc_AN][43] = 0.0;
    }

    /*****************************************}**********************
        THE FIRST CASE:
        In case of I=i or I=j
        for d [ \sum_k <i|k>ek<k|j> ]/dRI
    ****************************************************************/

    /*******************************************************
     *******************************************************
         multiplying overlap integrals WITH COMMUNICATION

         In case of I=i or I=j
         for d [ \sum_k <i|k>ek<k|j> ]/dRI
     *******************************************************
     *******************************************************/

    MPI_Barrier(mpi_comm_level1);
    dtime(&stime);

    Hx0 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hx0",3,List_YOUSO[7],List_YOUSO[7]);

    Hy0 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hy0",3,List_YOUSO[7],List_YOUSO[7]);

    Hz0 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hz0",3,List_YOUSO[7],List_YOUSO[7]);

    Hx1 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hx1",3,List_YOUSO[7],List_YOUSO[7]);

    Hy1 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hy1",3,List_YOUSO[7],List_YOUSO[7]);

    Hz1 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hz1",3,List_YOUSO[7],List_YOUSO[7]);

    for (ID = 0; ID < numprocs; ID++) {
        send_progress[ID] = 0;
        receive_progress[ID] = 0;
    }

    do {

        /***********************************
                set the size of data
        ************************************/

        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            /* find the data size to send the block data */

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS])) {

                size1 = 0;
                n = send_progress[IDS];

                Mc_AN = Snd_MAN[IDS][n];
                Gc_AN = Snd_GAN[IDS][n];
                Cwan = WhatSpecies[Gc_AN];
                tno1 = Spe_Total_CNO[Cwan];

                for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                    Gh_AN = natn[Gc_AN][h_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    tno2 = Spe_Total_CNO[Hwan];
                    size1 += tno1 * tno2;
                }

                Snd_OLP_Size[IDS] = size1;
                MPI_Isend(&size1, 1, MPI_INT, IDS, tag, mpi_comm_level1, &request);
            } else {
                Snd_OLP_Size[IDS] = 0;
            }

            /* receiving of the size of the data */

            if (0 < (F_Rcv_Num[IDR] - receive_progress[IDR])) {
                MPI_Recv(&size2, 1, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
                Rcv_OLP_Size[IDR] = size2;
            } else {
                Rcv_OLP_Size[IDR] = 0;
            }

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS]))
                MPI_Wait(&request, &stat);

        } /* ID */

        /***********************************
                   data transfer
        ************************************/

        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            /******************************
                  sending of the data
            ******************************/

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS])) {

                size1 = Snd_OLP_Size[IDS];

                /* allocation of the array */

                tmp_array = OpenMX_TransferBuffer(&projector_transfer,OPENMX_EXCHANGE_SEND,size1);

                /* multidimentional array to the vector array */

                num = 0;
                n = send_progress[IDS];

                Mc_AN = Snd_MAN[IDS][n];
                Gc_AN = Snd_GAN[IDS][n];
                Cwan = WhatSpecies[Gc_AN];
                tno1 = Spe_Total_CNO[Cwan];

                for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                    Gh_AN = natn[Gc_AN][h_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    tno2 = Spe_Total_CNO[Hwan];

                    for (i = 0; i < tno1; i++) {
                        for (j = 0; j < tno2; j++) {
                            tmp_array[num] = OLP_CH[0][Mc_AN][h_AN][i][j];
                            num++;
                        }
                    }
                }

                MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
            }

            /******************************
              receiving of the block data
            ******************************/

            if (0 < (F_Rcv_Num[IDR] - receive_progress[IDR])) {

                size2 = Rcv_OLP_Size[IDR];
                tmp_array2 = OpenMX_TransferBuffer(&projector_transfer,OPENMX_EXCHANGE_RECEIVE,size2);
                MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);

                /* store */

                num = 0;
                n = receive_progress[IDR];
                Original_Mc_AN = F_TopMAN[IDR] + n;

                Gc_AN = Rcv_GAN[IDR][n];
                Cwan = WhatSpecies[Gc_AN];
                tno1 = Spe_Total_CNO[Cwan];
                for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
                    Gh_AN = natn[Gc_AN][h_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    tno2 = Spe_Total_CNO[Hwan];

                    for (i = 0; i < tno1; i++) {
                        for (j = 0; j < tno2; j++) {
                            OLP_CH[0][Matomnum + 1][h_AN][i][j] = tmp_array2[num];
                            num++;
                        }
                    }
                }

                /* free tmp_array2 */

                /*****************************************************************
                                   multiplying overlap integrals
                *****************************************************************/

                for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

                    dtime(&Stime_atom);

                    dEx = 0.0;
                    dEy = 0.0;
                    dEz = 0.0;

                    Gc_AN = M2G[Mc_AN];
                    Cwan = WhatSpecies[Gc_AN];
                    fan = FNAN[Gc_AN];

                    h_AN = 0;
                    Gh_AN = natn[Gc_AN][h_AN];
                    Mh_AN = F_G2M[Gh_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    ian = Spe_Total_CNO[Hwan];

                    n = receive_progress[IDR];
                    jg = Rcv_GAN[IDR][n];

                    for (j0 = 0; j0 <= fan; j0++) {

                        jg0 = natn[Gc_AN][j0];
                        Mj_AN0 = F_G2M[jg0];

                        po2 = 0;
                        if (Original_Mc_AN == Mj_AN0) {
                            po2 = 1;
                            q_AN = j0;
                        }

                        if (po2 == 1) {

                            Gq_AN = natn[Gc_AN][q_AN];
                            Mq_AN = F_G2M[Gq_AN];
                            Qwan = WhatSpecies[Gq_AN];
                            jan = Spe_Total_CNO[Qwan];
                            kl = RMI1[Mc_AN][h_AN][q_AN];

                            dHCH(atomic,&core_hole,0, Mc_AN, h_AN, q_AN, OLP_CH, Hx0, Hy0, Hz0, electronic);

                            /* contribution of force = Trace(CDM0*dH) */
                            /* spin non-polarization */

                            if (SpinP_switch == 0) {

                                if (q_AN == h_AN)
                                    pref = 2.0;
                                else
                                    pref = 4.0;

                                OpenMX_ForceSpinTrace(SpinP_switch,0,pref,
                                    ian,jan,CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                    List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                            }

                            /* collinear spin polarized or non-colliear without SO and LDA+U */

                            else if (SpinP_switch == 1 || (SpinP_switch == 3 && SO_switch == 0 && Hub_U_switch == 0 && Constraint_NCS_switch == 0 && Zeeman_NCS_switch == 0 && Zeeman_NCO_switch == 0)) {

                                if (q_AN == h_AN)
                                    pref = 1.0;
                                else
                                    pref = 2.0;

                                OpenMX_ForceSpinTrace(SpinP_switch,0,pref,
                                    Spe_Total_CNO[Hwan],Spe_Total_CNO[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                    List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                            }

                            /* spin non-collinear with spin-orbit coupling or with LDA+U */

                            else if (SpinP_switch == 3 && (SO_switch == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)) {

                                if (q_AN == h_AN) {

                                    OpenMX_ForceSpinTrace(SpinP_switch,1,1.0,
                                        Spe_Total_CNO[Hwan],Spe_Total_CNO[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                        List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                                }

                                else {

                                    OpenMX_ForceSpinTrace(SpinP_switch,1,1.0,
                                        Spe_Total_CNO[Hwan],Spe_Total_CNO[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                        List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz); /* i */

                                    dHCH(atomic,&core_hole,0, Mc_AN, q_AN, h_AN, OLP_CH, Hx1, Hy1, Hz1, electronic);

                                    kl1 = RMI1[Mc_AN][q_AN][h_AN];

                                    OpenMX_ForceSpinTrace(SpinP_switch,1,1.0,
                                        Spe_Total_CNO[Qwan],Spe_Total_CNO[Hwan],CDM0,iDM0,Mq_AN,kl1,Hx1,Hy1,Hz1,
                                        List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz); /* i */
                                }
                            }

                        } /* if (po2==1) */
                    } /* j0 */

                    /* force from #4B */

                    Gxyz[Gc_AN][41] += dEx;
                    Gxyz[Gc_AN][42] += dEy;
                    Gxyz[Gc_AN][43] += dEz;

                    /* timing */
                    dtime(&Etime_atom);
                    time_per_atom[Gc_AN] += Etime_atom - Stime_atom;

                } /* Mc_AN */

                /********************************************
                  increment of receive_progress[IDR]
                ********************************************/

                receive_progress[IDR]++;

            } /* if ( 0<(F_Snd_Num[IDS]-send_progress[IDS]) ) */

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS])) {

                MPI_Wait(&request, &stat);
                 /* freeing of array */

                /********************************************
                     increment of send_progress[IDS]
                ********************************************/

                send_progress[IDS]++;
            }

        } /* ID */

        /*****************************************************
          check whether all the communications have finished
        *****************************************************/

        po = 0;
        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            if (0 < (F_Snd_Num[IDS] - send_progress[IDS]))
                po += F_Snd_Num[IDS] - send_progress[IDS];
            if (0 < (F_Rcv_Num[IDR] - receive_progress[IDR]))
                po += F_Rcv_Num[IDR] - receive_progress[IDR];
        }

    } while (po != 0);

    dtime(&etime);
    if (myid == 0 && measure_time) {
        printf("Time for part1 of force_HCH=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];

        if (2 <= level_stdout) {
            printf("<Force>  force(HCH1) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                myid, Mc_AN, Gc_AN, Gxyz[Gc_AN][41], Gxyz[Gc_AN][42], Gxyz[Gc_AN][43]);
            fflush(stdout);
        }
    }

    /*******************************************************
     *******************************************************
       THE FIRST CASE:
       multiplying overlap integrals WITHOUT COMMUNICATION

       In case of I=i or I=j
       for d [ \sum_k <i|k>ek<k|j> ]/dRI
     *******************************************************
     *******************************************************/

    dtime(&stime);

#pragma omp parallel shared(time_per_atom, Gxyz, CDM0, SpinP_switch, SO_switch, Hub_U_switch, F_U_flag, Constraint_NCS_switch, Zeeman_NCS_switch, Zeeman_NCO_switch, OLP_CH, RMI1, FNAN, Spe_Total_CNO, WhatSpecies, F_G2M, natn, M2G, Matomnum, List_YOUSO, F_NL_flag) private(Hx0, Hy0, Hz0, Hx1, Hy1, Hz1, OMPID, Nthrds, Nprocs, Mc_AN, Stime_atom, Etime_atom, dEx, dEy, dEz, Gc_AN, h_AN, Gh_AN, Mh_AN, Hwan, ian, q_AN, Gq_AN, Mq_AN, Qwan, jan, kl, kl1, i, j, kk, pref)
    {

        /* allocation of array */

        Hx0 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hx0",3,List_YOUSO[7],List_YOUSO[7]);

        Hy0 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hy0",3,List_YOUSO[7],List_YOUSO[7]);

        Hz0 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hz0",3,List_YOUSO[7],List_YOUSO[7]);

        Hx1 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hx1",3,List_YOUSO[7],List_YOUSO[7]);

        Hy1 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hy1",3,List_YOUSO[7],List_YOUSO[7]);

        Hz1 = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hz1",3,List_YOUSO[7],List_YOUSO[7]);

        /* get info. on OpenMP */

        OMPID = omp_get_thread_num();
        Nthrds = omp_get_num_threads();
        Nprocs = omp_get_num_procs();

        for (Mc_AN = (OMPID * Matomnum / Nthrds + 1); Mc_AN < ((OMPID + 1) * Matomnum / Nthrds + 1); Mc_AN++) {

            dtime(&Stime_atom);

            dEx = 0.0;
            dEy = 0.0;
            dEz = 0.0;

            Gc_AN = M2G[Mc_AN];
            h_AN = 0;
            Gh_AN = natn[Gc_AN][h_AN];
            Mh_AN = F_G2M[Gh_AN];
            Hwan = WhatSpecies[Gh_AN];
            ian = Spe_Total_CNO[Hwan];

            for (q_AN = 0; q_AN <= FNAN[Gc_AN]; q_AN++) {

                Gq_AN = natn[Gc_AN][q_AN];
                Mq_AN = F_G2M[Gq_AN];

                if (Mq_AN <= Matomnum) {

                    Qwan = WhatSpecies[Gq_AN];
                    jan = Spe_Total_CNO[Qwan];
                    kl = RMI1[Mc_AN][h_AN][q_AN];

                    dHCH(atomic,&core_hole,0, Mc_AN, h_AN, q_AN, OLP_CH, Hx0, Hy0, Hz0, electronic);

                    if (SpinP_switch == 0) {

                        if (q_AN == h_AN)
                            pref = 2.0;
                        else
                            pref = 4.0;

                        OpenMX_ForceSpinTrace(SpinP_switch,0,pref,
                            ian,jan,CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                            List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                    }

                    /* collinear spin polarized or non-colliear without SO and LDA+U */

                    else if (SpinP_switch == 1 || (SpinP_switch == 3 && SO_switch == 0 && Hub_U_switch == 0 && Constraint_NCS_switch == 0 && Zeeman_NCS_switch == 0 && Zeeman_NCO_switch == 0)) {

                        if (q_AN == h_AN)
                            pref = 1.0;
                        else
                            pref = 2.0;

                        OpenMX_ForceSpinTrace(SpinP_switch,0,pref,
                            ian,jan,CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                            List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                    }

                    /* spin non-collinear with spin-orbit coupling or with LDA+U */

                    else if (SpinP_switch == 3 && (SO_switch == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)) {

                        if (q_AN == h_AN) {

                            OpenMX_ForceSpinTrace(SpinP_switch,1,1.0,
                                Spe_Total_CNO[Hwan],Spe_Total_CNO[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz);
                        }

                        else {

                            OpenMX_ForceSpinTrace(SpinP_switch,1,1.0,
                                Spe_Total_CNO[Hwan],Spe_Total_CNO[Qwan],CDM0,iDM0,Mh_AN,kl,Hx0,Hy0,Hz0,
                                List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz); /* i */

                            dHCH(atomic,&core_hole,0, Mc_AN, q_AN, h_AN, OLP_CH, Hx1, Hy1, Hz1, electronic);

                            kl1 = RMI1[Mc_AN][q_AN][h_AN];

                            OpenMX_ForceSpinTrace(SpinP_switch,1,1.0,
                                Spe_Total_CNO[Qwan],Spe_Total_CNO[Hwan],CDM0,iDM0,Mq_AN,kl1,Hx1,Hy1,Hz1,
                                List_YOUSO[7],List_YOUSO[7],&dEx,&dEy,&dEz); /* i */
                        }
                    }
                }
            }

            /* force from #4B */

            if (F_NL_flag == 1) {
                Gxyz[Gc_AN][41] += dEx;
                Gxyz[Gc_AN][42] += dEy;
                Gxyz[Gc_AN][43] += dEz;
            }

            /* timing */
            dtime(&Etime_atom);
            time_per_atom[Gc_AN] += Etime_atom - Stime_atom;

        } /* Mc_AN */

        /* freeing of array */

    } /* #pragma omp parallel */

    dtime(&etime);
    if (myid == 0 && measure_time) {
        printf("Time for part2 of force_HCH=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];

        if (2 <= level_stdout) {
            printf("<Force>  force(HCH2) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                myid, Mc_AN, Gc_AN, Gxyz[Gc_AN][41], Gxyz[Gc_AN][42], Gxyz[Gc_AN][43]);
            fflush(stdout);
        }
    }

    /*************************************************************
       THE SECOND CASE:
       In case of I=k with I!=i and I!=j
       d [ \sum_k <i|k>ek<k|j> ]/dRI
    *************************************************************/

    /************************************************************
      MPI communication of OLP_CH whose basis part is not located
      on own site but projector part is located on own site.
    ************************************************************/

    MPI_Barrier(mpi_comm_level1);
    dtime(&stime);

    for (ID = 0; ID < numprocs; ID++)
        Indicator[ID] = 0;

    for (Mc_AN = 1; Mc_AN <= Max_Matomnum; Mc_AN++) {

        if (Mc_AN <= Matomnum)
            Gc_AN = M2G[Mc_AN];
        else
            Gc_AN = 0;

        for (ID = 0; ID < numprocs; ID++) {

            IDS = (myid + ID) % numprocs;
            IDR = (myid - ID + numprocs) % numprocs;

            i = Indicator[IDS];
            po = 0;

            Gh_AN = Pro_Snd_GAtom[IDS][i];

            if (Gh_AN != 0) {

                /* find the range with the same global atomic number */

                do {

                    i++;
                    if (Gh_AN != Pro_Snd_GAtom[IDS][i])
                        po = 1;
                } while (po == 0);

                i--;
                SA_num = i - Indicator[IDS] + 1;

                /* find the data size to send the block data */

                size1 = 0;
                for (q = Indicator[IDS]; q <= (Indicator[IDS] + SA_num - 1); q++) {

                    Sc_AN = Pro_Snd_MAtom[IDS][q];
                    GSc_AN = F_M2G[Sc_AN];
                    Sc_wan = WhatSpecies[GSc_AN];
                    tno1 = Spe_Total_CNO[Sc_wan];

                    Sh_AN = Pro_Snd_LAtom[IDS][q];
                    GSh_AN = natn[GSc_AN][Sh_AN];
                    Sh_wan = WhatSpecies[GSh_AN];
                    tno2 = Spe_Total_CNO[Sh_wan];

                    size1 += 4 * tno1 * tno2;
                    size1 += 3;
                }

            } /* if (Gh_AN!=0) */

            else {
                SA_num = 0;
                size1 = 0;
            }

            S_array[IDS][0] = Gh_AN;
            S_array[IDS][1] = SA_num;
            S_array[IDS][2] = size1;

            if (ID != 0) {
                MPI_Isend(&S_array[IDS][0], 3, MPI_INT, IDS, tag, mpi_comm_level1, &request);
                MPI_Recv(&R_array[IDR][0], 3, MPI_INT, IDR, tag, mpi_comm_level1, &stat);
                MPI_Wait(&request, &stat);
            } else {
                R_array[myid][0] = S_array[myid][0];
                R_array[myid][1] = S_array[myid][1];
                R_array[myid][2] = S_array[myid][2];
            }

            if (R_array[IDR][0] == Gc_AN)
                R_comm_flag = 1;
            else
                R_comm_flag = 0;

            if (ID != 0) {
                MPI_Isend(&R_comm_flag, 1, MPI_INT, IDR, tag, mpi_comm_level1, &request);
                MPI_Recv(&S_comm_flag, 1, MPI_INT, IDS, tag, mpi_comm_level1, &stat);
                MPI_Wait(&request, &stat);
            } else {
                S_comm_flag = R_comm_flag;
            }

            /*****************************************
                          send the data
            *****************************************/

            /* if (S_comm_flag==1) then, send data to IDS */

            if (S_comm_flag == 1) {

                /* allocate tmp_array */

                tmp_array = OpenMX_TransferBuffer(&projector_transfer,OPENMX_EXCHANGE_SEND,size1);

                /* multidimentional array to vector array */

                num = 0;

                for (q = Indicator[IDS]; q <= (Indicator[IDS] + SA_num - 1); q++) {

                    Sc_AN = Pro_Snd_MAtom[IDS][q];
                    GSc_AN = F_M2G[Sc_AN];
                    Sc_wan = WhatSpecies[GSc_AN];
                    tno1 = Spe_Total_CNO[Sc_wan];

                    Sh_AN = Pro_Snd_LAtom[IDS][q];
                    GSh_AN = natn[GSc_AN][Sh_AN];
                    Sh_wan = WhatSpecies[GSh_AN];
                    tno2 = Spe_Total_CNO[Sh_wan];
                    Sh_AN2 = Pro_Snd_LAtom2[IDS][q];

                    tmp_array[num] = (double)Sc_AN;
                    num++;
                    tmp_array[num] = (double)Sh_AN;
                    num++;
                    tmp_array[num] = (double)Sh_AN2;
                    num++;

                    for (kk = 0; kk <= 3; kk++) {
                        for (i = 0; i < tno1; i++) {
                            for (j = 0; j < tno2; j++) {
                                tmp_array[num] = OLP_CH[kk][Sc_AN][Sh_AN][i][j];
                                num++;
                            }
                        }
                    }
                }

                if (ID != 0) {
                    MPI_Isend(&tmp_array[0], size1, MPI_DOUBLE, IDS, tag, mpi_comm_level1, &request);
                }

                /* update Indicator[IDS] */

                Indicator[IDS] += SA_num;

            } /* if (S_comm_flag==1) */

            /*****************************************
                         receiving the data
            *****************************************/

            /* if (R_comm_flag==1) then, receive the data from IDR */

            if (R_comm_flag == 1) {

                size2 = R_array[IDR][2];
                tmp_array2 = OpenMX_TransferBuffer(&projector_transfer,OPENMX_EXCHANGE_RECEIVE,size2);

                if (ID != 0) {
                    MPI_Recv(&tmp_array2[0], size2, MPI_DOUBLE, IDR, tag, mpi_comm_level1, &stat);
                } else {
                    for (i = 0; i < size2; i++)
                        tmp_array2[i] = tmp_array[i];
                }

                /* store */

                num = 0;

                for (n = 0; n < R_array[IDR][1]; n++) {

                    Sc_AN = (int)tmp_array2[num];
                    num++;
                    Sh_AN = (int)tmp_array2[num];
                    num++;
                    Sh_AN2 = (int)tmp_array2[num];
                    num++;

                    GSc_AN = natn[Gc_AN][Sh_AN2];
                    Sc_wan = WhatSpecies[GSc_AN];
                    tno1 = Spe_Total_CNO[Sc_wan];

                    GSh_AN = natn[GSc_AN][Sh_AN];
                    Sh_wan = WhatSpecies[GSh_AN];
                    tno2 = Spe_Total_CNO[Sh_wan];

                    for (kk = 0; kk <= 3; kk++) {
                        for (i = 0; i < tno1; i++) {
                            for (j = 0; j < tno2; j++) {
                                OLP_CH[kk][Matomnum + 1][Sh_AN2][i][j] = tmp_array2[num];
                                num++;
                            }
                        }
                    }
                }

                /* free tmp_array2 */

            } /* if (R_comm_flag==1) */

            if (S_comm_flag == 1) {
                if (ID != 0)
                    MPI_Wait(&request, &stat);
                 /* freeing of array */
            }

        } /* ID */

        if (Mc_AN <= Matomnum) {

            /* get Nthrds0 */
            Nthrds0 = omp_get_max_threads();

            /* allocation of arrays */
            dEx_threads = OpenMX_Solver_Real(scratch,"Force_CoreHole:dEx_threads",Nthrds0);
            dEy_threads = OpenMX_Solver_Real(scratch,"Force_CoreHole:dEy_threads",Nthrds0);
            dEz_threads = OpenMX_Solver_Real(scratch,"Force_CoreHole:dEz_threads",Nthrds0);

            for (Nloop = 0; Nloop < Nthrds0; Nloop++) {
                dEx_threads[Nloop] = 0.0;
                dEy_threads[Nloop] = 0.0;
                dEz_threads[Nloop] = 0.0;
            }

            /* one-dimensionalize the h_AN and q_AN loops */

            OneD2h_AN = OpenMX_Solver_Int(scratch,"Force_CoreHole:OneD2h_AN",(FNAN[Gc_AN] + 1) * (FNAN[Gc_AN] + 2));
            OneD2q_AN = OpenMX_Solver_Int(scratch,"Force_CoreHole:OneD2q_AN",(FNAN[Gc_AN] + 1) * (FNAN[Gc_AN] + 2));

            ODNloop = 0;
            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

                if (SpinP_switch == 3 && (SO_switch == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)
                    || (Solver == 5 || Solver == 8 || Solver == 11))
                    start_q_AN = 0;
                else
                    start_q_AN = h_AN;

                for (q_AN = start_q_AN; q_AN <= FNAN[Gc_AN]; q_AN++) {

                    kl = RMI1[Mc_AN][h_AN][q_AN];

                    if (0 <= kl) {
                        OneD2h_AN[ODNloop] = h_AN;
                        OneD2q_AN[ODNloop] = q_AN;
                        ODNloop++;
                    }
                }
            }

#pragma omp parallel shared(ODNloop, OneD2h_AN, OneD2q_AN, Mc_AN, Gc_AN, dEx_threads, dEy_threads, dEz_threads, CDM0, SpinP_switch, SO_switch, Hub_U_switch, Constraint_NCS_switch, Zeeman_NCS_switch, Zeeman_NCO_switch, OLP_CH, RMI1, Spe_Total_CNO, WhatSpecies, F_G2M, natn, FNAN, List_YOUSO, Solver, F_NL_flag, F_U_flag) private(OMPID, Nthrds, Nprocs, Hx, Hy, Hz, i, j, h_AN, Gh_AN, Mh_AN, Hwan, ian, q_AN, Gq_AN, Mq_AN, Qwan, jan, kl, km, Nloop, pref)
            {

                /* allocation of arrays */

                Hx = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hx",3,List_YOUSO[7],List_YOUSO[7]);

                Hy = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hy",3,List_YOUSO[7],List_YOUSO[7]);

                Hz = OpenMX_ForceComplexVolume(scratch,"Force_CoreHole:Hz",3,List_YOUSO[7],List_YOUSO[7]);

                /* get info. on OpenMP */

                OMPID = omp_get_thread_num();
                Nthrds = omp_get_num_threads();
                Nprocs = omp_get_num_procs();

                for (Nloop = OMPID * ODNloop / Nthrds; Nloop < (OMPID + 1) * ODNloop / Nthrds; Nloop++) {

                    /* get h_AN and q_AN */

                    h_AN = OneD2h_AN[Nloop];
                    q_AN = OneD2q_AN[Nloop];

                    /* set informations on h_AN */

                    Gh_AN = natn[Gc_AN][h_AN];
                    Mh_AN = F_G2M[Gh_AN];
                    Hwan = WhatSpecies[Gh_AN];
                    ian = Spe_Total_CNO[Hwan];

                    /* set informations on q_AN */

                    Gq_AN = natn[Gc_AN][q_AN];
                    Mq_AN = F_G2M[Gq_AN];
                    Qwan = WhatSpecies[Gq_AN];
                    jan = Spe_Total_CNO[Qwan];
                    kl = RMI1[Mc_AN][h_AN][q_AN];
                    km = RMI1[Mc_AN][q_AN][h_AN];

                    if (0 <= kl) {

                        dHCH(atomic,&core_hole,1, Mc_AN, h_AN, q_AN, OLP_CH, Hx, Hy, Hz, electronic);

                        /* contribution of force = Trace(CDM0*dH) */

                        /* spin non-polarization */

                        if (SpinP_switch == 0) {

                            if (Solver == 5 || Solver == 8 || Solver == 11) {
                                pref = 2.0;
                            } else {
                                if (q_AN == h_AN)
                                    pref = 2.0;
                                else
                                    pref = 4.0;
                            }

                            OpenMX_ForceSpinTrace(SpinP_switch,0,pref,
                                ian,jan,CDM0,iDM0,Mh_AN,kl,Hx,Hy,Hz,
                                List_YOUSO[7],List_YOUSO[7],&dEx_threads[OMPID],&dEy_threads[OMPID],&dEz_threads[OMPID]);

                        }

                        /* collinear spin polarized or non-colliear without SO and LDA+U */

                        else if (SpinP_switch == 1 || (SpinP_switch == 3 && SO_switch == 0 && Hub_U_switch == 0 && Constraint_NCS_switch == 0 && Zeeman_NCS_switch == 0 && Zeeman_NCO_switch == 0)) {

                            if (Solver == 5 || Solver == 8 || Solver == 11) {
                                pref = 1.0;
                            } else {
                                if (q_AN == h_AN)
                                    pref = 1.0;
                                else
                                    pref = 2.0;
                            }

                            OpenMX_ForceSpinTrace(SpinP_switch,0,pref,
                                ian,jan,CDM0,iDM0,Mh_AN,kl,Hx,Hy,Hz,
                                List_YOUSO[7],List_YOUSO[7],&dEx_threads[OMPID],&dEy_threads[OMPID],&dEz_threads[OMPID]);
                        }

                        /* spin non-collinear with spin-orbit coupling or with LDA+U */

                        else if (SpinP_switch == 3 && (SO_switch == 1 || (Hub_U_switch == 1 && F_U_flag == 1) || 1 <= Constraint_NCS_switch || Zeeman_NCS_switch == 1 || Zeeman_NCO_switch == 1)) {

                            pref = 1.0;

                            OpenMX_ForceSpinTrace(SpinP_switch,1,1.0,
                                ian,jan,CDM0,iDM0,Mh_AN,kl,Hx,Hy,Hz,
                                List_YOUSO[7],List_YOUSO[7],&dEx_threads[OMPID],&dEy_threads[OMPID],&dEz_threads[OMPID]);
                        }

                    } /* if (0<=kl) */
                } /* Nloop */

                /* freeing of arrays */

            } /* #pragma omp parallel */

            /* sum of dEx_threads */

            dEx = 0.0;
            dEy = 0.0;
            dEz = 0.0;

            if (F_NL_flag == 1) {
                for (Nloop = 0; Nloop < Nthrds0; Nloop++) {
                    dEx += dEx_threads[Nloop];
                    dEy += dEy_threads[Nloop];
                    dEz += dEz_threads[Nloop];
                }

                /* force from #4B */

                Gxyz[Gc_AN][41] += dEx;
                Gxyz[Gc_AN][42] += dEy;
                Gxyz[Gc_AN][43] += dEz;
            }

            if (2 <= level_stdout) {
                printf("<Force>  force(HCH3) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                    myid, Mc_AN, Gc_AN, dEx, dEy, dEz);
                fflush(stdout);
            }

            /* freeing of array */

        } /* if (Mc_AN<=Matomnum) */

    } /* Mc_AN */

    dtime(&etime);
    if (myid == 0 && measure_time) {
        printf("Time for part3 of force_NL=%18.5f\n", etime - stime);
        fflush(stdout);
    }

    /********************************************************
      adding Gxyz[Gc_AN][41,42,43] to Gxyz[Gc_AN][17,18,19]
    ********************************************************/

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];

        if (2 <= level_stdout) {
            printf("<Force>  force(HCH) myid=%2d  Mc_AN=%2d Gc_AN=%2d  %15.12f %15.12f %15.12f\n",
                myid, Mc_AN, Gc_AN, Gxyz[Gc_AN][41], Gxyz[Gc_AN][42], Gxyz[Gc_AN][43]);
            fflush(stdout);
        }

        Gxyz[Gc_AN][17] += Gxyz[Gc_AN][41];
        Gxyz[Gc_AN][18] += Gxyz[Gc_AN][42];
        Gxyz[Gc_AN][19] += Gxyz[Gc_AN][43];
    }

    /***********************************
              freeing of arrays
    ************************************/

  OpenMX_TransferEnd(&projector_transfer);
}
