/* Diagnostic for benchmarks/inputs/sidia333_nc_cluster.dat only.
   Run in an empty directory. The native double snapshots are private
   inputs to check_eigen_refine --replay-si216 on the same host. */
#include "eigen_refine_gpu.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern double Beta;
extern int empty_occupation_flag;
extern int __real_openmx_eigen_refine_finish(EigenRefineState *, EigenRefineDevice *,
    const EigenRefineProblem *, const double *, EigenRefineReport *);

static void require(int ok)
{
    if (!ok) {
        fprintf(stderr, "Si216 snapshot failed. Check the input and the output directory.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        abort();
    }
}

static void write_device(FILE *file, const void *ptr, size_t count)
{
    const double *in = ptr;
    const size_t block = 1024 * 1024;
    double *buffer = malloc(block * sizeof(double));
    require(buffer != NULL);
    while (count > 0) {
        size_t chunk = count < block ? count : block;
        require(cudaMemcpy(buffer, in, chunk * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);
        require(fwrite(buffer, sizeof(double), chunk, file) == chunk);
        in += chunk;
        count -= chunk;
    }
    free(buffer);
}

int __wrap_openmx_eigen_refine_finish(EigenRefineState *state, EigenRefineDevice *dev,
    const EigenRefineProblem *p, const double *f, EigenRefineReport *report)
{
    /* Only the owning rank runs this serial Cluster solve. The first
       call includes all columns. Count calls, not assumed SCF steps. */
    static int call;
    ++call;
    if (call == 2 || call == 8 || call == 10 || call == 21) {
        require(p->n == 5616 && p->maxn == 1987 && p->cplx == 1 && p->iterations == 2);
        require(!p->trial && p->occupation_ctx && !empty_occupation_flag);
        const size_t count = 2u * p->n * p->n;
        char path[48];
        snprintf(path, sizeof(path), "step-%02d.raw", call);
        FILE *out = fopen(path, "wbx");
        require(out != NULL);
        /* ClusterNonColOccupationCtx starts with the chemical potential. */
        double header[10] = {p->n, p->maxn, p->cplx, p->warm, p->iterations, state->anorm,
                             state->delta_cold, 0., Beta, 0.};
        memcpy(&header[7], p->occupation_ctx, sizeof(double));
        require(fwrite(header, sizeof(double), 10, out) == 10);
        require(fwrite(f, sizeof(double), p->n, out) == (size_t)p->n);
        write_device(out, state->lam, p->n);
        write_device(out, p->a, count);
        write_device(out, p->x, count);
        require(fclose(out) == 0);
    }
    return __real_openmx_eigen_refine_finish(state, dev, p, f, report);
}
