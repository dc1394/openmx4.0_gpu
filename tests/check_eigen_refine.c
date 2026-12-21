/* GPU diagnostic linked to the actual prepare and finish routines.
   A Householder reflector Q gives an independent analytic reference
   for both the Hamiltonian and its density, including a close pair. */
#include "eigen_refine_gpu.h"
#include "openmx_gpu_runtime.h"
#include "openmx_precision.h"
#include "openmx_scf_accuracy_gpu.h"
#include <complex.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

extern MPI_Comm mpi_comm_level1;
extern void openmx_gemmul8SetEnabled(int enabled);
extern void openmx_gemmul8ReleaseWorkspaces(void);

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "%s:%d failed: %s\n", __FILE__, __LINE__, #expr); exit(1); \
} } while (0)
#define GPU(call) CHECK((call) == OPENMX_GPU_SUCCESS)

static void *host_alloc(size_t count, size_t bytes, const char *label)
{
    void *ptr = calloc(count, bytes);
    if (!ptr) { fprintf(stderr, "Cannot allocate %s\n", label); exit(1); }
    return ptr;
}

#if !OPENMX_GPU_HIP
#include "replay_scf_si216.h"
#endif

static double occupation(double e, int index, void *ctx)
{
    (void)index;
    (void)ctx;
    return 1.0 / (1.0 + exp(80.0 * e));
}

/* Q diag(d) Q^H, Q = I - 2 vv^H and mean = v^H diag(d) v. */
static double complex entry(const double complex *v, const double *d, double mean, int i, int j)
{
    return (i == j ? d[i] : 0.0) + (4.0 * mean - 2.0 * (d[i] + d[j])) * (v[i] * conj(v[j]));
}

static void check_problem(EigenRefineDevice *dev, int n, int m, int z, int split, int reject)
{
    const int width = z + 1, near = split ? m - 1 : n / 3;
    const size_t count = (size_t)width * n * n, bytes = count * sizeof(double);
    double *a = host_alloc(count, sizeof(double), "matrix");
    double *x = host_alloc(count, sizeof(double), "result");
    double complex *vectors = host_alloc((size_t)n * m, sizeof(*vectors), "eigenvectors");
    double e[n], f[n], w[n], f0[n];
    double complex v[n];
    EigenRefineState st = {0};
    EigenRefineProblem pb = {.n=n, .maxn=m, .cplx=z, .iterations=2, .occupation=occupation,
                             .region=3 * bytes};
    OpenMXScfTrial trial={0};
    if (reject) {
        /* Zero tolerance forces the extra correction and then a local
           replacement. Neither is allowed to overwrite the original H. */
        pb.trial=&trial;
        pb.iterations=trial.requested=trial.enforce=1;
        trial.scale=1;
        trial.beta=80;
    }
    GPU(OpenMXGpuMalloc(&pb.a, bytes));
    GPU(OpenMXGpuMalloc(&pb.x, bytes));
    GPU(OpenMXGpuMalloc(&pb.w, m * sizeof(double)));
    GPU(OpenMXGpuMalloc(&pb.fp32, pb.region));
    for (int step = 0; step < (split || reject ? 1 : 2); ++step) {
        /* Perturb the reflector for the warm start, keeping the spectrum.
           Split the close pair only in the fallback test. */
        double norm = 0, mean_e = 0, mean_f = 0, band = 0;
        for (int i = 0; i < n; ++i) {
            double t = 0.81 * i + step * 1.e-5;
            double r = 1 + 0.15 * cos(t);
            v[i] = z ? r * cexp(I * (0.25 * i * i)) : (i % 2 ? r : -r);
            norm += r * r;
            e[i] = i == near ? -5.e-7 : i == near + 1 ? 5.e-7 : 0.01 * (i - near);
            f[i] = i < m ? occupation(e[i], i + 1, NULL) : 0;
            band += f[i] * e[i];
        }
        for (int i = 0; i < n; ++i) {
            v[i] /= sqrt(norm);
            double weight = creal(v[i] * conj(v[i]));
            mean_e += weight * e[i];
            mean_f += weight * f[i];
        }
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
            int at = width * (j * n + i);
            double complex h = entry(v, e, mean_e, i, j);
            a[at] = creal(h);
            if (z) a[at+1] = i == j ? 0 : cimag(h);
        }
        GPU(OpenMXGpuMemcpy(pb.a, a, bytes, OPENMX_GPU_COPY_HOST_TO_DEVICE));
        EigenRefineReport rep = {0};
        pb.warm = step;
        CHECK(openmx_eigen_refine_prepare(&st, dev, &pb, w, &rep) == 1);
        CHECK(rep.fp32_solved == !step);
        for (int i = 0; i < n; ++i) f0[i] = occupation(w[i], i + 1, NULL);
        int ok = openmx_eigen_refine_finish(&st, dev, &pb, f0, &rep);
        GPU(OpenMXGpuMemcpy(x, pb.a, bytes, OPENMX_GPU_COPY_DEVICE_TO_HOST));
        if (split || reject) {
            CHECK(!ok && !st.basis_valid && rep.persistent == split);
            if (reject) CHECK(trial.retry && trial.rejected && trial.attempted && trial.completed==2);
            for (int j = 0; j < n; ++j) for (int i = j; i < n; ++i) {
                int at = width * (j * n + i);
                CHECK(a[at] == x[at] && (!z || a[at+1] == x[at+1]));
            }
            printf("n=%d m=%d complex=%d split=%d: FP64 retry input intact\n", n, m, z, split);
            continue;
        }
        CHECK(ok && st.basis_valid && rep.columns == m && rep.rr_clusters > 0);
        GPU(OpenMXGpuMemcpy(w, pb.w, m * sizeof(double), OPENMX_GPU_COPY_DEVICE_TO_HOST));
        double dp = 0, de = 0, sum = 0;
        for (int k = 0; k < m; ++k) {
            CHECK(isfinite(w[k]));
            de = fmax(de, fabs(w[k] - e[k]));
            f0[k] = occupation(w[k], k + 1, NULL);
            sum += w[k] * f0[k];
            for (int i = k * n; i < (k+1) * n; ++i)
                vectors[i] = z ? x[2*i] + I * x[2*i+1] : x[i];
        }
        for (int j = 0; j < n; ++j) for (int i = j; i < n; ++i) {
            double complex p = 0;
            for (int k = 0; k < m; ++k)
                p += vectors[k*n+i] * f0[k] * conj(vectors[k*n+j]);
            double error = cabs(p - entry(v, f, mean_f, i, j));
            CHECK(isfinite(error));
            dp = fmax(dp, error);
        }
        printf("n=%d m=%d complex=%d warm=%d: max|dP| %.3e max|dE| %.3e |dEband| %.3e\n",
               n, m, z, step, dp, de, fabs(sum - band));
        CHECK(dp < 1.e-10 && de < 1.e-9 && fabs(sum - band) < 1.e-9);
    }
    openmx_eigen_refine_state_release(&st);
    GPU(OpenMXGpuFree(pb.a));
    GPU(OpenMXGpuFree(pb.x));
    GPU(OpenMXGpuFree(pb.w));
    GPU(OpenMXGpuFree(pb.fp32));
    free(a);
    free(x);
    free(vectors);
}

int main(int argc, char **argv)
{
    void *dw = NULL;
    size_t db = 0;
    EigenRefineDevice dev = {.d_work=&dw, .d_work_bytes=&db, .try_malloc=OPENMX_GPU_SDK_MALLOC,
                             .host_malloc=host_alloc};
    /* The workspace budget queries the application communicator when the
       launcher does not provide a node-local rank count. */
    CHECK(MPI_Init(&argc, &argv) == MPI_SUCCESS);
    mpi_comm_level1 = MPI_COMM_WORLD;
    openmx_set_fp32_enabled(1);
    openmx_gemmul8SetEnabled(1);
    GPU(OpenMXGpuMalloc(&dev.d_info, sizeof(*dev.d_info)));
#if OPENMX_GPU_HIP
    CHECK(hipblasCreate(&dev.hipblas) == HIPBLAS_STATUS_SUCCESS);
#else
    void *hw = NULL;
    size_t hb = 0;
    dev.h_work = &hw;
    dev.h_work_bytes = &hb;
    GPU(cudaStreamCreate(&dev.stream));
    CHECK(cublasCreate(&dev.cublas) == CUBLAS_STATUS_SUCCESS);
    CHECK(cusolverDnCreate(&dev.cusolver) == CUSOLVER_STATUS_SUCCESS);
    CHECK(cusolverDnSetStream(dev.cusolver, dev.stream) == CUSOLVER_STATUS_SUCCESS);
#endif
#if !OPENMX_GPU_HIP
    if (argc >= 2 && !strcmp(argv[1], "--replay-si216")) {
        int ranks;
        CHECK(MPI_Comm_size(mpi_comm_level1, &ranks) == MPI_SUCCESS && ranks == 1 && argc >= 4);
        for (int i = 3; i < argc; ++i) replay_si216(&dev, argv[i], argv[2]);
    } else
#endif
    for (int z = 0; z < 2; ++z) {
        check_problem(&dev, 192, 128, z, 0, 0);
        check_problem(&dev, 67, 66, z, 0, 0);
        check_problem(&dev, 192, 192, z, 0, 0);
        check_problem(&dev, 195, 119, z, 1, 0);
        check_problem(&dev, 192, 128, z, 0, 1);
    }
    openmx_eigen_refine_device_release(&dev);
    openmx_gemmul8ReleaseWorkspaces();
    GPU(OpenMXGpuFree(dev.d_info));
    if (dw) GPU(OpenMXGpuFree(dw));
#if OPENMX_GPU_HIP
    CHECK(hipblasDestroy(dev.hipblas) == HIPBLAS_STATUS_SUCCESS);
#else
    free(hw);
    CHECK(cusolverDnDestroy(dev.cusolver) == CUSOLVER_STATUS_SUCCESS);
    CHECK(cublasDestroy(dev.cublas) == CUBLAS_STATUS_SUCCESS);
    GPU(cudaStreamDestroy(dev.stream));
#endif
    CHECK(MPI_Finalize() == MPI_SUCCESS);
    return 0;
}
