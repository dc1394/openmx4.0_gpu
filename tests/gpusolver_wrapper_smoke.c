/* Validate cached host/OpenACC wrappers, partial output and cache release.
   The Hermitian case is a diagonal-unitary transform of the tridiagonal
   Laplacian, so both cases have the analytic eigenvalues 2-2*cos(k*pi/(n+1)). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct { double r, i; } dcomplex;
/* Standalone smoke test, one local rank on device zero. */
int SCF_Gpu_Num = 1;
int openmx_gpu_local_rank_noncollective(void) { return 0; }
int openmx_gpu_local_size_noncollective(void) { return 1; }
int openmx_gpu_map_rank_to_device(int rank, int size, int count)
{
    if (rank != 0 || size != 1 || count != 1) abort();
    return 0;
}
int gpusolver_Syevd(double *, double *, int);
int32_t gpusolver_Syevdx(double *, double *, int32_t, int32_t);
int32_t gpusolver_Syevdx_Complex(dcomplex *, double *, int32_t, int32_t);
int32_t gpusolver_Syevdx_openacc(double *, double *, int32_t, int32_t);
int32_t gpusolver_Syevdx_Complex_openacc(dcomplex *, double *, int32_t, int32_t);
void openmx_gpusolver_cache_release(void);

static void run_case(int n, int maxn, int complex_matrix, int resident)
{
    double *a = calloc((size_t)n*n, sizeof(double));
    dcomplex *z = calloc((size_t)n*n, sizeof(dcomplex));
    double *w = calloc(maxn+1, sizeof(double));
    double worst = 0, worst_residual = 0;
    if (!a || !z || !w) exit(1);
    for (int repeat = 0; repeat < 2; ++repeat) {
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
            double t = i == j ? 2.0 : abs(i-j) == 1 ? -1.0 : 0.0;
            a[j*n+i] = t;
            z[j*n+i].r = t*cos((i-j)*0.17);
            z[j*n+i].i = t*sin((i-j)*0.17);
        }
        w[maxn] = 123456.0;
        int info;
        if (resident && complex_matrix) {
#pragma acc data copy(z[0:n*n], w[0:maxn])
            { info = gpusolver_Syevdx_Complex_openacc(z, w, n, maxn); }
        }
        else if (resident) {
#pragma acc data copy(a[0:n*n], w[0:maxn])
            { info = gpusolver_Syevdx_openacc(a, w, n, maxn); }
        }
        else if (complex_matrix) info = gpusolver_Syevdx_Complex(z, w, n, maxn);
        else if (maxn == n && !repeat) info = gpusolver_Syevd(a, w, n);
        else info = gpusolver_Syevdx(a, w, n, maxn);
        if (info || w[maxn] != 123456.0) {
            fprintf(stderr, "wrapper info=%d guard=%g\n", info, w[maxn]); exit(1);
        }
        for (int k = 0; k < maxn; ++k) {
            double exact = 2-2*cos((k+1)*acos(-1.0)/(n+1));
            double error = fabs(w[k]-exact);
            if (error > worst) worst = error;
            double norm = 0, residual = 0;
            /* Undo the phase before checking the tridiagonal residual. */
            double previous_r = 0, previous_i = 0;
            for (int i = 0; i < n; ++i) {
                size_t p = (size_t)k*n+i;
                double r = a[p], im = 0, next_r = 0, next_i = 0;
                if (complex_matrix) {
                    r = z[p].r*cos(i*0.17) + z[p].i*sin(i*0.17);
                    im = z[p].i*cos(i*0.17) - z[p].r*sin(i*0.17);
                }
                if (i+1 < n) {
                    next_r = complex_matrix ? z[p+1].r*cos((i+1)*0.17) + z[p+1].i*sin((i+1)*0.17) : a[p+1];
                    if (complex_matrix) next_i = z[p+1].i*cos((i+1)*0.17) - z[p+1].r*sin((i+1)*0.17);
                }
                const double dr = (2-w[k])*r - previous_r - next_r;
                const double di = (2-w[k])*im - previous_i - next_i;
                residual += dr*dr + di*di;
                norm += r*r + im*im;
                previous_r = r;
                previous_i = im;
            }
            residual = sqrt(residual);
            if (residual > worst_residual) worst_residual = residual;
            if (!(fabs(norm-1) <= 1e-11 && error <= 1e-11 && residual <= 1e-11)) exit(1);
        }
    }
    printf("wrapper %s %s n=%d maxn=%d max_eigenvalue_error=%.3e max_residual=%.3e\n",
           complex_matrix ? "complex" : "real", resident ? "OpenACC" : "host", n, maxn, worst, worst_residual);
    free(a); free(z); free(w);
}

int main(void)
{
    if (gpusolver_Syevd(NULL, NULL, 0) || !gpusolver_Syevd(NULL, NULL, 4) ||
        !gpusolver_Syevdx(NULL, NULL, 4, 1) || gpusolver_Syevdx(NULL, NULL, 0, 0) != 0 ||
        gpusolver_Syevdx(NULL, NULL, 4, 5) == 0) return 1;
    for (int resident = 0; resident < 2; ++resident)
        for (int c = 0; c < 2; ++c) {
            run_case(64, 64, c, resident);
            run_case(129, 7, c, resident);
            openmx_gpusolver_cache_release();
            run_case(257, 7, c, resident);
        }
    openmx_gpusolver_cache_release();
#ifdef _OPENMP
#pragma omp parallel num_threads(2)
    {
        run_case(64, 7, omp_get_thread_num() % 2, 0);
    }
#endif
    return 0;
}
