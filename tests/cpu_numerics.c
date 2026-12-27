/* Exercise the selected MPI/BLACS, real/complex ScaLAPACK and the production
   ELPA1/ELPA2 adapters against analytically known matrices. */
#include "openmx_elpa_cpu.h"
#include <complex.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void Cblacs_get(int, int, int *);
extern void Cblacs_gridinit(int *, const char *, int, int);
extern void Cblacs_gridexit(int);
extern void F77_NAME(descinit, DESCINIT)(int *, int *, int *, int *, int *, int *, int *, int *, int *, int *);
extern void F77_NAME(pdpotrf, PDPOTRF)(const char *, int *, double *, int *, int *, int *, int *);
extern void F77_NAME(pzpotrf, PZPOTRF)(const char *, int *, void *, int *, int *, int *, int *);
#ifdef OPENMX_TEST_CXX_BOUNDARY
extern int openmx_test_cpu_cxx(void);
#endif
#ifdef OPENMX_TEST_CPU_KPATH
extern int openmx_test_cpu_kpath(void);
#endif
#ifdef OPENMX_TEST_CPU_HERMITIAN
extern int openmx_test_cpu_hermitian(void);
#endif

#ifndef OPENMX_TEST_SCALAPACK_ONLY
/* The eigenvectors are gathered to every rank (two ranks, 16 rows) and
   checked by the residual ||A q - lambda q|| and by Q^T Q = I. ELPA's
   2-stage back-transformation kernels, selected at run time among the SIMD
   variants, determine the vectors; eigenvalues alone would not notice a
   broken kernel build. */
static void gather_rows(const void *local, void *full, int n, int local_rows, int block, int size, MPI_Datatype type, size_t width)
{
    char gathered[2 * 128 * 16];
    MPI_Allgather(local, local_rows * n, type, gathered, local_rows * n, type, MPI_COMM_WORLD);
    for (int r = 0; r < size; ++r)
        for (int i = 0; i < local_rows; ++i) {
            int row = (i / block * size + r) * block + i % block;
            for (int k = 0; k < n; ++k)
                memcpy((char *)full + (row * n + k) * width,
                       gathered + ((size_t)r * local_rows * n + (size_t)k * local_rows + i) * width, width);
        }
}

static int check_real_vectors(const double *q, const double *ev, int n, int local_rows, int block, int size)
{
    double full[16 * 16];
    int bad = 0;
    gather_rows(q, full, n, local_rows, block, size, MPI_DOUBLE, sizeof(double));
    for (int k = 0; k < n; ++k) {
        for (int row = 0; row < n; ++row) {
            double aq = 2. * full[row * n + k] + (row > 0 ? full[(row - 1) * n + k] : 0.)
                      + (row + 1 < n ? full[(row + 1) * n + k] : 0.);
            if (!isfinite(aq) || fabs(aq - ev[k] * full[row * n + k]) > 1e-10) bad = 1;
        }
        for (int l = 0; l < n; ++l) {
            double dot = 0.;
            for (int row = 0; row < n; ++row) dot += full[row * n + k] * full[row * n + l];
            if (fabs(dot - (k == l)) > 1e-10) bad = 1;
        }
    }
    return bad;
}

static int check_complex_vectors(const double complex *v, const double *ev, int n, int local_rows, int block, int size)
{
    double complex full[16 * 16];
    int bad = 0;
    gather_rows(v, full, n, local_rows, block, size, MPI_C_DOUBLE_COMPLEX, sizeof(double complex));
    for (int k = 0; k < n; ++k) {
        for (int row = 0; row < n; ++row) {
            double complex av = 2. * full[row * n + k] + (row > 0 ? I * full[(row - 1) * n + k] : 0.)
                              - (row + 1 < n ? I * full[(row + 1) * n + k] : 0.);
            if (!isfinite(creal(av)) || !isfinite(cimag(av)) || cabs(av - ev[k] * full[row * n + k]) > 1e-10) bad = 1;
        }
        for (int l = 0; l < n; ++l) {
            double complex dot = 0.;
            for (int row = 0; row < n; ++row) dot += conj(full[row * n + k]) * full[row * n + l];
            if (cabs(dot - (k == l)) > 1e-10) bad = 1;
        }
    }
    return bad;
}

/* On a one-process grid ELPA keeps the Householder vectors of its band step in
   a local array. The OpenMP path wrote one column too many when n is a multiple
   of the bandwidth plus one: 33 (complex), 65, 129, 257, ... with OpenMX's block
   sizes. The matrix is dense, so displaced vectors spoil the eigenvectors.
   ELPA's one-stage back-transformation failed instead when the matrix is not
   dense: blocks of `coupled` states without coupling between them (n: dense)
   give zero Householder vectors. */
static int check_one_process(int stage, int n, int coupled, int is_complex)
{
    const size_t size = (size_t)n * n;
    double *ev = malloc(n * sizeof(*ev));
    double complex *full = malloc(size * sizeof(*full)), *q = malloc(size * sizeof(*q));
    int block = 128, bad = 0;
    MPI_Comm rows, cols;
    if (!ev || !full || !q) MPI_Abort(MPI_COMM_WORLD, 4);
    while (block > n) block /= 2; /* the rule of the band and cluster solvers */
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const size_t k = (size_t)j * n + i;
            full[k] = .03 * cos(i + j + 2.) + .02 * sin((i + 1.) * (j + 1.)) + (i == j ? 2. + .3 * i : 0.);
            if (is_complex) full[k] += .025 * I * sin((double)(i - j));
            if (i / coupled != j / coupled) full[k] = 0.;
        }
    MPI_Comm_dup(MPI_COMM_SELF, &rows);
    MPI_Comm_dup(MPI_COMM_SELF, &cols);
    int frows = (int)MPI_Comm_c2f(rows), fcols = (int)MPI_Comm_c2f(cols), self = (int)MPI_Comm_c2f(MPI_COMM_SELF);
    if (is_complex) {
        double complex *a = malloc(size * sizeof(*a));
        if (!a) MPI_Abort(MPI_COMM_WORLD, 4);
        memcpy(a, full, size * sizeof(*a));
        if (stage == 1)
            F77_NAME(solve_evp_complex, SOLVE_EVP_COMPLEX)(&n, &n, a, &n, ev, q, &n, &block, &frows, &fcols);
        else
            F77_NAME(elpa_solve_evp_complex_2stage_double_impl, ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)(
                &n, &n, a, &n, ev, q, &n, &block, &n, &frows, &fcols, &self);
        free(a);
    } else {
        double *ra = malloc(size * sizeof(*ra)), *rq = malloc(size * sizeof(*rq));
        if (!ra || !rq) MPI_Abort(MPI_COMM_WORLD, 4);
        for (size_t k = 0; k < size; ++k) ra[k] = creal(full[k]);
        if (stage == 1)
            F77_NAME(solve_evp_real, SOLVE_EVP_REAL)(&n, &n, ra, &n, ev, rq, &n, &block, &frows, &fcols);
        else
            F77_NAME(elpa_solve_evp_real_2stage_double_impl, ELPA_SOLVE_EVP_REAL_2STAGE_DOUBLE_IMPL)(
                &n, &n, ra, &n, ev, rq, &n, &block, &n, &frows, &fcols, &self);
        for (size_t k = 0; k < size; ++k) q[k] = rq[k];
        free(rq);
        free(ra);
    }
    MPI_Comm_free(&cols);
    MPI_Comm_free(&rows);
    for (int k = 0; k < n; ++k) {
        const double complex *v = q + (size_t)k * n;
        for (int i = 0; i < n; ++i) {
            double complex r = -ev[k] * v[i];
            for (int j = 0; j < n; ++j) r += full[(size_t)j * n + i] * v[j];
            if (!(cabs(r) < 1e-10)) bad = 1;
        }
        for (int l = 0; l < n; ++l) {
            double complex dot = k == l ? -1. : 0.;
            for (int i = 0; i < n; ++i) dot += conj(v[i]) * q[(size_t)l * n + i];
            if (!(cabs(dot) < 1e-10)) bad = 1;
        }
    }
    if (bad) fprintf(stderr, "ELPA%d %s, one process, n=%d, coupled=%d, block=%d: wrong eigenvectors\n",
                     stage, is_complex ? "complex" : "real", n, coupled, block);
    free(q); free(full); free(ev);
    return bad;
}
#endif

int main(int argc, char **argv)
{
    int rank, size, context, info, failed = 0, all_failed;
    int n = 16, block = 2, zero = 0, one = 1, desc[9];
#ifdef OPENMX_TEST_CPU_KPATH
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 2);
#else
    MPI_Init(&argc, &argv);
#endif
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#ifdef OPENMX_TEST_CXX_BOUNDARY
    if (openmx_test_cpu_cxx() != 6) failed = 1;
#endif
#ifdef OPENMX_TEST_CPU_KPATH
    if (!openmx_test_cpu_kpath()) failed = 1;
#endif
#ifdef OPENMX_TEST_CPU_HERMITIAN
    if (!openmx_test_cpu_hermitian()) failed = 1;
#endif
    if (size != 2) MPI_Abort(MPI_COMM_WORLD, 2);
    int local_rows = n / size;
    double a[128];
    double complex z[128];
    Cblacs_get(-1, 0, &context);
    Cblacs_gridinit(&context, "R", size, 1);
    F77_NAME(descinit, DESCINIT)(desc, &n, &n, &block, &block, &zero, &zero, &context, &local_rows, &info);
    if (info) MPI_Abort(MPI_COMM_WORLD, 3);
    /* A diagonal matrix makes each local Cholesky element independently
       checkable, including the imaginary part and the descriptor's LP64 ABI. */
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < local_rows; ++i) {
            int row = (i / block * size + rank) * block + i % block;
            a[j * local_rows + i] = row == j ? (j + 1.) * (j + 1.) : 0.;
            z[j * local_rows + i] = a[j * local_rows + i];
        }
    }
    F77_NAME(pdpotrf, PDPOTRF)("L", &n, a, &one, &one, desc, &info);
    if (info) failed = 1;
    F77_NAME(pzpotrf, PZPOTRF)("L", &n, z, &one, &one, desc, &info);
    if (info) failed = 1;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < local_rows; ++i) {
            int row = (i / block * size + rank) * block + i % block;
            if (row >= j) {
                double expected = row == j ? j + 1. : 0.;
                if (!isfinite(a[j * local_rows + i]) ||
                    !isfinite(creal(z[j * local_rows + i])) ||
                    !isfinite(cimag(z[j * local_rows + i])) ||
                    fabs(a[j * local_rows + i] - expected) > 1e-12 ||
                    cabs(z[j * local_rows + i] - expected) > 1e-12) failed = 1;
            }
        }
    }
    Cblacs_gridexit(context);
#ifndef OPENMX_TEST_SCALAPACK_ONLY
    MPI_Comm rows, cols;
    double q[128], ev[16];
    double complex v[128];
    MPI_Comm_dup(MPI_COMM_WORLD, &rows);
    MPI_Comm_split(MPI_COMM_WORLD, rank, 0, &cols);
    int frows = (int)MPI_Comm_c2f(rows), fcols = (int)MPI_Comm_c2f(cols);
    int parent = (int)MPI_Comm_c2f(MPI_COMM_WORLD);
    for (int stage = 1; stage <= 2; ++stage) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < local_rows; ++i) {
                int row = (i / block * size + rank) * block + i % block;
                int index = j * local_rows + i;
                a[index] = row == j ? 2. : abs(row - j) == 1 ? 1. : 0.;
                z[index] = row == j ? 2. : row == j + 1 ? I : row + 1 == j ? -I : 0.;
            }
        }
        if (stage == 1) {
            F77_NAME(solve_evp_real, SOLVE_EVP_REAL)(&n, &n, a, &local_rows, ev, q, &local_rows, &block, &frows, &fcols);
        } else {
            F77_NAME(elpa_solve_evp_real_2stage_double_impl, ELPA_SOLVE_EVP_REAL_2STAGE_DOUBLE_IMPL)(
                &n, &n, a, &local_rows, ev, q, &local_rows, &block, &n, &frows, &fcols, &parent);
        }
        for (int k = 0; k < n; ++k) {
            double expected = 2. - 2. * cos((k + 1.) * acos(-1.) / (n + 1.));
            if (!isfinite(ev[k]) || fabs(ev[k] - expected) > 2e-11) failed = 1;
        }
        if (check_real_vectors(q, ev, n, local_rows, block, size)) failed = 1;
        if (stage == 1) {
            F77_NAME(solve_evp_complex, SOLVE_EVP_COMPLEX)(&n, &n, z, &local_rows, ev, v, &local_rows, &block, &frows, &fcols);
        } else {
            F77_NAME(elpa_solve_evp_complex_2stage_double_impl, ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)(
                &n, &n, z, &local_rows, ev, v, &local_rows, &block, &n, &frows, &fcols, &parent);
        }
        for (int k = 0; k < n; ++k) {
            double expected = 2. - 2. * cos((k + 1.) * acos(-1.) / (n + 1.));
            if (!isfinite(ev[k]) || fabs(ev[k] - expected) > 2e-11) failed = 1;
        }
        if (check_complex_vectors(v, ev, n, local_rows, block, size)) failed = 1;
    }
    MPI_Comm_free(&cols);
    MPI_Comm_free(&rows);
    if (!rank) {
        static const int sizes[] = {32, 33, 34, 65, 97, 129, 257};
        for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i)
            for (int is_complex = 0; is_complex <= 1; ++is_complex)
                failed |= check_one_process(2, sizes[i], sizes[i], is_complex);
        for (int stage = 1; stage <= 2; ++stage)
            for (int is_complex = 0; is_complex <= 1; ++is_complex)
                failed |= check_one_process(stage, 300, 40, is_complex);
    }
#endif
    MPI_Allreduce(&failed, &all_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (!rank) printf("MPI/BLACS and LP64 real/complex numerical libraries: %s\n", all_failed ? "FAIL" : "PASS");
    MPI_Finalize();
    return all_failed;
}
