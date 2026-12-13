/* Private to gpusolver_Syevdx.c. The HIP path stages the input for retry.
   Keep phase correction, nonfinite checks and MAGMA recovery on that path. */

/* magma_openmx.cu */
int    openmx_gpu_zheevd_phase_in(void *d_A, int n, hipStream_t stream);
int    openmx_gpu_eigen_check(int cplx, int phase, void *d_V, int n, int cols, const double *d_w,
                              int *d_bad, hipStream_t stream);
int    openmx_gpu_eigen_check_input(int cplx, const void *d_A, int n, int *d_bad, hipStream_t stream);
int    openmx_gpusolver_use_evd(int n, int maxn);
int    openmx_gpu_eigen_retry_policy(void);
size_t openmx_gpusolver_cache_limit(void);
int    openmx_magma_eigen_gpu(int cplx, int n, int maxn, void *d_A, double *w, int *mout);

#define GPUSOLVER_NONFINITE (-2)

/* an OpenMP-mapped host array stands for its device copy; any other
   pointer is used as it is */
static void *solver_device_view(void *p)
{
    int   device = omp_get_default_device();
    void *mapped;

    if (p == NULL || device == omp_get_initial_device() || !omp_target_is_present(p, device)) return p;
    mapped = omp_get_mapped_ptr(p, device);
    return (mapped != NULL) ? mapped : p;
}

/* rocSOLVER on the staged matrix c->a: the lowest maxn eigenpairs, the
   eigenvalues in c->w and the vectors in the first maxn columns of c->a.
   0, the solver's positive info, GPUSOLVER_NONFINITE or -1000-status. */
static int solver_run(GpusolverContext *c, int n, int maxn, int cplx)
{
    const int                evd = openmx_gpusolver_use_evd(n, maxn);
    const int                kind = 2 * cplx + (evd ? 0 : 1);  /* 0 dsyevd, 1 dsyevdx, 2 zheevd, 3 zheevdx */
    const size_t             width = cplx ? sizeof(hipDoubleComplex) : sizeof(double);
    const hipsolverEigMode_t jobz = HIPSOLVER_EIG_MODE_VECTOR;
    const hipblasFillMode_t  uplo = HIPBLAS_FILL_MODE_LOWER;
    int                      h_info[2] = {0, 0};
    int                      nev = maxn;
    int                      result;

    if (c->query_n != n || c->query_maxn != maxn || c->query_kind != kind) {
        int lwork = 0;

        switch (kind) {
        case 0:
            SOLVER_CHECK(hipsolverDnDsyevd_bufferSize(c->handle, jobz, uplo, n, (const double *)c->a, n, c->w,
                                                      &lwork));
            break;
        case 1:
            SOLVER_CHECK(hipsolverDnDsyevdx_bufferSize(c->handle, jobz, HIPSOLVER_EIG_RANGE_I, uplo, n,
                                                       (const double *)c->a, n, 0.0, 0.0, 1, maxn, &nev, c->w,
                                                       &lwork));
            break;
        case 2:
            SOLVER_CHECK(hipsolverDnZheevd_bufferSize(c->handle, jobz, uplo, n, (const hipDoubleComplex *)c->a, n,
                                                      c->w, &lwork));
            break;
        default:
            SOLVER_CHECK(hipsolverDnZheevdx_bufferSize(c->handle, jobz, HIPSOLVER_EIG_RANGE_I, uplo, n,
                                                       (const hipDoubleComplex *)c->a, n, 0.0, 0.0, 1, maxn, &nev,
                                                       c->w, &lwork));
            break;
        }
        if (lwork < 1) lwork = 1;
        c->query_n = n;
        c->query_maxn = maxn;
        c->query_kind = kind;
        c->query_lwork = lwork;
    }
    result = solver_reserve(&c->work, &c->work_bytes, width * (size_t)c->query_lwork);
    if (result) return result;

    if (cplx && evd) SOLVER_CHECK(openmx_gpu_zheevd_phase_in(c->a, n, c->stream));
    switch (kind) {
    case 0:
        SOLVER_CHECK(hipsolverDnDsyevd(c->handle, jobz, uplo, n, (double *)c->a, n, c->w, (double *)c->work,
                                       c->query_lwork, c->info));
        break;
    case 1:
        SOLVER_CHECK(hipsolverDnDsyevdx(c->handle, jobz, HIPSOLVER_EIG_RANGE_I, uplo, n, (double *)c->a, n,
                                        0.0, 0.0, 1, maxn, &nev, c->w, (double *)c->work, c->query_lwork,
                                        c->info));
        break;
    case 2:
        SOLVER_CHECK(hipsolverDnZheevd(c->handle, jobz, uplo, n, (hipDoubleComplex *)c->a, n, c->w,
                                       (hipDoubleComplex *)c->work, c->query_lwork, c->info));
        break;
    default:
        SOLVER_CHECK(hipsolverDnZheevdx(c->handle, jobz, HIPSOLVER_EIG_RANGE_I, uplo, n,
                                        (hipDoubleComplex *)c->a, n, 0.0, 0.0, 1, maxn, &nev, c->w,
                                        (hipDoubleComplex *)c->work, c->query_lwork, c->info));
        break;
    }
    /* c->info[1]: a non-finite value among the pairs returned (the complex
       divide and conquer also completes its phase similarity here) */
    SOLVER_CHECK(openmx_gpu_eigen_check(cplx, cplx && evd, c->a, n, maxn, c->w, c->info + 1, c->stream));
    SOLVER_CHECK(hipMemcpyAsync(h_info, c->info, sizeof(h_info), hipMemcpyDeviceToHost, c->stream));
    SOLVER_CHECK(hipStreamSynchronize(c->stream));
    if (h_info[0] != 0) return h_info[0];
    /* the subset driver may add eigenvalues degenerate with the last one;
       the one of ROCm 7.2 also returns none at all (info 0) for the
       identity, the zero matrix or a diagonal with repeated entries, which
       the MAGMA retry then solves */
    if (!evd && nev != maxn) return solver_error("eigenpair count", nev);
    if (h_info[1] != 0) return GPUSOLVER_NONFINITE;
    return 0;
}

/* a failed solve that MAGMA does not solve either: the input's state */
static void solver_report_input(GpusolverContext *c, const void *src, int n, int cplx, int result)
{
    const size_t count = (size_t)n * (size_t)n * (cplx ? 2u : 1u);
    double      *h = (double *)malloc(count * sizeof(double));
    size_t       nonfinite = 0, i;
    double       amax = 0.0, asym = 0.0;
    int          r, col;

    if (h == NULL ||
        hipMemcpyAsync(c->a, src, count * sizeof(double), hipMemcpyDefault, c->stream) != hipSuccess ||
        hipMemcpyAsync(h, c->a, count * sizeof(double), hipMemcpyDeviceToHost, c->stream) != hipSuccess ||
        hipStreamSynchronize(c->stream) != hipSuccess) {
        openmx_gpu_consume_oom();
        free(h);
        fprintf(stderr, "OpenMX GPU eigensolver: n=%d failed (%d); the input could not be examined.\n", n, result);
        fflush(stderr);
        return;
    }
    for (i = 0; i < count; i++) {
        if (!isfinite(h[i])) nonfinite++;
        else if (fabs(h[i]) > amax) amax = fabs(h[i]);
    }
    for (col = 0; col < n; col++) {
        for (r = col + 1; r < n; r++) {
            const size_t lo = (size_t)col * n + r, up = (size_t)r * n + col;
            const double d = cplx ? fabs(h[2 * lo] - h[2 * up]) + fabs(h[2 * lo + 1] + h[2 * up + 1])
                                  : fabs(h[lo] - h[up]);

            if (d > asym) asym = d;
        }
    }
    fprintf(stderr, "OpenMX GPU eigensolver: n=%d failed (%d): the input has %zu non-finite values, "
            "max |a| = %.3e, max |a_ij - conj(a_ji)| = %.3e (both triangles; the solvers read the lower)\n",
            n, result, nonfinite, amax, asym);
    fflush(stderr);
    free(h);
}

/* the failed (or, in the retry test, the successful) rocSOLVER solve of
   c->a again with MAGMA, from the unchanged input src; the eigenvalues end
   up in c->w as after rocSOLVER */
static int solver_retry_magma(GpusolverContext *c, const void *src, int n, int maxn, int cplx, int first,
                              int forced)
{
    const size_t abytes = (size_t)n * (size_t)n * (cplx ? sizeof(hipDoubleComplex) : sizeof(double));
    int          mout = 0;
    int          result;

    if (forced) {
        if (!c->retry_announced) {
            c->retry_announced = 1;
            fprintf(stderr, "OpenMX GPU eigensolver: retry test (OPENMX_GPUSOLVER_RETRY_TEST=1): every rocSOLVER "
                    "solve is solved again with MAGMA (first n=%d).\n", n);
            fflush(stderr);
        }
    }
    else {
        if (OPENMX_STDOUT_LEVEL(2)) {
            fprintf(stderr, "OpenMX GPU eigensolver: rocSOLVER %s failed (%d, n=%d, %d pairs); solving again with "
                    "MAGMA.\n", cplx ? "complex" : "real", first, n, maxn);
            fflush(stderr);
        }
    }

    /* MAGMA works on its own queue. Release the failed solver's scratch
       before MAGMA competes for the same memory. Keep the matrix and W. */
    SOLVER_CHECK(hipStreamSynchronize(c->stream));
    if (c->work) {
        SOLVER_CHECK(OpenMXGpuFree(c->work));
        c->work = NULL;
        c->work_bytes = 0;
        c->query_n = 0;
    }
    SOLVER_CHECK(hipMemcpyAsync(c->a, src, abytes, hipMemcpyDefault, c->stream));
    SOLVER_CHECK(hipStreamSynchronize(c->stream));
    if (c->host_bytes < sizeof(double) * (size_t)n) {
        void *p = realloc(c->host, sizeof(double) * (size_t)n);

        if (p == NULL) return solver_error("host eigenvalue buffer allocation", 1);
        c->host = (double *)p;
        c->host_bytes = sizeof(double) * (size_t)n;
    }

    result = openmx_magma_eigen_gpu(cplx, n, maxn, c->a, c->host, &mout);
    if (result == 0 && mout != maxn) result = solver_error("MAGMA eigenpair count", mout);
    if (result == 0) {
        int bad = 0;

        /* the eigenvalues back into c->w; MAGMA's eigenpairs are checked as
           rocSOLVER's were */
        SOLVER_CHECK(hipMemcpyAsync(c->w, c->host, sizeof(double) * (size_t)maxn, hipMemcpyHostToDevice,
                                    c->stream));
        SOLVER_CHECK(openmx_gpu_eigen_check(cplx, 0, c->a, n, maxn, c->w, c->info + 1, c->stream));
        SOLVER_CHECK(hipMemcpyAsync(&bad, c->info + 1, sizeof(int), hipMemcpyDeviceToHost, c->stream));
        SOLVER_CHECK(hipStreamSynchronize(c->stream));
        if (bad) result = GPUSOLVER_NONFINITE;
    }
    if (result == 0) {
        if (!forced) {
            if (OPENMX_STDOUT_LEVEL(2)) {
                fprintf(stderr, "OpenMX GPU eigensolver: the MAGMA solve succeeded (n=%d).\n", n);
                fflush(stderr);
            }
        }
    }
    else {
        solver_report_input(c, src, n, cplx, result);
    }
    return result;
}

static int solve_staged(GpusolverContext *c, void *src, int n, int maxn, int cplx)
{
    int bad = 0;
    int status = openmx_gpu_eigen_check_input(cplx, c->a, n, c->info + 1, c->stream);
    if (!status) status = (int)hipMemcpyAsync(&bad, c->info + 1, sizeof(bad), hipMemcpyDeviceToHost, c->stream);
    if (!status) status = (int)hipStreamSynchronize(c->stream);
    if (status) return solver_error("input check", status);
    if (bad) {
        solver_report_input(c, src, n, cplx, GPUSOLVER_NONFINITE);
        return GPUSOLVER_NONFINITE;
    }

    const int policy = openmx_gpu_eigen_retry_policy();
    const int result = solver_run(c, n, maxn, cplx);
    if (policy != 0 && (result != 0 || policy == 2))
        return solver_retry_magma(c, src, n, maxn, cplx, result, result == 0);
    return result;
}
