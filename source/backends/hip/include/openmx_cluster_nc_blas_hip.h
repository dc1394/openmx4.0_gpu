/* Private to Cluster_DFT_NonCol.c. Included after the shared declarations. */

static const char *ClusterNonCol_HipblasStatusName(hipblasStatus_t status)
{
    switch (status) {
    case HIPBLAS_STATUS_SUCCESS:
        return "HIPBLAS_STATUS_SUCCESS";
    case HIPBLAS_STATUS_NOT_INITIALIZED:
        return "HIPBLAS_STATUS_NOT_INITIALIZED";
    case HIPBLAS_STATUS_ALLOC_FAILED:
        return "HIPBLAS_STATUS_ALLOC_FAILED";
    case HIPBLAS_STATUS_INVALID_VALUE:
        return "HIPBLAS_STATUS_INVALID_VALUE";
    case HIPBLAS_STATUS_ARCH_MISMATCH:
        return "HIPBLAS_STATUS_ARCH_MISMATCH";
    case HIPBLAS_STATUS_MAPPING_ERROR:
        return "HIPBLAS_STATUS_MAPPING_ERROR";
    case HIPBLAS_STATUS_EXECUTION_FAILED:
        return "HIPBLAS_STATUS_EXECUTION_FAILED";
    case HIPBLAS_STATUS_INTERNAL_ERROR:
        return "HIPBLAS_STATUS_INTERNAL_ERROR";
    case HIPBLAS_STATUS_NOT_SUPPORTED:
        return "HIPBLAS_STATUS_NOT_SUPPORTED";
    default:
        return "HIPBLAS_STATUS_UNKNOWN";
    }
}

static int ClusterNonCol_MpiRankForLog(void)
{
    int initialized = 0;
    int rank = -1;

    MPI_Initialized(&initialized);
    if (initialized) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    }

    return rank;
}

static void ClusterNonCol_RequireOpenMPTargetDevice(const char *where)
{
    int devices = omp_get_num_devices();

    if (devices <= 0) {
        fprintf(stderr,
                "<Cluster> rank %d: %s requires an OpenMP GPU target, but omp_get_num_devices() returned %d.\n",
                ClusterNonCol_MpiRankForLog(), where, devices);
        fflush(stderr);
        ClusterNonCol_AbortWithMessage("Cluster_DFT_NonCol GPU path cannot continue without an OpenMP target device.");
    }
}

static char ClusterNonCol_DgemmOpChar(hipblasOperation_t op)
{
    return (op == HIPBLAS_OP_N) ? 'N' : 'T';
}

static void ClusterNonCol_DgemmCPU(hipblasOperation_t transa, hipblasOperation_t transb, int m, int n, int k,
                                   const double *A, const double *B, double *C)
{
    char ta = ClusterNonCol_DgemmOpChar(transa);
    char tb = ClusterNonCol_DgemmOpChar(transb);
    INTEGER mi = m, ni = n, ki = k, lda = ta == 'N' ? m : k, ldb = tb == 'N' ? k : n, ldc = m;
    double alpha = 1.0, beta = 0.0;

    F77_NAME(dgemm, DGEMM)(&ta, &tb, &mi, &ni, &ki, &alpha, (double *)A, &lda, (double *)B, &ldb, &beta, C, &ldc);
}

static void ClusterNonCol_LogGemmRetry(const char *where, const char *kind, hipblasStatus_t status, int m, int n,
                                          int k)
{
    fprintf(stderr,
            "<GEMM> rank %d: GPU GEMM bridge failed in %s for %sGEMM(m=%d,n=%d,k=%d): %s (%d). "
            "Retrying with native hipBLAS.\n",
            ClusterNonCol_MpiRankForLog(), where, kind, m, n, k, ClusterNonCol_HipblasStatusName(status),
            (int)status);
    fflush(stderr);
}

static void ClusterNonCol_LogGemmCpuFallback(const char *where, const char *kind, const char *backend,
                                             hipblasStatus_t status, int m, int n, int k)
{
    fprintf(stderr,
            "<GEMM> rank %d: %s failed in %s for %sGEMM(m=%d,n=%d,k=%d): %s (%d). "
            "Falling back to CPU BLAS for this GEMM.\n",
            ClusterNonCol_MpiRankForLog(), backend, where, kind, m, n, k, ClusterNonCol_HipblasStatusName(status),
            (int)status);
    fflush(stderr);
}

static void ClusterNonCol_LogHipCpuFallback(const char *where, const char *kind, hipError_t status, int m, int n,
                                             int k)
{
    fprintf(stderr,
            "<GEMM> rank %d: GPU setup/transfer failed in %s for %sGEMM(m=%d,n=%d,k=%d): %s (%d). "
            "Falling back to CPU BLAS for this GEMM.\n",
            ClusterNonCol_MpiRankForLog(), where, kind, m, n, k, hipGetErrorString(status), (int)status);
    fflush(stderr);
}

static void ClusterNonCol_LogGemmBackendOnce(ClusterNonColState *state, const char *kind, const char *backend, int m, int n, int k)
{

    int rank = ClusterNonCol_MpiRankForLog();
    int *logged;

    if (!ClusterNonCol_GpuVerbose()) return;

    if (rank != 0) return;

    if (kind[0] == 'D') {
        logged = (backend[0] == 'G') ? &state->LogGemmBackendOnce_logged_d_gemmul8 : &state->LogGemmBackendOnce_logged_d_native;
    }
    else {
        logged = (backend[0] == 'G') ? &state->LogGemmBackendOnce_logged_z_gemmul8 : &state->LogGemmBackendOnce_logged_z_native;
    }

    if (*logged) return;

    fprintf(stderr,
            "<GEMM> rank %d: using %s for %sGEMM(m=%d,n=%d,k=%d).\n",
            rank, backend, kind, m, n, k);
    fflush(stderr);
    *logged = 1;
}

static hipblasStatus_t ClusterNonCol_TryDeviceDgemm(ClusterNonColState *state, hipblasHandle_t handle, hipblasOperation_t transa,
                                                   hipblasOperation_t transb, int m, int n, int k, const double *A,
                                                   const double *B, double *C, const char *where)
{
    const double alpha = 1.0;
    const double beta = 0.0;
    hipblasStatus_t status;
    const long long native_before = openmx_gemmul8NativeCalls(0);

    const int lda = transa == HIPBLAS_OP_N ? m : k;
    const int ldb = transb == HIPBLAS_OP_N ? k : n;
    status = openmx_gemmul8Dgemm(handle, transa, transb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, m);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ClusterNonCol_LogGemmBackendOnce(state, "D", openmx_gemmul8NativeCalls(0) == native_before ?
                                       "GEMMul8" : "native hipBLAS", m, n, k);
        return status;
    }

    ClusterNonCol_LogGemmRetry(where, "D", status, m, n, k);
    status = hipblasDgemm(handle, transa, transb, m, n, k, &alpha, A, lda, B, ldb, &beta, C, m);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ClusterNonCol_LogGemmBackendOnce(state, "D", "native hipBLAS", m, n, k);
    }
    return status;
}

/* The forward transform S^T M S of the host-staged solve: every matrix goes
   to the device and back.  shared is a hipBLAS handle to borrow (the device
   solve's), NULL for one of the call's own. */
static void ClusterNonCol_TransformRealDenseMatricesGPU(ClusterNonColState *state, int n, const double *S, double **matrices, int matrix_count,
                                                        double *work, hipblasHandle_t shared)
{
    hipblasHandle_t handle = shared;
    double *d_S = NULL;
    double *d_A = NULL;
    double *d_C = NULL;
    size_t bytes = ClusterNonCol_CheckedMulCount((size_t)n * (size_t)n, sizeof(double), "real GEMM bytes");
    hipError_t hip_status;
    hipblasStatus_t blas_status = HIPBLAS_STATUS_SUCCESS;

    if (handle == NULL) blas_status = OpenMX_Resource_BlasCreate(state->resources,&handle);
    if (blas_status != HIPBLAS_STATUS_SUCCESS) {
        for (int i = 0; i < matrix_count; i++) {
            ClusterNonCol_LogGemmCpuFallback("ClusterNonCol_TransformRealDenseMatricesGPU:create", "D",
                                             "native hipBLAS", blas_status, n, n, n);
            ClusterNonCol_DgemmCPU(HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, matrices[i], S, work);
            ClusterNonCol_DgemmCPU(HIPBLAS_OP_T, HIPBLAS_OP_N, n, n, n, S, work, matrices[i]);
        }
        return;
    }

    hip_status = OpenMX_Resource_GpuMalloc(state->resources,(void **)&d_S,bytes);
    if (hip_status != hipSuccess) goto setup_failed;
    hip_status = OpenMX_Resource_GpuMalloc(state->resources,(void **)&d_A,bytes);
    if (hip_status != hipSuccess) goto setup_failed;
    hip_status = OpenMX_Resource_GpuMalloc(state->resources,(void **)&d_C,bytes);
    if (hip_status != hipSuccess) goto setup_failed;
    hip_status = hipMemcpy(d_S, S, bytes, hipMemcpyHostToDevice);
    if (hip_status != hipSuccess) goto setup_failed;

    for (int i = 0; i < matrix_count; i++) {
        int use_cpu = 0;

        hip_status = hipMemcpy(d_A, matrices[i], bytes, hipMemcpyHostToDevice);
        if (hip_status != hipSuccess) {
            ClusterNonCol_LogHipCpuFallback("ClusterNonCol_TransformRealDenseMatricesGPU:copyin", "D",
                                             hip_status, n, n, n);
            use_cpu = 1;
        }

        if (!use_cpu) {
            blas_status = ClusterNonCol_TryDeviceDgemm(state, handle, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n,
                                                       d_A, d_S, d_C,
                                                       "ClusterNonCol_TransformRealDenseMatricesGPU:H*S");
            if (blas_status != HIPBLAS_STATUS_SUCCESS) {
                ClusterNonCol_LogGemmCpuFallback("ClusterNonCol_TransformRealDenseMatricesGPU:H*S", "D",
                                                 "native hipBLAS", blas_status, n, n, n);
                use_cpu = 1;
            }
        }

        if (!use_cpu) {
            blas_status = ClusterNonCol_TryDeviceDgemm(state, handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, n, n,
                                                       d_S, d_C, d_A,
                                                       "ClusterNonCol_TransformRealDenseMatricesGPU:S^T*(H*S)");
            if (blas_status != HIPBLAS_STATUS_SUCCESS) {
                ClusterNonCol_LogGemmCpuFallback("ClusterNonCol_TransformRealDenseMatricesGPU:S^T*(H*S)", "D",
                                                 "native hipBLAS", blas_status, n, n, n);
                use_cpu = 1;
            }
        }

        if (!use_cpu) {
            hip_status = hipMemcpy(work, d_A, bytes, hipMemcpyDeviceToHost);
            if (hip_status != hipSuccess) {
                ClusterNonCol_LogHipCpuFallback("ClusterNonCol_TransformRealDenseMatricesGPU:copyout", "D",
                                                 hip_status, n, n, n);
                use_cpu = 1;
            }
        }

        /* Only publish a complete copy. On transfer failure the CPU needs
           the original matrix, not a partially overwritten device result. */
        if (!use_cpu) memcpy(matrices[i],work,bytes);
        if (use_cpu) {
            ClusterNonCol_DgemmCPU(HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, matrices[i], S, work);
            ClusterNonCol_DgemmCPU(HIPBLAS_OP_T, HIPBLAS_OP_N, n, n, n, S, work, matrices[i]);
        }
    }

    if (d_C != NULL) wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,d_C));
    if (d_A != NULL) wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,d_A));
    if (d_S != NULL) wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,d_S));
    if (handle != shared) OpenMXBlasWait(OpenMX_Resource_BlasDestroy(state->resources,handle));
    return;

setup_failed:
    ClusterNonCol_LogHipCpuFallback("ClusterNonCol_TransformRealDenseMatricesGPU:setup", "D", hip_status, n, n, n);
    if (d_C != NULL) OpenMX_Resource_GpuFree(state->resources,d_C);
    if (d_A != NULL) OpenMX_Resource_GpuFree(state->resources,d_A);
    if (d_S != NULL) OpenMX_Resource_GpuFree(state->resources,d_S);
    if (handle != NULL && handle != shared) OpenMX_Resource_BlasDestroy(state->resources,handle);
    for (int i = 0; i < matrix_count; i++) {
        ClusterNonCol_DgemmCPU(HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, matrices[i], S, work);
        ClusterNonCol_DgemmCPU(HIPBLAS_OP_T, HIPBLAS_OP_N, n, n, n, S, work, matrices[i]);
    }
}

/* The back transform of the host-staged solve (no device room for the
   device-resident one, or OPENMX_CLUSTER_NC_DEVICE_SOLVE=0): V (host,
   n2 x n2, the eigenvectors of the transformed problem in its first maxn
   columns) becomes the state-major dense_evec (host, state l of basis i at
   l + i ld, l < maxn),

       dense_evec[l + i ld] = sum_j S[i' + j' n] V[j + l n2]

   over the spin block of i (i' = i mod n, j' = j mod n): the transpose
   vt = V(:, 0:maxn)^T and, per spin half, one real GEMM of the real view of
   vt (2 maxn x n) with S^T, as the device-resident back transform does.  The
   former form, one complex GEMM against an n2 x n2 copy of diag(S, S) (four
   times the work, and that copy kept on the host: 505 MB at n2 = 5616), is
   gone.  On the device when it has room for the three panels (handle may
   be NULL), else with CPU BLAS. */
static void ClusterNonCol_BackTransformHostStaged(ClusterNonColState *state, int n, int n2, int maxn, const dcomplex *V, const double *S,
                                                  dcomplex *dense_evec, int ld, hipblasHandle_t handle)
{
    dcomplex *vt;
    INTEGER m2 = 2 * maxn, ni = n, ldv = 2 * maxn, lds = n, ldc = 2 * ld;
    double alpha = 1.0, beta = 0.0;
    char ta = 'N', tb = 'T';

    if (ClusterNonCol_BackTransformHost_HIP(handle, n, n2, maxn, V, S, dense_evec, ld) == 0) return;

    if (2 <= level_stdout) {
        fprintf(stderr, "<GEMM> rank %d: the host-staged back transform (maxn=%d, n2=%d) has no room on the device; "
                "CPU BLAS.\n", ClusterNonCol_MpiRankForLog(), maxn, n2);
        fflush(stderr);
    }
    vt = (dcomplex *)ClusterNonCol_MallocArray(state, ClusterNonCol_CheckedMulCount((size_t)maxn, (size_t)n2,
                                                                             "back transform panel"),
                                               sizeof(dcomplex), "back transform panel");
    for (int col = 0; col < n2; col++) {
        for (int l = 0; l < maxn; l++) {
            vt[(size_t)l + (size_t)col * (size_t)maxn] = V[(size_t)col + (size_t)l * (size_t)n2];
        }
    }
    for (int half = 0; half < 2; half++) {
        size_t const col = (size_t)half * (size_t)n;

        F77_NAME(dgemm, DGEMM)(&ta, &tb, &m2, &ni, &ni, &alpha, (double *)vt + (size_t)2 * (size_t)maxn * col, &ldv,
                               (double *)S, &lds, &beta, (double *)dense_evec + (size_t)2 * (size_t)ld * col, &ldc);
    }
    openmx_core_native_free(state->resources,vt);
}
