/* Private to Divide_Conquer.c. Included after the shared declarations. */

/****************************************************
   GPU solve of the non-collinear clusters (DC_NonCol)
****************************************************/

/* EigenBand_lapack on the CPU at every size: under scf.eigen.lib gpusolver
   it would send n >= GPU_CPU_SWITCH_NUM to the GPU solver wrappers, which
   the CPU path of DC_NonCol (also the fallback of its GPU solve) must not
   do. */
static void DC_EigenBand_lapack_cpu(dcomplex **a, double *ko, int n)
{
    int saved_scf_eigen_lib_flag = scf_eigen_lib_flag;

    scf_eigen_lib_flag = ELPA2;
    EigenBand_lapack(a, ko, n, n, 1);
    scf_eigen_lib_flag = saved_scf_eigen_lib_flag;
}

/* Device memory a GPU eigensolve leaves free (the NVIDIA version's cuSOLVER
   workspace preflight).  The collinear solves use MAGMA, which sizes and
   checks its own workspace; the non-collinear admission keeps this much
   of the shared device free. */
static size_t DC_GpuSolver_EigenReserveBytes(void)
{
    unsigned reserve_mib;

    reserve_mib = DC_EnvU32(OPENMX_ENV_EXT_GPUSOLVER_MIN_FREE_AFTER_MB, 1536u);
    reserve_mib = DC_EnvU32(OPENMX_ENV_GPUSOLVER_MIN_FREE_AFTER_MB, reserve_mib);

    return (size_t)reserve_mib * (size_t)1024 * (size_t)1024;
}

/* Buffers of the non-collinear solve.  The device matrices are sized once
   per DC_NonCol call for the largest admitted cluster and returned at its
   end; the stream and hipBLAS handle are those of DC_gpusolver_ctx, and the
   pinned staging buffer stays until the run boundary. */




static void DCNonCol_GpuRelease(DCState *state, int keep_stage)
{
    DCNonColGpuCtx *nc = &state->noncol_gpu;

    if (nc->d_A != NULL)
        wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,nc->d_A));
    if (nc->d_Y != NULL)
        wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,nc->d_Y));
    if (nc->d_T != NULL)
        wait_hipfunc(OpenMX_Resource_GpuFree(state->resources,nc->d_T));
    nc->d_A = NULL;
    nc->d_Y = NULL;
    nc->d_T = NULL;
    nc->num = 0;

    if (!keep_stage) {
        if (nc->h_stage != NULL)
            wait_hipfunc(OpenMX_Resource_HostFree(state->resources,nc->h_stage));
        nc->h_stage       = NULL;
        nc->h_stage_bytes = 0;
        nc->reports       = 0;
    }
}

/* byte offset of the complex rows in the staging buffer */
static size_t DCNonCol_StageOffset(int num)
{
    size_t bytes = DC_CheckedArrayBytes(DC_CheckedMulCount((size_t)num, (size_t)num, "DC NonCol GPU overlap"),
                                        sizeof(double), "DC NonCol GPU overlap");

    return (bytes + 255) / 256 * 256;
}

static size_t DCNonCol_ComplexBytes(int num)
{
    return DC_CheckedArrayBytes(DC_CheckedMulCount(2 * (size_t)num, 2 * (size_t)num, "DC NonCol GPU matrix"),
                                sizeof(hipDoubleComplex), "DC NonCol GPU matrix");
}

/* Device bytes of one rank for clusters up to num: d_A, d_Y and d_T, the
   eigensolver workspace (MAGMA's is about one matrix, rocSOLVER's zheevd is
   counted as two), the hipBLAS (or GEMMul8) workspace and some slack. */
static size_t DCNonCol_GpuNeedBytes(DCState *state, int num)
{
    size_t zmat = DCNonCol_ComplexBytes(num);
    size_t gemm = DC_GpuSolver_HipblasReserveBytes();
    size_t need;

    if (!state->gpusolver_gemmul8_disabled) {
        size_t gemmul8 = openmx_gemmul8DWorkspaceSize(4 * num, num, num);

        if (gemm < gemmul8)
            gemm = gemmul8;
    }

    need = DC_CheckedMulCount(zmat, openmx_gpu_eigensolver_use_hipsolver() ? 4u : 3u, "DC NonCol GPU memory");
    need += DCNonCol_StageOffset(num) + gemm + (size_t)64 * 1024 * 1024;
    return need;
}

/* Device-memory admission of the non-collinear GPU solve for one DC_NonCol
   call, agreed by the ranks sharing a GPU.  Collective over mpi_comm_level1:
   every rank calls it whenever scf.eigen.lib is gpusolver (that flag is the
   same on all ranks).  A rank needs DCNonCol_GpuNeedBytes() for its largest
   cluster with 2*NUM >= OPENMX_DC_NONCOL_GPU_THRESHOLD; the sum over the
   ranks of a GPU must fit into the smallest free memory they see minus
   GPUSOLVER_MIN_FREE_AFTER_MB.  Returns the admitted capacity (that NUM),
   or 0 when this call solves every cluster on the CPU. */
static int DCNonCol_GpuAdmit(DCState *state, int matomnum, const int *Msize)
{

    MPI_Comm           node_comm = MPI_COMM_NULL, gpu_comm = MPI_COMM_NULL;
    unsigned long long my_need = 0, my_free, group_need = 0, group_free = 0;
    unsigned long long reserve = (unsigned long long)DC_GpuSolver_EigenReserveBytes();
    size_t             free_bytes = 0, total_bytes = 0;
    int                max_num = 0, device = 0, node_rank = 0, gpu_rank = 0, gpu_ranks = 1, Mc_AN, fits;

    state->noncol_gpu.off = 0;

    if (!DC_GpuSolver_GemmDisabled(state) && !DC_GpuSolver_EigenDisabled(state)) {
        for (Mc_AN = 1; Mc_AN <= matomnum; Mc_AN++) {
            if (DC_NonCol_GPU_Threshold(state) <= 2 * Msize[Mc_AN] && max_num < Msize[Mc_AN]) {
                max_num = Msize[Mc_AN];
            }
        }
    }
    if (0 < max_num) {
        my_need = (unsigned long long)DCNonCol_GpuNeedBytes(state, max_num);
    }
    if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
        openmx_gpu_consume_oom();
        free_bytes = 0;
    }
    my_free = (unsigned long long)free_bytes;
    if (hipGetDevice(&device) != hipSuccess) {
        openmx_gpu_consume_oom();
        device = 0;
    }

    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Comm_rank(node_comm, &node_rank);
    gpu_comm=openmx_gpu_device_group(node_comm,device,node_rank);
    MPI_Comm_rank(gpu_comm, &gpu_rank);
    MPI_Comm_size(gpu_comm, &gpu_ranks);
    MPI_Allreduce(&my_need, &group_need, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, gpu_comm);
    MPI_Allreduce(&my_free, &group_free, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, gpu_comm);
    MPI_Comm_free(&gpu_comm);
    MPI_Comm_free(&node_comm);

    fits = (reserve <= group_free && group_need <= group_free - reserve);
    if (!fits && 0 < group_need && !state->DCNonCol_GpuAdmit_warned && gpu_rank == 0 && 0 < level_stdout) {
        printf("<DC> GPU device %d: %d rank(s) would need %.3f GiB for the non-collinear solves "
               "(free %.3f GiB, reserve %.3f GiB); solving them on the CPU instead.\n",
               device, gpu_ranks, (double)group_need / (1024.0 * 1024.0 * 1024.0),
               (double)group_free / (1024.0 * 1024.0 * 1024.0), (double)reserve / (1024.0 * 1024.0 * 1024.0));
        fflush(stdout);
        state->DCNonCol_GpuAdmit_warned = 1;
    }

    return fits ? max_num : 0;
}

/* Buffers for clusters up to num; a failure leaves the rest of this call
   on the CPU (the next call is admitted afresh). */
static int DCNonCol_GpuEnsure(DCState *state, int num)
{
    DCNonColGpuCtx *nc      = &state->noncol_gpu;
    size_t          zbytes  = DCNonCol_ComplexBytes(num);
    size_t          dbytes  = DC_CheckedArrayBytes(DC_CheckedMulCount((size_t)num, (size_t)num, "DC NonCol GPU overlap"),
                                                   sizeof(double), "DC NonCol GPU overlap");
    size_t          sbytes  = DCNonCol_StageOffset(num) + zbytes;
    const char *    what    = NULL;
    hipError_t      status  = hipSuccess;
    int             rank    = -1;

    if (num <= nc->num && nc->d_A != NULL && nc->h_stage != NULL) {
        return 1;
    }

    if (!DC_GpuSolver_Init(state)) {
        return 0;
    }
    DCNonCol_GpuRelease(state, 1);

    if ((status = OpenMX_Resource_GpuMalloc(state->resources,(void **)&nc->d_A,zbytes)) != hipSuccess) {
        nc->d_A = NULL;
        what    = "hipMalloc(non-collinear H)";
    } else if ((status = OpenMX_Resource_GpuMalloc(state->resources,(void **)&nc->d_Y,zbytes)) != hipSuccess) {
        nc->d_Y = NULL;
        what    = "hipMalloc(non-collinear work)";
    } else if ((status = OpenMX_Resource_GpuMalloc(state->resources,(void **)&nc->d_T,dbytes)) != hipSuccess) {
        nc->d_T = NULL;
        what    = "hipMalloc(non-collinear overlap)";
    } else if (nc->h_stage_bytes < sbytes) {
        if (nc->h_stage != NULL)
            wait_hipfunc(OpenMX_Resource_HostFree(state->resources,nc->h_stage));
        nc->h_stage       = NULL;
        nc->h_stage_bytes = 0;
        if ((status = OpenMX_Resource_HostAlloc(state->resources,&nc->h_stage,sbytes,0)) != hipSuccess) {
            nc->h_stage = NULL;
            what        = "hipHostMalloc(non-collinear staging)";
        } else {
            nc->h_stage_bytes = sbytes;
        }
    }

    if (what != NULL) {
        openmx_gpu_consume_oom();
        DCNonCol_GpuRelease(state, 1);
        nc->off = 1;
        if (nc->reports < 8) {
            nc->reports++;
            MPI_Comm_rank(mpi_comm_level1, &rank);
            fprintf(stderr,
                    "<DC> rank %d: %s failed for a %d x %d non-collinear cluster: %s (%d). "
                    "Solving the rest of this step on the CPU.\n",
                    rank, what, 2 * num, 2 * num, hipGetErrorString(status), (int)status);
            fflush(stderr);
        }
        return 0;
    }

    nc->num = num;
    return 1;
}

/* a failed solve of one cluster; the first few of a run are reported */
static void DCNonCol_GpuReport(DCState *state, const char *what, int code, int num)
{
    int rank = -1;

    if (8 <= state->noncol_gpu.reports) {
        return;
    }
    state->noncol_gpu.reports++;

    MPI_Comm_rank(mpi_comm_level1, &rank);
    fprintf(stderr,
            "<DC> rank %d: GPU solve of a %d x %d non-collinear cluster failed (%s: %d); "
            "solving this atom on the CPU.\n",
            rank, 2 * num, 2 * num, what, code);
    fflush(stderr);
}

/* d_out (dim x dim) = plain transpose of d_in, by the in-place-B mode of
   geam with beta == 0 (d_out's old contents are not read) */
static int DCNonCol_GpuTranspose(DCState *state, int dim, const hipDoubleComplex *d_in, hipDoubleComplex *d_out, const char *where)
{
    const hipDoubleComplex one  = make_hipDoubleComplex(1.0, 0.0);
    const hipDoubleComplex zero = make_hipDoubleComplex(0.0, 0.0);
    hipblasStatus_t        status;

    status = hipblasZgeam(state->gpusolver_ctx.hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, dim, dim, &one, d_in, dim, &zero,
                          d_out, dim, d_out, dim);
    if (status != HIPBLAS_STATUS_SUCCESS) {
        DC_GpuSolver_DisableGemmPath(state, where, "hipblasZgeam", status, dim, dim, 0);
        return 0;
    }

    return 1;
}

/* d_out = d_in * diag(R, R) for the complex dim x dim matrix d_in, column
   block by column block.  d_T holds the rows of T (column-major T^T), so
   op_t == HIPBLAS_OP_T gives R = T and HIPBLAS_OP_N gives R = T^T.  A
   complex column-major matrix times a real one on the right is a real GEMM
   on its interleaved (re, im) storage viewed as a 2*dim-row real matrix:
   half the flops of a complex GEMM against a zero-imaginary T. */
static int DCNonCol_GpuTimesT(DCState *state, int num, const hipDoubleComplex *d_in, hipblasOperation_t op_t,
                              hipDoubleComplex *d_out, const char *where)
{
    const double one  = 1.0;
    const double zero = 0.0;
    const int    dim  = 2 * num;
    int          k;

    for (k = 0; k < 2; k++) {
        if (!DC_GpuSolver_TryGpuDgemm(state, state->gpusolver_ctx.hipblas, HIPBLAS_OP_N, op_t, 2 * dim, num, num, &one,
                                     (const double *)(d_in + (size_t)k * (size_t)num * (size_t)dim), 2 * dim,
                                     state->noncol_gpu.d_T, num, &zero,
                                     (double *)(d_out + (size_t)k * (size_t)num * (size_t)dim), 2 * dim, where)) {
            return 0;
        }
    }

    return 1;
}

/* GPU solve of one non-collinear cluster with P_min == 1 (all NUM overlap
   eigenvectors kept): fills ko[1..2NUM] and C[1..2NUM][1..2NUM] like the
   CPU path of DC_NonCol and returns 1, or returns 0 for the CPU path.
   With T = S_DC (NUM x NUM, real, U * lambda^-1/2) and B = diag(T, T), the
   CPU path diagonalizes X^T H X with X = B P^T, P interleaving the two spin
   blocks, and back-transforms C = X V.  The same spectrum comes from
   H' = B^T H B, whose eigenvectors are W = P^T V, and C = B W:
     d_A <- rows of H        (column-major: H^T)
     d_Y <- H^T B
     d_A <- (H^T B)^T = B^T H
     d_Y <- B^T H B = H'     -> eigenvalues ko, eigenvectors W in place
     d_A <- W^T
     d_Y <- W^T B^T = C^T    (column-major: C row by row, as the host wants)
   S_DC and H_DC are only read, so the CPU path can redo the atom after any
   failure.  The context is shared, so DC_NonCol's atom loop stays serial. */
static int DCNonCol_GpuSolve(DCState *state, int num, int capacity, double **S_DC, dcomplex **H_DC, dcomplex **C, double *ko)
{
    DCGpuSolverCtx *  ctx    = &state->gpusolver_ctx;
    DCNonColGpuCtx *  nc     = &state->noncol_gpu;
    const int         dim    = 2 * num;
    const size_t      zcount = (size_t)dim * (size_t)dim;
    double *          h_T;
    hipDoubleComplex *h_Z;
    const double *    h_check;
    hipError_t        status;
    size_t            idx;
    int               i, info, mout = 0;

    if (omp_in_parallel() || nc->off || num <= 0) {
        return 0;
    }
    if (!DCNonCol_GpuEnsure(state, num < capacity ? capacity : num)) {
        return 0;
    }

    h_T = (double *)nc->h_stage;
    h_Z = (hipDoubleComplex *)((char *)nc->h_stage + DCNonCol_StageOffset(num));

    for (i = 0; i < num; i++) {
        memcpy(h_T + (size_t)i * (size_t)num, &S_DC[i + 1][1], sizeof(double) * (size_t)num);
    }
    status = hipMemcpyAsync(nc->d_T, h_T, sizeof(double) * (size_t)num * (size_t)num, hipMemcpyHostToDevice,
                            ctx->stream);
    if (status != hipSuccess) {
        DC_GpuSolver_DisableGemmPathHip(state, "hipMemcpyAsync(non-collinear overlap)", status);
        return 0;
    }
    for (i = 0; i < dim; i++) {
        memcpy(h_Z + (size_t)i * (size_t)dim, &H_DC[i + 1][1], sizeof(dcomplex) * (size_t)dim);
    }
    status = hipMemcpyAsync(nc->d_A, h_Z, sizeof(hipDoubleComplex) * zcount, hipMemcpyHostToDevice, ctx->stream);
    if (status != hipSuccess) {
        DC_GpuSolver_DisableGemmPathHip(state, "hipMemcpyAsync(non-collinear Hamiltonian)", status);
        return 0;
    }

    if (!DCNonCol_GpuTimesT(state, num, nc->d_A, HIPBLAS_OP_T, nc->d_Y, "non-collinear H*T") ||
        !DCNonCol_GpuTranspose(state, dim, nc->d_Y, nc->d_A, "non-collinear T^T*H") ||
        !DCNonCol_GpuTimesT(state, num, nc->d_A, HIPBLAS_OP_T, nc->d_Y, "non-collinear T^T*H*T")) {
        return 0;
    }

    /* MAGMA and rocSOLVER run outside ctx->stream */
    status = hipStreamSynchronize(ctx->stream);
    if (status != hipSuccess) {
        DC_GpuSolver_DisableGemmPathHip(state, "hipStreamSynchronize(non-collinear eigensolver input)", status);
        return 0;
    }
    if (openmx_gpu_eigensolver_use_hipsolver()) {
        info = openmx_hipsolver_zheevd_gpu(dim, dim, nc->d_Y, ko + 1, &mout);
    } else {
        info = openmx_magma_zheevdx_gpu(dim, dim, nc->d_Y, ko + 1, &mout);
    }
    if (info != 0) {
        /* a failed solve can return before its closing device
           synchronization */
        (void)hipDeviceSynchronize();
        openmx_gpu_consume_oom();
        if (info == DC_MAGMA_ERR_DEVICE_ALLOC || info == DC_MAGMA_ERR_HOST_ALLOC) {
            /* no memory for the eigensolver workspace: the rest of this
               call runs on the CPU */
            nc->off = 1;
            DCNonCol_GpuReport(state, "eigensolver workspace allocation", info, num);
        } else {
            DCNonCol_GpuReport(state, "eigensolver info", info, num);
        }
        return 0;
    }
    if (mout != dim) {
        DCNonCol_GpuReport(state, "eigenpairs returned", mout, num);
        return 0;
    }
    for (i = 1; i <= dim; i++) {
        if (!isfinite(ko[i])) {
            DCNonCol_GpuReport(state, "non-finite eigenvalue", i, num);
            return 0;
        }
    }

    if (!DCNonCol_GpuTranspose(state, dim, nc->d_Y, nc->d_A, "non-collinear eigenvector transpose") ||
        !DCNonCol_GpuTimesT(state, num, nc->d_A, HIPBLAS_OP_N, nc->d_Y, "non-collinear W^T*T^T")) {
        return 0;
    }
    status = hipMemcpyAsync(h_Z, nc->d_Y, sizeof(hipDoubleComplex) * zcount, hipMemcpyDeviceToHost, ctx->stream);
    if (status != hipSuccess) {
        DC_GpuSolver_DisableGemmPathHip(state, "hipMemcpyAsync(non-collinear eigenvectors)", status);
        return 0;
    }
    status = hipStreamSynchronize(ctx->stream);
    if (status != hipSuccess) {
        DC_GpuSolver_DisableGemmPathHip(state, "hipStreamSynchronize(non-collinear eigenvectors)", status);
        return 0;
    }

    h_check = (const double *)h_Z;
    for (idx = 0; idx < 2 * zcount; idx++) {
        if (!isfinite(h_check[idx])) {
            DCNonCol_GpuReport(state, "non-finite eigenvector element", (int)(idx / 2 / (size_t)dim) + 1, num);
            return 0;
        }
    }
    for (i = 0; i < dim; i++) {
        memcpy(&C[i + 1][1], h_Z + (size_t)i * (size_t)dim, sizeof(dcomplex) * (size_t)dim);
    }

    return 1;
}
