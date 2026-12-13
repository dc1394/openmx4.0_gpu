/* Private to gpusolver_Syevdx.c. The workspace query and the solve use the
   same 1-based interval and the lower triangle. For the cuSOLVER API see
   NVIDIA/CUDALibrarySamples/cuSOLVER/Xsyevdx/cusolver_Xsyevdx_example.cu
   (Apache-2.0, copyright 2020 NVIDIA CORPORATION & AFFILIATES). */

static int solve_cuda(GpusolverContext *c, void *matrix, double *values, void *vectors,
                      int n, int wanted, int complex_matrix, size_t vector_bytes)
{
    const cudaDataType type = complex_matrix ? CUDA_C_64F : CUDA_R_64F;
    const cusolverEigRange_t range = wanted == n ? CUSOLVER_EIG_RANGE_ALL : CUSOLVER_EIG_RANGE_I;
    double lower = 0, upper = 0;
    int64_t count = 0;
    int info = 0;

    if (c->query_n != n || c->query_maxn != wanted || c->query_kind != complex_matrix) {
        size_t device_bytes = 0, host_bytes = 0;
        SOLVER_CHECK(cusolverDnXsyevdx_bufferSize(
            c->handle, NULL, CUSOLVER_EIG_MODE_VECTOR, range, CUBLAS_FILL_MODE_LOWER,
            n, type, matrix, n, &lower, &upper, 1, wanted, &count, CUDA_R_64F, c->w, type,
            &device_bytes, &host_bytes));
        int result = solver_reserve(&c->work, &c->work_bytes, device_bytes);
        if (result) return result;
        if (host_bytes > c->host_bytes) {
            void *p = realloc(c->host, host_bytes);
            if (!p) return solver_error("host workspace allocation", 1);
            c->host = p;
            c->host_bytes = host_bytes;
        }
        c->device_required = device_bytes;
        c->host_required = host_bytes;
        c->query_n = n;
        c->query_maxn = wanted;
        c->query_kind = complex_matrix;
    }
    SOLVER_CHECK(cusolverDnXsyevdx(
        c->handle, NULL, CUSOLVER_EIG_MODE_VECTOR, range, CUBLAS_FILL_MODE_LOWER,
        n, type, matrix, n, &lower, &upper, 1, wanted, &count, CUDA_R_64F, c->w, type,
        c->work, c->device_required, c->host, c->host_required, c->info));
    SOLVER_CHECK(cudaMemcpyAsync(values, c->w, sizeof(double) * (size_t)wanted,
                                 vectors ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, c->stream));
    if (vectors)
        SOLVER_CHECK(cudaMemcpyAsync(vectors, matrix, vector_bytes, cudaMemcpyDeviceToHost, c->stream));
    SOLVER_CHECK(cudaMemcpyAsync(&info, c->info, sizeof(info), cudaMemcpyDeviceToHost, c->stream));
    SOLVER_CHECK(cudaStreamSynchronize(c->stream));
    if (info) return info;
    return count == wanted ? 0 : solver_error("eigenpair count", (int)count);
}
