/* Transposed eigenvector panels on the CUDA collinear Band path.
   The temporary is also used for the forward transformation. Only the
   range written by this call changes, never its pitch or allocation. */
#ifndef OPENMX_BAND_BACK_CUDA_H
#define OPENMX_BAND_BACK_CUDA_H

static inline int openmx_band_back_rows(int n, int maxn, int panel_only, int enabled)
{
    return (enabled && panel_only && maxn > 0 && maxn < n) ? maxn : n;
}

static inline cublasStatus_t openmx_band_back_product(cublasHandle_t handle, int n, int rows,
                                                      const cuDoubleComplex *vectors, const cuDoubleComplex *x,
                                                      cuDoubleComplex *tmp)
{
    const cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
    const cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);

    /* (X Q)^T, not the conjugate transpose. Column j begins at j*n
       even when only the leading MaxN entries will be consumed. */
    return openmx_gemmul8Zgemm(handle, CUBLAS_OP_T, CUBLAS_OP_T, rows, n, n, &alpha,
                              vectors, n, x, n, &beta, tmp, n);
}

#endif
