/* The trial stage is passed by value. This interface owns no storage. */
#ifndef OPENMX_BAND_FAST_CUDA_H
#define OPENMX_BAND_FAST_CUDA_H

#ifdef __cplusplus
extern "C" {
#endif
size_t openmx_band_fast_workspace(int n, int moduli, int full);
cublasStatus_t openmx_band_fast_forward(cublasHandle_t handle, int left, int n,
                                       const cuDoubleComplex *x, const cuDoubleComplex *input,
                                       cuDoubleComplex *output, int moduli, int full);
#ifdef __cplusplus
}
#endif
#endif
