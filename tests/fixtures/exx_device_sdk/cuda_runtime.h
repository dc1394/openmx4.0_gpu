#ifndef OPENMX_TEST_EXX_DEVICE_SDK_CUDA_RUNTIME_H
#define OPENMX_TEST_EXX_DEVICE_SDK_CUDA_RUNTIME_H

/* Model of the part of the CUDA runtime that source/Exact_Exchange_Device.c
   uses. The functions are defined in tests/exx_device_product_harness.c:
   device memory is host memory that the harness keeps apart and counts. */

#include <stddef.h>

typedef int cudaError_t;
/* a stream of the model: the queue of OpenACC has one (openacc.h) */
typedef struct OpenMXTestStream *cudaStream_t;
enum {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorNoDevice = 100,
  cudaErrorUnknown = 999
};
typedef struct OpenMXTestEvent *cudaEvent_t;
enum { cudaEventDisableTiming=2, cudaHostAllocPortable=1 };
cudaError_t cudaHostAlloc(void **p, size_t size, unsigned flags);
cudaError_t cudaFreeHost(void *p);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned flags);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned flags);
enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3
};
enum { cudaStreamNonBlocking = 1 };

cudaError_t cudaGetDevice(int *device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaMalloc(void **pointer, size_t bytes);
cudaError_t cudaFree(void *pointer);
cudaError_t cudaMemcpyAsync(void *destination, const void *source, size_t bytes, enum cudaMemcpyKind kind,
                            cudaStream_t stream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *stream, unsigned int flags);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaPeekAtLastError(void);
cudaError_t cudaGetLastError(void);

#endif
