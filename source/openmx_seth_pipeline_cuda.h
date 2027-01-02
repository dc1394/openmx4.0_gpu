/* Per-invocation CUDA state for independent OTF pair batches.
   Only the two packed images are duplicated. OpenACC and the CUDA
   integration kernels share one set of grid indices and orbital tiles. */
#ifndef OPENMX_SETH_PIPELINE_CUDA_H
#define OPENMX_SETH_PIPELINE_CUDA_H

#include <cuda_runtime.h>
#include <stddef.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Zero denotes a successful launch. Completion is established separately. */
int openmx_seth_launch_matrix(cudaStream_t stream, int pair_count, int spin_count, size_t vpot_len,
    double grid_vol, int max_no, int max_output_count,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG, const int *nolg_MN, const int *nolg_Nc,
    const size_t *pair_h_offset, const size_t *pair_nolg_offset,
    const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset, const float *orbs0buf,
    const float *orbs1buf, const double *vpotgrid, double *hbuf, int mode);

#ifdef __cplusplus
}
#endif

typedef struct {
    cudaStream_t upload, compute, download;
    cudaEvent_t ready[2], integrated[2], returned[2];
} SetHOTFPipeline;

/* A partial failure must also drain queued copies before releasing pinned
   memory. Always attempt all three streams, even after the first error. */
static inline int SETH_PipeClose(SetHOTFPipeline *p)
{
    int ok = 1;
    if (p->upload && cudaStreamSynchronize(p->upload) != cudaSuccess) ok = 0;
    if (p->compute && cudaStreamSynchronize(p->compute) != cudaSuccess) ok = 0;
    if (p->download && cudaStreamSynchronize(p->download) != cudaSuccess) ok = 0;
    for (int i = 0; i < 2; i++) {
        if (p->ready[i] && cudaEventDestroy(p->ready[i]) != cudaSuccess) ok = 0;
        if (p->integrated[i] && cudaEventDestroy(p->integrated[i]) != cudaSuccess) ok = 0;
        if (p->returned[i] && cudaEventDestroy(p->returned[i]) != cudaSuccess) ok = 0;
    }
    if (p->upload && cudaStreamDestroy(p->upload) != cudaSuccess) ok = 0;
    if (p->compute && cudaStreamDestroy(p->compute) != cudaSuccess) ok = 0;
    if (p->download && cudaStreamDestroy(p->download) != cudaSuccess) ok = 0;
    memset(p, 0, sizeof(*p));
    return ok;
}

/* One means ready, zero means no resources, negative means stop. */
static inline int SETH_PipeOpen(SetHOTFPipeline *p)
{
    memset(p, 0, sizeof(*p));
    int ok = cudaStreamCreateWithFlags(&p->upload, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&p->compute, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&p->download, cudaStreamNonBlocking) == cudaSuccess;
    for (int i = 0; ok && i < 2; i++) {
        ok = cudaEventCreateWithFlags(&p->ready[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&p->integrated[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&p->returned[i], cudaEventDisableTiming) == cudaSuccess;
    }
    if (ok) return 1;
    const cudaError_t cause = cudaGetLastError();
    if (!SETH_PipeClose(p)) return -1;
    return cause == cudaErrorMemoryAllocation || cause == cudaSuccess ? 0 : -1;
}

static inline int SETH_PipeUpload(SetHOTFPipeline *p, int b, void *device, const void *image, size_t bytes)
{
    const unsigned i = (unsigned)b & 1u;
    /* Prepare and upload b while the integration of b-1 is in flight.
       The synchronous OpenACC orbital evaluation may reuse the shared
       tiles only after integration finishes. D2H reads the image only. */
    return cudaMemcpyAsync(device, image, bytes, cudaMemcpyHostToDevice, p->upload) == cudaSuccess &&
           cudaEventRecord(p->ready[i], p->upload) == cudaSuccess &&
           cudaEventSynchronize(p->ready[i]) == cudaSuccess &&
           (b == 0 || cudaEventSynchronize(p->integrated[i ^ 1u]) == cudaSuccess);
}

static inline int SETH_PipeReadback(SetHOTFPipeline *p, int b, void *host, const void *result, size_t bytes)
{
    const unsigned i = (unsigned)b & 1u;
    return cudaEventRecord(p->integrated[i], p->compute) == cudaSuccess &&
           cudaStreamWaitEvent(p->download, p->integrated[i], 0) == cudaSuccess &&
           cudaMemcpyAsync(host, result, bytes, cudaMemcpyDeviceToHost, p->download) == cudaSuccess &&
           cudaEventRecord(p->returned[i], p->download) == cudaSuccess;
}

static inline int SETH_PipeReady(SetHOTFPipeline *p, int b)
{
    return cudaEventSynchronize(p->returned[(unsigned)b & 1u]) == cudaSuccess;
}
#endif
