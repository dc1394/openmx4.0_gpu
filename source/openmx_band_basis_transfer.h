/* CUDA-only data movement, no global context. A transfer borrows both
   allocations until completion, including on a partial enqueue failure. */
#ifndef OPENMX_BAND_BASIS_TRANSFER_H
#define OPENMX_BAND_BASIS_TRANSFER_H
#include <cuda_runtime.h>
#include <stddef.h>
#include <string.h>

typedef struct {
    cudaStream_t stream;
    cudaEvent_t ready;
    const void *source;
    void *destination;
    const double *src_lambda;
    double *dst_lambda;
    int recorded;
} OpenMXBandBasisTransfer;

/* An interrupted enqueue can own a live stream without a ready event. */
static inline int openmx_band_basis_has_stream(const OpenMXBandBasisTransfer *t)
{
    return t->stream != NULL;
}

static inline int openmx_band_basis_matches(const OpenMXBandBasisTransfer *t,
                                            const void *src, void *dst, const double *lam, double *values)
{
    return t->recorded && t->source == src && t->destination == dst &&
           t->src_lambda == lam && t->dst_lambda == values;
}

/* Enqueued work must finish before any source, destination or event is
   freed. If no event was recorded, the first copy may still be running. */
static inline cudaError_t openmx_band_basis_complete(OpenMXBandBasisTransfer *t)
{
    if (!t->stream) return cudaSuccess;
    cudaError_t rc = t->recorded ? cudaEventSynchronize(t->ready) : cudaStreamSynchronize(t->stream);
    if (rc != cudaSuccess) return rc;
    if (t->ready) {
        rc = cudaEventDestroy(t->ready);
        if (rc != cudaSuccess) return rc;
    }
    rc = cudaStreamDestroy(t->stream);
    if (rc == cudaSuccess) memset(t, 0, sizeof(*t));
    return rc;
}

/* All callers check completion even if only the first copy was issued.
   Optional allocation failures can use the regular synchronous path.
   Faults in an active stream must be reported instead of using its data. */
static inline cudaError_t openmx_band_basis_begin(OpenMXBandBasisTransfer *t,
                                                const void *q, void *x, size_t q_bytes,
                                                const double *lam, double *values, size_t n)
{
    if (t->stream || !q || !x || !lam || !values || !q_bytes || !n ||
        n > (size_t)-1 / sizeof(double)) return cudaErrorInvalidValue;
    cudaError_t rc = cudaStreamCreateWithFlags(&t->stream, cudaStreamNonBlocking);
    if (rc != cudaSuccess) { t->stream = NULL; return rc; }
    rc = cudaEventCreateWithFlags(&t->ready, cudaEventDisableTiming);
    if (rc != cudaSuccess) { t->ready = NULL; return rc; }
    rc = cudaMemcpyAsync(x, q, q_bytes, cudaMemcpyHostToDevice, t->stream);
    if (rc == cudaSuccess)
        rc = cudaMemcpyAsync(values, lam, sizeof(double)*n, cudaMemcpyHostToDevice, t->stream);
    if (rc == cudaSuccess) rc = cudaEventRecord(t->ready, t->stream);
    if (rc == cudaSuccess) {
        t->source = q;
        t->destination = x;
        t->src_lambda = lam;
        t->dst_lambda = values;
        t->recorded = 1;
    }
    return rc;
}
#endif
