#include "openmx_gpu_runtime.h"
#include "openmx_scf_accuracy_gpu.h"

#include <algorithm>

namespace {
constexpr int threads=256, max_blocks=128;

/* Work in the approximate eigenbasis. No dense delta-P or host copy of X.
   Read the complement block as well, even though it is not published. */
__global__ void moments(const double *g, const double *b, const double *lam,
    int width, int n, int m, double beta, double mu, const double *levels, double *out)
{
    __shared__ double values[OPENMX_OA_MOMENTS][threads];
    const int lane=threadIdx.x;
    double local[OPENMX_OA_MOMENTS]={};
    for (size_t k=size_t(blockIdx.x)*threads+lane; k<size_t(n)*m; k+=size_t(gridDim.x)*threads) {
        const int i=int(k%n), j=int(k/n);
        const double di=i<m ? levels[i] : lam[i], dj=levels[j];
        const double fi=openmx_scf_fermi(di,mu,beta), fj=openmx_scf_fermi(dj,mu,beta);
        local[OPENMX_OA_P2]+=openmx_scf_error_term(g,b,di,dj,width,n,m,i,j,fi,fj,beta);
        if (i==j) {
            const double l=-beta*fi*(1-fi), e=b[width*k]-di*g[width*k];
            const double p=l*e-fi*(g[width*k]-1);
            local[OPENMX_OA_PL]+=p*l;
            local[OPENMX_OA_L2]+=l*l;
            local[OPENMX_OA_LE]+=l*e;
            local[OPENMX_OA_L]+=l;
            local[OPENMX_OA_TRACE]+=p;
        }
        if (j==0 && i>=m) local[OPENMX_OA_TAIL]+=fi;
    }
    for (int i=0; i<OPENMX_OA_MOMENTS; ++i) values[i][lane]=local[i];
    __syncthreads();
    for (int stride=threads/2; stride; stride/=2) {
        if (lane<stride)
            for (int i=0; i<OPENMX_OA_MOMENTS; ++i) values[i][lane]+=values[i][lane+stride];
        __syncthreads();
    }
    if (lane<OPENMX_OA_MOMENTS) out[blockIdx.x*OPENMX_OA_MOMENTS+lane]=values[lane][0];
}
}

extern "C" int openmx_gpu_scf_moments(const double *g, const double *b, const double *lam,
    int width, int n, int m, double *scratch, double *levels, const OpenMXScfTrial *trial,
    double *result, void *queue)
{
    const int blocks=std::min(max_blocks,m/OPENMX_OA_MOMENTS);
    if (blocks<1 || n<m) return -1;
    auto stream=static_cast<OpenMXGpuStream>(queue);
    // A planned j=2 calibration uses the existing j=1 Rayleigh estimates.
    // Post-RR, occ is available for the true pass-1 density weights.
    const double *density=lam;
    if (trial->density_levels && levels) {
        const auto copy=OpenMXGpuMemcpyAsync(levels,trial->density_levels,size_t(m)*sizeof(double),
                                              OPENMX_GPU_COPY_HOST_TO_DEVICE,stream);
        if (copy!=OPENMX_GPU_SUCCESS) return int(copy);
        density=levels;
    }
    moments<<<blocks,threads,0,stream>>>(g,b,lam,width,n,m,trial->beta,trial->mu,density,scratch);
    auto rc=OpenMXGpuGetLastError();
    if (rc!=OPENMX_GPU_SUCCESS) return int(rc);
    double partial[max_blocks*OPENMX_OA_MOMENTS];
    rc=OpenMXGpuMemcpyAsync(partial,scratch,blocks*OPENMX_OA_MOMENTS*sizeof(double),
                             OPENMX_GPU_COPY_DEVICE_TO_HOST,stream);
    if (rc!=OPENMX_GPU_SUCCESS) return int(rc);
    rc=OpenMXGpuStreamSynchronize(stream);
    if (rc!=OPENMX_GPU_SUCCESS) return int(rc);
    for (int i=0; i<OPENMX_OA_MOMENTS; ++i) {
        result[i]=0;
        for (int block=0; block<blocks; ++block)
            result[i]+=partial[block*OPENMX_OA_MOMENTS+i];
    }
    return 0;
}
