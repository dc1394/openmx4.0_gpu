// SPDX-License-Identifier: GPL-3.0-or-later
// Windows C ABI shared by MSVC/CUDA and the UCRT64/MPI application.
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <cusolverMg.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void cu(cudaError_t e, const char *op) {
    if(e!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}
void solver(cusolverStatus_t e, const char *op) {
    if(e!=CUSOLVER_STATUS_SUCCESS) throw std::runtime_error(std::string(op)+" status "+std::to_string(int(e)));
}
size_t mul(size_t a,size_t b) {
    if(b && a>std::numeric_limits<size_t>::max()/b) throw std::length_error("matrix/workspace size");
    return a*b;
}
struct Buffer {
    int device=0; void *p=nullptr;
    Buffer()=default; Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){ if(p){ cudaSetDevice(device); cudaFree(p); } }
    void reserve(int d,size_t bytes) {
        device=d; cu(cudaSetDevice(d),"set device"); cu(cudaMalloc(&p,std::max<size_t>(bytes,1)),"device allocation");
    }
};
struct Dn {
    cusolverDnHandle_t h{};
    ~Dn(){if(h) cusolverDnDestroy(h);}
};
struct Mg {
    cusolverMgHandle_t h{}; cudaLibMgGrid_t grid{}; cudaLibMgMatrixDesc_t desc{};
    ~Mg() { if(desc) cusolverMgDestroyMatrixDesc(desc); if(grid) cusolverMgDestroyGrid(grid); if(h) cusolverMgDestroy(h); }
};

void single(bool z,int n,double *a,double *w) {
    const size_t unit=z?sizeof(cuDoubleComplex):sizeof(double), bytes=mul(mul(n,n),unit);
    Buffer mat, eig, work, devinfo;
    mat.reserve(0,bytes); eig.reserve(0,mul(n,sizeof(double))); devinfo.reserve(0,sizeof(int));
    cu(cudaMemcpy(mat.p,a,bytes,cudaMemcpyHostToDevice),"upload Hermitian matrix");
    Dn h; solver(cusolverDnCreate(&h.h),"cusolverDnCreate");
    int count=0,info=-1;
    if(z) solver(cusolverDnZheevd_bufferSize(h.h,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,n,
        static_cast<cuDoubleComplex*>(mat.p),n,static_cast<double*>(eig.p),&count),"Zheevd workspace");
    else solver(cusolverDnDsyevd_bufferSize(h.h,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,n,
        static_cast<double*>(mat.p),n,static_cast<double*>(eig.p),&count),"Dsyevd workspace");
    if(count<1) throw std::runtime_error("invalid cuSOLVER workspace");
    work.reserve(0,mul(count,unit));
    if(z) solver(cusolverDnZheevd(h.h,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,n,
        static_cast<cuDoubleComplex*>(mat.p),n,static_cast<double*>(eig.p),static_cast<cuDoubleComplex*>(work.p),count,
        static_cast<int*>(devinfo.p)),"Zheevd");
    else solver(cusolverDnDsyevd(h.h,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_UPPER,n,
        static_cast<double*>(mat.p),n,static_cast<double*>(eig.p),static_cast<double*>(work.p),count,
        static_cast<int*>(devinfo.p)),"Dsyevd");
    cu(cudaMemcpy(&info,devinfo.p,sizeof(info),cudaMemcpyDeviceToHost),"read solver status");
    if(info) throw std::runtime_error("cuSOLVER info "+std::to_string(info));
    cu(cudaMemcpy(w,eig.p,mul(n,sizeof(double)),cudaMemcpyDeviceToHost),"download eigenvalues");
    cu(cudaMemcpy(a,mat.p,bytes,cudaMemcpyDeviceToHost),"download eigenvectors");
}

void multi(bool z,int n,int g,double *a,double *w) {
    if(g>n) throw std::runtime_error("more selected GPUs than matrix columns");
    const auto type=z?CUDA_C_64F:CUDA_R_64F;
    const size_t unit=z?sizeof(cuDoubleComplex):sizeof(double);
    const int tile=std::min(256,std::max(1,n/g));
    const int blocks=1+(n-1)/tile, slots=1+(blocks-1)/g;
    // MgSyevd consumes the lower triangle. Make it the conjugate transpose
    // of the same upper triangle used by the host and single-device solvers.
    for(int j=0;j<n;j++) for(int i=j+1;i<n;i++) {
        size_t lo=(size_t(j)*n+i)*(z?2:1),hi=(size_t(i)*n+j)*(z?2:1);
        a[lo]=a[hi]; if(z) a[lo+1]=-a[hi+1];
    }
    std::vector<int> ids(g);
    for(int i=0;i<g;i++) ids[i]=i;
    Mg mgr; solver(cusolverMgCreate(&mgr.h),"cusolverMgCreate");
    solver(cusolverMgDeviceSelect(mgr.h,g,ids.data()),"select multiple GPUs");
    solver(cusolverMgCreateDeviceGrid(&mgr.grid,1,g,ids.data(),CUDALIBMG_GRID_MAPPING_COL_MAJOR),"make device grid");
    solver(cusolverMgCreateMatrixDesc(&mgr.desc,n,n,n,tile,type,mgr.grid),"describe matrix");
    std::vector<Buffer> mat(g),work(g);
    std::vector<void*> ap(g),wp(g);
    const size_t stride=mul(mul(n,tile),unit), bytes=mul(slots,stride);
    for(int d=0;d<g;d++) {
        mat[d].reserve(d,bytes); ap[d]=mat[d].p; cu(cudaMemset(ap[d],0,bytes),"clear tile padding");
    }
    auto transfer=[&](bool upload) {
        for(int k=0;k<blocks;k++) {
            int device=k%g, col=k*tile, cols=std::min(tile,n-col);
            cu(cudaSetDevice(device),"select tile device");
            auto *dst=static_cast<unsigned char*>(ap[device])+size_t(k/g)*stride;
            auto *src=reinterpret_cast<unsigned char*>(a)+mul(mul(col,n),unit);
            size_t count=mul(mul(cols,n),unit);
            if(upload) cu(cudaMemcpy(dst,src,count,cudaMemcpyHostToDevice),"upload column tile");
            else cu(cudaMemcpy(src,dst,count,cudaMemcpyDeviceToHost),"download column tile");
        }
    };
    transfer(true);
    cu(cudaSetDevice(0),"select primary device");
    int64_t count=0; int info=-1;
    solver(cusolverMgSyevd_bufferSize(mgr.h,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,ap.data(),1,1,
        mgr.desc,w,CUDA_R_64F,type,&count),"MgSyevd workspace");
    if(count<1) throw std::runtime_error("invalid multi-GPU workspace");
    for(int d=0;d<g;d++){work[d].reserve(d,mul(size_t(count),unit)); wp[d]=work[d].p;}
    cu(cudaSetDevice(0),"select solver device");
    solver(cusolverMgSyevd(mgr.h,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,ap.data(),1,1,
        mgr.desc,w,CUDA_R_64F,type,wp.data(),count,&info),"MgSyevd");
    if(info) throw std::runtime_error("cuSOLVERMg info "+std::to_string(info));
    for(int d=0;d<g;d++){cu(cudaSetDevice(d),"select device");cu(cudaDeviceSynchronize(),"wait for device");}
    transfer(false);
}
}

extern "C" __declspec(dllexport) int openmx_cuda_eigen_v1(int z,int n,int requested,double *a,double *w,
        char *error,size_t capacity) noexcept {
    try {
        int count=0; cu(cudaGetDeviceCount(&count),"enumerate visible NVIDIA devices");
        if(!a || !w || n<1 || requested<1 || requested>count) throw std::runtime_error("requested devices unavailable");
        if(requested==1) single(z!=0,n,a,w); else multi(z!=0,n,requested,a,w);
        static bool reported=false;
        if(!reported) {
            std::printf("OPENMX_CUDA_SOLVE devices=%d solver=%s FP64\n",requested,requested==1?"cuSOLVERDn":"cuSOLVERMg");
            std::fflush(stdout); reported=true;
        }
        return 0;
    } catch(const std::exception& e) {
        if(capacity) std::snprintf(error,capacity,"%s",e.what()); return 1;
    } catch(...) {
        if(capacity) std::snprintf(error,capacity,"unknown CUDA solver error"); return 1;
    }
}
