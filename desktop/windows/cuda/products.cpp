// SPDX-License-Identifier: GPL-3.0-or-later
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include "force_task.h"
#include "force_image.hpp"
#include <cstdio>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
std::mutex lock;
int owner=-1;
cublasHandle_t handle=nullptr;
double *arena=nullptr;
size_t capacity=0;
cudaLibrary_t forceLibrary=nullptr;
cudaKernel_t forceKernel=nullptr;

void check(cudaError_t code,const char *what) {
    if (code!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(code));
}
void release() {
    if (owner>=0) cudaSetDevice(owner);
    if (handle) cublasDestroy(handle);
    if (arena) cudaFree(arena);
    handle=nullptr; arena=nullptr; capacity=0; owner=-1;
}
}

static void workspace(int device,size_t total) {
    if (owner>=0 && owner!=device) release();
    check(cudaSetDevice(device),"select device"); owner=device;
    if(total>capacity) {
        if(arena) {check(cudaFree(arena),"release workspace"); arena=nullptr; capacity=0;}
        check(cudaMalloc(reinterpret_cast<void**>(&arena),total*sizeof(double)),"allocate workspace");
        capacity=total;
    }
}

extern "C" __declspec(dllexport) int openmx_cuda_force_v1(int device,const OpenMXForceTask *task,int items,
        const double *input,size_t ni,double *result,size_t no,char *error,size_t cap) noexcept {
    try {
        std::lock_guard<std::mutex> guard(lock);
        const size_t limit=(std::numeric_limits<size_t>::max)()/sizeof(double);
        if(!task || !input || !result || items<=0 || !ni || !no || ni>limit || no>limit-ni)
            throw std::runtime_error("invalid force batch");
        workspace(device,ni+no);
        if(!forceKernel) {
            cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop,device),"query force device");
            const void *image=(prop.major==8 && prop.minor==9) ? force_sm89 : force_ptx;
            cudaLibrary_t lib=nullptr;
            check(cudaLibraryLoadData(&lib,image,nullptr,nullptr,0,nullptr,nullptr,0),"load CUDA force kernels");
            cudaError_t rc=cudaLibraryGetKernel(&forceKernel,lib,"openmx_force_items");
            if(rc!=cudaSuccess) {cudaLibraryUnload(lib);check(rc,"find force kernel");}
            forceLibrary=lib;
        }
        double *in=arena,*out=arena+ni;
        check(cudaMemcpy(in,input,ni*sizeof(double),cudaMemcpyHostToDevice),"copy force operands");
        void *args[]={const_cast<OpenMXForceTask*>(task),&in,&out,&items};
        check(cudaLaunchKernel(reinterpret_cast<const void*>(forceKernel),dim3((unsigned(items)-1)/128+1),
                               dim3(128),args,0,nullptr),"launch force kernel");
        check(cudaMemcpy(result,out,no*sizeof(double),cudaMemcpyDeviceToHost),"return forces");
        return 0;
    } catch(const std::exception &ex) {
        if(error && cap) std::snprintf(error,cap,"%s",ex.what());
        return 1;
    }
}
extern "C" __declspec(dllexport) void openmx_cuda_release_products_v1() {
    std::lock_guard<std::mutex> guard(lock);
    release();
}
extern "C" __declspec(dllexport) int openmx_cuda_product_v1(int device,int m,int n,int k,
        const double *a,int lda,const double *b,int ldb,double *c,int ldc,char *error,size_t size) noexcept {
    try {
        std::lock_guard<std::mutex> guard(lock);
        if (!a || !b || !c || m<1 || n<1 || k<1 || lda<m || ldb<k || ldc<m)
            throw std::runtime_error("invalid matrix dimensions");
        const size_t na=size_t(m)*k, nb=size_t(k)*n, nc=size_t(m)*n;
        const size_t limit=(std::numeric_limits<size_t>::max)()/sizeof(double);
        if (na>limit || nb>limit-na || nc>limit-na-nb) throw std::runtime_error("matrix storage overflow");
        workspace(device,na+nb+nc);
        if (!handle && cublasCreate(&handle)!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cannot create cuBLAS context");
        double *da=arena, *db=da+na, *dc=db+nb;
        check(cudaMemcpy2D(da,m*sizeof(double),a,lda*sizeof(double),m*sizeof(double),k,cudaMemcpyHostToDevice),"copy radial table");
        check(cudaMemcpy2D(db,k*sizeof(double),b,ldb*sizeof(double),k*sizeof(double),n,cudaMemcpyHostToDevice),"copy quadrature weights");
        const double one=1.0,zero=0.0;
        auto rc=cublasDgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&one,da,m,db,k,&zero,dc,m);
        if (rc!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasDgemm status "+std::to_string(int(rc)));
        // Synchronous D2H on the same default stream also reports execution errors.
        check(cudaMemcpy2D(c,ldc*sizeof(double),dc,m*sizeof(double),m*sizeof(double),n,cudaMemcpyDeviceToHost),"return matrix product");
        return 0;
    } catch (const std::exception &ex) {
        if (error && size) std::snprintf(error,size,"%s",ex.what());
        return 1;
    } catch (...) {
        if (error && size) std::snprintf(error,size,"unknown matrix product error");
        return 1;
    }
}
