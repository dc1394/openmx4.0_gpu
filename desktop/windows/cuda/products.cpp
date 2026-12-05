// SPDX-License-Identifier: GPL-3.0-or-later
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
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
        if (owner>=0 && owner!=device) release();
        check(cudaSetDevice(device),"select matrix device");
        owner=device;
        if (!handle && cublasCreate(&handle)!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cannot create cuBLAS context");
        const size_t total=na+nb+nc;
        if (total>capacity) {
            if (arena) { check(cudaFree(arena),"release matrix workspace"); arena=nullptr; capacity=0; }
            check(cudaMalloc(reinterpret_cast<void**>(&arena),total*sizeof(double)),"allocate matrix workspace");
            capacity=total;
        }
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
