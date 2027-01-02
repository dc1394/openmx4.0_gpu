#!/usr/bin/env python3
"""Run CUDA Band host-basis transfers, invalidation and partial submission on a real device."""
from pathlib import Path
import os
import subprocess
import tempfile

CODE = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static int count, fail;
static cudaError_t copy(void *out, const void *in, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream)
{
    ++count;
    if (count == fail) return cudaErrorMemoryAllocation;
    return cudaMemcpyAsync(out,in,bytes,kind,stream);
}
static cudaError_t record(cudaEvent_t event, cudaStream_t stream)
{
    if (fail == 3) return cudaErrorMemoryAllocation;
    return cudaEventRecord(event,stream);
}
#define cudaMemcpyAsync copy
#define cudaEventRecord record
#include "openmx_band_basis_transfer.h"
#undef cudaMemcpyAsync
#undef cudaEventRecord
#define TEST(ok) do { if (!(ok)) { std::fprintf(stderr,"failure line %d, n=%zu, fault=%d\n",__LINE__,n,fail); std::abort(); } } while(0)
#define GPU(call) TEST((call)==cudaSuccess)
int main()
{
    int checks=0;
    for(size_t n:{1u,2u,17u,127u,257u,1025u}) {
        const size_t nc=2*n*n, elements=nc+n;
        const size_t bytes=elements*sizeof(double);
        double *host=nullptr, *device=nullptr;
        GPU(cudaMallocHost((void **)&host,bytes)); GPU(cudaMalloc((void **)&device,bytes));
        std::vector<double> expected(elements), actual(elements);
        for(int fault=0;fault<4;fault++) for(int discard=0;discard<2;discard++) {
            OpenMXBandBasisTransfer t{};
            count=0; fail=fault;
            TEST(!openmx_band_basis_has_stream(&t));
            for(size_t i=0;i<elements;i++) expected[i]=host[i]=i+0.25+fault+discard;
            GPU(cudaMemset(device,0,bytes)); GPU(cudaDeviceSynchronize());
            TEST(!openmx_band_basis_matches(&t,host,device,host+nc,device+nc));
            TEST(openmx_band_basis_begin(&t,host,device,0,host+nc,device+nc,n)==cudaErrorInvalidValue);
            const auto rc=openmx_band_basis_begin(&t,host,device,nc*sizeof(double),host+nc,device+nc,n);
            TEST(rc==(fault ? cudaErrorMemoryAllocation : cudaSuccess));
            TEST(count==(fault==1 ? 1 : 2));
            TEST(openmx_band_basis_has_stream(&t));
            TEST(openmx_band_basis_matches(&t,host,device,host+nc,device+nc)==!fault);
            TEST(!openmx_band_basis_matches(&t,host+1,device,host+nc,device+nc));
            TEST(!openmx_band_basis_matches(&t,host,device+1,host+nc,device+nc));
            TEST(!openmx_band_basis_matches(&t,host,device,host+nc+1,device+nc));
            TEST(!openmx_band_basis_matches(&t,host,device,host+nc,device+nc+1));
            TEST(openmx_band_basis_begin(&t,host,device,nc*sizeof(double),host+nc,device+nc,n)==cudaErrorInvalidValue);
            if (!discard && !fault) GPU(cudaEventSynchronize(t.ready));
            GPU(openmx_band_basis_complete(&t)); GPU(openmx_band_basis_complete(&t));
            TEST(!openmx_band_basis_has_stream(&t));
            TEST(!t.stream && !t.ready && !t.recorded && !t.source);
            std::memset(host,0,bytes);
            GPU(cudaMemcpy(actual.data(),device,bytes,cudaMemcpyDeviceToHost));
            if (fault == 1) std::memset(expected.data(),0,bytes);
            if (fault == 2) std::memset(expected.data()+nc,0,sizeof(double)*n);
            TEST(!std::memcmp(expected.data(),actual.data(),bytes));
            checks++;
        }
        GPU(cudaFreeHost(host)); GPU(cudaFree(device));
    }
    std::printf("PASS: %d actual CUDA basis/eigenvalue transfers, invalid identities, in-flight disposal and partial enqueue\n",checks);
}
"""

def main():
    root = Path(__file__).resolve().parents[1]
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    arch = os.environ.get("GPU_ARCH","120")
    if not arch.isdigit():
        raise ValueError("GPU_ARCH must be a decimal GPU architecture")
    with tempfile.TemporaryDirectory(prefix="openmx-basis-transfer-") as tmp:
        p = Path(tmp)/"transfer.cu"
        exe = p.with_suffix("")
        p.write_text(CODE)
        subprocess.run([str(cuda/"bin/nvcc"), "-std=c++17", "-O3", "-lineinfo", "-arch=sm_"+arch,
                        "-I"+str(root/"source"),str(p),"-o",str(exe)],check=True)
        cmd = [str(exe)]
        if os.environ.get("BAND_TRANSFER_SANITIZE") == "1":
            cmd = [str(cuda/"bin/compute-sanitizer"),"--tool","memcheck","--error-exitcode","99"]+cmd
        subprocess.run(cmd,check=True,timeout=180)
if __name__=="__main__":
    main()
