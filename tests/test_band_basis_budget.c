#include "openmx_band_basis_budget.h"
#include <assert.h>
#include <stdio.h>
#define MIB ((size_t)1048576)
int main(void)
{
    const size_t n=6670;
    const size_t slot=16u*n*n+8u*n;
    const uint64_t available=UINT64_C(184)*1048576;
    assert(openmx_band_basis_share(available,18,1024*MIB,slot,1)==0);
    assert(openmx_band_basis_share(available,2,1024*MIB,slot,1)==slot);
    assert(openmx_band_basis_share(available,2,slot-1,slot,1)==0);
    assert(openmx_band_basis_share(available,2,0,slot,1)==0);
    assert(openmx_band_basis_share(available,0,1024*MIB,slot,1)==0);
    assert(openmx_band_basis_share(available,2,1024*MIB,0,1)==0);
    assert(openmx_band_basis_share(0,2,1024*MIB,slot,1)==0);
    assert(openmx_band_basis_share(available,2,1024*MIB,slot,0)==0);
    assert(openmx_band_basis_share(UINT64_MAX,2,SIZE_MAX,1,3)==0);
    for (unsigned owners=1;owners<=128;owners++) {
        for (unsigned j=1;j<=1024;j++) {
            const size_t bytes=16u*j*j+8u*j;
            const uint64_t avail=7919ull*j*37u;
            const size_t grant=openmx_band_basis_share(avail,owners,256*MIB,bytes,9);
            assert(grant*owners<=avail*16u);
            assert(grant<=256*MIB && !(grant%bytes) && grant/bytes<=9);
            assert(grant/bytes==9 || grant+bytes>256*MIB || grant+bytes>avail/owners*16u);
        }
    }
    printf("PASS: 131072 owner budgets, zero and byte boundaries, DNA %zu bytes\n",slot);
    return 0;
}
