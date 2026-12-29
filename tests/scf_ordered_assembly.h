/* CUDA diagnostic for distinguishing SCF history carry-over from variation
 * in the order of lattice-image sums. Included only by the operator probe.
 * Uses the same two entry formats as openmx_gpu_scatter. */
#ifndef OPENMX_SCF_ORDERED_ASSEMBLY_H
#define OPENMX_SCF_ORDERED_ASSEMBLY_H

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

int scf_test_order_entries(void *table, int entries, int width);
void scf_test_ordered_scatter(int n, int count, int width, int imaginary,
                              const int *index, const double *values,
                              const double *pr, const double *pi, dcomplex *out);

/* Emit the OpenACC kernels in one translation unit only. */
#ifdef SCF_TEST_ORDERED_IMPLEMENTATION
static int scf_test_entry_compare(const void *lhs, const void *rhs)
{
    int a[2],b[2];
    memcpy(a,lhs,sizeof a);
    memcpy(b,rhs,sizeof b);
    if (a[1]!=b[1]) return (a[1]>b[1])-(a[1]<b[1]);
    /* Packed indices are unique and increase in the original order. */
    return (a[0]>b[0])-(a[0]<b[0]);
}

int scf_test_order_entries(void *table, int entries, int width)
{
    const char *enabled=getenv("SCF_TEST_V13_ORDERED");
    if (!enabled || strcmp(enabled,"1") || entries<1) return 0;
    qsort(table,(size_t)entries,(size_t)width*sizeof(int),scf_test_entry_compare);
    printf("<nc_ordered> width=%d entries=%d\n",width,entries);
    return 1;
}

/* One writer per target. The collinear table stores only the upper
 * triangle, so its conjugate mirror is never a target of another group. */
void scf_test_ordered_scatter(int n, int count, int width, int imaginary,
                              const int *index, const double *values,
                              const double *pr, const double *pi, dcomplex *out)
{
    const size_t size=(size_t)n*n;
#pragma acc parallel loop deviceptr(out)
    for (size_t p=0;p<size;++p) {
        out[p].r=0.;
        out[p].i=0.;
    }
#pragma acc parallel loop deviceptr(index,values,pr,pi,out)
    for (int j=0;j<count;++j) {
        const size_t base=(size_t)j*width;
        const int dst=index[base+1];
        if (j && index[base-width+1]==dst) continue;
        double re=0.,im=0.;
        int i=j;
        do {
            const size_t p=(size_t)i*width;
            const int k=index[p+width-1];
            const double v=values[index[p]];
            re+=v*(imaginary ? -pi[k] : pr[k]);
            im+=v*(imaginary ? pr[k] : pi[k]);
            ++i;
        } while (i<count && index[(size_t)i*width+1]==dst);
        out[dst].r=re;
        out[dst].i=im;
        if (width==7 && index[base+2]>=0) {
            out[index[base+2]].r=re;
            out[index[base+2]].i=-im;
        }
    }
}
#endif
#endif
