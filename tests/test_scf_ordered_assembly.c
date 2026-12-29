/* Compile with a host C compiler or with nvc -acc. */
#define _POSIX_C_SOURCE 200809L
#include "openmx/basis/complex.h"
#define SCF_TEST_ORDERED_IMPLEMENTATION
#include "scf_ordered_assembly.h"

static int check(int width, int imaginary)
{
    /* In packed order, (2^54 - 2^54) + 1 is exactly one. Changing
       that order to (1 - 2^54) + 2^54 would erase the last term. */
    double val[] = {0x1p54, -0x1p54, 1., 2., 4.};
    double pr[] = {1., -0.5, 1.}, pi[] = {0.25, 1., 0.};
    int index[35], original[35];
    const int order[] = {2, 3, 4, 1, 0};
    const int target[] = {3, 3, 3, 4, 6}, mirror[] = {1, 1, 1, -1, 2};
    const int phase[] = {0, 0, 0, 2, 1};
    const int cells = width * 5;
    dcomplex out[9], want[9] = {{0., 0.}};
    for (int j=0; j<5; ++j) {
        int v = order[j];
        int *p = index+j*width;
        p[0]=v;
        p[1]=target[v];
        if (width==7) {
            p[2]=mirror[v];
            p[3]=p[4]=p[5]=0;
        }
        p[width-1]=phase[v];
    }
    memcpy(original,index,cells*sizeof(int));
    if (unsetenv("SCF_TEST_V13_ORDERED") || scf_test_order_entries(index,5,width)
        || memcmp(original,index,cells*sizeof(int))) return 1;
    if (setenv("SCF_TEST_V13_ORDERED","1",1) || !scf_test_order_entries(index,5,width))
        return 1;
    for (int j=0; j<5; ++j)
        if (index[j*width]!=j) return 1;

    want[3]=(dcomplex){1.,0.25};
    want[4]=(dcomplex){2.,0.};
    want[6]=(dcomplex){-2.,4.};
    if (width==7) {
        want[1]=(dcomplex){1.,-0.25};
        want[2]=(dcomplex){-2.,-4.};
    }
    for (int j=0; j<9; ++j) out[j]=(dcomplex){123.,456.};
#pragma acc data copyin(index[0:cells],val[0:5],pr[0:3],pi[0:3]) copy(out[0:9])
    {
#pragma acc host_data use_device(index,val,pr,pi,out)
        {
            scf_test_ordered_scatter(3,5,width,imaginary,index,val,pr,pi,out);
        }
    }
    for (int j=0; j<9; ++j) {
        double re=imaginary ? -want[j].i : want[j].r;
        double im=imaginary ?  want[j].r : want[j].i;
        if (out[j].r!=re || out[j].i!=im) {
            fprintf(stderr,"width=%d imaginary=%d item=%d got=(%g,%g) want=(%g,%g)\n",
                    width,imaginary,j,out[j].r,out[j].i,re,im);
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    return check(3,0) || check(3,1) || check(7,0);
}
