#include "openmx_exx_anderson.h"
#include <stdio.h>

#define CHECK(x) do { if (!(x)) {fprintf(stderr,"failed at line %d\n",__LINE__); return 1;} } while (0)
int main(void)
{
    enum { n=317 };
    double history[6][n], *r[6], c[2];
    for (int k=0;k<6;++k) r[k]=history[k];
    for (int s=0;s<2;++s) for (int i=0;i<n;++i) {
        const double x=(i+1)*1e154, y=(s?1:-1)*x;
        r[4+s][i]=0.25*x-0.75*y;
        r[2+s][i]=r[4+s][i]-y;
        r[s][i]=r[2+s][i]-x;
    }
    CHECK(openmx_exx_anderson(2,2,n,2,r,c)==2);
    CHECK(fabs(c[0]-.25)<1e-13 && fabs(c[1]+.75)<1e-13);
    CHECK(openmx_exx_anderson(2,1,n,2,r,c)==1 && fabs(c[0]+1)<1e-13);
    for (int i=0;i<n;++i) r[2][i]=r[4][i]*(1-1e-8);
    CHECK(!openmx_exx_anderson(1,1,n,2,r,c));
    r[2][0]=NAN;
    CHECK(!openmx_exx_anderson(1,1,n,2,r,c));
    return 0;
}
