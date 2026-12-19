/* Test the configured LP64 LAPACK, including every tridiagonal retry.
   The phase of the off-diagonal makes a transpose error visible in H q. */
#include "openmx_core_hermitian.h"
#include "f77func.h"
#include <math.h>
#include <stdio.h>

extern OpenMXZheevx F77_NAME(zheevx,ZHEEVX);
extern OpenMXZhetrd F77_NAME(zhetrd,ZHETRD);
extern OpenMXZunmtr F77_NAME(zunmtr,ZUNMTR);
extern OpenMXDstegr F77_NAME(dstegr,DSTEGR);
extern OpenMXDstedc F77_NAME(dstedc,DSTEDC);
extern OpenMXDstevx F77_NAME(dstevx,DSTEVX);
extern OpenMXDsteqr F77_NAME(dsteqr,DSTEQR);

enum { limit = 17 };
typedef struct { dcomplex a[limit][limit]; } Matrix;

static dcomplex *row(void *context, int i) { return ((Matrix *)context)->a[i]; }

static int fail(dcomplex *a, double *w, int n, int wanted)
{
    a[n-1].r = NAN;
    w[wanted-1] = NAN;
    return 7;
}

static dcomplex entry(int i, int j)
{
    return (dcomplex){i == j ? 2.0 : 0.0, (i == j-1) - (i == j+1)};
}

static int check(int n, int wanted, int vectors, int method)
{
    Matrix h;
    double w[limit+1];
    for (int i=0; i<n; ++i)
        for (int j=0; j<n; ++j) h.a[i][j] = entry(i,j);
    w[wanted] = 123;
    const OpenMXHermitianProblem p = {n,wanted,vectors,6e-15,&h,row,w};
    const OpenMXHermitianOps ops = {
        F77_NAME(zheevx,ZHEEVX), method<0 ? NULL : fail,
        F77_NAME(zhetrd,ZHETRD), F77_NAME(zunmtr,ZUNMTR),
        {method,F77_NAME(dstegr,DSTEGR),F77_NAME(dstedc,DSTEDC),
         F77_NAME(dstevx,DSTEVX),F77_NAME(dsteqr,DSTEQR)}
    };
    char error[256];
    if (!openmx_core_hermitian_lowest(&p,&ops,error,sizeof(error))) {
        fprintf(stderr,"Hermitian eigensolver: %s\n",error);
        return 0;
    }
    if (w[wanted]!=123) return 0;
    for (int j=0; j<wanted; ++j) {
        const double exact = 2 - 2*cos(acos(-1.0)*(j+1)/(n+1));
        if (!isfinite(w[j]) || fabs(w[j]-exact)>1e-12) return 0;
        if (!vectors) continue;
        for (int i=0; i<n; ++i) {
            double re = -w[j]*h.a[i][j].r, im = -w[j]*h.a[i][j].i;
            for (int k=0; k<n; ++k) {
                const dcomplex b = entry(i,k), q = h.a[k][j];
                re += b.r*q.r-b.i*q.i;
                im += b.r*q.i+b.i*q.r;
            }
            if (!isfinite(re) || !isfinite(im) || hypot(re,im)>1e-12) return 0;
        }
    }
    for (int i=0; i<n; ++i)
        for (int j=vectors ? wanted : 0; j<n; ++j) {
            const dcomplex b = entry(i,j);
            if (h.a[i][j].r!=b.r || h.a[i][j].i!=b.i) return 0;
        }
    return 1;
}

int openmx_test_cpu_hermitian(void)
{
    for (int method=-1; method<=OPENMX_DSTEQR; ++method)
        for (int vectors=0; vectors<2; ++vectors)
            if (!check(1,1,vectors,method) || !check(2,1,vectors,method) ||
                !check(17,5,vectors,method) || !check(17,17,vectors,method)) {
                fprintf(stderr,"Hermitian selection failed for method %d, vectors=%d\n",method,vectors);
                return 0;
            }
    return 1;
}
