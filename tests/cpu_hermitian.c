/* Test the configured LP64 LAPACK, including every tridiagonal retry.
   The phase of the off-diagonal makes a transpose error visible in H q. */
#include "openmx_core_hermitian.h"
#include "openmx_core_symmetric.h"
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
extern OpenMXDsyevx F77_NAME(dsyevx,DSYEVX);
extern OpenMXDsyevd F77_NAME(dsyevd,DSYEVD);
extern OpenMXDsytrd F77_NAME(dsytrd,DSYTRD);
extern OpenMXDormtr F77_NAME(dormtr,DORMTR);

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

typedef struct { double a[limit][limit]; } RealMatrix;
static double *real_row(void *context, int i) { return ((RealMatrix *)context)->a[i]; }

static int real_fail(double *a, double *w, int n, int wanted)
{
    a[0]=a[n*n-1]=w[wanted-1]=NAN;
    return 3;
}

static int check_real(int n, int wanted, int method, int inertia)
{
    /* Last singleton partition of input_example/H2O-EF.dat on four ranks.
       At ABSTOL=6e-15 both DSYEVX and DSTEVX can return INFO=3. */
    RealMatrix h={{{3.689986648655908e-8,5.572695879757239e-8,2.331900012925172e-8},
                   {0,-1.031567507797631e-8,-1.919094561313504e-7},
                   {0,0,6.317147636857511e-8}}};
    double w[limit+1], z[limit*limit+1];
    for (int i=0; i<n; ++i)
        for (int j=0; j<n; ++j) {
            if (i>j) h.a[i][j]=NAN;
            else if (!inertia) h.a[i][j]=i==j ? 2 : j==i+1 ? -1 : 0;
        }
    w[wanted]=z[n*wanted]=123;
    const OpenMXSymmetricProblem p={n,wanted,6e-15,&h,real_row,w,z};
    const OpenMXSymmetricOps ops={
        F77_NAME(dsyevx,DSYEVX),method<0 ? NULL : real_fail,
        F77_NAME(dsytrd,DSYTRD),F77_NAME(dormtr,DORMTR),
        {method<0 ? OPENMX_DSTEVX : method,F77_NAME(dstegr,DSTEGR),F77_NAME(dstedc,DSTEDC),
         F77_NAME(dstevx,DSTEVX),F77_NAME(dsteqr,DSTEQR)},
        inertia ? NULL : F77_NAME(dsyevd,DSYEVD)
    };
    char error[256];
    if (!openmx_core_symmetric_lowest(&p,&ops,error,sizeof(error))) {
        fprintf(stderr,"Symmetric eigensolver: %s\n",error);
        return 0;
    }
    if (w[wanted]!=123 || z[n*wanted]!=123) return 0;
    for (int j=0; j<wanted; ++j) {
        const double exact=2-2*cos(acos(-1.0)*(j+1)/(n+1));
        if (!isfinite(w[j]) || (!inertia && fabs(w[j]-exact)>1e-12)) return 0;
        for (int i=0; i<n; ++i) {
            double r=-w[j]*z[j*n+i];
            for (int k=0; k<n; ++k)
                r+=(i<=k ? h.a[i][k] : h.a[k][i])*z[j*n+k];
            if (!(fabs(r)<(inertia ? 1e-19 : 1e-12))) return 0;
        }
    }
    return 1;
}

int openmx_test_cpu_hermitian(void)
{
    for (int method=-1; method<=OPENMX_DSTEQR; ++method) {
        if (!check_real(1,1,method,0) || !check_real(17,5,method,0) ||
            !check_real(17,17,method,0) || !check_real(3,3,method,1)) {
            fprintf(stderr,"Symmetric selection failed for method %d\n",method);
            return 0;
        }
        for (int vectors=0; vectors<2; ++vectors)
            if (!check(1,1,vectors,method) || !check(2,1,vectors,method) ||
                !check(17,5,vectors,method) || !check(17,17,vectors,method)) {
                fprintf(stderr,"Hermitian selection failed for method %d, vectors=%d\n",method,vectors);
                return 0;
            }
    }
    return 1;
}
