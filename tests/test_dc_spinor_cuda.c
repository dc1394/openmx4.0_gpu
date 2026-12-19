/* Run the production OpenACC transforms with an eigensolver probe. A CPU
   compiler ignores the directives. nvc -acc exercises the same assertions
   on a device without linking any eigensolver or a mock GPU runtime. */
#include "openmx_complex.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void require(int ok, const char *what)
{
    if (!ok) {
        fprintf(stderr,"noncollinear DC: %s\n",what);
        exit(1);
    }
}

static double transform(int i, int j)
{
    return (i == j) + 0.02*(i - 2*j);
}

static dcomplex matrix(int i, int j)
{
    return (dcomplex){1.0+i+j,0.25*(i-j)};
}

static dcomplex vector(int row, int col)
{
    return (dcomplex){1.0+row-0.3*col,0.5*row+col};
}

static int close_pair(dcomplex a, dcomplex b)
{
    return fabs(a.r-b.r) < 1.e-10 && fabs(a.i-b.i) < 1.e-10;
}

static int gpusolver_Syevdx_Complex_openacc_cached(dcomplex *a, double *w, int dim, int wanted)
{
    const int n = dim/2;
    require(wanted == dim,"incomplete eigensolver request");
    if (dim == 2) return 3;
#pragma acc update self(a[0:dim*dim])
    for (int col=0; col<dim; ++col) {
        w[col] = col+10.0;
        for (int row=0; row<dim; ++row) {
            dcomplex sum = {0,0};
            for (int i=0; i<n; ++i) {
                for (int j=0; j<n; ++j) {
                    const double factor = transform(i,row/2)*transform(j,col/2);
                    const dcomplex h = matrix(i+n*(row%2),j+n*(col%2));
                    sum.r += factor*h.r;
                    sum.i += factor*h.i;
                }
            }
            require(close_pair(a[col*dim+row],sum),"transposed or conjugated Hamiltonian");
            a[col*dim+row] = vector(row,col);
        }
    }
#pragma acc update device(a[0:dim*dim], w[0:dim])
    return 0;
}

#include "openmx_dc_noncol_cuda.h"

int main(void)
{
    enum { n = 7, dim = 2*n, ld = dim+3 };
    double t[(n+2)*(n+2)] = {0}, ko[ld] = {0};
    dcomplex h[ld*ld] = {{0}}, c[ld*ld], packed[dim*dim];
    for (int i=0; i<n; ++i)
        for (int j=0; j<n; ++j)
            t[(i+1)*(n+2)+j+1] = transform(i,j);
    for (int i=0; i<dim; ++i)
        for (int j=0; j<dim; ++j)
            h[(i+1)*ld+j+1] = matrix(i,j);

    require(DCNonCol_OpenACC(n,t,h,c,packed,ko)==0,"unexpected solve error");
    for (int i=0; i<dim; ++i) {
        require(ko[i+1] == i+10.0,"eigenvalue offset");
        for (int j=0; j<dim; ++j) {
            dcomplex sum = {0,0};
            for (int k=0; k<n; ++k) {
                const dcomplex z = vector(2*k+i/n,j);
                sum.r += transform(i%n,k)*z.r;
                sum.i += transform(i%n,k)*z.i;
            }
            require(close_pair(c[(i+1)*ld+j+1],sum),"wrong complex back-transform");
        }
    }
    dcomplex saved[ld*ld];
    memcpy(saved,h,sizeof(h));
    require(DCNonCol_OpenACC(1,t,h,c,packed,ko)==3,"positive solver failure was ignored");
    require(!memcmp(saved,h,sizeof(h)),"CPU retry lost the original matrix");
    return 0;
}
