// SPDX-License-Identifier: GPL-3.0-or-later
/* Dense Householder rotation of a known non-degenerate diagonal matrix.
   A tridiagonal fixture alone does not test reduction/backtransformation. */
#include "openmx_elpa_cpu.h"
#include <complex.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#define MAX_N 73

/* H = I - 2 v v* / (v* v); H diag(1,...,n) H has known eigenvalues.
   Compute the matrix once per size and spin so a case larger than the ELPA
   reduction bandwidth can exercise both backtransform stages. */
static void rotated_matrix(double complex *a, int n, int z) {
    double norm = 0, weighted = 0;
    double complex v[MAX_N];
    for (int k=0;k<n;k++) {
        v[k] = k+1.0 + (z ? (k%3-1)*I : 0);
        const double square = creal(v[k]*conj(v[k]));
        norm += square;
        weighted += (k+1)*square;
    }
    for (int j=0;j<n;j++) for (int i=0;i<n;i++)
        a[j*n+i] = (i==j ? i+1.0 : 0.0) + v[i]*conj(v[j]) *
                   (4*weighted/(norm*norm) - 2*(i+j+2)/norm);
}

static int check(int n,int b,int z,int rank,int size,int rows,int col) {
    int nr=0, failed=0;
    for(int i=0;i<n;i++) if(i/b%size==rank) nr++;
    int lda=nr?nr:1, ldq=lda+1;
    double ev[MAX_N],a[MAX_N*MAX_N]={0},q[(MAX_N+1)*MAX_N]={0};
    double complex az[MAX_N*MAX_N]={0},qz[(MAX_N+1)*MAX_N]={0},all[MAX_N*MAX_N]={0};
    double complex reference[MAX_N*MAX_N];
    rotated_matrix(reference,n,z);
    for(int j=0;j<n;j++) for(int i=0,ii=0;i<n;i++) if(i/b%size==rank) {
        az[j*lda+ii]=reference[j*n+i]; a[j*lda+ii]=creal(az[j*lda+ii]); ii++;
    }
    if(z) F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)(&n,&n,az,&lda,ev,qz,&ldq,&b,&rows,&col);
    else F77_NAME(solve_evp_real,SOLVE_EVP_REAL)(&n,&n,a,&lda,ev,q,&ldq,&b,&rows,&col);
    for(int j=0;j<n;j++) for(int i=0,ii=0;i<n;i++) if(i/b%size==rank) {
        all[j*n+i]=z?qz[j*ldq+ii]:q[j*ldq+ii]; ii++;
    }
    MPI_Allreduce(MPI_IN_PLACE,all,2*n*n,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
    double err=0;
    for(int j=0;j<n;j++) {
        if (!isfinite(ev[j])) failed=1;
        err=fmax(err,fabs(ev[j]-j-1));
        for(int i=0;i<n;i++) {
            double complex r=-ev[j]*all[j*n+i], d=-(j==i);
            for(int k=0;k<n;k++) {
                r+=reference[k*n+i]*all[j*n+k];
                d+=conj(all[j*n+k])*all[i*n+k];
            }
            if (!isfinite(cabs(r)) || !isfinite(cabs(d))) failed=1;
            err=fmax(err,fmax(cabs(r),cabs(d)));
        }
    }
    if(!rank) printf("dense %s ranks=%d N=%d NB=%d max error %.3e\n",z?"complex":"real",size,n,b,err);
    return failed || err>2e-11;
}

int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);
    int rank,size,failed=0;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    MPI_Comm cols;
    MPI_Comm_split(MPI_COMM_WORLD,rank,0,&cols);
    int rows=(int)MPI_Comm_c2f(MPI_COMM_WORLD), col=(int)MPI_Comm_c2f(cols);
    for(int z=0;z<2;z++) {
        for(int b=2;b<=8;b*=2) failed |= check(8,b,z,rank,size,rows,col);
        failed |= check(MAX_N,8,z,rank,size,rows,col);
    }
    MPI_Allreduce(MPI_IN_PLACE,&failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Comm_free(&cols); MPI_Finalize(); return failed;
}
