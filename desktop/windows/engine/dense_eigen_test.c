// SPDX-License-Identifier: GPL-3.0-or-later
/* Dense Householder rotation of a known non-degenerate diagonal matrix.
   A tridiagonal fixture alone does not test reduction/backtransformation. */
#include "openmx_elpa_cpu.h"
#include <complex.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#define N 8

static double complex v(int i,int z) { return (i+1.0)+(z ? (i%3-1)*I : 0); }
static double complex house(int i,int j,int z) {
    double norm=0;
    for(int k=0;k<N;k++) norm+=creal(v(k,z)*conj(v(k,z)));
    return (i==j)-2*v(i,z)*conj(v(j,z))/norm;
}
static double complex matrix(int i,int j,int z) {
    double complex sum=0;
    for(int k=0;k<N;k++) sum+=house(i,k,z)*(k+1)*conj(house(j,k,z));
    return sum;
}
int main(int argc,char **argv) {
    MPI_Init(&argc,&argv);
    int rank,size,n=N,failed=0;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    MPI_Comm cols;
    MPI_Comm_split(MPI_COMM_WORLD,rank,0,&cols);
    int rows=(int)MPI_Comm_c2f(MPI_COMM_WORLD), col=(int)MPI_Comm_c2f(cols);
    for(int b=2;b<=8;b*=2) for(int z=0;z<2;z++) {
        int nr=0;
        for(int i=0;i<n;i++) if(i/b%size==rank) nr++;
        int ld=nr?nr:1;
        double ev[N],a[N*N]={0},q[N*N]={0};
        double complex az[N*N]={0},qz[N*N]={0},all[N*N]={0};
        for(int j=0;j<n;j++) for(int i=0,ii=0;i<n;i++) if(i/b%size==rank) {
            az[j*ld+ii]=matrix(i,j,z); a[j*ld+ii]=creal(az[j*ld+ii]); ii++;
        }
        if(z) F77_NAME(solve_evp_complex,SOLVE_EVP_COMPLEX)(&n,&n,az,&ld,ev,qz,&ld,&b,&rows,&col);
        else F77_NAME(solve_evp_real,SOLVE_EVP_REAL)(&n,&n,a,&ld,ev,q,&ld,&b,&rows,&col);
        for(int j=0;j<n;j++) for(int i=0,ii=0;i<n;i++) if(i/b%size==rank) {
            all[j*n+i]=z?qz[j*ld+ii]:q[j*ld+ii]; ii++;
        }
        MPI_Allreduce(MPI_IN_PLACE,all,2*n*n,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        double err=0;
        for(int j=0;j<n;j++) {
            if (!isfinite(ev[j])) failed=1;
            err=fmax(err,fabs(ev[j]-j-1));
            for(int i=0;i<n;i++) {
                double complex r=-ev[j]*all[j*n+i], d=-(j==i);
                for(int k=0;k<n;k++) {
                    r+=matrix(i,k,z)*all[j*n+k];
                    d+=conj(all[j*n+k])*all[i*n+k];
                }
                if (!isfinite(cabs(r)) || !isfinite(cabs(d))) failed=1;
                err=fmax(err,fmax(cabs(r),cabs(d)));
            }
        }
        if(!rank) printf("dense %s ranks=%d N=%d NB=%d max error %.3e\n",z?"complex":"real",size,n,b,err);
        if(err>2e-11) failed=1;
    }
    MPI_Allreduce(MPI_IN_PLACE,&failed,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    MPI_Comm_free(&cols); MPI_Finalize(); return failed;
}
