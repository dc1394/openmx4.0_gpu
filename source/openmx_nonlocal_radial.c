#include "openmx_nonlocal_radial.h"
#include "openmx_gpu_backend.h"
#include <math.h>

/* thread-private scratch length of the device spherical Bessel evaluation;
   matches asize_lmax+10 of the host Spherical_Bessel.c */
#define  SETNL_SB_ARR   40

#if OPENMX_GPU_HIP
#pragma omp declare target
#elif OPENMX_GPU_CUDA
#pragma acc routine seq
#endif
static void SetNL_bessel(double x,int lmax,double *sbv,double *dsbv)
{
    double tsb[SETNL_SB_ARR];int n,m,nmax;
    double invx,vsb0,vsb1,vsb2,vsbi=0,j0,j1,sf,tmp,si,co,ix;
    nmax = lmax + (int)(1.5*x) + 10;
    if (nmax<30) nmax = 30;

    if (0.0 < x){

      invx = 1.0/x;
      vsb0 = 0.0;
      vsb1 = 1.0e-14;

      for ( n=nmax-1; (lmax+2)<n; n-- ){
        vsb2 = (2.0*(double)n + 1.0)*invx*vsb1 - vsb0;
        if (0.0<(vsb2-1.0e+250)){
          tmp = 1.0/vsb2;
          vsb1 *= tmp;
          vsb2 = 1.0;
        }
        vsbi = vsb0;
        vsb0 = vsb1;
        vsb1 = vsb2;
      }

      n = lmax + 3;
      tsb[n-1] = vsb1;
      tsb[n  ] = vsb0;
      tsb[n+1] = vsbi;

      tmp = tsb[n-1];
      tsb[n-1] /= tmp;
      tsb[n  ] /= tmp;

      for ( n=lmax+2; 0<n; n-- ){
        tsb[n-1] = (2.0*(double)n + 1.0)*invx*tsb[n] - tsb[n+1];
        if (1.0e+250<tsb[n-1]){
          tmp = tsb[n-1];
          for (m=n-1; m<=lmax+1; m++){
            tsb[m] /= tmp;
          }
        }
      }

      si = sin(x);
      co = cos(x);
      ix = 1.0/x;
      j0 = si*ix;
      j1 = si*ix*ix - co*ix;

      if (fabs(tsb[1])<fabs(tsb[0])) sf = j0/tsb[0];
      else                           sf = j1/tsb[1];

      for ( n=0; n<=lmax+1; n++ ){
        sbv[n] = tsb[n]*sf;
      }

      dsbv[0] = co*ix - si*ix*ix;
      for ( n=1; n<=lmax; n++ ){
        dsbv[n] = ( (double)n*sbv[n-1] - ((double)n+1.0)*sbv[n+1] )/(2.0*(double)n + 1.0);
      }
    }

    else{
      for ( n=0; n<=lmax+1; n++ ){
        sbv[n] = 0.0;
      }
      sbv[0] = 1.0;

      dsbv[0] = 0.0;
      for ( n=1; n<=lmax; n++ ){
        dsbv[n] = ( (double)n*sbv[n-1] - ((double)n+1.0)*sbv[n+1] )/(2.0*(double)n + 1.0);
      }
    }

}
#if OPENMX_GPU_HIP
#pragma omp end declare target
#endif
void SetNL_capacity_kernel(size_t first,size_t rows,const void *parameters,void *const v[],int gpu)
{
    (void)first;const SetNLCapacityParameters p=*(const SetNLCapacityParameters*)parameters;
    const int grid=p.grid;const double step=p.step;
    const SetNLCapacityRow *row=v[0];const double *norm=v[1],*rf=v[2],*nlrf=v[3];double *out=v[4],*deriv=v[5];
#if OPENMX_GPU_HIP
#pragma omp target teams distribute thread_limit(256) is_device_ptr(row,norm,rf,nlrf,out,deriv) if(gpu)
#elif OPENMX_GPU_CUDA
#pragma acc parallel loop gang deviceptr(row,norm,rf,nlrf,out,deriv) if(gpu)
#endif
    for(size_t r=0;r<rows;r++) {
        const SetNLCapacityRow q=row[r];double sum=0,gradient=0;

#if OPENMX_GPU_HIP
#pragma omp parallel for reduction(+:sum,gradient)
#elif OPENMX_GPU_CUDA
#pragma acc loop vector reduction(+:sum,gradient)
#endif
        for(int i=0;i<grid;i++) {
            double sb[SETNL_SB_ARR],dsb[SETNL_SB_ARR];
            SetNL_bessel(norm[i]*q.radius,q.lmax,sb,dsb);
            double factor=(i==0 || i==grid-1?.5:1)*step*norm[i]*norm[i]*rf[q.rf+i];
            sum+=(factor*sb[q.l])*nlrf[q.nlrf+i];
            gradient+=(factor*norm[i]*dsb[q.l])*nlrf[q.nlrf+i];
        }
        out[r]=sum;deriv[r]=q.diag?0:gradient;
    }
}


void SetNL_bessel_chunk(int p0, int p1, int grid_dim, size_t sph_stride,
    const int *d_pair_nLL, const double *d_normk, const double *d_pair_r,
    double *d_SphB, double *d_SphBp)
{
  int pp, i;
#if OPENMX_GPU_HIP
#pragma omp target teams distribute parallel for collapse(2) \
  is_device_ptr(d_pair_nLL,d_normk,d_pair_r,d_SphB,d_SphBp)
#elif OPENMX_GPU_CUDA
#pragma acc parallel loop gang vector collapse(2) \
      deviceptr(d_pair_nLL,d_normk,d_pair_r,d_SphB,d_SphBp)
#endif
  for (pp=p0; pp<p1; pp++){
    for (i=0; i<grid_dim; i++){
      int lmax = d_pair_nLL[pp] - 1;

      if (0 <= lmax){
        double x = d_normk[i]*d_pair_r[pp];
        size_t sph_base = (size_t)(pp - p0)*sph_stride + (size_t)i;
        double sbv[SETNL_SB_ARR], dsbv[SETNL_SB_ARR];
        SetNL_bessel(x, lmax, sbv, dsbv);
        for (int n=0; n<=lmax; n++){
          d_SphB[sph_base + (size_t)n*grid_dim] = sbv[n];
          d_SphBp[sph_base + (size_t)n*grid_dim] = dsbv[n];
        }
      }
    }
  }
}

void SetNL_integrate_chunk(int p0, int row0, int row1, int grid_dim, double grid_h,
    size_t sph_stride, const int *d_row_pair, const int *d_row_sph_off,
    const int *d_row_rf_base, const int *d_row_nlrf_base, const int *d_pair_diag,
    const double *d_normk, const double *d_rf_all, const double *d_nlrf_all,
    const double *d_SphB, const double *d_SphBp, double *d_sums0, double *d_sums1)
{
  int row;
#if OPENMX_GPU_HIP
#pragma omp target teams distribute thread_limit(256) \
  is_device_ptr(d_row_pair,d_row_sph_off,d_row_rf_base,d_row_nlrf_base, \
                d_pair_diag,d_normk,d_rf_all,d_nlrf_all,d_SphB,d_SphBp, \
                d_sums0,d_sums1)
#elif OPENMX_GPU_CUDA
#pragma acc parallel loop gang \
      deviceptr(d_row_pair,d_row_sph_off,d_row_rf_base,d_row_nlrf_base, \
                d_pair_diag,d_normk,d_rf_all,d_nlrf_all,d_SphB,d_SphBp, \
                d_sums0,d_sums1)
#endif
  for (row=row0; row<row1; row++){
    int pp2 = d_row_pair[row];
    size_t sph_base = (size_t)(pp2 - p0)*sph_stride + (size_t)d_row_sph_off[row];
    size_t rfb = (size_t)d_row_rf_base[row];
    size_t nlb = (size_t)d_row_nlrf_base[row];
    double local_sum0 = 0.0;
    double local_sumr = 0.0;
    int ii;

#if OPENMX_GPU_HIP
#pragma omp parallel for reduction(+:local_sum0,local_sumr)
#elif OPENMX_GPU_CUDA
#pragma acc loop vector reduction(+:local_sum0,local_sumr)
#endif
    for (ii=0; ii<grid_dim; ii++){
      double coe0,Normk,tmp0,tmp1,tmp2,Bessel_Pro1;

      if (ii==0 || ii==(grid_dim-1)) coe0 = 0.50;
      else                           coe0 = 1.00;

      Normk = d_normk[ii];
      tmp0 = coe0*grid_h*Normk*Normk*d_rf_all[rfb + ii];
      tmp1 = tmp0*d_SphB[sph_base + ii];
      tmp2 = tmp0*Normk*d_SphBp[sph_base + ii];
      Bessel_Pro1 = d_nlrf_all[nlb + ii];
      local_sum0 += tmp1*Bessel_Pro1;
      local_sumr += tmp2*Bessel_Pro1;
    }

    d_sums0[row] = local_sum0;
    d_sums1[row] = d_pair_diag[pp2] ? 0.0 : local_sumr;
  }
}
