#include "openmx_gpu_backend.h"
#include "openmx_gpu_blas.h"
#include "openmx_gpu_complex.h"
#include "openmx_gpu_runtime.h"
#include "openmx_gpu_solver.h"
#include <math.h>
#include <limits.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lapack_prototypes.h"
#include "tran_prototypes.h"

#include "openmx_common.h"



#if OPENMX_GPU_HIP
#include <omp.h>
#else
#include <openacc.h>
#endif

#if OPENMX_GPU_HIP
#ifndef hipcall
#define hipcall(call)                                                                                                        \
    do {                                                                                                                      \
        OpenMXGpuError err = (call);                                                                                             \
        if (OPENMX_GPU_SUCCESS != err) {                                                                                             \
            fprintf(stderr, "HIP Error:\nFile = %s\nLine = %d\nReason = %s\n", __FILE__, __LINE__, OpenMXGpuGetErrorString(err)); \
            OpenMXGpuDeviceReset();                                                                                                \
            exit(EXIT_FAILURE);                                                                                               \
        }                                                                                                                     \
    } while (0)
#endif
#else
#ifndef cudacall
#define cudacall(call)                                                                                                        \
    do {                                                                                                                      \
        OpenMXGpuError err = (call);                                                                                             \
        if (OPENMX_GPU_SUCCESS != err) {                                                                                             \
            fprintf(stderr, "CUDA Error:\nFile = %s\nLine = %d\nReason = %s\n", __FILE__, __LINE__, OpenMXGpuGetErrorString(err)); \
            OpenMXGpuDeviceReset();                                                                                                \
            exit(EXIT_FAILURE);                                                                                               \
        }                                                                                                                     \
    } while (0)
#endif
#endif

#if OPENMX_GPU_HIP
#define hipblascall(call)                                                                                     \
    do {                                                                                                     \
        OpenMXBlasStatus status = (call);                                                                      \
        if (OPENMX_BLAS_SUCCESS != status) {                                                               \
            fprintf(stderr, "hipBLAS Error:\nFile = %s\nLine = %d\nCode = %d\n", __FILE__, __LINE__, status); \
            OpenMXGpuDeviceReset();                                                                               \
            exit(EXIT_FAILURE);                                                                              \
        }                                                                                                    \
                                                                                                             \
    } while (0)
#else
#define cublascall(call)                                                                                     \
    do {                                                                                                     \
        OpenMXBlasStatus status = (call);                                                                      \
        if (OPENMX_BLAS_SUCCESS != status) {                                                               \
            fprintf(stderr, "CUBLAS Error:\nFile = %s\nLine = %d\nCode = %d\n", __FILE__, __LINE__, status); \
            OpenMXGpuDeviceReset();                                                                               \
            exit(EXIT_FAILURE);                                                                              \
        }                                                                                                    \
                                                                                                             \
    } while (0)
#endif

/* typedef struct { double r,i; } dcomplex; */

/*
#ifdef MUL_TEST
#undef MUL_TEST
#endif
*/


int LU_Zinverse_Kino(int n, dcomplex *A);
int LU_Zinverse_Ozaki(int n, dcomplex *A);
int LU_Zinverse_GPU(int n, dcomplex* A, OpenMXBlasHandle handle);
static dcomplex MyComplex(double re, double im);
static dcomplex MyCadd(dcomplex a, dcomplex b);
static dcomplex MyCmul(dcomplex a, dcomplex b);
static dcomplex MyCdiv(dcomplex a, dcomplex b);
static dcomplex MyCsub(dcomplex a, dcomplex b);
static dcomplex MyRCdiv(double x, dcomplex a);


int Lapack_LU_Zinverse(int n, dcomplex *A)
{

  /* All callers consume the inverse immediately, including ranks in
     independent energy loops. Never return an LU factorization as G. */
  const int status=LU_Zinverse_Kino(n,A);
  if (status) {
    MPI_Abort(MPI_COMM_WORLD,EXIT_FAILURE);
    abort();
  }
  return status;
}
  









int LU_Zinverse_Kino(int n, dcomplex *A)
#define C_ref(i,j) C[n*(j)+i]
{
    static char *thisprogram="Lapack_LU_inverse";
    int *ipiv;
    dcomplex *work;
    int lwork;
    int info;

#ifdef MUL_TEST
    int i,j;
    dcomplex *B,*C;
    dcomplex alpha,beta;
    double eps=1.0e-13;
    alpha.r=1.0; alpha.i=0.0;
    beta.r=0.0; beta.i=0.0;
    B=(dcomplex*)malloc(sizeof(dcomplex)*n*n);
    C=(dcomplex*)malloc(sizeof(dcomplex)*n*n);
    for (i=0;i<n*n;i++) B[i]=A[i];
#endif

    /* L*U factorization */

    if (n<=0 || n>INT_MAX/4 || !A) return 1;
    ipiv = (int*) malloc(sizeof(int)*n);
    if (!ipiv) return 1;

    F77_NAME(zgetrf,ZGETRF)(&n,&n,A,&n,ipiv,&info);

    if ( info !=0 ) {
      fprintf(stderr,"zgetrf failed, info=%i, %s\n",info,thisprogram);
      free(ipiv);
      return info;
    }
    lwork = 4*n;
    work = (dcomplex*)malloc(sizeof(dcomplex)*lwork);
    if (!work) { free(ipiv); return 1; }
    F77_NAME(zgetri,ZGETRI)(&n,A,&n,ipiv,work,&lwork,&info);
    if (info) {
      fprintf(stderr,"zgetri failed, info=%i, %s\n",info,thisprogram);
      free(work);
      free(ipiv);
      return info;
    }
    for (size_t k=0;k<(size_t)n*n;++k) {
      if (!isfinite(A[k].r) || !isfinite(A[k].i)) {
        fprintf(stderr,"%s: non-finite complex inverse.\n",thisprogram);
        free(work);
        free(ipiv);
        return 1;
      }
    }

    free(work); free(ipiv);

#ifdef MUL_TEST

    printf("A*B test n=%d\n",n);
    F77_NAME(zgemm,ZGEMM)("N","N", &n,&n,&n, &alpha, A,&n, B, &n, &beta, C, &n);
    for (j=0; j<n; j++) {
      for (i=0; i<n; i++) {
	if (i==j && ( fabs(C_ref(i,j).r-1.0) > eps ||  fabs(C_ref(i,j).i) > eps )) {
	  printf("error in %d %d C=%le %le\n",i,j,C_ref(i,j).r,C_ref(i,j).i);
	  exit(EXIT_FAILURE);
	}
	if (i!=j && ( fabs(C_ref(i,j).r) > eps ||  fabs(C_ref(i,j).i) > eps ) ) {
	  printf("error in %d %d C=%le %le\n",i,j,C_ref(i,j).r,C_ref(i,j).i);
	  exit(EXIT_FAILURE);
	}
      }
    }
    free(C);
    free(B);

#endif

    return 0;
}






int LU_Zinverse_Ozaki(int n, dcomplex *A)
{
  static int i,j,k,vecsize; 
  static dcomplex w,sum;
  static dcomplex *x,*y;
  static dcomplex **ia;
  static dcomplex **a;
  static dcomplex **b;
  static dcomplex **da;

  vecsize = n + 4;

  /****************************************************
    allocation of arrays:

    static dcomplex x[vecsize];
    static dcomplex y[vecsize];
    static dcomplex ia[vecsize][vecsize];
    static dcomplex a[vecsize][vecsize];
    static dcomplex b[vecsize][vecsize];
    static dcomplex da[vecsize][vecsize];
  ****************************************************/

  x = (dcomplex*)malloc(sizeof(dcomplex)*vecsize);
  y = (dcomplex*)malloc(sizeof(dcomplex)*vecsize);

  ia = (dcomplex**)malloc(sizeof(dcomplex*)*vecsize);
  for (i=0; i<vecsize; i++){
    ia[i] = (dcomplex*)malloc(sizeof(dcomplex)*vecsize);
  }

  a = (dcomplex**)malloc(sizeof(dcomplex*)*vecsize);
  for (i=0; i<vecsize; i++){
    a[i] = (dcomplex*)malloc(sizeof(dcomplex)*vecsize);
  }

  b = (dcomplex**)malloc(sizeof(dcomplex*)*vecsize);
  for (i=0; i<vecsize; i++){
    b[i] = (dcomplex*)malloc(sizeof(dcomplex)*vecsize);
  }

  da = (dcomplex**)malloc(sizeof(dcomplex*)*vecsize);
  for (i=0; i<vecsize; i++){
    da[i] = (dcomplex*)malloc(sizeof(dcomplex)*vecsize);
  }

  /***************************************************
     A -> a
  ****************************************************/

  for (i=0; i<n; i++){
    for (j=0; j<n; j++){
      a[i][j].r = A[i*n+j].r;
      a[i][j].i = A[i*n+j].i;
    }
  }

  /***************************************************
                     start calc.
  ****************************************************/

  if (n==-1){
    for (i=0; i<vecsize; i++){
      for (j=0; j<vecsize; j++){
	a[i][j].r = 0.0;
	a[i][j].i = 0.0;
      }
    }
  }
  else{
    for (i=0; i<n; i++){
      for (j=0; j<n; j++){
	da[i][j] = a[i][j];
      }
    }

    /****************************************************
                       LU factorization
    ****************************************************/

    for (k=0; k<(n-1); k++){
      w = MyRCdiv(1.0,a[k][k]);
      for (i=k+1; i<n; i++){
	a[i][k] = MyCmul(w,a[i][k]);
	for (j=k+1; j<n; j++){
	  a[i][j] = MyCsub(a[i][j], MyCmul(a[i][k],a[k][j]));
	}
      }
    }

    for (k=0; k<n; k++){

      /****************************************************
                             Ly = b
      ****************************************************/

      for (i=0; i<n; i++){
	if (i==k)
	  y[i] = MyComplex(1.0,0.0);
	else
	  y[i] = MyComplex(0.0,0.0);
	for (j=0; j<=(i-1); j++){
	  y[i] = MyCsub(y[i], MyCmul(a[i][j],y[j]));
	}
      }

      /****************************************************
                             Ux = y 
      ****************************************************/

      for (i=(n-1); 0<=i; i--){
	x[i] = y[i];
	for (j=(n-1); (i+1)<=j; j--){
	  x[i] = MyCsub(x[i],MyCmul(a[i][j],x[j]));
	}
	x[i] = MyCdiv(x[i],a[i][i]);
	ia[i][k] = x[i];
      }
    }

    for (i=0; i<n; i++){
      for (j=0; j<n; j++){
	sum = MyComplex(0.0,0.0);
	for (k=0; k<n; k++){
	  sum = MyCadd(sum,MyCmul(da[i][k],ia[k][j]));
	}
	b[i][j] = sum;
      }
    }

    for (i=0; i<n; i++){
      for (j=0; j<n; j++){
	a[i][j] = ia[i][j];
      }
    }
  }

  /****************************************************
    a -> A
  ****************************************************/

  for (i=0; i<n; i++){
    for (j=0; j<n; j++){
      A[i*n+j] = a[i][j];
    }
  }
  
  /****************************************************
    freeing of arrays:
  ****************************************************/

  free(x);
  free(y);

  for (i=0; i<vecsize; i++){
    free(ia[i]);
  }
  free(ia);

  for (i=0; i<vecsize; i++){
    free(a[i]);
  }
  free(a);

  for (i=0; i<vecsize; i++){
    free(b[i]);
  }
  free(b);

  for (i=0; i<vecsize; i++){
    free(da[i]);
  }
  free(da);

  return 0;
}

int LU_Zinverse_GPU(int n, dcomplex* A, OpenMXBlasHandle handle)
#define C_ref(i, j) C[n * (j) + i]
{
    static char* thisprogram = "Lapack_LU_inverse";

#ifdef MUL_TEST
    int i, j;
    dcomplex *B, *C;
    dcomplex alpha, beta;
    double eps = 1.0e-13;
    alpha.r = 1.0;
    alpha.i = 0.0;
    beta.r = 0.0;
    beta.i = 0.0;
    B = (dcomplex*)malloc(sizeof(dcomplex) * n * n);
    C = (dcomplex*)malloc(sizeof(dcomplex) * n * n);
    for (i = 0; i < n * n; i++)
        B[i] = A[i];
#endif

    dcomplex* Ainv = (dcomplex*)malloc(n * n * sizeof(dcomplex));

    int* P = (int*)malloc(n * sizeof(int));
    int* INFO = (int*)malloc(sizeof(int));

    int lda = n;

#if !OPENMX_GPU_HIP
#pragma acc data deviceptr(A)
#pragma acc data create(P[0 : n], INFO[0 : 1])
#pragma acc data copyout(Ainv[0 : n * n])
#pragma acc host_data use_device(Ainv, P, INFO)
#endif
    {
        dcomplex* A_[] = { A };

#if !OPENMX_GPU_HIP
#pragma acc data copyin(A_[0 : 1])
#pragma acc host_data use_device(A_)
#endif
        {
#if OPENMX_GPU_HIP
            hipblascall(OpenMXBlasZgetrfBatched(handle, n, (OpenMXGpuComplex* const*)A_, lda, P, INFO, 1));
#else
            cublascall(OpenMXBlasZgetrfBatched(handle, n, (OpenMXGpuComplex* const*)A_, lda, P, INFO, 1));
#endif

            int INFOh = 0;
#if OPENMX_GPU_HIP
            hipcall(OpenMXGpuMemcpy(&INFOh, INFO, sizeof(int), OPENMX_GPU_COPY_DEVICE_TO_HOST));
#else
            cudacall(OpenMXGpuMemcpy(&INFOh, INFO, sizeof(int), OPENMX_GPU_COPY_DEVICE_TO_HOST));
#endif

            if (INFOh == n) {
                printf("Factorization Failed: Matrix is singular\n");
                OpenMXGpuDeviceReset();
                exit(EXIT_FAILURE);
            }

            dcomplex* C_[] = { Ainv };

#if !OPENMX_GPU_HIP
#pragma acc data copyin(C_[0 : 1])
#pragma acc host_data use_device(C_)
#endif
            {
#if OPENMX_GPU_HIP
                hipblascall(OpenMXBlasZgetriBatched(handle, n, (OpenMXGpuComplex* const*)A_, lda, P, (OpenMXGpuComplex* const*)C_, lda, INFO, 1));
#else
                cublascall(OpenMXBlasZgetriBatched(handle, n, (OpenMXGpuComplex* const*)A_, lda, P, (OpenMXGpuComplex* const*)C_, lda, INFO, 1));
#endif
            }

#if OPENMX_GPU_HIP
            hipcall(OpenMXGpuMemcpy(&INFOh, INFO, sizeof(int), OPENMX_GPU_COPY_DEVICE_TO_HOST));
#else
            cudacall(OpenMXGpuMemcpy(&INFOh, INFO, sizeof(int), OPENMX_GPU_COPY_DEVICE_TO_HOST));
#endif

            if (INFOh != 0) {
                printf("Inversion Failed: Matrix is singular\n");
                OpenMXGpuDeviceReset();
                exit(EXIT_FAILURE);
            }
        }

#if OPENMX_GPU_HIP
#pragma omp parallel for
#else
#pragma acc kernels
#endif
        for (int i = 0; i < n * n; i++) {
            A[i] = Ainv[i];
        }
    }

    free(P);
    free(INFO);

#ifdef MUL_TEST
    printf("A*B test n=%d\n", n);
    F77_NAME(zgemm, ZGEMM)
    ("N", "N", &n, &n, &n, &alpha, A, &n, B, &n, &beta, C, &n);

    for (j = 0; j < n; j++) {
        for (i = 0; i < n; i++) {
            if (i == j && (fabs(C_ref(i, j).r - 1.0) > eps || fabs(C_ref(i, j).i) > eps)) {
                printf("error in %d %d C=%le %le\n", i, j, C_ref(i, j).r, C_ref(i, j).i);
                exit(EXIT_FAILURE);
            }
            if (i != j && (fabs(C_ref(i, j).r) > eps || fabs(C_ref(i, j).i) > eps)) {
                printf("error in %d %d C=%le %le\n", i, j, C_ref(i, j).r, C_ref(i, j).i);
                exit(EXIT_FAILURE);
            }
        }
    }
    free(C);
    free(B);
#endif
    free(Ainv);

    return 0;
}






dcomplex MyComplex(double re, double im)
{
  dcomplex c;
  c.r = re;
  c.i = im;
  return c;
}

dcomplex MyCadd(dcomplex a, dcomplex b)
{
  dcomplex c;
  c.r = a.r + b.r;
  c.i = a.i + b.i;
  return c;
}


dcomplex MyCmul(dcomplex a, dcomplex b)
{
  dcomplex c;
  c.r = a.r*b.r - a.i*b.i;
  c.i = a.i*b.r + a.r*b.i;
  return c;
}



dcomplex MyCdiv(dcomplex a, dcomplex b)
{
  dcomplex c;
  double r,den;
  if (fabs(b.r) >= fabs(b.i)){
    r = b.i/b.r;
    den = b.r + r*b.i;
    c.r = (a.r + r*a.i)/den;
    c.i = (a.i - r*a.r)/den;
  }
  else{
    r = b.r/b.i;
    den = b.i + r*b.r;
    c.r = (a.r*r + a.i)/den;
    c.i = (a.i*r - a.r)/den;
  }
  return c;
}

dcomplex MyCsub(dcomplex a, dcomplex b)
{
  dcomplex c;
  c.r = a.r - b.r;
  c.i = a.i - b.i;
  return c;
}


dcomplex MyRCdiv(double x, dcomplex a)
{
  dcomplex c;
  double xx,yy,w;
  xx = a.r;
  yy = a.i;
  w = xx*xx+yy*yy;
  c.r = x*a.r/w;
  c.i = -x*a.i/w;
  return c;
}

