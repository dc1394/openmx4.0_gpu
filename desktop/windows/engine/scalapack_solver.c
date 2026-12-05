// SPDX-License-Identifier: GPL-3.0-or-later
/* Preserve OpenMX's block-cyclic eigensolver ABI, including all N eigenvalues.
   Select native two-stage ELPA or ScaLAPACK on CPU, or the CUDA bridge. */
#include "openmx_elpa_cpu.h"
#include "windows_solver.h"
#include <string.h>
#include "elpa_cosma_bridge.h"
#include <mpi.h>
#include <complex.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int Csys2blacs_handle(MPI_Comm);
extern void Cfree_blacs_system_handle(int);
extern void Cblacs_gridinit(int *, const char *, int, int);
extern void Cblacs_gridexit(int);
extern void descinit_(int *, int *, int *, int *, int *, int *, int *, int *, int *, int *);
extern void pdsyevd_(const char *, const char *, int *, void *, int *, int *, int *,
                    double *, void *, int *, int *, int *, void *, int *, int *, int *, int *, size_t, size_t);
extern void pzheevd_(const char *, const char *, int *, void *, int *, int *, int *,
                    double *, void *, int *, int *, int *, void *, int *, double *, int *, int *, int *, int *, size_t, size_t);

/* The top-level divide-and-conquer drivers call the Householder reduction
   and backtransform internally, but do not propagate their IINFO. Query
   those phases too: the driver's advertised workspace can be too small
   on a grid with few large blocks. */
#define TRD_ARGS const char *,int *,void *,int *,int *,int *,double *,double *,void *,void *,int *,int *,size_t
extern void pdsytrd_(TRD_ARGS);
extern void pzhetrd_(TRD_ARGS);
#define MTR_ARGS const char *,const char *,const char *,int *,int *,void *,int *,int *,int *,void *,void *,int *,int *,int *,void *,int *,int *,size_t,size_t,size_t
extern void pdormtr_(MTR_ARGS);
extern void pzunmtr_(MTR_ARGS);

#ifdef OPENMX_WINDOWS_CUDA_EIGEN
extern int openmx_windows_cuda_solve(int,int,void *,int *,double *,void *,int *,MPI_Comm);
#endif

static void die(const char *where, int info) {
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    fprintf(stderr, "OpenMX Windows eigensolver: %s on rank %d (info=%d)\n", where, rank, info);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
    abort();
}
static void *work_array(double count, size_t width, int *length) {
    if (!isfinite(count) || count < 1 || count > INT_MAX || ceil(count) > (double)(SIZE_MAX / width))
        die("invalid solver workspace query", -1);
    *length = (int)ceil(count);
    void *ptr = malloc((size_t)*length * width);
    if (!ptr) die("solver workspace allocation", -1);
    return ptr;
}

static int diagonalize(int complex_data, int n, void *a, int *da, double *w, void *q, int *dq) {
    int one = 1, lw = -1, li = -1, lr = -1, iq = 0, info = 0;
    double rq = 0, wq[2] = {0, 0};
    /* GFortran's trailing CHARACTER lengths are size_t. Use the same
       Hermitian upper triangle as the original dense solver. */
    if (complex_data)
        pzheevd_("V","U",&n,a,&one,&one,da,w,q,&one,&one,dq,wq,&lw,&rq,&lr,&iq,&li,&info,1,1);
    else
        pdsyevd_("V","U",&n,a,&one,&one,da,w,q,&one,&one,dq,wq,&lw,&iq,&li,&info,1,1);
    if (info) die("workspace query", info);
    double tri[2]={0,0}, back[2]={0,0}, tau[2]={0,0}, td=0, te=0;
    if (complex_data) {
        pzhetrd_("U",&n,a,&one,&one,da,&td,&te,tau,tri,&lw,&info,1);
        if (info) die("PZHETRD workspace query",info);
        pzunmtr_("L","U","N",&n,&n,a,&one,&one,da,tau,q,&one,&one,dq,back,&lw,&info,1,1,1);
        if (info) die("PZUNMTR workspace query",info);
        wq[0]=fmax(wq[0],n+fmax(tri[0],back[0]));
    } else {
        pdsytrd_("U",&n,a,&one,&one,da,&td,&te,tau,tri,&lw,&info,1);
        if (info) die("PDSYTRD workspace query",info);
        pdormtr_("L","U","N",&n,&n,a,&one,&one,da,tau,q,&one,&one,dq,back,&lw,&info,1,1,1);
        if (info) die("PDORMTR workspace query",info);
        wq[0]=fmax(wq[0],fmax(4.0*n+tri[0],2.0*n+back[0]));
    }
    void *work = work_array(wq[0], complex_data ? 2*sizeof(double) : sizeof(double), &lw);
    int *iwork = work_array(iq, sizeof(int), &li);
    if (complex_data) {
        double *rwork = work_array(rq, sizeof(double), &lr);
        pzheevd_("V","U",&n,a,&one,&one,da,w,q,&one,&one,dq,work,&lw,rwork,&lr,iwork,&li,&info,1,1);
        free(rwork);
    } else {
        pdsyevd_("V","U",&n,a,&one,&one,da,w,q,&one,&one,dq,work,&lw,iwork,&li,&info,1,1);
    }
    free(iwork); free(work);
    return info;
}

/* The older ABI has only row/column communicators. MS-MPI lacks
   MPI_Comm_create_group. Merge adjacent columns without a collective on
   MPI_COMM_WORLD: other k-point/spin groups may be in different solves. */
static MPI_Comm grid_parent(MPI_Comm rows, MPI_Comm cols, int col, int nc) {
    MPI_Comm group;
    MPI_Comm_dup(rows, &group);
    for (int64_t stride = 1; stride < nc; stride *= 2) {
        int64_t first = (col / (2 * stride)) * 2 * stride;
        if (first + stride >= nc) continue;
        int high = col >= first + stride;
        MPI_Comm inter, joined;
        MPI_Intercomm_create(group, 0, cols, (int)(high ? first : first + stride), 0, &inter);
        MPI_Intercomm_merge(inter, high, &joined);
        MPI_Comm_free(&inter); MPI_Comm_free(&group);
        group = joined;
    }
    return group;
}

static int local_count(int n, int b, int p, int np) {
    int blocks = n / b;
    return (blocks / np) * b + (p < blocks % np ? b : p == blocks % np ? n % b : 0);
}

#ifndef OPENMX_WINDOWS_CUDA_EIGEN
static int use_elpa2 = 1;
void openmx_windows_use_elpa2(int enabled) { use_elpa2 = enabled; }

typedef void elpa_2stage_fn(int *,int *,void *,int *,double *,void *,int *,int *,int *,int *,int *,int *);
extern elpa_2stage_fn desktop_elpa_real_2stage_double_impl_;
extern elpa_2stage_fn desktop_elpa_complex_2stage_double_impl_;

static void elpa2_solve(int z, int n, int block, void *a, int lda, double *ev,
                        void *q, int ldq, MPI_Comm grid, int row, int col, int rows, int cols) {
    MPI_Comm along_rows, along_cols;
    MPI_Comm_split(grid, col, row, &along_rows);
    MPI_Comm_split(grid, row, col, &along_cols);
    int rcomm = MPI_Comm_c2f(along_rows), ccomm = MPI_Comm_c2f(along_cols), parent = MPI_Comm_c2f(grid);
    if (block > n) block = n; /* Same distribution, without an oversized ELPA band. */
    int nr = local_count(n,block,row,rows), nc = local_count(n,block,col,cols);
    const size_t elem = z ? 2*sizeof(double) : sizeof(double);
    /* ELPA's backtransform expects compact local arrays. OpenMX also permits
       padded matrices and independent input and eigenvector leading dimensions. */
    void *matrix = a, *vectors = q;
    if (lda != nr) {
        matrix = malloc((size_t)nr*nc*elem);
        if (!matrix) die("ELPA matrix allocation",-1);
        for (int j=0;j<nc;j++) memcpy((char *)matrix+j*(size_t)nr*elem,(char *)a+j*(size_t)lda*elem,nr*elem);
    }
    if (ldq != nr && !(vectors=malloc((size_t)nr*nc*elem))) die("ELPA eigenvector allocation",-1);
    elpa_2stage_fn *diagonalize_elpa = z ? desktop_elpa_complex_2stage_double_impl_ : desktop_elpa_real_2stage_double_impl_;
    int nev = n;
    for (int i=0;i<n;i++) ev[i]=NAN;
    diagonalize_elpa(&n,&nev,matrix,&nr,ev,vectors,&nr,&block,&nc,&rcomm,&ccomm,&parent);
    for (int i=0;i<n;i++) if (!isfinite(ev[i])) die("ELPA2 eigenvalue calculation",-1);
    if (vectors != q) {
        for (int j=0;j<nc;j++) memcpy((char *)q+j*(size_t)ldq*elem,(char *)vectors+j*(size_t)nr*elem,nr*elem);
        free(vectors);
    }
    if (matrix != a) free(matrix);
    MPI_Comm_free(&along_rows);
    MPI_Comm_free(&along_cols);
    static int reported;
    if (!reported && row==0 && col==0) {
        /* Several k-point groups can finish at once. MS-MPI merges their
           redirected streams, so emit one complete line from the host. */
        int world_rank;
        MPI_Comm_rank(MPI_COMM_WORLD,&world_rank);
        if (world_rank==0) {
            char message[96];
            int count=snprintf(message,sizeof message,"OPENMX_ELPA2_SOLVE two-stage FP64 completed (N=%d)\n",n);
            fwrite(message,1,(size_t)count,stdout);
            fflush(stdout);
        }
        reported=1;
    }
}
#endif

static void solve(int z, int n, int nev, void *a, int lda, double *w,
                  void *q, int ldq, int b, int supplied_cols, MPI_Comm rows,
                  MPI_Comm cols, MPI_Comm parent) {
    int row, col, nr, nc, size = 0, zero = 0, info, da[9], dq[9];
    MPI_Comm_rank(rows,&row); MPI_Comm_size(rows,&nr);
    MPI_Comm_rank(cols,&col); MPI_Comm_size(cols,&nc);
    if (n <= 0 || nev <= 0 || nev > n || b <= 0 || nr > INT_MAX / nc || !w)
        die("matrix dimensions", -1);
    if (parent != MPI_COMM_NULL) MPI_Comm_size(parent, &size);
    int owned = size != nr * nc;
    if (owned) parent = grid_parent(rows,cols,col,nc);
    int blocks = 1 + (n - 1) / b, ar = nr < blocks ? nr : blocks, ac = nc < blocks ? nc : blocks;
    int active = row < ar && col < ac;
    int rank, root;
    MPI_Comm_rank(parent,&rank);
    int root_candidate = (row == 0 && col == 0) ? rank : INT_MAX;
    MPI_Allreduce(&root_candidate,&root,1,MPI_INT,MPI_MIN,parent);
    MPI_Comm ordered;
    MPI_Comm_split(parent, active ? 0 : MPI_UNDEFINED, col*nr+row, &ordered);
    if (active) {
        if (lda < local_count(n,b,row,nr) || ldq < local_count(n,b,row,nr) ||
            (supplied_cols >= 0 && supplied_cols < local_count(n,b,col,nc)) || !a || !q)
            die("local matrix storage", -1);
        /* This communicator is ours; releasing its system handle cannot
           invalidate an OpenMX-owned BLACS context. */
        int handle = Csys2blacs_handle(ordered), ctxt = handle;
        Cblacs_gridinit(&ctxt, "C", ar, ac);
        descinit_(da,&n,&n,&b,&b,&zero,&zero,&ctxt,&lda,&info);
        if (info) die("input descriptor",info);
        descinit_(dq,&n,&n,&b,&b,&zero,&zero,&ctxt,&ldq,&info);
        if (info) die("vector descriptor",info);
        /* Optional small-molecule regression diagnostic in a single rank:
           compare AQ to Q*lambda for the actual overlap / transformed H. */
        double initial[16*16];
        static int samples;
        int inspect = getenv("OPENMX_VALIDATE_MATRIX") && !z && ar*ac==1 && n<=16 && samples<3;
        if (inspect) {
            for(int j=0;j<n;j++) for(int i=0;i<n;i++) initial[j*n+i]=((double *)a)[j*lda+i];
        }
#ifdef OPENMX_WINDOWS_CUDA_EIGEN
        info = openmx_windows_cuda_solve(z,n,a,da,w,q,dq,ordered);
#else
        if (use_elpa2) elpa2_solve(z,n,b,a,lda,w,q,ldq,ordered,row,col,ar,ac);
        else info = diagonalize(z,n,a,da,w,q,dq);
#endif
        if (inspect && !info) {
            double asym=0, resid=0, orth=0;
            for(int j=0;j<n;j++) for(int i=0;i<n;i++) {
                asym=fmax(asym,fabs(initial[j*n+i]-initial[i*n+j]));
                double v=-w[j]*((double *)q)[j*ldq+i], d=-(i==j);
                for(int k=0;k<n;k++) {
                    v+=initial[k*n+i]*((double *)q)[j*ldq+k];
                    d+=((double *)q)[i*ldq+k]*((double *)q)[j*ldq+k];
                }
                resid=fmax(resid,fabs(v)); orth=fmax(orth,fabs(d));
            }
            printf("MATRIX sample=%d n=%d a00=%.12g a11=%.12g a01=%.12g a04=%.12g lambda_min=%.12g lambda_max=%.12g asym=%.3g residual=%.3g orth=%.3g\n",
                   ++samples,n,initial[0],n>1?initial[n+1]:0,n>1?initial[n]:0,n>4?initial[4*n]:0,w[0],w[n-1],asym,resid,orth);
            fflush(stdout);
            if (!isfinite(resid) || resid>1e-7*(1+fmax(fabs(w[0]),fabs(w[n-1]))) || orth>1e-10)
                die("application eigenpair residual",-1);
        }
        if (info) die(z ? "PZHEEVD" : "PDSYEVD", info);
        Cblacs_gridexit(ctxt);
        Cfree_blacs_system_handle(handle);
        MPI_Comm_free(&ordered);
    }
    if (ar != nr || ac != nc) MPI_Bcast(w, n, MPI_DOUBLE, root, parent);
    if (owned) MPI_Comm_free(&parent);
}

/* The Windows CPU executable has no GPU handles or GPU memory. If an
   existing call site asks for a transform/solve, perform its host operation. */
void openmx_gs2_finalize(void) {}
void openmx_gs2_grid_free(int ctxt) { (void)ctxt; }
void openmx_gs2_set_fallback_report(int on) { (void)on; }
int openmx_gs2_gpu_fits(int ctxt,int n,int b,int z,unsigned long long *need,
                       unsigned long long *avail,int *ranks) {
    (void)ctxt; (void)n; (void)b; (void)z;
    if (need) *need=0; if (avail) *avail=0; if (ranks) *ranks=0;
    return 0;
}
int openmx_gs2_eigen_real(int n,int nev,double *a,int *da,double *w,double *q,int *dq) {
    return nev > 0 && nev <= n ? diagonalize(0,n,a,da,w,q,dq) : -1;
}
int openmx_gs2_eigen_complex(int n,int nev,void *a,int *da,double *w,void *q,int *dq) {
    return nev > 0 && nev <= n ? diagonalize(1,n,a,da,w,q,dq) : -1;
}
#define GEMM_ARGS const char *ta,const char *tb,const int *m,const int *n,const int *k, \
    const double *alpha,const double *a,const int *ia,const int *ja,const int *da, \
    const double *b,const int *ib,const int *jb,const int *db,const double *beta, \
    double *c,const int *ic,const int *jc,const int *dc
#define GEMM_VALUES ta,tb,m,n,k,alpha,a,ia,ja,da,b,ib,jb,db,beta,c,ic,jc,dc
extern void pdgemm_(GEMM_ARGS);
extern void pzgemm_(GEMM_ARGS);
void openmx_gs2_pdgemm_(GEMM_ARGS) { pdgemm_(GEMM_VALUES); }
void openmx_gs2_pzgemm_(GEMM_ARGS) { pzgemm_(GEMM_VALUES); }

void F77_NAME(solve_evp_real, SOLVE_EVP_REAL)(
    int *na, int *nev, double *a, int *lda, double *ev, double *q, int *ldq,
    int *nblk, int *mpi_comm_rows, int *mpi_comm_cols)
{
    solve(0, *na, *nev, a, *lda, ev, q, *ldq,
                     *nblk, -1, MPI_Comm_f2c((MPI_Fint)*mpi_comm_rows),
                     MPI_Comm_f2c((MPI_Fint)*mpi_comm_cols), MPI_COMM_NULL);
}

void F77_NAME(solve_evp_complex, SOLVE_EVP_COMPLEX)(
    int *na, int *nev, void *a, int *lda, double *ev, void *q, int *ldq,
    int *nblk, int *mpi_comm_rows, int *mpi_comm_cols)
{
    solve(1, *na, *nev, a, *lda, ev, q, *ldq,
                     *nblk, -1, MPI_Comm_f2c((MPI_Fint)*mpi_comm_rows),
                     MPI_Comm_f2c((MPI_Fint)*mpi_comm_cols), MPI_COMM_NULL);
}

void F77_NAME(elpa_solve_evp_real_2stage_double_impl,
              ELPA_SOLVE_EVP_REAL_2STAGE_DOUBLE_IMPL)(
    int *na, int *nev, double *a, int *lda, double *ev, double *q, int *ldq,
    int *nblk, int *local_ncols, int *mpi_comm_rows, int *mpi_comm_cols,
    int *mpi_comm_parent)
{
    solve(0, *na, *nev, a, *lda, ev, q, *ldq,
                     *nblk, *local_ncols, MPI_Comm_f2c((MPI_Fint)*mpi_comm_rows),
                     MPI_Comm_f2c((MPI_Fint)*mpi_comm_cols),
                     MPI_Comm_f2c((MPI_Fint)*mpi_comm_parent));
}

void F77_NAME(elpa_solve_evp_complex_2stage_double_impl,
              ELPA_SOLVE_EVP_COMPLEX_2STAGE_DOUBLE_IMPL)(
    int *na, int *nev, void *a, int *lda, double *ev, void *q, int *ldq,
    int *nblk, int *local_ncols, int *mpi_comm_rows, int *mpi_comm_cols,
    int *mpi_comm_parent)
{
    solve(1, *na, *nev, a, *lda, ev, q, *ldq,
                     *nblk, *local_ncols, MPI_Comm_f2c((MPI_Fint)*mpi_comm_rows),
                     MPI_Comm_f2c((MPI_Fint)*mpi_comm_cols),
                     MPI_Comm_f2c((MPI_Fint)*mpi_comm_parent));
}
