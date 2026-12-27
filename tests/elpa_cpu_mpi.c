#include <complex.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#ifdef OPENMX_TEST_ELPA_WORKERS
#include <stdatomic.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <elpa/elpa.h>
#include "openmx_elpa_cpu.h"

extern void dsyev_(char *, char *, int *, double *, int *, double *, double *, int *, int *);
extern void zheev_(char *, char *, int *, double complex *, int *, double *, double complex *, int *, double *, int *);

static int world_rank, checked;
#ifdef OPENMX_TEST_ELPA_WORKERS
static _Atomic int observed_elpa_threads;
extern int __real_omp_get_thread_num(void);
int __wrap_omp_get_thread_num(void)
{
    const int threads=__real_omp_get_thread_num()+1;
    int old=atomic_load(&observed_elpa_threads);
    while(old<threads && !atomic_compare_exchange_weak(&observed_elpa_threads,&old,threads)) {}
    return threads-1;
}
#endif
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"rank %d line %d: %s\n",world_rank,__LINE__,#x); MPI_Abort(MPI_COMM_WORLD,1); } } while (0)

static int local_count(int n, int block, int coord, int procs)
{
    int count=0;
    for (int i=0;i<n;i++) count+=(i/block)%procs==coord;
    return count;
}

static int global_index(int local, int block, int coord, int procs)
{
    return (local/block*procs+coord)*block+local%block;
}

/* > 0: only states of the same block of this many are coupled */
static int coupled;

static double complex entry(int i, int j, int is_complex)
{
    if(coupled && i/coupled!=j/coupled) return 0.0;
    double real=cos((double)(i+j+2))*.03+sin((double)((i+1)*(j+1)))*.02;
    if(i==j) real+=2.0+.3*i;
    return real + (is_complex ? I*.025*sin((double)(i-j)) : 0.0);
}

static void run_case(MPI_Comm parent, int np_rows, int np_cols,
                     int solver, int is_complex, int n, int nev, int block)
{
    MPI_Comm row_comm,col_comm;
    int parent_rank,parent_size;
    MPI_Comm_rank(parent,&parent_rank); MPI_Comm_size(parent,&parent_size);
    CHECK(parent_size==np_rows*np_cols);
    int prow=parent_rank%np_rows,pcol=parent_rank/np_rows;
    MPI_Comm_split(parent,pcol,prow,&row_comm);
    MPI_Comm_split(parent,prow,pcol,&col_comm);
    int fr=MPI_Comm_c2f(row_comm),fc=MPI_Comm_c2f(col_comm),fp=MPI_Comm_c2f(parent);
    int rows=local_count(n,block,prow,np_rows),cols=local_count(n,block,pcol,np_cols);
    /* Different ranks may independently need repacking. All must still
       participate in the same allocation and ELPA collectives. */
    int lda=rows+2,ldq=(n==11 || (n==23 && pcol%2==0))?lda:rows+5;
    double *ev=calloc(n,sizeof(*ev)),*reference=calloc(n,sizeof(*reference));
    double complex *full=calloc((size_t)n*n,sizeof(*full));
    double complex *vectors=calloc((size_t)n*n,sizeof(*vectors));
    CHECK(ev && reference && full && vectors);
    for(int j=0;j<n;j++)for(int i=0;i<n;i++)full[(size_t)j*n+i]=entry(i,j,is_complex);
    char job='N',uplo='U'; int info,lwork=8*n*n+100;
    if(is_complex) {
        double complex *work=calloc(lwork,sizeof(*work));
        double *rwork=calloc(3*n+1,sizeof(*rwork)); CHECK(work && rwork);
        zheev_(&job,&uplo,&n,full,&n,reference,work,&lwork,rwork,&info);
        free(work);free(rwork);
        /* ZHEEV overwrites its input. Rebuild it once for all residuals. */
        for(int j=0;j<n;j++)for(int i=0;i<n;i++)full[(size_t)j*n+i]=entry(i,j,1);
    } else {
        double *real=calloc((size_t)n*n,sizeof(*real)),*work=calloc(lwork,sizeof(*work)); CHECK(real && work);
        for(int i=0;i<n*n;i++)real[i]=creal(full[i]);
        dsyev_(&job,&uplo,&n,real,&n,reference,work,&lwork,&info);
        free(real);free(work);
    }
    CHECK(info==0);
    const double sentinel=-987654.25;
    if(is_complex) {
        double complex *a=malloc((size_t)lda*(cols?cols:1)*sizeof(*a));
        double complex *q=malloc((size_t)ldq*(cols?cols:1)*sizeof(*q)); CHECK(a && q);
        for(int k=0;k<lda*(cols?cols:1);k++)a[k]=sentinel;
        for(int k=0;k<ldq*(cols?cols:1);k++)q[k]=sentinel;
        for(int j=0;j<cols;j++)for(int i=0;i<rows;i++)a[(size_t)j*lda+i]=entry(global_index(i,block,prow,np_rows),global_index(j,block,pcol,np_cols),1);
        if(solver==1) solve_evp_complex_(&n,&nev,a,&lda,ev,q,&ldq,&block,&fr,&fc);
        else elpa_solve_evp_complex_2stage_double_impl_(&n,&nev,a,&lda,ev,q,&ldq,&block,&cols,&fr,&fc,&fp);
        for(int j=0;j<cols;j++) {
            for(int i=rows;i<ldq;i++)CHECK(q[(size_t)j*ldq+i]==sentinel);
            for(int i=rows;i<lda;i++)CHECK(a[(size_t)j*lda+i]==sentinel);
            int gj=global_index(j,block,pcol,np_cols);
            if(gj<nev)for(int i=0;i<rows;i++)vectors[(size_t)gj*n+global_index(i,block,prow,np_rows)]=q[(size_t)j*ldq+i];
        }
        free(a);free(q);
    } else {
        double *a=malloc((size_t)lda*(cols?cols:1)*sizeof(*a));
        double *q=malloc((size_t)ldq*(cols?cols:1)*sizeof(*q)); CHECK(a && q);
        for(int k=0;k<lda*(cols?cols:1);k++)a[k]=sentinel;
        for(int k=0;k<ldq*(cols?cols:1);k++)q[k]=sentinel;
        for(int j=0;j<cols;j++)for(int i=0;i<rows;i++)a[(size_t)j*lda+i]=creal(entry(global_index(i,block,prow,np_rows),global_index(j,block,pcol,np_cols),0));
        if(solver==1) solve_evp_real_(&n,&nev,a,&lda,ev,q,&ldq,&block,&fr,&fc);
        else elpa_solve_evp_real_2stage_double_impl_(&n,&nev,a,&lda,ev,q,&ldq,&block,&cols,&fr,&fc,&fp);
        for(int j=0;j<cols;j++) {
            for(int i=rows;i<ldq;i++)CHECK(q[(size_t)j*ldq+i]==sentinel);
            for(int i=rows;i<lda;i++)CHECK(a[(size_t)j*lda+i]==sentinel);
            int gj=global_index(j,block,pcol,np_cols);
            if(gj<nev)for(int i=0;i<rows;i++)vectors[(size_t)gj*n+global_index(i,block,prow,np_rows)]=q[(size_t)j*ldq+i];
        }
        free(a);free(q);
    }
    MPI_Allreduce(MPI_IN_PLACE,vectors,n*n,MPI_C_DOUBLE_COMPLEX,MPI_SUM,parent);
    double eigen_error=0,residual=0,orthogonality=0;
    for(int k=0;k<nev;k++) {
        CHECK(isfinite(ev[k]));
        for(int i=0;i<n;i++)CHECK(isfinite(creal(vectors[(size_t)k*n+i])) && isfinite(cimag(vectors[(size_t)k*n+i])));
        eigen_error=fmax(eigen_error,fabs(ev[k]-reference[k]));
        for(int i=0;i<n;i++) {
            double complex r=-ev[k]*vectors[(size_t)k*n+i];
            for(int j=0;j<n;j++)r+=full[(size_t)j*n+i]*vectors[(size_t)k*n+j];
            residual=fmax(residual,cabs(r));
        }
        for(int j=0;j<nev;j++) {
            double complex dot=k==j?-1.0:0.0;
            for(int i=0;i<n;i++)dot+=conj(vectors[(size_t)k*n+i])*vectors[(size_t)j*n+i];
            orthogonality=fmax(orthogonality,cabs(dot));
        }
    }
    if(parent_rank==0)printf("CPU ELPA%d %s grid=%dx%d n=%d nev=%d: eigen=%.3g residual=%.3g orthogonality=%.3g\n",solver,is_complex?"complex":"real",np_rows,np_cols,n,nev,eigen_error,residual,orthogonality);
    CHECK(isfinite(eigen_error) && eigen_error<2e-11);
    CHECK(isfinite(residual) && residual<2e-11);
    CHECK(isfinite(orthogonality) && orthogonality<2e-11);
    free(ev);free(reference);free(full);free(vectors);
    MPI_Comm_free(&row_comm);MPI_Comm_free(&col_comm);
    ++checked;
}

int main(int argc,char **argv)
{
    int world_size,provided;
    CHECK(MPI_Init_thread(&argc,&argv,MPI_THREAD_SERIALIZED,&provided)==MPI_SUCCESS);
    CHECK(provided>=MPI_THREAD_SERIALIZED);
    MPI_Comm_rank(MPI_COMM_WORLD,&world_rank); MPI_Comm_size(MPI_COMM_WORLD,&world_size);
    CHECK(world_size==6 || world_size==8);
    /* A serial ELPA archive can pass all eigenpair checks with OMP_NUM_THREADS
       set. Reject that build explicitly when a threaded run was requested. */
    int error, configured_threads;
    const int threads=omp_get_max_threads();
    CHECK(elpa_init(ELPA_API_VERSION)==ELPA_OK);
    elpa_t probe=elpa_allocate(&error);
    CHECK(error==ELPA_OK && probe);
    elpa_set_integer(probe,"omp_threads",threads,&error);CHECK(error==ELPA_OK);
    elpa_get_integer(probe,"omp_threads",&configured_threads,&error);
    CHECK(error==ELPA_OK && configured_threads==threads);
    elpa_deallocate(probe,&error);CHECK(error==ELPA_OK);
    if(world_rank==0)printf("ELPA accepts %d OpenMP threads per rank\n",threads);
    const int wide=world_size/2;
    for(int solver=1;solver<=2;solver++)for(int z=0;z<=1;z++) {
        run_case(MPI_COMM_WORLD,2,wide,solver,z,23,13,3);
        run_case(MPI_COMM_WORLD,wide,2,solver,z,11,11,2);
        run_case(MPI_COMM_WORLD,wide,2,solver,z,3,2,2);
        run_case(MPI_COMM_WORLD,2,wide,solver,z,3,2,2);
        /* Enough rows for both OpenMP workers and the SIMD backtransform. */
        run_case(MPI_COMM_WORLD,2,wide,solver,z,257,31,16);
        /* Blocks without coupling have zero Householder vectors, for which
           ELPA's one-stage back-transformation used a vector of an earlier
           group: wrong eigenvectors. */
        coupled=100;
        run_case(MPI_COMM_WORLD,2,wide,solver,z,300,300,16);
        coupled=0;
        /* ELPA must not leave a message behind on the caller's communicator:
           a later solve could receive it instead of its own. */
        int leftover;
        MPI_Status status;
        MPI_Barrier(MPI_COMM_WORLD);
        CHECK(MPI_Iprobe(MPI_ANY_SOURCE,MPI_ANY_TAG,MPI_COMM_WORLD,&leftover,&status)==MPI_SUCCESS);
        if(leftover)fprintf(stderr,"ELPA%d %s: unexpected message from rank %d to %d, tag %d\n",
                            solver,z?"complex":"real",status.MPI_SOURCE,world_rank,status.MPI_TAG);
        CHECK(!leftover);
        MPI_Barrier(MPI_COMM_WORLD);
    }
    /* A one-process grid keeps the Householder vectors of ELPA's band step in
       a local array. The OpenMP path wrote one column too many when n is a
       multiple of the bandwidth plus one: 33 (complex), 65, 129, 257, ... with
       OpenMX's block sizes. The matrix is dense, so misplaced vectors show. */
    const int before_single=checked;
    if(world_rank==0)for(int solver=1;solver<=2;solver++)for(int z=0;z<=1;z++) {
        static const int sizes[]={32,33,34,65,97,129,257,385};
        for(size_t i=0;i<sizeof(sizes)/sizeof(*sizes);i++) {
            int block=128;
            while(block>sizes[i])block/=2;
            run_case(MPI_COMM_SELF,1,1,solver,z,sizes[i],sizes[i],block);
        }
        coupled=40;
        run_case(MPI_COMM_SELF,1,1,solver,z,300,300,128);
        coupled=0;
    }
    const int single=checked-before_single;
    /* Equal-sized, interleaved groups use different spectra and row/column
       orientations. Accidental MPI_COMM_WORLD collectives then cannot pass. */
    MPI_Comm group;
    int color=world_rank%2;
    MPI_Comm_split(MPI_COMM_WORLD,color,world_rank,&group);
    for(int solver=1;solver<=2;solver++)for(int z=0;z<=1;z++)
        run_case(group,color?wide:1,color?1:wide,solver,z,17+2*color,7+color,2);
    MPI_Comm_free(&group);
    if(world_rank==0)printf("PASS: %d CPU ELPA ABI cases per rank, %d single-process cases\n",checked-single,single);
#ifdef OPENMX_TEST_ELPA_WORKERS
    int observed=atomic_load(&observed_elpa_threads),minimum;
    MPI_Allreduce(&observed,&minimum,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
    if(omp_get_max_threads()>1)CHECK(minimum==omp_get_max_threads());
    if(world_rank==0)printf("PASS: ELPA workers observed on every rank: %d threads\n",minimum);
#endif
    MPI_Finalize();return 0;
}
