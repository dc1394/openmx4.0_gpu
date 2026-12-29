/* Diagnostic build only, one nonmagnetic k point per rank. Capture the
   transformed operator and its actual basis map before diagonalization.
   A collective retry replaces the trial files in the retry directory. */
#include <stdlib.h>
#include <stdio.h>

static void scf_test_copy(FILE *out, const void *ptr, size_t bytes)
{
    void *host=malloc(bytes);
    if (!host || !ptr || cudaMemcpy(host,ptr,bytes,cudaMemcpyDeviceToHost)!=cudaSuccess ||
        fwrite(host,1,bytes,out)!=bytes) abort();
    free(host);
}

/* V13 diagnostic. Keep A and the actual overlap map Z from the same solve
   as the returned eigenvectors. This also handles k-dense and two-pass
   callers without changing their prior basis or replacing any operator.
   Each process can write only its own records in the trial directory. */
static FILE *scf_test_begin_refinement(BandColState *state, const EigenRefineProblem *p,
                                        const double *occupations)
{
    if (!getenv("SCF_TEST_V13_BASIS") || !state->adaptive ||
        !state->adaptive->experiment.trace || state->test_kpoint!=0 || state->test_spin!=0) return NULL;
    const int step=state->refine.scf_iter;
    if (step!=5 && step!=6 && step!=12 && step!=17) return NULL;
    if (p->n<=0 || p->maxn<1 || p->maxn>p->n || !p->cplx || !occupations ||
        !state->gpusolver_ctx.d_S || cudaDeviceSynchronize()!=cudaSuccess) abort();
    char path[128];
    snprintf(path,sizeof path,"refined-%d-%d-%d.bin",state->basis_owner,step,state->test_pass);
    FILE *f=fopen(path,"wbx");
    const double header[]={13,p->n,p->maxn,state->adaptive->beta,state->refine_occ.mu,
                            state->basis_owner,step,state->test_kpoint,state->test_spin,
                            state->test_pass,p->warm};
    if (!f || fwrite(header,sizeof header,1,f)!=1 ||
        fwrite(occupations,sizeof(double),p->n,f)!=(size_t)p->n) abort();
    size_t bytes=sizeof(dcomplex)*(size_t)p->n*p->n;
    scf_test_copy(f,p->a,bytes);
    scf_test_copy(f,state->gpusolver_ctx.d_S,bytes);
    return f;
}

static void scf_test_end_refinement(FILE *f, const EigenRefineProblem *p,
                                    const EigenRefineReport *report, int ok)
{
    const double status[]={ok,report->columns,report->products,report->corrections};
    if (fwrite(status,sizeof status,1,f)!=1) abort();
    if (ok==1) {
        if (cudaDeviceSynchronize()!=cudaSuccess) abort();
        scf_test_copy(f,p->w,sizeof(double)*(size_t)p->maxn);
        scf_test_copy(f,p->a,sizeof(dcomplex)*(size_t)p->n*p->maxn);
    }
    if (fclose(f)) abort();
}

/* Diagonalizing the same overlap can change signs, phases and rotations
   within degenerate subspaces. Match the actual orthogonalizing map from
   the first step. Reject a different spectrum or multiple k points. */
static void scf_test_basis(void *device, int n, const double *values)
{
    if (!getenv("SCF_TEST_OPERATOR")) return;
    const char *rank=getenv("OMPI_COMM_WORLD_RANK");
    if (!rank || n<=0) abort();
    const int read=getenv("SCF_TEST_REPLAY")!=NULL;
    const size_t bytes=(size_t)n*n*sizeof(dcomplex);
    char path[96];
    snprintf(path,sizeof(path),"%sbasis-%d.bin",read ? "../trial/" : "",atoi(rank));
    FILE *f=fopen(path,read ? "rb" : "wbx");
    if (!f || cudaDeviceSynchronize()!=cudaSuccess) abort();
    if (!read) {
        if (fwrite(values,sizeof(double),n,f)!=(size_t)n) abort();
        scf_test_copy(f,device,bytes);
    } else {
        double *data=malloc(bytes);
        if (!data || fread(data,sizeof(double),n,f)!=(size_t)n) abort();
        for (int i=0;i<n;++i)
            if (!(fabs(data[i]-values[i])<=1.e-11*(1.+fabs(values[i])))) abort();
        if (fread(data,1,bytes,f)!=bytes || fgetc(f)!=EOF ||
            cudaMemcpy(device,data,bytes,cudaMemcpyHostToDevice)!=cudaSuccess) abort();
        free(data);
    }
    if (fclose(f)) abort();
}

static void scf_test_operator(BandColState *state, int n, int m, const double *levels)
{
    const char *target=getenv("SCF_TEST_SOLVE");
    if (!target || !getenv("SCF_TEST_OPERATOR") || !state->adaptive) return;
    const int offset=state->adaptive->step-atoi(target);
    if (offset<0 || offset>1 || (offset && levels)) return;
    const char *rank=getenv("OMPI_COMM_WORLD_RANK");
    if (!rank || state->refine.kdense || state->refine.staged || n<=0 || m<1 || m>n) abort();
    char path[96];
    snprintf(path,sizeof(path),"%s-%d.bin",levels ? "X" : offset ? "next" : "A",atoi(rank));
    FILE *out=fopen(path,"wb");
    const double header[]={n,m,state->adaptive->beta};
    if (!out || fwrite(header,sizeof(header),1,out)!=1 || cudaDeviceSynchronize()!=cudaSuccess) abort();
    if (levels && fwrite(levels,sizeof(double),m,out)!=(size_t)m) abort();
    scf_test_copy(out,state->gpusolver_ctx.d_H,sizeof(dcomplex)*(size_t)n*(levels ? m : n));
    if (!levels) scf_test_copy(out,state->gpusolver_ctx.d_S,sizeof(dcomplex)*(size_t)n*n);
    if (fclose(out)) abort();
}
