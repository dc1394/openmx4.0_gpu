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
