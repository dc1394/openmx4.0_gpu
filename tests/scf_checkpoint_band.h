#include "scf_checkpoint_io.h"
static void scf_device(ScfSnapshot *s, void *p, size_t bytes)
{
    void *buf=malloc(bytes);
    if (!buf || !p) scf_checkpoint_fail("missing device basis");
    if (!s->read && OpenMXGpuMemcpy(buf,p,bytes,OPENMX_GPU_COPY_DEVICE_TO_HOST)!=OPENMX_GPU_SUCCESS)
        scf_checkpoint_fail("device read");
    scf_transfer(s,buf,bytes);
    if (s->read && OpenMXGpuMemcpy(p,buf,bytes,OPENMX_GPU_COPY_HOST_TO_DEVICE)!=OPENMX_GPU_SUCCESS)
        scf_checkpoint_fail("device write");
    free(buf);
}
void scf_checkpoint_band(ScfSnapshot *s, OpenMXBandColState *b)
{
    if (!b || b->refine.pending || b->refine.kdense || b->refine.staged || b->kref_slots)
        scf_checkpoint_fail("requires the one-k-point-per-rank Band solver");
    scf_transfer(s,&b->chemical->chemical_potential,sizeof(double));
    scf_transfer(s,&b->refine_occ,sizeof(b->refine_occ));
    scf_transfer(s,&b->refine,sizeof(b->refine));
    /* A repeated eigendecomposition of the overlap can choose other
       phases or rotate a degenerate subspace. The saved X is expressed
       in the original orthogonal frame. Restore its map as well. */
    BandColGpuSolverCtx *ctx=&b->gpusolver_ctx;
    if (!ctx->transformed_s_valid || ctx->transformed_s_dim<=0)
        scf_checkpoint_fail("the checkpoint requires a resident overlap transform");
    const size_t n=ctx->transformed_s_dim;
    scf_same(s,n);
    scf_device(s,ctx->d_S,n*n*sizeof(dcomplex));
    EigenRefineState *x=&b->refine_state;
    scf_same(s,x->basis_valid);
    if (!x->basis_valid) return;
    if (n!=x->basis_n || n!=b->refine_x_n || !x->cplx || n>x->capacity)
        scf_checkpoint_fail("invalid warm basis");
    scf_transfer(s,&x->delta_cold,sizeof(double));
    scf_transfer(s,&x->anorm,sizeof(double));
    scf_device(s,b->refine_x,n*n*sizeof(dcomplex));
    scf_device(s,x->lam,n*sizeof(double));
}
