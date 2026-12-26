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
    if (!b || b->refine.pending || b->mgpu_host_dense)
        scf_checkpoint_fail("requires a completed single-device Band solve");
    scf_same(s,b->refine.kdense);
    scf_same(s,b->refine.staged);
    scf_same(s,b->kref_slots);
    scf_transfer(s,&b->chemical->chemical_potential,sizeof(double));
    scf_transfer(s,&b->refine_occ,sizeof(b->refine_occ));
    scf_transfer(s,&b->refine,sizeof(b->refine));
    /* A repeated eigendecomposition of the overlap can choose other
       phases or rotate a degenerate subspace. The saved X is expressed
       in the original orthogonal frame. Restore its map as well. */
    BandColGpuSolverCtx *ctx=&b->gpusolver_ctx;
    /* The overlap may be cached on the host even with concurrent owners.
       Device residency and the storage of the warm basis are independent. */
    const int staged=b->refine.staged || b->kref_slots;
    const int dim=staged ? b->kref_n :
        ctx->transformed_s_valid ? ctx->transformed_s_dim : ctx->h_transformed_s_dim;
    if (dim<0) scf_checkpoint_fail("invalid overlap dimension");
    const size_t n=dim;
    scf_same(s,n);
    scf_same(s,ctx->h_transformed_s_dim);
    scf_same(s,ctx->transformed_s_valid);
    if (ctx->h_transformed_s_dim>0) {
        if (!n || ctx->h_transformed_s_dim!=dim || ctx->h_transformed_s_count<n*n)
            scf_checkpoint_fail("invalid host overlap");
        scf_transfer(s,ctx->h_transformed_s,n*n*sizeof(dcomplex));
    }
    if (ctx->transformed_s_valid) {
        if (!n || ctx->transformed_s_dim!=dim) scf_checkpoint_fail("device overlap size");
        scf_device(s,ctx->d_S,n*n*sizeof(dcomplex));
    }
    /* A k-dense owner overwrites d_S for every k point. Each cached
       transform includes the overlap eigenvalues after the matrix. */
    scf_same(s,b->k_overlap_points);
    scf_same(s,b->k_overlap_bytes);
    for (int k=0;k<b->k_overlap_points;++k) {
        BandColKOverlap *entry=&b->k_overlap[k];
        scf_same(s,entry->matrix!=NULL);
        if (!entry->matrix) continue;
        double key[]={entry->k1,entry->k2,entry->k3};
        scf_transfer(s,key,sizeof key);
        if (key[0]!=entry->k1 || key[1]!=entry->k2 || key[2]!=entry->k3 ||
            b->k_overlap_n!=dim || b->k_overlap_bytes!=n*n*sizeof(dcomplex)+n*sizeof(double))
            scf_checkpoint_fail("changed k-point overlap layout");
        scf_transfer(s,entry->matrix,b->k_overlap_bytes);
    }
    if (staged) {
        for (int k=0;k<b->kref_slots;++k) {
            BandColKRefineSlot *slot=&b->kref[k];
            scf_same(s,slot->valid);
            if (!slot->valid) continue;
            if (b->refine.kdense && (k>=b->k_overlap_points || !b->k_overlap[k].matrix))
                scf_checkpoint_fail("uncached k-dense overlap");
            if (!n || (!b->refine.kdense && !ctx->h_transformed_s_dim && !ctx->transformed_s_valid))
                scf_checkpoint_fail("missing staged overlap");
            scf_transfer(s,slot->basis,n*n*sizeof(dcomplex));
            scf_transfer(s,slot->lam,n*sizeof(double));
        }
        scf_transfer(s,&b->kref_state.delta_cold,sizeof(double));
        scf_transfer(s,&b->kref_state.anorm,sizeof(double));
        if (b->refine.staged || b->refine.kdense) return;
    }
#ifdef OPENMX_TEST_SCF_WIDTH
    if (!n && !b->refine_state.basis_valid && !b->refine.solved) return;
#endif
    if (!n) scf_checkpoint_fail("missing overlap transform");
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
