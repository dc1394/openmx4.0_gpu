/* Included by Band_DFT_Col.c after BandCol_RefineFallback. No MPI
   collectives: the owners may be executing different numbers of solves. */
#ifndef OPENMX_BAND_BASIS_POLICY_H
#define OPENMX_BAND_BASIS_POLICY_H
typedef struct {
    int active, trace, action, shadow, policy;
    int pass, step, owner, kpoint, spin, n, generation, host;
    double previous_r2, upload, select;
    OpenMXScfBasisHistory *history;
} BandColBasisAttempt;

static BandColBasisAttempt BandCol_BasisBegin(BandColState *state, EigenRefineProblem *pb,
    OpenMXScfBasisHistory *history, int k, int spin, int pass, int host)
{
    BandColBasisAttempt t={0};
    const OpenMXAdaptiveScf *a=state->adaptive;
    if (!a || !(a->experiment.warm_policy || a->experiment.trace)) return t;
    t.active=1;
    t.trace=a->experiment.trace && a->step;
    const double start=t.trace ? MPI_Wtime() : 0;
    t.owner=state->basis_owner;
    t.kpoint=k;
    t.spin=spin;
    t.step=state->refine.scf_iter;
#ifdef OPENMX_TEST_SCF_OPERATOR
    state->test_kpoint=k;
    state->test_spin=spin;
    state->test_pass=pass;
#endif
    t.n=pb->n;
    t.pass=pass;
    t.host=host;
    t.previous_r2=a->prior_r2;
    t.generation=history->generation;
    t.policy=a->experiment.warm_policy;
    t.history=history;
    if (pass==1) {
        t.action=openmx_scf_basis_select(history,t.policy,pb->warm,t.owner,k,spin,pb->n,t.step,t.previous_r2);
        t.shadow=t.action==OPENMX_BASIS_SKIP && t.trace && a->experiment.warm_replay;
        pb->warm=t.action==OPENMX_BASIS_TEST || t.shadow;
    }
    else t.action=pb->warm ? OPENMX_BASIS_TEST : OPENMX_BASIS_COLD;
#if OPENMX_GPU_CUDA
    pb->trace_prepare=t.trace;
#endif
    if (t.trace) t.select=MPI_Wtime()-start;
    return t;
}

static int BandCol_BasisPrepare(BandColState *state, BandColBasisAttempt *t,
    EigenRefineState *ks, EigenRefineDevice *dev, EigenRefineProblem *pb,
    double *e0, EigenRefineReport *rep)
{
    const int tried=pb->warm;
    const double start=t->trace ? MPI_Wtime() : 0;
    const int initial=openmx_eigen_refine_prepare(ks,dev,pb,e0,rep);
    int rc=initial;
    double test=0,cold=0;
    double prior=0,transfer=0,submit=0,wait=0;
    if (t->trace) {
        if (tried) test=MPI_Wtime()-start;
        else cold=MPI_Wtime()-start;
#if OPENMX_GPU_CUDA
        prior=rep->prior_wait_s;
        transfer=rep->transfer_s;
        submit=rep->submit_s;
        wait=rep->product_wait_s;
#else
        prior=transfer=submit=wait=-1;
#endif
    }
    if (rc<0 || t->shadow) {
        /* A shadow probe uses the same transformed H, x and lam, before
           computing occupations. prepare() leaves those inputs intact and
           discards all product blocks on re-entry. Never publish a shadow
           result or let it count as a production rejection. */
        if (!t->shadow) BandCol_RefineFallback(state,1);
        pb->warm=0;
        ks->basis_valid=0;
        const double restart=t->trace ? MPI_Wtime() : 0;
        rc=openmx_eigen_refine_prepare(ks,dev,pb,e0,rep);
        if (t->trace) {
            cold=MPI_Wtime()-restart;
#if OPENMX_GPU_CUDA
            prior+=rep->prior_wait_s;
            transfer+=rep->transfer_s;
#endif
        }
    }
    if (t->active && t->pass==1)
        openmx_scf_basis_record(t->history,t->owner,t->kpoint,t->spin,t->n,t->step,t->action,
                                tried && initial<0);
    if (t->trace)
        printf("<basis_probe> step=%d owner=%d k=%d spin=%d n=%d pass=%d generation=%d host=%d path=%d "
               "policy=%d prior_r2=%.17g choice=%d shadow=%d tried=%d result=%d warm=%d ok=%d "
               "select_s=%.9g upload_s=%.9g test_s=%.9g cold_s=%.9g prior_s=%.9g transfer_s=%.9g "
               "submit_s=%.9g sync_s=%.9g\n",t->step,t->owner,t->kpoint,t->spin,t->n,t->pass,
               t->generation,t->host,state->refine.kdense ? 2 : state->refine.staged ? 1 : 0,
               t->policy,t->previous_r2,t->action,t->shadow,tried,initial,pb->warm,rc,
               t->select,t->upload,test,cold,prior,transfer,submit,wait);
    return rc;
}
#endif
