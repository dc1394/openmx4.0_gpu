/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

/* ---- the batch workspace of the on-the-fly density ------------------------
   A rank takes the smaller of OPENMX_SETDEN_ONTHEFLY_MB (default 128 MiB) and
   its share of free device memory, less a 512 MiB reserve.  A large atom
   no longer has to fit its whole orbital sphere: compact overlap chunks
   bound both orbital tiles, even with an explicit workspace cap.  Keep
   the preparation's budget for the coming quadrature so ranks allocating
   later do not divide the remaining memory a second time. */

#define SETH_OTF_DEN_RESERVE_BYTES (512ULL * 1024ULL * 1024ULL)
#define SETH_OTF_DEN_RUNTIME_SLACK (64ULL * 1024ULL * 1024ULL)
#define SETH_OTF_DEN_ALIGNMENT_SLACK ((size_t)(16 * 512))
/* a grown workspace that the share limits is rounded down to this, so the
   drift of the free memory between steps keeps the cached batch plan */
#define SETH_OTF_DEN_GROW_QUANTUM (64ULL * 1024ULL * 1024ULL)


/* OPENMX_SETDEN_ONTHEFLY_MB: the bound of the density's batch workspace
   (default 128 MiB, at least 32); *explicit_limit when it was given */
static size_t SETH_OTF_DensityLimitBytes(int *explicit_limit)
{
    const unsigned long long mib = openmx_env_ulong_at(OPENMX_ENV_SETDEN_ONTHEFLY_MB, 0);

    *explicit_limit = (mib >= 32);
    return openmx_env_mib_bytes_at(OPENMX_ENV_SETDEN_ONTHEFLY_MB, mib >= 32 ? mib : 128);
}

/* the device storage beside the batches: the density matrix in the form
   the kernel reads (FP64, float, or hi and lo floats) and the output */
static size_t SETH_OTF_DensityFixedBytes(int spin_count, size_t dm_count, size_t output_count)
{
    const int mode = Grid_Precision_Kernel();
    const size_t dm_bytes = (mode == 0) ? sizeof(double) * dm_count : 0;
    const size_t dmf_bytes = (mode == 1) ? sizeof(float) * dm_count : (mode == 2) ? 2 * sizeof(float) * dm_count : 0;
    const size_t den_bytes = sizeof(double) * (size_t)spin_count * output_count;

    return dm_bytes + dmf_bytes + den_bytes + 3 * 512;
}

/* The bound's workspace: the rank's share of physical free memory less
   the reserve and fixed storage, capped by the configured limit. */
static size_t SETH_OTF_DensityBoundWorkspace(size_t limit, size_t fixed_bytes, int otf_ranks, size_t free_bytes)
{
    const size_t fair_bytes = (SETH_OTF_DEN_RESERVE_BYTES < free_bytes)
                              ? (free_bytes - SETH_OTF_DEN_RESERVE_BYTES) / (size_t)(otf_ranks > 0 ? otf_ranks : 1) : 0;
    size_t workspace_bytes = SETH_OTF_DEN_RUNTIME_SLACK < fair_bytes ? fair_bytes - SETH_OTF_DEN_RUNTIME_SLACK : 0;
    workspace_bytes = fixed_bytes < workspace_bytes ? workspace_bytes - fixed_bytes : 0;
    if (limit < workspace_bytes) workspace_bytes = limit;
    /* A preferred floor cannot exceed the physical free-memory share. */
    return workspace_bytes;
}

/* Preferred full-tile workspace, and the minimum workspace required by any
   pair (one compact overlap point suffices).  Preserve beneficial growth
   for large atoms when memory permits, without requiring it for admission. */
static void SETH_OTF_DensityPairBytes(int spin_count, int myid, size_t *largest, size_t *all, size_t *minimum)
{
    *largest = 0;
    *all = 0;
    *minimum = 0;
    for (int Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        for (int h_AN = 0; h_AN <= FNAN[M2G[Mc_AN]]; h_AN++) {
            SetHOTFPairCost opening, cost;

            SETH_OTF_PairCost(1, spin_count, Mc_AN, h_AN, 1, myid, &opening);
            SETH_OTF_CompactCost(1, spin_count, Mc_AN, h_AN, NumOLG[Mc_AN][h_AN] > 0 ? 1 : 0, myid, &cost);
            if (opening.bytes < cost.bytes) cost.bytes = opening.bytes;
            if (*minimum < cost.bytes) *minimum = cost.bytes;
            if (*largest < opening.bytes) *largest = opening.bytes;
            if (h_AN == 0) {
                *all += opening.bytes;
            }
            else {
                SETH_OTF_PairCost(1, spin_count, Mc_AN, h_AN, 0, myid, &cost);
                *all += cost.bytes;
            }
        }
    }
}

/* Plan one density call before ranks allocate their workspaces.  Return
   the rank's bytes with grow=0 if the preferred pair fits, or an explicit
   cap permits compact chunks.  Otherwise grow=1 requests optional growth
   once other ranks' needs are known.  grow=-1 means even a compact point
   cannot fit, or the physical memory query failed.  need_bytes is that
   minimum feasible chunk, avail_bytes the current payload. */
size_t Set_Hamiltonian_OnTheFly_DensityBudget(OpenMXHamiltonianGpuState *hamiltonian_state, int spin_count, size_t dm_count, size_t output_count, int otf_ranks,
                                              int *grow, size_t *need_bytes, size_t *avail_bytes, int myid)
{
    SetHOTFDensityPlan *p = &hamiltonian_state->density_plan;
    size_t limit, free_now = 0, total_now = 0;

    memset(p, 0, sizeof(*p));
    *grow = -1;
    *avail_bytes = 0;
    limit = SETH_OTF_DensityLimitBytes(&p->explicit_limit);
    p->fixed = SETH_OTF_DensityFixedBytes(spin_count, dm_count, output_count);
    SETH_OTF_DensityPairBytes(spin_count, myid, &p->largest, &p->all, &p->minimum);
    *need_bytes = p->minimum;
    if (OpenMX_GpuMemGetInfo(&free_now, &total_now) != cudaSuccess) return 0;
    p->free_bytes = free_now;
    p->default_workspace = SETH_OTF_DensityBoundWorkspace(limit, p->fixed, otf_ranks, free_now);
    p->matomnum = Matomnum;
    p->spin_count = spin_count;
    p->valid = 1;
    *avail_bytes = SETH_OTF_DEN_ALIGNMENT_SLACK < p->default_workspace ?
                   p->default_workspace - SETH_OTF_DEN_ALIGNMENT_SLACK : 0;
    if (p->minimum > *avail_bytes) return 0;
    if (p->largest <= *avail_bytes || p->explicit_limit) {
        *grow = 0;
        return p->default_workspace + p->fixed + SETH_OTF_DEN_RUNTIME_SLACK;
    }
    *grow = 1;
    return 0;
}

/* The planned on-the-fly density call of this rank for the stage vote of
   Set_Density_Grid. need = what the call takes on a device with room to
   spare: the fixed buffers, the runtime slack and one workspace of the
   configured bound (of the largest pair's full tiles when they exceed a
   default bound; never more than one batch of every pair). The bound is a
   batch size, not a shortage. budget = the rank's share of free memory less
   the reserve, the figure the bound and the growth divide among the node's
   otf_ranks. Returns 0 without a valid plan (the memory query failed). */
int Set_Hamiltonian_OnTheFly_DensityStage(OpenMXHamiltonianGpuState *hamiltonian_state, int otf_ranks, size_t *need_bytes, size_t *budget_bytes)
{
    const SetHOTFDensityPlan *p = &hamiltonian_state->density_plan;
    const size_t slack = SETH_OTF_DEN_ALIGNMENT_SLACK;
    int explicit_limit = 0;
    size_t workspace = SETH_OTF_DensityLimitBytes(&explicit_limit);

    *need_bytes = 0;
    *budget_bytes = 0;
    if (!p->valid) return 0;
    if (!p->explicit_limit && workspace - slack < p->largest)
        workspace = p->largest < SIZE_MAX - slack ? p->largest + slack : SIZE_MAX;
    if (p->all < SIZE_MAX - slack && p->all + slack < workspace) workspace = p->all + slack;
    *need_bytes = (SIZE_MAX - workspace < p->fixed + SETH_OTF_DEN_RUNTIME_SLACK) ? SIZE_MAX
                  : p->fixed + workspace + SETH_OTF_DEN_RUNTIME_SLACK;
    *budget_bytes = SETH_OTF_DEN_RESERVE_BYTES < p->free_bytes ?
                    (p->free_bytes - SETH_OTF_DEN_RESERVE_BYTES) / (size_t)(otf_ranks > 0 ? otf_ranks : 1) : 0;
    return 1;
}

/* Share the remaining physical memory among ranks requesting growth.
   Prefer a whole batch, then whole pairs; otherwise retain bounded compact
   chunks.  Return 1 whenever at least one compact point fits. */
int Set_Hamiltonian_OnTheFly_DensityGrow(OpenMXHamiltonianGpuState *hamiltonian_state, size_t others_bytes, int grow_ranks, size_t *avail_bytes)
{
    SetHOTFDensityPlan *p = &hamiltonian_state->density_plan;
    const size_t slack = SETH_OTF_DEN_ALIGNMENT_SLACK;
    size_t left, share, room, grown;

    *avail_bytes = 0;
    if (!p->valid || grow_ranks <= 0) return 0;
    left = SETH_OTF_DEN_RESERVE_BYTES < p->free_bytes ? p->free_bytes - SETH_OTF_DEN_RESERVE_BYTES : 0;
    left = others_bytes < left ? left - others_bytes : 0;
    share = left / (size_t)grow_ranks;
    room = SETH_OTF_DEN_RUNTIME_SLACK < share ? share - SETH_OTF_DEN_RUNTIME_SLACK : 0;
    room = p->fixed < room ? room - p->fixed : 0;
    if (p->all <= room && slack <= room - p->all) {
        /* One full batch: retain the fast path when spare memory allows it. */
        grown = p->all + slack;
    }
    else if (p->largest <= room && slack <= room - p->largest) {
        grown = room - room % SETH_OTF_DEN_GROW_QUANTUM;
        if (grown < p->largest + slack) grown = p->largest + slack;
    }
    else {
        /* All large-atom ranks may need compact chunks simultaneously.
           Keep their bounded workspaces rather than making all decline. */
        grown = p->default_workspace < room ? p->default_workspace : room;
        if (grown <= slack || grown - slack < p->minimum) grown = 0;
    }
    p->grown = grown;
    *avail_bytes = grown ? grown - slack : (slack < room ? room - slack : 0);
    return grown != 0;
}

/* rho(r) += sum_ij DM_ij phi_i(r) phi_j(r) over the pairs of a batch, into
   tmpden[spin * output_count + out_base + Nc] (atomic: the pairs of one
   atom share its points) */
static void Set_Hamiltonian_OTF_DensityPart(int pair_count, int spin_count, int max_no, int max_nolg, const int *d_NO0, const int *d_NO1,
                                              const int *d_NOLG, const size_t *d_h_off, const size_t *d_nolg_off,
                                              const size_t *d_orbs0_off, const size_t *d_orbs1_off,
                                              const size_t *d_out_base, const int *d_Nc, const float *d_orbs0,
                                              const float *d_orbs1, const double *d_dm, const float *d_dmf,
                                              const float *d_dml, double *d_tmpden, size_t output_count, int mode,
                                              int compact_orbs0, size_t output_first, size_t output_last, int myid)
{
    /* A compact batch has one pair but may contain millions of points.
       Distribute those points across gangs instead of serializing every
       vector-sized row on one gang.  Full batches retain their pair gangs. */
    const int points_per_gang = 256;
    const int gang_count = compact_orbs0 ?
        (max_nolg > 0 ? 1 + (max_nolg - 1) / points_per_gang : 0) : pair_count;
    int gang;

    if (mode == 0 || mode == 2) {
        /* CUDA quadrature uses a shared density matrix and register-resident
           orbitals in native FP64 as well as DF.  A return of 1 leaves the
           output untouched and selects the OpenACC fallback below. */
        const int status = mode == 0 ?
            Set_Hamiltonian_Cuda_Density_FP64_Range(pair_count, spin_count, max_no, max_nolg, d_NO0, d_NO1, d_NOLG,
                d_h_off, d_nolg_off, d_orbs0_off, d_orbs1_off, d_out_base, d_Nc,
                d_orbs0, d_orbs1, d_dm, d_tmpden, output_count, compact_orbs0, output_first, output_last) :
            Set_Hamiltonian_Cuda_Density_Range(pair_count, spin_count, max_no, max_nolg, d_NO0, d_NO1, d_NOLG,
                d_h_off, d_nolg_off, d_orbs0_off, d_orbs1_off, d_out_base, d_Nc,
                d_orbs0, d_orbs1, d_dmf, d_dml, d_tmpden, output_count, compact_orbs0, output_first, output_last);
        if (status == 0) return;
        if (status < 0) {
            Set_Hamiltonian_abort("on-the-fly density", "unrecoverable CUDA failure in the density kernel", myid);
        }
    }
    if (mode == 2) {
        /* double-float: the density matrix as hi (d_dmf) + lo (d_dml) floats,
           every product exact through an FMA, the hi products of a row
           summed with Neumaier's compensation and the lo products plainly
           (they are 2^-24 smaller), the rows accumulated over i as a
           float pair (hi + lo, TwoSum); the only FP64 operation per point
           and spin is the atomic add of the pair (a GeForce runs FP64 at
           1/64 of the FP32 rate: the former FP64 row accumulation cost as
           much as the FP32 products) */
#pragma acc parallel loop gang deviceptr(d_NO0, d_NO1, d_NOLG, d_h_off, d_nolg_off, d_orbs0_off, d_orbs1_off, \
                                        d_out_base, d_Nc, d_orbs0, d_orbs1, d_dmf, d_dml, d_tmpden)
        for (gang = 0; gang < gang_count; gang++) {
            const int p = compact_orbs0 ? 0 : gang;
            const int NO0 = d_NO0[p], NO1 = d_NO1[p], nolg = d_NOLG[p];
            const int first_k = compact_orbs0 ? gang * points_per_gang : 0;
            const int last_k = compact_orbs0 && points_per_gang < nolg - first_k ?
                               first_k + points_per_gang : nolg;
            const size_t mat = (size_t)NO0 * (size_t)NO1;
            const size_t hoff = d_h_off[p], noff = d_nolg_off[p], o0 = d_orbs0_off[p], o1 = d_orbs1_off[p];
            const size_t obase = d_out_base[p];
            int k;
#pragma acc loop vector
            for (k = first_k; k < last_k; k++) {
                const int Nc = d_Nc[noff + (size_t)k];
                const size_t output = obase + (size_t)Nc;
                if (output < output_first || output >= output_last) continue;
                const float *phi1 = d_orbs1 + o1 + (size_t)k * (size_t)NO1;
                const float *phi0 = d_orbs0 + o0 + (size_t)(compact_orbs0 ? k : Nc) * (size_t)NO0;
                float e0h = 0.0f, e0l = 0.0f, e1h = 0.0f, e1l = 0.0f, e2h = 0.0f, e2l = 0.0f, e3h = 0.0f, e3l = 0.0f;
                int ii, jj, sp;

                for (ii = 0; ii < NO0; ii++) {
                    const float f0 = phi0[ii];
                    for (sp = 0; sp < spin_count; sp++) {
                        const float *hi = d_dmf + hoff + (size_t)sp * mat + (size_t)ii * (size_t)NO1;
                        const float *lo = d_dml + hoff + (size_t)sp * mat + (size_t)ii * (size_t)NO1;
                        float ts = 0.0f, tc = 0.0f, qs = 0.0f;
                        float ph, pl, eh, el, su, v;

                        for (jj = 0; jj < NO1; jj++) {
                            const float f = phi1[jj];
                            const float pr = f * hi[jj];
                            const float er = fmaf(f, hi[jj], -pr);
                            const float q = fmaf(f, lo[jj], er);
                            const float u = ts + pr;
                            if (fabsf(ts) >= fabsf(pr)) tc += (ts - u) + pr; else tc += (pr - u) + ts;
                            ts = u;
                            qs += q;
                        }
                        /* f0 * (ts + tc + qs) as (ph, pl), added to the spin's pair by TwoSum */
                        ph = f0 * ts;
                        pl = fmaf(f0, ts, -ph) + f0 * (tc + qs);
                        if (sp == 0) { eh = e0h; el = e0l; }
                        else if (sp == 1) { eh = e1h; el = e1l; }
                        else if (sp == 2) { eh = e2h; el = e2l; }
                        else { eh = e3h; el = e3l; }
                        su = eh + ph;
                        v = su - eh;
                        el += ((eh - (su - v)) + (ph - v)) + pl;
                        eh = su;
                        if (sp == 0) { e0h = eh; e0l = el; }
                        else if (sp == 1) { e1h = eh; e1l = el; }
                        else if (sp == 2) { e2h = eh; e2l = el; }
                        else { e3h = eh; e3l = el; }
                    }
                }
#pragma acc atomic update
                d_tmpden[output-output_first] += (double)e0h + (double)e0l;
                if (spin_count >= 2) {
#pragma acc atomic update
                    d_tmpden[(output_last-output_first) + output-output_first] += (double)e1h + (double)e1l;
                }
                if (spin_count == 4) {
#pragma acc atomic update
                    d_tmpden[2 * (output_last-output_first) + output-output_first] += (double)e2h + (double)e2l;
#pragma acc atomic update
                    d_tmpden[3 * (output_last-output_first) + output-output_first] += (double)e3h + (double)e3l;
                }
            }
        }
    }
    else if (mode == 1) {
#pragma acc parallel loop gang deviceptr(d_NO0, d_NO1, d_NOLG, d_h_off, d_nolg_off, d_orbs0_off, d_orbs1_off, \
                                        d_out_base, d_Nc, d_orbs0, d_orbs1, d_dmf, d_tmpden)
        for (gang = 0; gang < gang_count; gang++) {
            const int p = compact_orbs0 ? 0 : gang;
            const int NO0 = d_NO0[p], NO1 = d_NO1[p], nolg = d_NOLG[p];
            const int first_k = compact_orbs0 ? gang * points_per_gang : 0;
            const int last_k = compact_orbs0 && points_per_gang < nolg - first_k ?
                               first_k + points_per_gang : nolg;
            const size_t mat = (size_t)NO0 * (size_t)NO1;
            const size_t hoff = d_h_off[p], noff = d_nolg_off[p], o0 = d_orbs0_off[p], o1 = d_orbs1_off[p];
            const size_t obase = d_out_base[p];
            int k;
#pragma acc loop vector
            for (k = first_k; k < last_k; k++) {
                const int Nc = d_Nc[noff + (size_t)k];
                const size_t output = obase + (size_t)Nc;
                if (output < output_first || output >= output_last) continue;
                const float *phi1 = d_orbs1 + o1 + (size_t)k * (size_t)NO1;
                const float *phi0 = d_orbs0 + o0 + (size_t)(compact_orbs0 ? k : Nc) * (size_t)NO0;
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                int ii, jj;

                for (ii = 0; ii < NO0; ii++) {
                    const float *row = d_dmf + hoff + (size_t)ii * (size_t)NO1;
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

                    for (jj = 0; jj < NO1; jj++) {
                        const float f = phi1[jj];
                        t0 += f * row[jj];
                        if (spin_count >= 2) t1 += f * row[mat + (size_t)jj];
                        if (spin_count == 4) {
                            t2 += f * row[2 * mat + (size_t)jj];
                            t3 += f * row[3 * mat + (size_t)jj];
                        }
                    }
                    e0 += phi0[ii] * t0;
                    if (spin_count >= 2) e1 += phi0[ii] * t1;
                    if (spin_count == 4) {
                        e2 += phi0[ii] * t2;
                        e3 += phi0[ii] * t3;
                    }
                }
#pragma acc atomic update
                d_tmpden[output-output_first] += (double)e0;
                if (spin_count >= 2) {
#pragma acc atomic update
                    d_tmpden[(output_last-output_first) + output-output_first] += (double)e1;
                }
                if (spin_count == 4) {
#pragma acc atomic update
                    d_tmpden[2 * (output_last-output_first) + output-output_first] += (double)e2;
#pragma acc atomic update
                    d_tmpden[3 * (output_last-output_first) + output-output_first] += (double)e3;
                }
            }
        }
    }
    else {
#pragma acc parallel loop gang deviceptr(d_NO0, d_NO1, d_NOLG, d_h_off, d_nolg_off, d_orbs0_off, d_orbs1_off, \
                                        d_out_base, d_Nc, d_orbs0, d_orbs1, d_dm, d_tmpden)
        for (gang = 0; gang < gang_count; gang++) {
            const int p = compact_orbs0 ? 0 : gang;
            const int NO0 = d_NO0[p], NO1 = d_NO1[p], nolg = d_NOLG[p];
            const int first_k = compact_orbs0 ? gang * points_per_gang : 0;
            const int last_k = compact_orbs0 && points_per_gang < nolg - first_k ?
                               first_k + points_per_gang : nolg;
            const size_t mat = (size_t)NO0 * (size_t)NO1;
            const size_t hoff = d_h_off[p], noff = d_nolg_off[p], o0 = d_orbs0_off[p], o1 = d_orbs1_off[p];
            const size_t obase = d_out_base[p];
            int k;
#pragma acc loop vector
            for (k = first_k; k < last_k; k++) {
                const int Nc = d_Nc[noff + (size_t)k];
                const size_t output = obase + (size_t)Nc;
                if (output < output_first || output >= output_last) continue;
                const float *phi1 = d_orbs1 + o1 + (size_t)k * (size_t)NO1;
                const float *phi0 = d_orbs0 + o0 + (size_t)(compact_orbs0 ? k : Nc) * (size_t)NO0;
                double e0 = 0.0, e1 = 0.0, e2 = 0.0, e3 = 0.0;
                int ii, jj;

                for (ii = 0; ii < NO0; ii++) {
                    const double *row = d_dm + hoff + (size_t)ii * (size_t)NO1;
                    double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;

                    for (jj = 0; jj < NO1; jj++) {
                        const double f = (double)phi1[jj];
                        t0 += f * row[jj];
                        if (spin_count >= 2) t1 += f * row[mat + (size_t)jj];
                        if (spin_count == 4) {
                            t2 += f * row[2 * mat + (size_t)jj];
                            t3 += f * row[3 * mat + (size_t)jj];
                        }
                    }
                    e0 += (double)phi0[ii] * t0;
                    if (spin_count >= 2) e1 += (double)phi0[ii] * t1;
                    if (spin_count == 4) {
                        e2 += (double)phi0[ii] * t2;
                        e3 += (double)phi0[ii] * t3;
                    }
                }
#pragma acc atomic update
                d_tmpden[output-output_first] += e0;
                if (spin_count >= 2) {
#pragma acc atomic update
                    d_tmpden[(output_last-output_first) + output-output_first] += e1;
                }
                if (spin_count == 4) {
#pragma acc atomic update
                    d_tmpden[2 * (output_last-output_first) + output-output_first] += e2;
#pragma acc atomic update
                    d_tmpden[3 * (output_last-output_first) + output-output_first] += e3;
                }
            }
        }
    }
}


typedef struct {
    OpenMXGpuWorkers workers;
    int pair_count,spin_count,max_no,max_nolg,mode,compact_orbs0,myid;
    size_t output_count,first,last,nc_count,orb0_count,orb1_count,dm_count,float_dm_count,low_dm_count;
    const int *NO0;
    const int *NO1;
    const int *NOLG;
    const size_t *h_off;
    const size_t *nolg_off;
    const size_t *orbs0_off;
    const size_t *orbs1_off;
    const size_t *out_base;
    const int *Nc;
    const float *orbs0;
    const float *orbs1;
    const double *dm;
    const float *dmf;
    const float *dml;
    double *tmpden;
    double *output[OPENMX_GPU_WORKERS_MAX];
    OpenMXGpuReadView input[OPENMX_GPU_WORKERS_MAX][14];
} SetHDensityWork;

static int SetH_density_worker(void *opaque,int worker,int phase)
{
    SetHDensityWork *w=(SetHDensityWork*)opaque;
    size_t first=w->first+openmx_gpu_worker_cut(w->workers.items,worker,w->workers.count);
    size_t last=w->first+openmx_gpu_worker_cut(w->workers.items,worker+1,w->workers.count);
    if (phase==OPENMX_GPU_WORKER_PREPARE) {
        if (!openmx_gpu_read_view(&w->input[worker][0],w->NO0,w->pair_count*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][1],w->NO1,w->pair_count*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][2],w->NOLG,w->pair_count*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][3],w->h_off,w->pair_count*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][4],w->nolg_off,w->pair_count*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][5],w->orbs0_off,w->pair_count*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][6],w->orbs1_off,w->pair_count*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][7],w->out_base,w->pair_count*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][8],w->Nc,w->nc_count*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][9],w->orbs0,w->orb0_count*sizeof(float))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][10],w->orbs1,w->orb1_count*sizeof(float))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][11],w->dm,w->dm_count*sizeof(double))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][12],w->dmf,w->float_dm_count*sizeof(float))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][13],w->dml,w->low_dm_count*sizeof(float))) return 0;
        if (OpenMXGpuMalloc((void**)&w->output[worker],(last-first)*(size_t)w->spin_count*sizeof(double))!=cudaSuccess) return 0;
        for (int spin=0;spin<w->spin_count;spin++)
            if (!openmx_gpu_copy_device(w->output[worker]+(size_t)spin*(last-first),
                w->tmpden+(size_t)spin*w->output_count+first,(last-first)*sizeof(double))) return 0;
    } else if (phase==OPENMX_GPU_WORKER_EXECUTE) {
        Set_Hamiltonian_OTF_DensityPart(w->pair_count,w->spin_count,w->max_no,w->max_nolg,
            (const int*)w->input[worker][0].pointer,
            (const int*)w->input[worker][1].pointer,
            (const int*)w->input[worker][2].pointer,
            (const size_t*)w->input[worker][3].pointer,
            (const size_t*)w->input[worker][4].pointer,
            (const size_t*)w->input[worker][5].pointer,
            (const size_t*)w->input[worker][6].pointer,
            (const size_t*)w->input[worker][7].pointer,
            (const int*)w->input[worker][8].pointer,
            (const float*)w->input[worker][9].pointer,
            (const float*)w->input[worker][10].pointer,
            (const double*)w->input[worker][11].pointer,
            (const float*)w->input[worker][12].pointer,
            (const float*)w->input[worker][13].pointer,
            w->output[worker],w->output_count,w->mode,w->compact_orbs0,first,last,w->myid);
    } else if (phase==OPENMX_GPU_WORKER_COMMIT) {
        for (int spin=0;spin<w->spin_count;spin++)
            if (!openmx_gpu_copy_device(w->tmpden+(size_t)spin*w->output_count+first,
                w->output[worker]+(size_t)spin*(last-first),(last-first)*sizeof(double))) return 0;
    } else if (phase==OPENMX_GPU_WORKER_RELEASE) {
        if (w->output[worker]) cudaFree(w->output[worker]);
        for (int i=0;i<14;i++) openmx_gpu_read_view_release(&w->input[worker][i]);
    }
    return 1;
}

static void Set_Hamiltonian_OTF_DensityKernel(int pair_count, int spin_count, int max_no, int max_nolg, const int *d_NO0, const int *d_NO1,
                                              const int *d_NOLG, const size_t *d_h_off, const size_t *d_nolg_off,
                                              const size_t *d_orbs0_off, const size_t *d_orbs1_off,
                                              const size_t *d_out_base, const int *d_Nc, const float *d_orbs0,
                                              const float *d_orbs1, const double *d_dm, const float *d_dmf,
                                              const float *d_dml, double *d_tmpden, size_t output_count, int mode,
                                              int compact_orbs0)
{
    SetHDensityWork w={0};
    int *metadata=NULL,*nc=NULL,used=0,myid=0;
    size_t *offsets=NULL;
    MPI_Comm_rank(mpi_comm_level1,&myid);
    w.pair_count=pair_count;w.spin_count=spin_count;w.max_no=max_no;w.max_nolg=max_nolg;
    w.mode=mode;w.compact_orbs0=compact_orbs0;w.myid=myid;w.output_count=output_count;w.tmpden=d_tmpden;
    w.NO0=d_NO0;
    w.NO1=d_NO1;
    w.NOLG=d_NOLG;
    w.h_off=d_h_off;
    w.nolg_off=d_nolg_off;
    w.orbs0_off=d_orbs0_off;
    w.orbs1_off=d_orbs1_off;
    w.out_base=d_out_base;
    w.Nc=d_Nc;
    w.orbs0=d_orbs0;
    w.orbs1=d_orbs1;
    w.dm=d_dm;
    w.dmf=d_dmf;
    w.dml=d_dml;
    openmx_gpu_workers_local(&w.workers,output_count);
    if (pair_count>0 && w.workers.count>1) {
        /* Find the touched point span, so compact batches keep bounded output
           buffers. Ownership is by output point, including duplicate Nc values. */
        metadata=(int*)malloc((size_t)3*pair_count*sizeof(int));
        offsets=(size_t*)malloc((size_t)5*pair_count*sizeof(size_t));
        if (!metadata || !offsets) goto done;
        if (cudaDeviceSynchronize()!=cudaSuccess) goto done;
        if (cudaMemcpy(metadata+0*pair_count,d_NO0,(size_t)pair_count*sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess) goto done;
        if (cudaMemcpy(metadata+1*pair_count,d_NO1,(size_t)pair_count*sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess) goto done;
        if (cudaMemcpy(metadata+2*pair_count,d_NOLG,(size_t)pair_count*sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess) goto done;
        if (cudaMemcpy(offsets+0*pair_count,d_h_off,(size_t)pair_count*sizeof(size_t),cudaMemcpyDeviceToHost)!=cudaSuccess) goto done;
        if (cudaMemcpy(offsets+1*pair_count,d_nolg_off,(size_t)pair_count*sizeof(size_t),cudaMemcpyDeviceToHost)!=cudaSuccess) goto done;
        if (cudaMemcpy(offsets+2*pair_count,d_orbs0_off,(size_t)pair_count*sizeof(size_t),cudaMemcpyDeviceToHost)!=cudaSuccess) goto done;
        if (cudaMemcpy(offsets+3*pair_count,d_orbs1_off,(size_t)pair_count*sizeof(size_t),cudaMemcpyDeviceToHost)!=cudaSuccess) goto done;
        if (cudaMemcpy(offsets+4*pair_count,d_out_base,(size_t)pair_count*sizeof(size_t),cudaMemcpyDeviceToHost)!=cudaSuccess) goto done;
        w.first=output_count;
        for (int p=0;p<pair_count;p++) {
            size_t end=offsets[pair_count+p]+(size_t)metadata[2*pair_count+p];
            if (end>w.nc_count) w.nc_count=end;
            end=offsets[p]+(size_t)spin_count*metadata[p]*metadata[pair_count+p];
            if (end>w.dm_count) w.dm_count=end;
            end=offsets[3*pair_count+p]+(size_t)metadata[2*pair_count+p]*metadata[pair_count+p];
            if (end>w.orb1_count) w.orb1_count=end;
        }
        nc=(int*)malloc((w.nc_count?w.nc_count:1)*sizeof(int));
        if (!nc || cudaMemcpy(nc,d_Nc,w.nc_count*sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess) goto done;
        for (int p=0;p<pair_count;p++) for (int k=0;k<metadata[2*pair_count+p];k++) {
            int point=nc[offsets[pair_count+p]+(size_t)k];
            if (point<0) goto done;
            size_t output=offsets[4*pair_count+p]+(size_t)point;
            if (output>=output_count) goto done;
            if (output<w.first) w.first=output;
            if (output>=w.last) w.last=output+1;
            size_t end=offsets[2*pair_count+p]+((size_t)(compact_orbs0?k:point)+1)*metadata[p];
            if (end>w.orb0_count) w.orb0_count=end;
        }
        if (mode) w.float_dm_count=w.dm_count;
        if (mode==2) w.low_dm_count=w.dm_count;
        if (mode) w.dm_count=0;
        if (w.last>w.first) {
            openmx_gpu_workers_local(&w.workers,w.last-w.first);
            used=openmx_gpu_workers_run(&w.workers,SetH_density_worker,&w,"density-OTF-points");
        } else used=1;
    }
 done:
    free(metadata);free(offsets);free(nc);
#ifdef OPENMX_TEST_SCF_OPERATOR
    /* Replay one pair per launch to isolate the order of atomic updates to
       a shared density point. Keep the very same orbital tiles, DM, FP64
       arithmetic, point kernel and output addresses. Offsets in a batch are
       absolute, so only the per-pair metadata arrays advance. */
    const char *ordered=getenv("SCF_TEST_V13_OTF_PAIRS");
    if (!used && mode==0 && !compact_orbs0 && pair_count>1 && ordered && !strcmp(ordered,"1")) {
        fprintf(stderr,"<nc_otf_pairs> rank=%d pairs=%d\n",myid,pair_count);
        for (int p=0;p<pair_count;++p) {
            Set_Hamiltonian_OTF_DensityPart(1,spin_count,max_no,max_nolg,
                d_NO0+p,d_NO1+p,d_NOLG+p,d_h_off+p,d_nolg_off+p,d_orbs0_off+p,
                d_orbs1_off+p,d_out_base+p,d_Nc,d_orbs0,d_orbs1,d_dm,d_dmf,d_dml,
                d_tmpden,output_count,mode,compact_orbs0,0,output_count,myid);
        }
        return;
    }
#endif
    if (!used) Set_Hamiltonian_OTF_DensityPart(pair_count,spin_count,max_no,max_nolg,
        d_NO0,d_NO1,d_NOLG,d_h_off,d_nolg_off,d_orbs0_off,d_orbs1_off,d_out_base,d_Nc,
        d_orbs0,d_orbs1,d_dm,d_dmf,d_dml,d_tmpden,output_count,mode,compact_orbs0,0,output_count,myid);
}

/* The density of the rank's atoms from the on-the-fly tiles: dm is the
   packed density matrix of the rank's pairs (pair order, spin-major blocks
   of NO0 x NO1, as the H blocks), tmpden receives spin_count x output_count
   values (atom_out_base[Mc_AN] + Nc).  1 when done on the device. */
int Set_Hamiltonian_OnTheFly_Density(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, int Cnt_kind, int spin_count, const double *dm, size_t dm_count,
                                     double *tmpden, size_t output_count, const unsigned int *atom_out_base,
                                     int myid)
{
    const size_t alignment_slack = SETH_OTF_DEN_ALIGNMENT_SLACK;
    const int profile = SetH_ProfileEnabled();
    const int mode = OpenMX_GridKernelMode(&hamiltonian_state->grid_study, OPENMX_SCF_GRID_DENSITY);
    const int fp32 = (mode == 1);
    SetHOTFDensityPlan *den_plan = &hamiltonian_state->density_plan;
    int explicit_limit = 0, planned;
    const size_t limit = SETH_OTF_DensityLimitBytes(&explicit_limit);
    size_t workspace_bytes, payload_bytes, arena_bytes, fixed_bytes, largest = 0, all_pairs = 0, minimum = 0;
    /* DF/FP32 kernels consume the split/float DM only, including their
       OpenACC fallback.  Do not allocate/upload an unused FP64 duplicate. */
    size_t dm_bytes = (mode == 0) ? sizeof(double) * dm_count : 0;
    size_t dmf_bytes = (mode == 1) ? sizeof(float) * dm_count : (mode == 2) ? 2 * sizeof(float) * dm_count : 0;
    size_t den_bytes = sizeof(double) * (size_t)spin_count * output_count;
    int nonresident_ranks;
    int pair_count = 0, batch_count = 0;
    unsigned char *arena;
    double *d_dm, *d_tmpden;
    float *d_dmf = NULL, *dmf = NULL, *d_dml = NULL;
    double start = 0.0, finish = 0.0, stamp = 0.0;
    double pack_seconds = 0.0, eval_seconds = 0.0, device_seconds = 0.0;
    size_t unused_h, unused_nolg, unused_orbs0, unused_orbs1;

#define SETH_OTF_PROFILE_ADD(counter) \
    do { \
        if (profile) { \
            dtime(&finish); \
            (counter) += finish - stamp; \
            stamp = finish; \
        } \
    } while (0)

    /* the workspace plan of Set_Density_Grid_GPU_Local_Prepare serves one call */
    planned = den_plan->valid && den_plan->matomnum == Matomnum && den_plan->spin_count == spin_count;
    den_plan->valid = 0;
    if (Cnt_kind != 0 || Matomnum <= 0 || output_count == 0) return 0;
    if (!Set_Hamiltonian_OTF_Ensure(hamiltonian_state, atomic, Cnt_kind, myid)) return 0;
    /* the ranks that take this path at the same time: every rank without
       resident tables (Set_Density_Grid_GPU_Local_Prepare counts them), not
       the last Set_Hamiltonian plan's non-resident count -- in the hybrid
       mode the staged ranks have no resident tables either, so all of them
       integrate on the fly (RTX 5080, 2026-10-08: 18 ranks shared a budget
       meant for 14 and one or two lost the device every step) */
    nonresident_ranks = hamiltonian_state->density_ranks > 0 ? hamiltonian_state->density_ranks :
                        hamiltonian_state->otf.nonresident_ranks > 0 ? hamiltonian_state->otf.nonresident_ranks : 1;
    fixed_bytes = dm_bytes + dmf_bytes + den_bytes + 3 * 512;
    if (planned) {
        /* All ranks admitted the prepared budget before allocations began.
           Re-reading free memory here makes later ranks shrink their share
           after earlier ranks have already allocated theirs. */
        workspace_bytes = den_plan->grown ? den_plan->grown : den_plan->default_workspace;
    }
    else {
        size_t free_now = 0, total_now = 0;
        if (OpenMX_GpuMemGetInfo(&free_now, &total_now) != cudaSuccess) return 0;
        workspace_bytes = SETH_OTF_DensityBoundWorkspace(limit, fixed_bytes, nonresident_ranks, free_now);
    }
    if (workspace_bytes <= alignment_slack) return 0;
    payload_bytes = workspace_bytes - alignment_slack;
    /* A compact point is sufficient; large overlaps are split by the plan. */
    if (planned) minimum = den_plan->minimum;
    else SETH_OTF_DensityPairBytes(spin_count, myid, &largest, &all_pairs, &minimum);
    if (payload_bytes < minimum) return 0;
    Set_Hamiltonian_MatrixElements_CountTotals(Cnt_kind, myid, &pair_count, &unused_h, &unused_nolg,
                                               &unused_orbs0, &unused_orbs1);
    if (pair_count <= 0 || unused_h != dm_count) return 0;
    SetHamiltonianOnTheFlyCache *otf = &hamiltonian_state->otf;
    OpenMXGridStudy *study=&hamiltonian_state->grid_study;
    const int compare=study->replay && mode==2;
    double *reference=NULL, *d_reference=NULL;
    double probe_start=0.0;
    if (profile) {
        dtime(&start);
        stamp = start;
    }
    arena_bytes = workspace_bytes + fixed_bytes;
    arena = (unsigned char *)acc_malloc(arena_bytes);
    if (arena == NULL) {
        if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
        arena = (unsigned char *)acc_malloc(arena_bytes);
    }
    if (arena == NULL) {
        if (3 <= level_stdout) {
            fprintf(stderr, "<Set_Density_Grid> rank %d: %.1f MiB of on-the-fly workspace could not be allocated "
                    "on the device; CPU loop\n", myid, (double)arena_bytes / (1024.0 * 1024.0));
            fflush(stderr);
        }
        return 0;
    }
    d_dm = (mode == 0) ? (double *)(void *)arena : NULL;
    d_tmpden = (double *)(void *)(arena + ((dm_bytes + 511) & ~(size_t)511));
    if (dm_bytes != 0) acc_memcpy_to_device(d_dm, (void *)dm, dm_bytes);
    if (mode == 1 || mode == 2) {
        size_t q;
        dmf = (float *)Set_Hamiltonian_malloc(dmf_bytes, "on-the-fly float density matrix", myid);
        for (q = 0; q < dm_count; q++) dmf[q] = (float)dm[q];
        if (mode == 2) {
            /* the lo parts follow the hi parts */
            for (q = 0; q < dm_count; q++) dmf[dm_count + q] = (float)(dm[q] - (double)dmf[q]);
        }
        d_dmf = (float *)(void *)(arena + ((dm_bytes + 511) & ~(size_t)511) + ((den_bytes + 511) & ~(size_t)511));
        if (compare) probe_start=MPI_Wtime();
        acc_memcpy_to_device(d_dmf, dmf, dmf_bytes);
        if (compare) {
            study->d[0].h2d+=MPI_Wtime()-probe_start;
            study->d[0].input+=dmf_bytes;
        }
        if (mode == 2) d_dml = d_dmf + dm_count;
    }
    /* the accumulator is zeroed on the device (uploading the zeros cost a
       transfer of the whole output every step) */
    if (cudaMemset(d_tmpden, 0, den_bytes) != cudaSuccess) {
        openmx_gpu_consume_oom();
        memset(tmpden, 0, den_bytes);
        acc_memcpy_to_device(d_tmpden, tmpden, den_bytes);
    }
    SETH_OTF_PROFILE_ADD(pack_seconds);
    {
        SetHOTFPlan *otf_plan = SETH_OTF_GetPlan(hamiltonian_state, 1, Cnt_kind, spin_count, payload_bytes, atom_out_base, myid);
#define SETH_OTF_SUB(ptr, type, count) \
        do { \
            pos = (pos + 511) & ~(size_t)511; \
            ptr = (type *)(void *)(arena + pos); \
            pos += sizeof(type) * (size_t)(count); \
        } while (0)
        if (otf_plan == NULL) {
            /* a single pair beyond the workspace: give up on the device */
            free(dmf);
            acc_free(arena);
            if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
            return 0;
        }
        /* The DF density matrix and its FP64 source take the same number
           of bytes. Keep a second accumulator only during the diagnostic,
           after admission of the production arena. If there is no room,
           leave the comparison missing and complete the normal update. */
        if (compare && dm_count <= (SIZE_MAX-den_bytes)/sizeof(double)) {
            size_t bytes=dm_count*sizeof(double);
            reference=(double *)malloc(den_bytes);
            if (reference) d_reference=(double *)acc_malloc(bytes+den_bytes);
            if (d_reference) {
                probe_start=MPI_Wtime();
                acc_memcpy_to_device(d_reference,(void *)dm,bytes);
                study->d[1].h2d+=MPI_Wtime()-probe_start;
                study->d[1].input+=bytes;
                if (cudaMemset(d_reference+dm_count,0,den_bytes)!=cudaSuccess) {
                    openmx_gpu_consume_oom();
                    memset(reference,0,den_bytes);
                    acc_memcpy_to_device(d_reference+dm_count,reference,den_bytes);
                    study->d[1].input+=den_bytes;
                }
            }
        }
        for (int b = 0; b < otf_plan->batch_count; b++) {
            const SetHOTFBatch *bt = &otf_plan->batch[b];
            const unsigned char *img = bt->image;
            const int *pair_NO0 = (const int *)(const void *)(img + bt->off_NO0);
            const size_t *pair_orbs0_offset = (const size_t *)(const void *)(img + bt->off_orbs0_off);
            unsigned char *dev;
            size_t pos;
            int *d_NO0, *d_NO1, *d_NOLG, *d_Nc;
            size_t *d_h_off, *d_nolg_off, *d_orbs0_off, *d_orbs1_off, *d_gla_off, *d_out_base;
            SOG_GpuPair *d_pairs, atom_desc;
            float *d_orbs0, *d_orbs1;
            int previous_mc = -1;

            if (bt->pair_count == 0) continue;
            pos = (fixed_bytes + 511) & ~(size_t)511;
            dev = arena + pos;
            d_NO0 = (int *)(void *)(dev + bt->off_NO0);
            d_NO1 = (int *)(void *)(dev + bt->off_NO1);
            d_NOLG = (int *)(void *)(dev + bt->off_NOLG);
            d_h_off = (size_t *)(void *)(dev + bt->off_h_off);
            d_nolg_off = (size_t *)(void *)(dev + bt->off_nolg_off);
            d_orbs0_off = (size_t *)(void *)(dev + bt->off_orbs0_off);
            d_orbs1_off = (size_t *)(void *)(dev + bt->off_orbs1_off);
            d_gla_off = (size_t *)(void *)(dev + bt->off_gla_off);
            d_out_base = (size_t *)(void *)(dev + bt->off_out_base);
            d_pairs = (SOG_GpuPair *)(void *)(dev + bt->off_pairs);
            d_Nc = (int *)(void *)(dev + bt->off_Nc);
            pos += bt->image_bytes;
            const int use_resident_central = otf_plan->resident_central && !bt->compact_orbs0;
            if (use_resident_central) d_orbs0 = otf->d_orbs0;
            else SETH_OTF_SUB(d_orbs0, float, bt->total_orbs0_tiles);
            SETH_OTF_SUB(d_orbs1, float, bt->total_orbs1);
            if (arena_bytes < pos) Set_Hamiltonian_abort("on-the-fly density", "batch exceeds its workspace", myid);
            if (d_reference) probe_start=MPI_Wtime();
            acc_memcpy_to_device(dev, (void *)img, bt->image_bytes);
            if (d_reference) {
                study->tile_bytes+=bt->image_bytes;
                study->tile_upload+=MPI_Wtime()-probe_start;
                study->density_tiles++;
                study->resident_centers+=use_resident_central;
                probe_start=MPI_Wtime();
            }
            SETH_OTF_PROFILE_ADD(pack_seconds);
            if (bt->compact_orbs0) {
                const size_t goff = hamiltonian_state->otf.atom_gla_off[bt->pair_Mc_AN[0]];
                SOG_Device_EvalPairChunk(hamiltonian_state->orbital_state, (const SOG_GpuPair *)(const void *)(img + bt->off_central_pairs),
                                         (int)bt->total_nolg, d_Nc, hamiltonian_state->otf.d_gla + goff,
                                         hamiltonian_state->otf.d_cla + goff, d_orbs0);
                SOG_Device_EvalPairChunk(hamiltonian_state->orbital_state, (const SOG_GpuPair *)(const void *)(img + bt->off_pairs),
                                         (int)bt->total_nolg, d_Nc, hamiltonian_state->otf.d_gla + goff,
                                         hamiltonian_state->otf.d_cla + goff, d_orbs1);
            }
            for (int q = 0; !use_resident_central && !bt->compact_orbs0 && q < bt->pair_count; q++) {
                const int Mc_AN = bt->pair_Mc_AN[q];
                if (Mc_AN != previous_mc) {
                    const int Gc_AN = M2G[Mc_AN];
                    const size_t goff = hamiltonian_state->otf.atom_gla_off[Mc_AN];
                    atom_desc.wan = WhatSpecies[Gc_AN];
                    atom_desc.no = pair_NO0[q];
                    atom_desc.pt0 = 0;
                    atom_desc.pad = 0;
                    atom_desc.out = 0;
                    atom_desc.gx = Gxyz[Gc_AN][1];
                    atom_desc.gy = Gxyz[Gc_AN][2];
                    atom_desc.gz = Gxyz[Gc_AN][3];
                    atom_desc.ax = atom_desc.ay = atom_desc.az = 0.0;
                    SOG_Device_EvalAtomTile(hamiltonian_state->orbital_state, &atom_desc, GridN_Atom[Gc_AN], hamiltonian_state->otf.d_gla + goff,
                                            hamiltonian_state->otf.d_cla + goff, d_orbs0 + pair_orbs0_offset[q]);
                    previous_mc = Mc_AN;
                }
            }
            if (!bt->compact_orbs0)
                SOG_Device_EvalPairTiles(hamiltonian_state->orbital_state, bt->pair_count, bt->max_nolg,
                                         d_pairs, d_NOLG, d_nolg_off, d_orbs1_off, d_gla_off, d_Nc,
                                         otf->d_gla, otf->d_cla, d_orbs1, NULL, NULL);
            acc_wait_all();
            SETH_OTF_PROFILE_ADD(eval_seconds);
            if (d_reference) {
                study->orbital_seconds+=MPI_Wtime()-probe_start;
                probe_start=MPI_Wtime();
            }
            Set_Hamiltonian_OTF_DensityKernel(bt->pair_count, spin_count, bt->max_no, bt->max_nolg, d_NO0, d_NO1, d_NOLG,
                                              d_h_off, d_nolg_off, d_orbs0_off, d_orbs1_off, d_out_base, d_Nc, d_orbs0,
                                              d_orbs1, d_dm, d_dmf, d_dml, d_tmpden, output_count, mode, bt->compact_orbs0);
            acc_wait_all();
            if (d_reference) {
                study->d[0].kernel+=MPI_Wtime()-probe_start;
                /* Reuse this batch's actual device addresses before the next
                   batch can overwrite the orbitals or compact join tables. */
                probe_start=MPI_Wtime();
                Set_Hamiltonian_OTF_DensityKernel(bt->pair_count, spin_count, bt->max_no, bt->max_nolg,
                     d_NO0,d_NO1,d_NOLG,d_h_off,d_nolg_off,d_orbs0_off,d_orbs1_off,d_out_base,d_Nc,
                     d_orbs0,d_orbs1,d_reference,NULL,NULL,d_reference+dm_count,output_count,0,bt->compact_orbs0);
                acc_wait_all();
                study->d[1].kernel+=MPI_Wtime()-probe_start;
            }
            SETH_OTF_PROFILE_ADD(device_seconds);
            batch_count++;
        }
#undef SETH_OTF_SUB
        if (!SETH_OTF_PlanCacheEnabled()) SETH_OTF_FreePlan(otf_plan);
    }
    if (d_reference) probe_start=MPI_Wtime();
    acc_memcpy_from_device(tmpden, d_tmpden, den_bytes);
    if (d_reference) {
        study->d[0].d2h+=MPI_Wtime()-probe_start;
        study->d[0].output+=den_bytes;
        probe_start=MPI_Wtime();
        acc_memcpy_from_device(reference,d_reference+dm_count,den_bytes);
        study->d[1].d2h+=MPI_Wtime()-probe_start;
        study->d[1].output+=den_bytes;
        if (batch_count) {
            study->d[0].succeeded++;
            study->d[1].succeeded++;
            OpenMX_GridCompare(study,1,tmpden,reference,den_bytes/sizeof(double));
        }
        acc_free(d_reference);
    }
    free(reference);
    free(dmf);
    acc_free(arena);
    if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
    SETH_OTF_PROFILE_ADD(device_seconds);
    if (profile) {
        dtime(&finish);
        fprintf(stderr, "SETHOTFDENPROF id=%d batches=%d workspace_mib=%.1f central_mib=%.1f mode=%d pack=%.3f eval=%.3f device=%.3f total=%.3f\n",
                myid, batch_count, (double)workspace_bytes / (1024.0 * 1024.0),
                otf->d_orbs0 ? (double)unused_orbs0 * sizeof(float) / (1024.0 * 1024.0) : 0.0, mode,
                pack_seconds, eval_seconds, device_seconds, finish - start);
    }
#undef SETH_OTF_PROFILE_ADD
    if (batch_count) OpenMX_GridNote(&hamiltonian_state->grid_study, OPENMX_SCF_GRID_DENSITY,mode);
    return 1;
}
