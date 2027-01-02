/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

/* ---------------------------------------------------------------------
   On-the-fly matrix elements for a rank whose orbital tables do not fit
   on the device: the orbitals of every batch of pairs are evaluated on
   the device from the species' PAO tables (orbs_grid_gpu.h, the same
   device code that fills the tables), so the rank holds neither the
   multi-GiB tables nor streams them; only its atoms' sphere indices (a
   few MiB) stay on the device beside a bounded batch workspace.  The
   values of the orbitals equal the tables' for the neighbours of other
   ranks (the same evaluation), and agree to the last bits for the local
   ones (a different but equivalent grid frame).  OPENMX_SETHAM_ONTHEFLY=0
   turns it off (the CPU or the streamed path follow),
   OPENMX_SETHAM_ONTHEFLY_MB bounds the workspace (default 128 MiB).
   --------------------------------------------------------------------- */


/* the ranks of this node that integrate the density on the fly at the same
   time (Set_Density_Grid_GPU_Local_Prepare counts them each step) */


void Set_Hamiltonian_OnTheFly_SetDensityRanks(OpenMXHamiltonianGpuState *hamiltonian_state, int otf_ranks)
{
    hamiltonian_state->density_ranks = otf_ranks;
}

/* OPENMX_SETHAM_ONTHEFLY_MB: the upper bound of a rank's batch workspace
   (default 128 MiB, at least 32) */
static size_t Set_Hamiltonian_OTF_LimitBytes(void)
{
    const unsigned long long mib = openmx_env_ulong_at(OPENMX_ENV_SETHAM_ONTHEFLY_MB, 128);

    return openmx_env_mib_bytes_at(OPENMX_ENV_SETHAM_ONTHEFLY_MB, mib >= 32 ? mib : 128);
}

/* OPENMX_SETHAM_ONTHEFLY_MARGIN_MB: device memory kept out of the
   on-the-fly budget (default 0: the workspaces are transient and go
   before the solvers run) */
static size_t Set_Hamiltonian_OTF_MarginBytes(void)
{
    return openmx_env_mib_bytes_at(OPENMX_ENV_SETHAM_ONTHEFLY_MARGIN_MB, 0);
}

/* what an on-the-fly rank needs on the device for a step: the workspace
   bound plus the potential and the slack the batches take beside it; zero
   when the on-the-fly path is not available, so the plan does not shrink
   its wave for ranks that would compute on the CPU anyway */
static size_t Set_Hamiltonian_OTF_ShareTarget(int Cnt_kind, int myid)
{
    const int spin_count = SpinP_switch == 3 ? 4 : SpinP_switch + 1;
    const size_t runtime_slack = 32ULL * 1024ULL * 1024ULL;
    const size_t alignment_slack = 16 * 512;
    size_t vpot_count, vpot_bytes;

    if (!openmx_env_flag_at(OPENMX_ENV_SETHAM_ONTHEFLY, 1) || !Set_Hamiltonian_MatrixElements_CudaKernel_Enabled() ||
        Cnt_kind != 0 || Matomnum <= 0) return 0;
    vpot_count = Set_Hamiltonian_checked_mul((size_t)spin_count, (size_t)My_NumGridC, "on-the-fly potential", myid);
    vpot_bytes = Set_Hamiltonian_array_bytes(vpot_count, sizeof(double), "on-the-fly potential", myid);
    return Set_Hamiltonian_OTF_LimitBytes() + runtime_slack + vpot_bytes + alignment_slack;
}

/* ---- cached batch plans of the on-the-fly paths ------------------------
   The batches (which pairs in which order, their offsets), the pair
   descriptors and the per-point index lists (Nc, and the potential's grid
   index MN for the matrix elements) depend on the geometry, the species
   and the workspace, not on the SCF step.  They used to be rebuilt every
   step and uploaded in many small synchronous copies. A batch keeps
   geometry and space for the H blocks in the arena's layout to upload
   them together. The plans live until the on-the-fly state is released (the end
   of the SCF cycle) or until the workspace, the spin count or the atom
   partition change; OPENMX_SETHAM_ONTHEFLY_PLAN_CACHE=0 rebuilds them on
   every call (the host memory of a plan is about 8 bytes per overlap
   point of the rank's pairs). */


/* the potential rows Vpot_Grid[spin] are uploaded every step: through a
   pinned staging buffer of this file's own (cudaHostRegister on the
   OpenMX-owned rows was tried first; a registration that outlives or
   partly overlaps a later allocation makes the driver refuse an unrelated
   copy with CUDA_ERROR_INVALID_VALUE -- nsV4Bz5's Force reduction on
   2026-10-09 -- so no foreign memory is pinned).  Returns the staging
   buffer, or NULL when pinned memory is not available (the rows are then
   copied as they are). */
static double *SETH_OTF_StagePotential(OpenMXHamiltonianGpuState *hamiltonian_state, int spin_count, size_t vpot_len)
{


    const size_t count = (size_t)spin_count * vpot_len;
    if (count == 0) return NULL;
    if (hamiltonian_state->potential_capacity < count) {
        OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);
        if (hamiltonian_state->potential_stage != NULL) (void)cudaFreeHost(hamiltonian_state->potential_stage);
        hamiltonian_state->potential_stage = NULL;
        hamiltonian_state->potential_capacity = 0;
        if (cudaMallocHost((void **)&hamiltonian_state->potential_stage, sizeof(double) * count) != cudaSuccess) {
            openmx_gpu_consume_oom();
            hamiltonian_state->potential_stage = NULL;
            return NULL;
        }
        hamiltonian_state->potential_capacity = count;
    }
    for (int spin = 0; spin < spin_count; spin++)
        memcpy(hamiltonian_state->potential_stage + (size_t)spin * vpot_len, Vpot_Grid[spin], sizeof(double) * vpot_len);
    return hamiltonian_state->potential_stage;
}

static int SETH_OTF_PlanCacheEnabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_SETHAM_ONTHEFLY_PLAN_CACHE, 1);
}

static void SETH_OTF_FreePlan(SetHOTFPlan *plan)
{
    if (plan->batch != NULL) {
        for (int b = 0; b < plan->batch_count; b++) {
            if (plan->batch[b].image != NULL) {
                if (plan->batch[b].image_pageable) free(plan->batch[b].image);
                else (void)cudaFreeHost(plan->batch[b].image);
            }
            free(plan->batch[b].pair_Mc_AN);
            free(plan->batch[b].pair_h_AN);
        }
        free(plan->batch);
    }
    free(plan->mc_table);
    free(plan->h_table);
    memset(plan, 0, sizeof(*plan));
}

static void SETH_OTF_FreePlans(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    SETH_OTF_FreePlan(&hamiltonian_state->plans[0]);
    SETH_OTF_FreePlan(&hamiltonian_state->plans[1]);
}

/* what one pair adds to a batch of kind (0 = matrix elements, 1 = density):
   its bytes in the workspace and the counts the batch totals carry;
   opens_atom when the pair brings its atom's orbital tile into the batch
   (the first pair of an atom in the batch) */
typedef struct {
    size_t bytes, hcount, nolg, orbs0, orbs1;
} SetHOTFPairCost;

static void SETH_OTF_PairCost(int kind, int spin_count, int Mc_AN, int h_AN, int opens_atom, int myid,
                              SetHOTFPairCost *cost)
{
    const int Gc_AN = M2G[Mc_AN], Gh_AN = natn[Gc_AN][h_AN];
    const int NO0 = Spe_Total_NO[WhatSpecies[Gc_AN]];
    const int NO1 = Spe_Total_NO[WhatSpecies[Gh_AN]];
    size_t increment = 3 * sizeof(int) + (kind == 0 ? 5 : 6) * sizeof(size_t) + sizeof(SOG_GpuPair) + 16 * 512;

    cost->nolg = (size_t)NumOLG[Mc_AN][h_AN];
    cost->hcount = Set_Hamiltonian_checked_mul((size_t)spin_count,
        Set_Hamiltonian_checked_mul((size_t)NO0, (size_t)NO1, "on-the-fly matrix", myid), "on-the-fly H", myid);
    cost->orbs0 = opens_atom ? Set_Hamiltonian_checked_mul(
        (size_t)GridN_Atom[Gc_AN], (size_t)NO0, "on-the-fly orbitals 0", myid) : 0;
    cost->orbs1 = Set_Hamiltonian_checked_mul(cost->nolg, (size_t)NO1, "on-the-fly orbitals 1", myid);
    if (kind == 0) Set_Hamiltonian_add_array_bytes(&increment, cost->hcount, sizeof(double), "on-the-fly H", myid);
    Set_Hamiltonian_add_array_bytes(&increment, cost->nolg, (kind == 0 ? 2 : 1) * sizeof(int), "on-the-fly grid indices", myid);
    Set_Hamiltonian_add_array_bytes(&increment, cost->orbs0, sizeof(float), "on-the-fly orbitals 0", myid);
    Set_Hamiltonian_add_array_bytes(&increment, cost->orbs1, sizeof(float), "on-the-fly orbitals 1", myid);
    cost->bytes = increment;
}

/* An oversized atom must not force its entire sphere into a batch.  A
   compact pair chunk evaluates both atoms only at the requested overlap
   points, in the original order.  The extra central descriptor and (for
   H) compact orbital indices are covered here, including alignment. */
static void SETH_OTF_CompactCost(int kind, int spin_count, int Mc_AN, int h_AN, size_t nolg, int myid,
                                SetHOTFPairCost *cost)
{
    const int Gc_AN = M2G[Mc_AN], Gh_AN = natn[Gc_AN][h_AN];
    const int NO0 = Spe_Total_NO[WhatSpecies[Gc_AN]];
    const int NO1 = Spe_Total_NO[WhatSpecies[Gh_AN]];
    size_t bytes = 3 * sizeof(int) + (kind == 0 ? 5 : 6) * sizeof(size_t) + 2 * sizeof(SOG_GpuPair) + 16 * 512;

    cost->nolg = nolg;
    cost->hcount = Set_Hamiltonian_checked_mul((size_t)spin_count,
        Set_Hamiltonian_checked_mul((size_t)NO0, (size_t)NO1, "compact on-the-fly matrix", myid), "compact on-the-fly H", myid);
    cost->orbs0 = Set_Hamiltonian_checked_mul(nolg, (size_t)NO0, "compact on-the-fly orbitals 0", myid);
    cost->orbs1 = Set_Hamiltonian_checked_mul(nolg, (size_t)NO1, "compact on-the-fly orbitals 1", myid);
    if (kind == 0) Set_Hamiltonian_add_array_bytes(&bytes, cost->hcount, sizeof(double), "compact on-the-fly H", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, nolg, (kind == 0 ? 3 : 1) * sizeof(int), "compact on-the-fly indices", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, cost->orbs0, sizeof(float), "compact on-the-fly orbitals 0", myid);
    Set_Hamiltonian_add_array_bytes(&bytes, cost->orbs1, sizeof(float), "compact on-the-fly orbitals 1", myid);
    cost->bytes = bytes;
}

/* The plan of kind for the current partition, workspace and spin count.
   Retain full central spheres when they fit, otherwise use compact chunks
   in overlap order.  NULL means even one compact density point cannot fit. */
static SetHOTFPlan *SETH_OTF_GetPlan(OpenMXHamiltonianGpuState *hamiltonian_state, int kind, int Cnt_kind, int spin_count, size_t payload_bytes,
                                     const unsigned int *atom_out_base, int myid)
{
    OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);

    SetHOTFPlan *plan = &hamiltonian_state->plans[kind];
    const long layout = kind == 0 ? openmx_env_long_at(OPENMX_ENV_SETHAM_OTF_DB, 0) : 0;
    const int planes = (layout == 1 || layout == 2) ? 2 : 1;
    const int resident_central = hamiltonian_state->otf.d_orbs0 != NULL;
    int pair_count = 0, batch_cap = 16, first_nolg = 0;
    size_t density_h_base = 0;
    size_t unused_h, unused_nolg, unused_orbs0, unused_orbs1;

    if (plan->ready && plan->planes == planes && plan->cnt_kind == Cnt_kind && plan->matomnum == Matomnum &&
        plan->spin_count == spin_count && plan->payload_bytes == payload_bytes &&
        plan->resident_central == resident_central) return plan;
    SETH_OTF_FreePlan(plan);
    Set_Hamiltonian_MatrixElements_CountTotals(Cnt_kind, myid, &pair_count, &unused_h, &unused_nolg,
                                               &unused_orbs0, &unused_orbs1);
    if (pair_count <= 0) return NULL;
    plan->kind = kind;
    plan->planes = planes;
    plan->cnt_kind = Cnt_kind;
    plan->matomnum = Matomnum;
    plan->spin_count = spin_count;
    plan->resident_central = resident_central;
    plan->payload_bytes = payload_bytes;
    plan->pair_count = pair_count;
    plan->mc_table = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "on-the-fly atom table", myid);
    plan->h_table = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "on-the-fly neighbor table", myid);
    {
        int q = 0;
        for (int Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
            for (int h_AN = 0; h_AN <= FNAN[M2G[Mc_AN]]; h_AN++) {
                plan->mc_table[q] = Mc_AN;
                plan->h_table[q++] = h_AN;
            }
        }
    }
    plan->batch = (SetHOTFBatch *)Set_Hamiltonian_malloc(sizeof(SetHOTFBatch) * (size_t)batch_cap, "on-the-fly batches", myid);
    for (int first = 0; first < pair_count;) {
        SetHOTFBatch *bt;
        size_t bytes = 0, h_total = 0, nolg_total = 0, orbs0_total = 0, orbs1_total = 0;
        int last = first, previous_mc = -1, compact = 0, chunk_nolg = 0;
        /* the batch: pairs in atom order while the tiles fit the workspace
           (the same accounting as the per-step path had) */
        while (first_nolg == 0 && last < pair_count) {
            const int Mc_AN = plan->mc_table[last], h_AN = plan->h_table[last];
            SetHOTFPairCost cost;
            SETH_OTF_PairCost(kind, spin_count, Mc_AN, h_AN, Mc_AN != previous_mc, myid, &cost);
            if (resident_central) {
                cost.bytes -= cost.orbs0 * sizeof(float);
                cost.orbs0 = 0;
            }
            if (planes == 2) {
                /* Only the second packed image is extra. The 16 alignment
                   slots per pair and the arena slack cover rounding. Check
                   the final layout against the actual workspace as well. */
                Set_Hamiltonian_add_array_bytes(&cost.bytes, cost.nolg, sizeof(int), "second OTF indices", myid);
                Set_Hamiltonian_add_array_bytes(&cost.bytes, cost.hcount, sizeof(double), "second OTF H", myid);
                Set_Hamiltonian_add_array_bytes(&cost.bytes, 1, 3 * sizeof(int) + 5 * sizeof(size_t) + sizeof(SOG_GpuPair),
                                                 "second OTF descriptor", myid);
            }
            if (payload_bytes - bytes < cost.bytes) break;
            bytes += cost.bytes;
            h_total += cost.hcount;
            nolg_total += cost.nolg;
            orbs0_total += cost.orbs0;
            orbs1_total += cost.orbs1;
            previous_mc = Mc_AN;
            last++;
        }
        if (last == first) {
            const int Mc_AN = plan->mc_table[first], h_AN = plan->h_table[first];
            const size_t remaining = (size_t)(NumOLG[Mc_AN][h_AN] - first_nolg);
            SetHOTFPairCost empty, point, chunk;
            size_t capacity = 0;
            SETH_OTF_CompactCost(kind, spin_count, Mc_AN, h_AN, 0, myid, &empty);
            SETH_OTF_CompactCost(kind, spin_count, Mc_AN, h_AN, 1, myid, &point);
            if (empty.bytes <= payload_bytes) capacity = (payload_bytes - empty.bytes) / (point.bytes - empty.bytes);
            if (remaining < capacity) capacity = remaining;
            if (capacity > 0 || (remaining == 0 && empty.bytes <= payload_bytes)) {
                compact = 1;
                chunk_nolg = (int)capacity;
                SETH_OTF_CompactCost(kind, spin_count, Mc_AN, h_AN, capacity, myid, &chunk);
                h_total = chunk.hcount;
                nolg_total = chunk.nolg;
                orbs0_total = chunk.orbs0;
                orbs1_total = chunk.orbs1;
                last = first + 1;
            }
        }
        if (plan->batch_count == batch_cap) {
            if (batch_cap == INT_MAX)
                Set_Hamiltonian_abort("on-the-fly plan", "too many batches", myid);
            batch_cap = batch_cap <= INT_MAX / 2 ? batch_cap * 2 : INT_MAX;
            plan->batch = (SetHOTFBatch *)realloc(plan->batch, sizeof(SetHOTFBatch) * (size_t)batch_cap);
            if (plan->batch == NULL) Set_Hamiltonian_abort("on-the-fly plan", "out of host memory", myid);
        }
        bt = &plan->batch[plan->batch_count];
        memset(bt, 0, sizeof(*bt));
        bt->first = first;
        bt->last = last;
        bt->compact_orbs0 = compact;
        bt->first_nolg = first_nolg;
        if (last == first) {
            /* a single pair beyond the workspace */
            if (kind == 1) {
                SETH_OTF_FreePlan(plan);
                return NULL;
            }
            plan->batch_count++;
            first++;
            continue;
        }
        bt->pair_count = last - first;
        bt->total_h = h_total;
        bt->total_nolg = nolg_total;
        bt->total_orbs0_tiles = orbs0_total;
        bt->total_orbs1 = orbs1_total;
        /* The image is a prefix of the device arena. */
        {
            size_t pos = 0;
#define SETH_OTF_IMG(off, type, count) \
            do { \
                pos = (pos + 511) & ~(size_t)511; \
                off = pos; \
                pos += sizeof(type) * (size_t)(count); \
            } while (0)
            SETH_OTF_IMG(bt->off_NO0, int, bt->pair_count);
            SETH_OTF_IMG(bt->off_NO1, int, bt->pair_count);
            SETH_OTF_IMG(bt->off_NOLG, int, bt->pair_count);
            SETH_OTF_IMG(bt->off_h_off, size_t, bt->pair_count);
            SETH_OTF_IMG(bt->off_nolg_off, size_t, bt->pair_count);
            SETH_OTF_IMG(bt->off_orbs0_off, size_t, bt->pair_count);
            SETH_OTF_IMG(bt->off_orbs1_off, size_t, bt->pair_count);
            SETH_OTF_IMG(bt->off_gla_off, size_t, bt->pair_count);
            if (kind == 1) SETH_OTF_IMG(bt->off_out_base, size_t, bt->pair_count);
            SETH_OTF_IMG(bt->off_pairs, SOG_GpuPair, bt->pair_count);
            if (compact) SETH_OTF_IMG(bt->off_central_pairs, SOG_GpuPair, bt->pair_count);
            SETH_OTF_IMG(bt->off_Nc, int, bt->total_nolg);
            if (kind == 0) SETH_OTF_IMG(bt->off_h_data, double, bt->total_h);
#undef SETH_OTF_IMG
            bt->image_bytes = pos;
            /* pinned: the image goes up every step, and a pageable copy of
               these tens of MiB runs at a fraction of the PCIe rate */
            if (cudaMallocHost((void **)&bt->image, pos) != cudaSuccess) {
                openmx_gpu_consume_oom();
                bt->image = (unsigned char *)Set_Hamiltonian_malloc(pos, "on-the-fly batch image", myid);
                bt->image_pageable = 1;
            }
            memset(bt->image, 0, pos);
        }
        bt->pair_Mc_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)bt->pair_count, "on-the-fly pair atoms", myid);
        bt->pair_h_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)bt->pair_count, "on-the-fly pair neighbours", myid);
        {
            int *pair_NO0 = (int *)(bt->image + bt->off_NO0);
            int *pair_NO1 = (int *)(bt->image + bt->off_NO1);
            int *pair_NOLG = (int *)(bt->image + bt->off_NOLG);
            size_t *pair_h_offset = (size_t *)(bt->image + bt->off_h_off);
            size_t *pair_nolg_offset = (size_t *)(bt->image + bt->off_nolg_off);
            size_t *pair_orbs0_offset = (size_t *)(bt->image + bt->off_orbs0_off);
            size_t *pair_orbs1_offset = (size_t *)(bt->image + bt->off_orbs1_off);
            size_t *gla_off = (size_t *)(bt->image + bt->off_gla_off);
            size_t *out_base = (kind == 1) ? (size_t *)(bt->image + bt->off_out_base) : NULL;
            SOG_GpuPair *pairs = (SOG_GpuPair *)(bt->image + bt->off_pairs);
            int *Nc_all = (int *)(bt->image + bt->off_Nc);
            size_t h_off = 0, nolg_off = 0, orbs0_off = 0, orbs1_off = 0, atom_off = 0;
            /* Density blocks use the full pair order; carry its prefix
               forward instead of rescanning all previous batches. */
            if (kind == 1) h_off = density_h_base;
            previous_mc = -1;
            for (int q = 0; q < bt->pair_count; q++) {
                const int Mc_AN = plan->mc_table[first + q], h_AN = plan->h_table[first + q];
                const int Gc_AN = M2G[Mc_AN], Gh_AN = natn[Gc_AN][h_AN], Rnh = ncn[Gc_AN][h_AN];
                const int NO0 = Spe_Total_NO[WhatSpecies[Gc_AN]];
                const int NO1 = Spe_Total_NO[WhatSpecies[Gh_AN]];
                const int NOLG = compact ? chunk_nolg : NumOLG[Mc_AN][h_AN];
                const size_t mat_size = (size_t)NO0 * (size_t)NO1;
                if (Mc_AN != previous_mc) {
                    if (resident_central && !compact) {
                        atom_off = hamiltonian_state->otf.atom_orbs0_off[Mc_AN];
                    }
                    else {
                        atom_off = orbs0_off;
                        orbs0_off += (size_t)(compact ? NOLG : GridN_Atom[Gc_AN]) * (size_t)NO0;
                    }
                    previous_mc = Mc_AN;
                }
                bt->pair_Mc_AN[q] = Mc_AN;
                bt->pair_h_AN[q] = h_AN;
                pair_NO0[q] = NO0;
                pair_NO1[q] = NO1;
                pair_NOLG[q] = NOLG;
                pair_h_offset[q] = h_off;
                pair_nolg_offset[q] = nolg_off;
                pair_orbs0_offset[q] = atom_off;
                pair_orbs1_offset[q] = orbs1_off;
                gla_off[q] = hamiltonian_state->otf.atom_gla_off[Mc_AN];
                if (out_base != NULL) out_base[q] = (size_t)atom_out_base[Mc_AN];
                pairs[q].wan = WhatSpecies[Gh_AN];
                pairs[q].no = NO1;
                pairs[q].pt0 = 0;
                pairs[q].pad = 0;
                pairs[q].out = 0;
                pairs[q].gx = Gxyz[Gh_AN][1];
                pairs[q].gy = Gxyz[Gh_AN][2];
                pairs[q].gz = Gxyz[Gh_AN][3];
                pairs[q].ax = atv[Rnh][1];
                pairs[q].ay = atv[Rnh][2];
                pairs[q].az = atv[Rnh][3];
                if (compact) {
                    SOG_GpuPair *central = (SOG_GpuPair *)(bt->image + bt->off_central_pairs);
                    central[q] = pairs[q];
                    central[q].wan = WhatSpecies[Gc_AN];
                    central[q].no = NO0;
                    central[q].gx = Gxyz[Gc_AN][1];
                    central[q].gy = Gxyz[Gc_AN][2];
                    central[q].gz = Gxyz[Gc_AN][3];
                    central[q].ax = central[q].ay = central[q].az = 0.0;
                }
                if (NOLG > 0) {
                    const int *Nc_list = GListTAtoms1[Mc_AN][h_AN] + (compact ? first_nolg : 0);
                    memcpy(Nc_all + nolg_off, Nc_list, sizeof(int) * (size_t)NOLG);
                }
                if (bt->max_no < NO0) bt->max_no = NO0;
                if (bt->max_no < NO1) bt->max_no = NO1;
                if (bt->max_nolg < NOLG) bt->max_nolg = NOLG;
                if ((size_t)INT_MAX < (size_t)spin_count * mat_size)
                    Set_Hamiltonian_abort("on-the-fly plan", "pair output exceeds INT_MAX", myid);
                if (bt->max_output_count < (int)((size_t)spin_count * mat_size))
                    bt->max_output_count = (int)((size_t)spin_count * mat_size);
                h_off += (size_t)spin_count * mat_size;
                nolg_off += (size_t)NOLG;
                orbs1_off += (size_t)NOLG * (size_t)NO1;
            }
        }
        plan->batch_count++;
        if (compact && first_nolg + chunk_nolg < NumOLG[plan->mc_table[first]][plan->h_table[first]]) {
            first_nolg += chunk_nolg;
        }
        else {
            density_h_base += bt->total_h;
            first = last;
            first_nolg = 0;
        }
    }
    plan->ready = 1;
    return plan;
}

static int SETH_OTF_ReleaseCentral(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    SetHamiltonianOnTheFlyCache *c = &hamiltonian_state->otf;
    if (!c->d_orbs0) return 0;
    OpenMXGridDeviceScope previous = OpenMX_GridDeviceEnter(&hamiltonian_state->affinity);
    (void)cudaFree(c->d_orbs0);
    c->d_orbs0 = NULL;
    free(c->atom_orbs0_off);
    c->atom_orbs0_off = NULL;
    OpenMX_GridDeviceLeave(previous);
    return 1;
}

static void Set_Hamiltonian_OTF_Release(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    SETH_OTF_ReleaseCentral(hamiltonian_state);
    OpenMXGridDeviceScope previous = OpenMX_GridDeviceEnter(&hamiltonian_state->affinity);

    SetHamiltonianOnTheFlyCache *c = &hamiltonian_state->otf;
    if (c->d_gla || c->d_mgla || c->d_cla) acc_wait_all();
    SETH_OTF_FreePlans(hamiltonian_state);
    if (c->d_gla != NULL) acc_free(c->d_gla);
    if (c->d_mgla != NULL) acc_free(c->d_mgla);
    if (c->d_cla != NULL) acc_free(c->d_cla);
    free(c->atom_gla_off);
    memset(c, 0, sizeof(*c));
    OpenMX_GridDeviceLeave(previous);
}

static int Set_Hamiltonian_OTF_Ensure(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, int Cnt_kind, int myid)
{
    OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);

    SetHamiltonianOnTheFlyCache *c = &hamiltonian_state->otf;
    size_t count = 0, off = 0;
    const int fp32_enabled = openmx_fp32_enabled();

    if (c->ready && c->cnt_kind == Cnt_kind && c->matomnum == Matomnum &&
        c->fp32_enabled == fp32_enabled && SOG_Device_Tables(hamiltonian_state->orbital_state) != NULL) return 1;
    Set_Hamiltonian_OTF_Release(hamiltonian_state);
    if (Cnt_kind != 0) return 0;
    if (!SOG_Device_Prepare(hamiltonian_state->orbital_state, atomic)) return 0;
    for (int Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) count += (size_t)GridN_Atom[M2G[Mc_AN]];
    if (count == 0) return 0;
    c->atom_gla_off = (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)(Matomnum + 1), "on-the-fly offsets", myid);
    c->d_gla = (int *)acc_malloc(sizeof(int) * count);
    c->d_mgla = (int *)acc_malloc(sizeof(int) * count);
    c->d_cla = (int *)acc_malloc(sizeof(int) * count);
    if (c->d_gla == NULL || c->d_mgla == NULL || c->d_cla == NULL) {
        Set_Hamiltonian_OTF_Release(hamiltonian_state);
        return 0;
    }
    for (int Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const size_t npts = (size_t)GridN_Atom[M2G[Mc_AN]];
        c->atom_gla_off[Mc_AN] = off;
        if (npts) {
            acc_memcpy_to_device(c->d_gla + off, GridListAtom[Mc_AN], sizeof(int) * npts);
            acc_memcpy_to_device(c->d_mgla + off, MGridListAtom[Mc_AN], sizeof(int) * npts);
            acc_memcpy_to_device(c->d_cla + off, CellListAtom[Mc_AN], sizeof(int) * npts);
        }
        off += npts;
    }
    c->gla_count = count;
    c->cnt_kind = Cnt_kind;
    c->fp32_enabled = fp32_enabled;
    c->matomnum = Matomnum;
    c->ready = 1;
    return 1;
}

/* Central spheres are small compared with the overlap tiles for all
   neighbours. Use spare room beyond the admitted workspaces and keep the
   tiles only for this grid frame. Both quadratures use the same floats. */
static void SETH_OTF_CacheCentral(OpenMXOrbitalGpuState *orbital_state, SetHamiltonianOnTheFlyCache *c,
        size_t orbital_count, size_t spare_bytes, const int *local_to_global, const int *species,
        const int *orbital_counts, const int *grid_counts, double *const *positions)
{
    const size_t cap = 128ULL * 1024ULL * 1024ULL;
    if (c->d_orbs0 || c->central_blocked || orbital_count == 0 || !SETH_OTF_PlanCacheEnabled() ||
        orbital_count > cap / sizeof(float) || orbital_count > spare_bytes / sizeof(float)) return;

    size_t *offsets = (size_t *)malloc(sizeof(*offsets) * (size_t)(c->matomnum + 1));
    if (!offsets) return;
    float *orbs = NULL;
    if (OpenMXGpuMalloc((void **)&orbs, orbital_count * sizeof(float)) != cudaSuccess) {
        openmx_gpu_consume_oom();
        free(offsets);
        return;
    }
    size_t off = 0;
    for (int mc = 1; mc <= c->matomnum; ++mc) {
        const int atom = local_to_global[mc], wan = species[atom], n = grid_counts[atom];
        const SOG_GpuPair center = {.wan = wan, .no = orbital_counts[wan],
            .gx = positions[atom][1], .gy = positions[atom][2], .gz = positions[atom][3]};
        const size_t grid = c->atom_gla_off[mc];
        offsets[mc] = off;
        SOG_Device_EvalAtomTile(orbital_state, &center, n, c->d_gla + grid, c->d_cla + grid, orbs + off);
        off += (size_t)n * (size_t)center.no;
    }
    c->atom_orbs0_off = offsets;
    c->d_orbs0 = orbs;
}

/* the batch's local grid indices for the potential: MN = mgla[Nc] */
static void Set_Hamiltonian_OTF_GridIndices(int pair_count, const int *d_NOLG, const size_t *d_nolg_off,
                                            const size_t *d_gla_off, const int *d_Nc, const int *d_mgla,
                                            int *d_MN, int *d_compact_Nc)
{
    int p;
#pragma acc parallel loop gang deviceptr(d_NOLG, d_nolg_off, d_gla_off, d_Nc, d_mgla, d_MN, d_compact_Nc)
    for (p = 0; p < pair_count; p++) {
        const int nolg = d_NOLG[p];
        const size_t noff = d_nolg_off[p], goff = d_gla_off[p];
        int k;
#pragma acc loop vector
        for (k = 0; k < nolg; k++) {
            const size_t point = noff + (size_t)k;
            d_MN[point] = d_mgla[goff + (size_t)d_Nc[point]];
            if (d_compact_Nc != NULL) d_compact_Nc[point] = k;
        }
    }
}

#include "openmx_seth_pipeline_cuda.h"

/* Validate the actual geometry before any H block can be updated. There
   must be a partition of complete pairs. Page-faulting inputs, split
   pairs and missing workspace all use the synchronous implementation. */
static size_t SETH_OTF_PlaneStride(const SetHOTFPlan *plan, size_t bytes)
{
    if (!plan || plan->kind != 0 || plan->planes != 2 || plan->batch_count < 2) return 0;
    size_t stride = 0, scratch = 0;
    int next = 0;
    for (int b = 0; b < plan->batch_count; b++) {
        const SetHOTFBatch *bt = &plan->batch[b];
        if (!bt->image || bt->image_pageable || bt->compact_orbs0 || bt->first_nolg ||
            bt->first != next || bt->last <= next || bt->last > plan->pair_count ||
            bt->last - next != bt->pair_count || !bt->image_bytes || bt->image_bytes > SIZE_MAX - 511) return 0;
        next = bt->last;
        size_t const image = (bt->image_bytes + 511) & ~(size_t)511;
        if (image > stride) stride = image;
        size_t used = 0;
        /* Include central tiles only when there is no persistent copy. */
        const size_t items[] = {bt->total_nolg, plan->resident_central ? 0 : bt->total_orbs0_tiles, bt->total_orbs1};
        const size_t widths[] = {sizeof(int), sizeof(float), sizeof(float)};
        for (int t = 0; t < 3; t++) {
            if (used > SIZE_MAX - 511) return 0;
            used = (used + 511) & ~(size_t)511;
            if (used > bytes || items[t] > (bytes - used) / widths[t]) return 0;
            used += items[t] * widths[t];
        }
        if (used > scratch) scratch = used;
    }
    return next == plan->pair_count && stride <= (bytes - scratch) / 2 ? stride : 0;
}

static void SETH_OTF_MoveH(const SetHOTFBatch *bt, double *****H, int spins, int to_image)
{
    const int *no0 = (const int *)(const void *)(bt->image + bt->off_NO0);
    const int *no1 = (const int *)(const void *)(bt->image + bt->off_NO1);
    const size_t *off = (const size_t *)(const void *)(bt->image + bt->off_h_off);
    double *image = (double *)(void *)(bt->image + bt->off_h_data);
    for (int q = 0; q < bt->pair_count; q++) {
        const int mc = bt->pair_Mc_AN[q], h = bt->pair_h_AN[q];
        for (int s = 0; s < spins; s++)
            for (int i = 0; i < no0[q]; i++) {
                double *row = H[s][mc][h][i];
                double *packed = image + off[q] + ((size_t)s * no0[q] + i) * no1[q];
                size_t bytes = sizeof(double) * (size_t)no1[q];
                if (to_image) memcpy(packed, row, bytes);
                else memcpy(row, packed, bytes);
            }
    }
}


static int Set_Hamiltonian_OnTheFly_MatrixElements(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXGridWorkspace *grid, const OpenMXAtomicViews *atomic,
                                                    const SetHamiltonianGpuTurnPlan *plan,
                                                    int Cnt_kind, int myid, const OpenMXElectronicViews *electronic)
{
  double *****H=electronic->H;

    const int spin_count = SpinP_switch == 3 ? 4 : SpinP_switch + 1;
    const size_t vpot_len = (size_t)My_NumGridC;
    const size_t vpot_count = Set_Hamiltonian_checked_mul((size_t)spin_count, vpot_len, "on-the-fly potential", myid);
    const size_t vpot_bytes = Set_Hamiltonian_array_bytes(vpot_count, sizeof(double), "on-the-fly potential", myid);
    const size_t runtime_slack = 32ULL * 1024ULL * 1024ULL;
    const size_t alignment_slack = 16 * 512;
    const int profile = SetH_ProfileEnabled();
    const size_t limit = Set_Hamiltonian_OTF_LimitBytes();
    size_t fair_bytes, workspace_bytes, payload_bytes, arena_bytes;
    int nonresident_ranks;
    int pair_count = 0, batch_count = 0, cpu_pairs = 0;
    unsigned char *arena;
    double *d_vpot;
    double start = 0.0, finish = 0.0, stamp = 0.0;
    double pack_seconds = 0.0, eval_seconds = 0.0, device_seconds = 0.0, unpack_seconds = 0.0, cpu_seconds = 0.0;
    size_t unused_h, unused_nolg, unused_orbs0, unused_orbs1;

#define SETH_OTF_PROFILE_ADD(counter) \
    do { \
        if (profile) { \
            dtime(&finish); \
            (counter) += finish - stamp; \
            stamp = finish; \
        } \
    } while (0)

    if (!openmx_env_flag_at(OPENMX_ENV_SETHAM_ONTHEFLY, 1) || !Set_Hamiltonian_MatrixElements_CudaKernel_Enabled() ||
        !plan->selected || plan->device_comm == MPI_COMM_NULL || plan->device_ranks <= 0 ||
        plan->free_bytes <= plan->reserve_bytes || Matomnum <= 0 || Cnt_kind != 0) return 0;
    nonresident_ranks = plan->device_ranks - plan->concurrent_ranks;
    if (nonresident_ranks <= 0) nonresident_ranks = plan->device_ranks;
    hamiltonian_state->otf.nonresident_ranks = nonresident_ranks;
    /* the share of the plan's free memory left beside the staged wave */
    {
        /* The budget is taken from the plan, not from cudaMemGetInfo() at
           this moment: the ranks of the first wave stage their tables while
           the on-the-fly ranks size their workspaces, so a live reading
           differs from rank to rank and from step to step (RTX 5080,
           2026-10-08: the workspace changed on 21 of 23 steps and 3 of 14
           ranks ended on the CPU).  The plan's free memory minus the wave's
           peak is what every rank sees the same way.  The workspace is
           transient (freed before the solvers run), so only a margin
           (OPENMX_SETHAM_ONTHEFLY_MARGIN_MB, default 0) is kept, not the
           plan's reserve.  This physical share is a hard bound; when it
           cannot hold even one compact overlap point the CPU takes over. */
        const size_t margin = Set_Hamiltonian_OTF_MarginBytes();
        size_t base;

        base = (plan->peak_bytes < plan->free_bytes) ? plan->free_bytes - plan->peak_bytes : 0;
        fair_bytes = (margin < base) ? (base - margin) / (size_t)nonresident_ranks : 0;
    }
    workspace_bytes = (runtime_slack + vpot_bytes < fair_bytes) ? fair_bytes - runtime_slack - vpot_bytes : 0;
    if (limit < workspace_bytes) workspace_bytes = limit;
    /* The physical free-memory share is a hard bound: a preferred floor
       must not manufacture memory when other GPU processes occupy it. */
    if (workspace_bytes <= alignment_slack) return 0;
    payload_bytes = workspace_bytes - alignment_slack;
    if (!Set_Hamiltonian_OTF_Ensure(hamiltonian_state, atomic, Cnt_kind, myid)) return 0;
    Set_Hamiltonian_MatrixElements_CountTotals(Cnt_kind, myid, &pair_count, &unused_h, &unused_nolg,
                                               &unused_orbs0, &unused_orbs1);
    if (pair_count <= 0) return 0;
    SetHamiltonianOnTheFlyCache *otf = &hamiltonian_state->otf;
    size_t central_budget = fair_bytes - runtime_slack - vpot_bytes - workspace_bytes;
    const size_t device_share = plan->total_bytes / 8 / (size_t)plan->device_ranks;
    if (device_share < central_budget) central_budget = device_share;
    SETH_OTF_CacheCentral(hamiltonian_state->orbital_state, otf, unused_orbs0, central_budget,
        M2G, WhatSpecies, atomic->species.orbitals, GridN_Atom, Gxyz);
    if (profile) {
        dtime(&start);
        stamp = start;
    }
    arena_bytes = workspace_bytes + vpot_bytes + 512;
    arena = (unsigned char *)acc_malloc(arena_bytes);
    if (arena == NULL) {
        if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
        arena = (unsigned char *)acc_malloc(arena_bytes);
    }
    if (arena == NULL) return 0;
    d_vpot = (double *)(void *)arena;
    {
        double *stage = SETH_OTF_StagePotential(hamiltonian_state, spin_count, vpot_len);
        if (stage != NULL) {
            acc_memcpy_to_device(d_vpot, stage, sizeof(double) * vpot_count);
        }
        else {
            for (int spin = 0; spin < spin_count; spin++) {
                acc_memcpy_to_device(d_vpot + (size_t)spin * vpot_len, Vpot_Grid[spin], sizeof(double) * vpot_len);
            }
        }
    }
    SETH_OTF_PROFILE_ADD(pack_seconds);
    if (2 <= level_stdout && (plan->device_rank == 0 || plan->concurrent_ranks == plan->device_rank)) {
        /* announced once, and again only when the workspace moves by more
           than a sixteenth (the plan's free memory drifts by a few MiB
           from step to step) or the wave changes; level.of.stdout 3
           announces every change */


        const size_t drift = (hamiltonian_state->me_workspace < workspace_bytes) ? workspace_bytes - hamiltonian_state->me_workspace
                                                                 : hamiltonian_state->me_workspace - workspace_bytes;
        if (hamiltonian_state->me_nonresident != nonresident_ranks || hamiltonian_state->me_workspace / 16 < drift ||
            (3 <= level_stdout && drift != 0)) {
            printf("<Set_Hamiltonian> GPU on-the-fly orbital tiles: %d rank(s) without resident tables, "
                   "%.1f MiB workspace/rank on device %d, %s evaluation\n",
                   nonresident_ranks, (double)workspace_bytes / (1024.0 * 1024.0), plan->cuda_device,
                   SOG_Device_EvalPrecisionName(hamiltonian_state->orbital_state));
            fflush(stdout);
            hamiltonian_state->me_workspace = workspace_bytes;
            hamiltonian_state->me_nonresident = nonresident_ranks;
        }
    }
    {
        SetHOTFPlan *otf_plan = SETH_OTF_GetPlan(hamiltonian_state, 0, Cnt_kind, spin_count, payload_bytes, NULL, myid);
#define SETH_OTF_SUB(ptr, type, count) \
        do { \
            pos = (pos + 511) & ~(size_t)511; \
            ptr = (type *)(void *)(arena + pos); \
            pos += sizeof(type) * (size_t)(count); \
        } while (0)
        if (otf_plan == NULL) {
            acc_free(arena);
            if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
            return 0;
        }
        const size_t origin = (vpot_bytes + 512 + 511) & ~(size_t)511;
        int pipeline = 0, committed = 0, stopped = 0, pending_mode[2] = {0, 0};
        size_t stride = 0;
        SetHOTFPipeline pipe;
        if (otf_plan->planes == 2 && openmx_env_long_at(OPENMX_ENV_SETHAM_OTF_DB, 0) == 1 && origin < arena_bytes) {
            OpenMXGpuWorkers workers;
            openmx_gpu_workers_local(&workers, OPENMX_GPU_WORKERS_MAX);
            if (workers.count == 1 && openmx_gpu_worker_device() < 0)
                stride = SETH_OTF_PlaneStride(otf_plan, arena_bytes - origin);
            if (stride) pipeline = SETH_PipeOpen(&pipe);
            if (pipeline < 0) Set_Hamiltonian_abort("on-the-fly matrix elements", "CUDA pipeline initialization failed", myid);
        }
        for (int b = 0; b < otf_plan->batch_count; b++) {
            /* A plane cannot be reused until its previous result has been
               committed. No write to H occurs from a GPU callback. */
            if (pipeline && b >= 2) {
                if (committed != b - 2) Set_Hamiltonian_abort("on-the-fly matrix elements", "invalid commit order", myid);
                if (!SETH_PipeReady(&pipe, committed)) { stopped = 1; break; }
                SETH_OTF_MoveH(&otf_plan->batch[committed], H, spin_count, 0);
                Grid_Precision_NoteKernel(pending_mode[committed & 1]);
                committed++;
                SETH_OTF_PROFILE_ADD(unpack_seconds);
            }
            const SetHOTFBatch *bt = &otf_plan->batch[b];
            const unsigned char *img = bt->image;
            const int *pair_NO0;
            const size_t *pair_orbs0_offset;
            unsigned char *dev;
            size_t pos;
            int *d_NO0, *d_NO1, *d_NOLG, *d_Nc, *d_MN, *d_compact_Nc = NULL;
            size_t *d_h_off, *d_nolg_off, *d_orbs0_off, *d_orbs1_off, *d_gla_off;
            SOG_GpuPair *d_pairs, atom_desc;
            float *d_orbs0, *d_orbs1;
            double *d_h;
            int previous_mc = -1;

            if (bt->pair_count == 0) {
                /* a single pair beyond the workspace: the host quadrature */
                SETH_OTF_PROFILE_ADD(pack_seconds);
                SetH_host_ranges(grid, Cnt_kind, electronic, 1, otf_plan->mc_table + bt->first,
                                 otf_plan->h_table + bt->first, NULL, NULL, myid);
                SETH_OTF_PROFILE_ADD(cpu_seconds);
                cpu_pairs++;
                continue;
            }
            pair_NO0 = (const int *)(const void *)(img + bt->off_NO0);
            pair_orbs0_offset = (const size_t *)(const void *)(img + bt->off_orbs0_off);
            /* The batch image is followed by the grid indices and orbital tiles. */
            pos = origin;
            dev = arena + pos + (pipeline ? (size_t)(b & 1) * stride : 0);
            d_NO0 = (int *)(void *)(dev + bt->off_NO0);
            d_NO1 = (int *)(void *)(dev + bt->off_NO1);
            d_NOLG = (int *)(void *)(dev + bt->off_NOLG);
            d_h_off = (size_t *)(void *)(dev + bt->off_h_off);
            d_nolg_off = (size_t *)(void *)(dev + bt->off_nolg_off);
            d_orbs0_off = (size_t *)(void *)(dev + bt->off_orbs0_off);
            d_orbs1_off = (size_t *)(void *)(dev + bt->off_orbs1_off);
            d_gla_off = (size_t *)(void *)(dev + bt->off_gla_off);
            d_pairs = (SOG_GpuPair *)(void *)(dev + bt->off_pairs);
            d_Nc = (int *)(void *)(dev + bt->off_Nc);
            pos += pipeline ? 2 * stride : bt->image_bytes;
            SETH_OTF_SUB(d_MN, int, bt->total_nolg);
            if (bt->compact_orbs0) SETH_OTF_SUB(d_compact_Nc, int, bt->total_nolg);
            const int use_resident_central = otf_plan->resident_central && !bt->compact_orbs0;
            if (use_resident_central) d_orbs0 = otf->d_orbs0;
            else SETH_OTF_SUB(d_orbs0, float, bt->total_orbs0_tiles);
            SETH_OTF_SUB(d_orbs1, float, bt->total_orbs1);
            d_h = (double *)(void *)(dev + bt->off_h_data);
            double *host_h = (double *)(void *)(bt->image + bt->off_h_data);
            if (arena_bytes < pos) Set_Hamiltonian_abort("on-the-fly matrix elements", "batch exceeds its workspace", myid);
            /* Each batch owns distinct H blocks when pipelining. */
            SETH_OTF_MoveH(bt, H, spin_count, 1);
            if (pipeline) {
                if (!SETH_PipeUpload(&pipe, b, dev, bt->image, bt->image_bytes)) { stopped = 1; break; }
            } else {
                acc_memcpy_to_device(dev, bt->image, bt->image_bytes);
            }
            SETH_OTF_PROFILE_ADD(pack_seconds);
            /* the orbital tiles: the central atoms' spheres, the neighbours at the overlap points */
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
            const int gathered_indices = !bt->compact_orbs0 &&
                SOG_Device_EvalPairTiles(hamiltonian_state->orbital_state, bt->pair_count, bt->max_nolg,
                                         d_pairs, d_NOLG, d_nolg_off, d_orbs1_off, d_gla_off, d_Nc,
                                         otf->d_gla, otf->d_cla, d_orbs1, otf->d_mgla, d_MN);
            acc_wait_all();
            SETH_OTF_PROFILE_ADD(eval_seconds);
            {
                if (!gathered_indices)
                    Set_Hamiltonian_OTF_GridIndices(bt->pair_count, d_NOLG, d_nolg_off, d_gla_off,
                                                   d_Nc, otf->d_mgla, d_MN, d_compact_Nc);
                const int precision_mode = Grid_Precision_Kernel();
                const int status = pipeline ?
                    openmx_seth_launch_matrix(pipe.compute, bt->pair_count, spin_count, vpot_len, GridVol,
                    bt->max_no, bt->max_output_count, d_NO0, d_NO1, d_NOLG, d_MN,
                    bt->compact_orbs0 ? d_compact_Nc : d_Nc, d_h_off, d_nolg_off,
                    d_orbs0_off, d_orbs1_off, d_orbs0, d_orbs1, d_vpot, d_h, precision_mode) :
                    Set_Hamiltonian_Cuda_MatrixElements(bt->pair_count, spin_count, vpot_len, GridVol,
                    bt->max_no, bt->max_output_count, d_NO0, d_NO1, d_NOLG, d_MN,
                    bt->compact_orbs0 ? d_compact_Nc : d_Nc, d_h_off, d_nolg_off,
                    d_orbs0_off, d_orbs1_off, d_orbs0, d_orbs1, d_vpot, d_h, precision_mode);
                SETH_OTF_PROFILE_ADD(device_seconds);
                if (status < 0) Set_Hamiltonian_abort("on-the-fly matrix elements", "unrecoverable CUDA failure", myid);
                if (pipeline) {
                    if (status || !SETH_PipeReadback(&pipe, b, host_h, d_h, sizeof(double) * bt->total_h)) {
                        stopped = 1;
                        break;
                    }
                    pending_mode[b & 1] = precision_mode;
                }
                else if (status == 0) {
                    Grid_Precision_NoteKernel(precision_mode);
                    acc_memcpy_from_device(host_h, d_h, sizeof(double) * bt->total_h);
                    SETH_OTF_MoveH(bt, H, spin_count, 0);
                }
                else {
                    /* the batch failed on the device and committed nothing:
                       its pairs (or the point chunk of its pair) on the host */
                    const int n = bt->last - bt->first;
                    int *range = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)(2 * (n > 0 ? n : 1)),
                                                               "on-the-fly host ranges", myid);
                    for (int q = 0; q < n; q++) {
                        const int Mc_AN = otf_plan->mc_table[bt->first + q], h_AN = otf_plan->h_table[bt->first + q];
                        range[q] = bt->first_nolg;
                        range[n + q] = bt->compact_orbs0 ? (int)bt->total_nolg : NumOLG[Mc_AN][h_AN];
                    }
                    SetH_host_ranges(grid, Cnt_kind, electronic, n, otf_plan->mc_table + bt->first,
                                     otf_plan->h_table + bt->first, range, range + n, myid);
                    free(range);
                    cpu_pairs += bt->pair_count;
                    SETH_OTF_PROFILE_ADD(cpu_seconds);
                }
            }
            SETH_OTF_PROFILE_ADD(unpack_seconds);
            batch_count++;
        }
        if (pipeline) {
            while (!stopped && committed < otf_plan->batch_count) {
                if (!SETH_PipeReady(&pipe, committed)) { stopped = 1; break; }
                SETH_OTF_MoveH(&otf_plan->batch[committed], H, spin_count, 0);
                Grid_Precision_NoteKernel(pending_mode[committed & 1]);
                committed++;
            }
            if (!SETH_PipeClose(&pipe))
                Set_Hamiltonian_abort("on-the-fly matrix elements", "could not drain the CUDA pipeline", myid);
            SETH_OTF_PROFILE_ADD(unpack_seconds);
            if (stopped) {
                /* Everything after the committed prefix still has its
                   original host H. Do not rerun a partially applied batch. */
                if (committed >= otf_plan->batch_count || cudaDeviceSynchronize() != cudaSuccess)
                    Set_Hamiltonian_abort("on-the-fly matrix elements", "unrecoverable transfer failure", myid);
                const int first = otf_plan->batch[committed].first;
                cpu_pairs = otf_plan->pair_count - first;
                SetH_host_ranges(grid, Cnt_kind, electronic, cpu_pairs, otf_plan->mc_table + first,
                                 otf_plan->h_table + first, NULL, NULL, myid);
                batch_count = committed;
                SETH_OTF_PROFILE_ADD(cpu_seconds);
            }
        }
#undef SETH_OTF_SUB
        if (!SETH_OTF_PlanCacheEnabled()) SETH_OTF_FreePlan(otf_plan);
    }
    acc_free(arena);
    if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
    SETH_OTF_PROFILE_ADD(device_seconds);
    if (profile) {
        dtime(&finish);
        fprintf(stderr, "SETHOTFPROF id=%d batches=%d cpu_pairs=%d workspace_mib=%.1f central_mib=%.1f "
                        "pack=%.3f eval=%.3f device=%.3f unpack=%.3f cpu=%.3f total=%.3f\n",
                myid, batch_count, cpu_pairs, (double)workspace_bytes / (1024.0 * 1024.0),
                otf->d_orbs0 ? (double)unused_orbs0 * sizeof(float) / (1024.0 * 1024.0) : 0.0,
                pack_seconds, eval_seconds, device_seconds, unpack_seconds, cpu_seconds, finish - start);
    }
#undef SETH_OTF_PROFILE_ADD
    return 1;
}


/* the end of an SCF cycle: the on-the-fly state (the atoms' sphere indices,
   the species' tables) goes, so the forces find the device memory free
   (RTX 5080, 2026-10-08: Force3's kernel launch had 207 MB left) */
void Set_Hamiltonian_OnTheFly_EndCycle(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    Set_Hamiltonian_OTF_Release(hamiltonian_state);
    SOG_Device_ReleaseAll(hamiltonian_state->orbital_state);
}

/* ---- the density on the grid from the same on-the-fly tiles ---------- */

int Set_Hamiltonian_OnTheFly_DensityPossible(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, int Cnt_kind, int myid)
{
    if (!openmx_env_flag_at(OPENMX_ENV_SETHAM_ONTHEFLY, 1) || Cnt_kind != 0 || Matomnum <= 0) return 0;
    return Set_Hamiltonian_OTF_Ensure(hamiltonian_state, atomic, Cnt_kind, myid);
}

size_t Set_Hamiltonian_MatrixElements_TotalH(int Cnt_kind, int myid)
{
    int pair_count = 0;
    size_t total_h = 0, total_nolg, total_orbs0, total_orbs1;

    Set_Hamiltonian_MatrixElements_CountTotals(Cnt_kind, myid, &pair_count, &total_h, &total_nolg,
                                               &total_orbs0, &total_orbs1);
    return total_h;
}
