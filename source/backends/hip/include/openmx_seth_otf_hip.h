/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

/* ---------------------------------------------------------------------
   On-the-fly matrix elements (port of the NVIDIA version's
   Set_Hamiltonian_OnTheFly_MatrixElements): a rank whose orbital tables
   are not resident on the device evaluates, batch by batch of its atoms,
   the central atoms' orbitals over their spheres and the neighbours'
   orbitals at the overlap points on the device (orbs_otf_hip.cu), gathers
   the potential there from the grid uploaded once per call, and runs the
   same matrix-element kernel; only the potential and the H blocks travel.
   The device holds the atoms' sphere lists (a few MiB) and one batch
   arena of OPENMX_SETHAM_ONTHEFLY_MB (default 256).
   OPENMX_SETHAM_ONTHEFLY=0 turns it off.
   --------------------------------------------------------------------- */
int Set_Hamiltonian_Hip_MatrixElements_Device(
    int pair_count, int spin_count, int max_output_count, int max_no, int max_nolg, size_t total_h,
    size_t total_nolg,
    const int *d_no0, const int *d_no1, const int *d_nolg,
    const size_t *d_hoff, const size_t *d_noff,
    const size_t *d_o0off, const size_t *d_o1off, const int *d_nc,
    const double *d_vpot, const float *d_o0, const float *d_o1, double *d_h);


static void SetH_OTF_ReleasePlans(OpenMXHamiltonianGpuState *hamiltonian_state);

static void SetH_OTF_DropCentral(SetHamOTFState *state)
{
    if (state->central_orbitals) (void)hipFree(state->central_orbitals);
    state->central_orbitals = NULL;
    state->central_bytes = 0;
    state->central_ready = 0;
    state->central_blocked = 1;
}

/* the device side of the on-the-fly state (the sphere indices); the batch
   plans, host memory of this geometry, stay (DemoteResidency) */
static void Set_Hamiltonian_OTF_ReleaseDevice(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    OpenMXGridDeviceScope previous = OpenMX_GridDeviceEnter(&hamiltonian_state->affinity);

    SetHamOTFState *st = &hamiltonian_state->otf;

    const int have_device = st->d_gla || st->d_cla || st->d_mgla;
    if (have_device) (void)hipDeviceSynchronize();
    SetH_OTF_DropCentral(st);
    if (st->d_gla != NULL) hipFree(st->d_gla);
    if (st->d_cla != NULL) hipFree(st->d_cla);
    if (st->d_mgla != NULL) hipFree(st->d_mgla);
    if (have_device) (void)hipGetLastError();
    free(st->atom_sph);
    memset(st, 0, sizeof(*st));
    OpenMX_GridDeviceLeave(previous);
}

/* the whole on-the-fly state with the plans and their page-locked host
   memory: at a new geometry (Set_Orbitals_Grid), at the end of the SCF
   cycle and at the run boundary (Free_Arrays) */
void Set_Hamiltonian_OTF_Release(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    SetH_OTF_ReleasePlans(hamiltonian_state);
    Set_Hamiltonian_OTF_ReleaseDevice(hamiltonian_state);
}

/* the end of an SCF cycle (the NVIDIA version's hook of the same name):
   the on-the-fly state and the PAO tables of the tiles go, so that the
   forces find the device memory free; a later Set_Density_Grid or the next
   geometry rebuilds them */
void Set_Hamiltonian_OnTheFly_EndCycle(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    Set_Hamiltonian_OTF_Release(hamiltonian_state);
    Set_Orbitals_Grid_OTF_Release(hamiltonian_state->orbital_state);
}

/* the device bytes of the on-the-fly state of this rank */
static size_t Set_Hamiltonian_OTF_DeviceBytes(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    const SetHamOTFState *st = &hamiltonian_state->otf;
    size_t bytes = OTF_Orbitals_Bytes(hamiltonian_state->orbital_state);

    if (st->d_gla != NULL) bytes += 3 * sizeof(int) * st->sph_total;
    return bytes + st->central_bytes;
}

/* The on-the-fly tiles hold no tables (a few MiB of sphere indices and a
   transient arena), so every rank may take them, as every rank enters the
   NVIDIA version's GPU scheduler; OPENMX_SETHAM_GPU_KOWNER_ONLY=1 keeps
   them to the ranks selected for the table path (one per k-point group). */
static int Set_Hamiltonian_OTF_Rank_Selected(void)
{
    return openmx_env_flag_at(OPENMX_ENV_SETHAM_GPU_KOWNER_ONLY, 0)
        ? Set_Hamiltonian_OpenMP_Rank_Selected : 1;
}

static int Set_Hamiltonian_OTF_Enabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_SETHAM_ONTHEFLY, 1);
}

/* the arena budget of a batch: OPENMX_SETHAM_ONTHEFLY_MB (default 256) for
   the matrix elements (kind 0); the density (kind 1) takes
   OPENMX_SETDEN_ONTHEFLY_MB when it is set, else the same value */
static size_t Set_Hamiltonian_OTF_Budget(int kind)
{
    size_t h = openmx_env_mib_bytes_at(OPENMX_ENV_SETHAM_ONTHEFLY_MB, 256);
    size_t d = openmx_env_mib_bytes_at(OPENMX_ENV_SETDEN_ONTHEFLY_MB, h / (1024ULL * 1024ULL));
    const size_t minimum = 32ULL * 1024ULL * 1024ULL;
    return kind == 1 ? (d < minimum ? minimum : d) : (h < minimum ? minimum : h);
}

/* the spheres of the local atoms on the device, once per geometry */
static int Set_Hamiltonian_OTF_Ensure(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic)
{
    OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);

    SetHamOTFState *st = &hamiltonian_state->otf;
    int *gla = NULL, *cla = NULL, *mgla = NULL;
    int Mc_AN, ok = 0;

    const int double_float = OTF_Orbitals_DoubleFloat(hamiltonian_state->orbital_state);
    if (st->ready && st->matomnum == Matomnum) {
        if (st->double_float != double_float) {
            SetH_OTF_DropCentral(st);
            st->central_blocked = 0;
            st->double_float = double_float;
        }
        return 1;
    }
    Set_Hamiltonian_OTF_ReleaseDevice(hamiltonian_state);
    st->matomnum = Matomnum;
    st->double_float = double_float;
    st->atom_sph = (size_t *)malloc(sizeof(size_t) * (size_t)(Matomnum + 2));
    if (st->atom_sph == NULL) return 0;
    st->sph_total = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        st->atom_sph[Mc_AN] = st->sph_total;
        st->sph_total += (size_t)GridN_Atom[M2G[Mc_AN]];
    }
    gla = (int *)malloc(sizeof(int) * (st->sph_total ? st->sph_total : 1));
    cla = (int *)malloc(sizeof(int) * (st->sph_total ? st->sph_total : 1));
    mgla = (int *)malloc(sizeof(int) * (st->sph_total ? st->sph_total : 1));
    if (gla == NULL || cla == NULL || mgla == NULL) goto done;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        const size_t base = st->atom_sph[Mc_AN];
        int Nc;

        for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {
            gla[base + (size_t)Nc] = GridListAtom[Mc_AN][Nc];
            cla[base + (size_t)Nc] = CellListAtom[Mc_AN][Nc];
            mgla[base + (size_t)Nc] = MGridListAtom[Mc_AN][Nc];
        }
    }
    if (hipMalloc((void **)&st->d_gla, sizeof(int) * (st->sph_total ? st->sph_total : 1)) != hipSuccess ||
        hipMalloc((void **)&st->d_cla, sizeof(int) * (st->sph_total ? st->sph_total : 1)) != hipSuccess ||
        hipMalloc((void **)&st->d_mgla, sizeof(int) * (st->sph_total ? st->sph_total : 1)) != hipSuccess ||
        hipMemcpy(st->d_gla, gla, sizeof(int) * st->sph_total, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(st->d_cla, cla, sizeof(int) * st->sph_total, hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(st->d_mgla, mgla, sizeof(int) * st->sph_total, hipMemcpyHostToDevice) != hipSuccess)
        goto done;
    st->ready = 1;
    ok = 1;

done:
    free(gla);
    free(cla);
    free(mgla);
    if (!ok) Set_Hamiltonian_OTF_ReleaseDevice(hamiltonian_state);
    return ok;
}

#define SETH_OTF_ALIGN(x) (((x) + (size_t)255) & ~(size_t)255)

/* The free-memory test and the allocation of an on-the-fly arena as one
   step among the processes of the node (under the lock of the device
   probe, set_hip_default_device_from_local_rank.c): ranks that allocate at
   the same moment then each see the others' arenas and all keep the
   reserve.  NULL when the device has no room (or the allocation fails). */
static void *SetH_OTF_LockedAlloc(size_t bytes, size_t reserve, size_t *free_out)
{
    char path[64];
    int fd;
    void *p = NULL;
    size_t free_bytes = 0, total_bytes = 0;

    snprintf(path, sizeof(path), "/tmp/.openmx_gpu_probe.%ld", (long)getuid());
    fd = open(path, O_CREAT | O_RDWR, 0600);   /* closed right after the lock */
    if (0 <= fd) {
        while (flock(fd, LOCK_EX) != 0 && errno == EINTR);
    }
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess &&
        reserve <= free_bytes && bytes <= free_bytes - reserve) {
        if (hipMalloc(&p, bytes) != hipSuccess) p = NULL;
    }
    (void)hipGetLastError();
    if (0 <= fd) {
        (void)flock(fd, LOCK_UN);
        (void)close(fd);
    }
    if (free_out != NULL) *free_out = free_bytes;
    return p;
}

/* the device bytes of a batch of atoms [a0, a1): the meta image, the H
   blocks, the potential at the overlap points and the two orbital tiles */
static void Set_Hamiltonian_OTF_BatchSizes(int a0, int a1, int spin_count, size_t *image_bytes, size_t *h_count,
                                           size_t *nolg_count, size_t *o0_count, size_t *o1_count, int *pair_count,
                                           int *max_nolg, int *max_sphere, int *max_output)
{
    size_t na = 0, np = 0, bn = 0, bo0 = 0, bo1 = 0, bh = 0;
    int Mc_AN;

    *max_nolg = 0;
    *max_sphere = 0;
    *max_output = 0;
    for (Mc_AN = a0; Mc_AN < a1; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        const int NO0 = Spe_Total_NO[WhatSpecies[Gc_AN]];
        int h_AN;

        na++;
        bo0 += (size_t)GridN_Atom[Gc_AN] * (size_t)NO0;
        if (*max_sphere < GridN_Atom[Gc_AN]) *max_sphere = GridN_Atom[Gc_AN];
        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            const int NO1 = Spe_Total_NO[WhatSpecies[natn[Gc_AN][h_AN]]];
            const int NOLG = NumOLG[Mc_AN][h_AN];

            np++;
            bn += (size_t)NOLG;
            bo1 += (size_t)NOLG * (size_t)NO1;
            bh += (size_t)spin_count * (size_t)NO0 * (size_t)NO1;
            if (*max_nolg < NOLG) *max_nolg = NOLG;
            if (*max_output < spin_count * NO0 * NO1) *max_output = spin_count * NO0 * NO1;
        }
    }
    *image_bytes = SETH_OTF_ALIGN(na * sizeof(OTF_Atom)) + SETH_OTF_ALIGN(na * sizeof(int)) +
                   3 * SETH_OTF_ALIGN(na * sizeof(size_t)) + SETH_OTF_ALIGN(np * sizeof(OTF_Atom)) +
                   SETH_OTF_ALIGN(np * sizeof(int)) + 3 * SETH_OTF_ALIGN(np * sizeof(size_t)) +
                   2 * SETH_OTF_ALIGN(np * sizeof(int)) + 2 * SETH_OTF_ALIGN(np * sizeof(size_t)) +
                   SETH_OTF_ALIGN(bn * sizeof(int)) + SETH_OTF_ALIGN(bh * sizeof(double));
    *h_count = bh;
    *nolg_count = bn;
    *o0_count = bo0;
    *o1_count = bo1;
    *pair_count = (int)np;
}

/* ---------------------------------------------------------------------
   Cached batch plans and page-locked transfers of the on-the-fly tiles
   (the NVIDIA version's SETH_OTF_GetPlan and its pinned staging).  The
   batches, their descriptors (the atoms and pairs, their point counts and
   offsets) and the overlap-point lists depend on the geometry, the species
   and the budget only, not on the SCF step: they are built once per
   geometry, the point lists of all the rank's pairs in one array.  Per call
   only the H (or DM) blocks are packed, in one page-locked array for the
   whole rank, and every transfer runs from page-locked memory: per batch
   the descriptors, the batch's slice of the point lists and of the H/DM
   blocks go up, and the results come back into the same H array (or
   through a page-locked bounce buffer into Tmp_Den_Grid).
   OPENMX_SETHAM_ONTHEFLY_PLAN_CACHE=0 rebuilds the plan in every call;
   OPENMX_SETHAM_ONTHEFLY_PINNED_MB (default 1024) caps the page-locked
   bytes of a rank, beyond which pageable memory is used.
   --------------------------------------------------------------------- */


/* the overlap points of all the rank's pairs (GListTAtoms1, atom and
   neighbour order) and the first point of every atom */


static int SetH_OTF_PlanCacheEnabled(void)
{
    return openmx_env_flag_at(OPENMX_ENV_SETHAM_ONTHEFLY_PLAN_CACHE, 1);
}

static size_t SetH_OTF_ArenaBytes(const SetHamOTFState *state, const SetHOTFPlan *plan)
{
    return state->central_orbitals ? plan->arena_without_central : plan->arena_bytes;
}

/* Keep one set of central sphere values per grid frame for both quadratures.
   The optional allocation leaves room for the transient tiles and their
   reserve. If another rank uses that room, retry without the cache. */
static unsigned char *SetH_OTF_AllocateArena(OpenMXHamiltonianGpuState *hamiltonian_state,
    const SetHOTFPlan *plan, size_t tail, size_t *arena_bytes, size_t *free_bytes)
{
    const size_t reserve = (size_t)256 * 1024 * 1024;
    const size_t central_cap = (size_t)128 * 1024 * 1024;
    SetHamOTFState *state = &hamiltonian_state->otf;
    if (!state->central_orbitals && !state->central_blocked && !hamiltonian_state->residency_demoted &&
        SetH_OTF_PlanCacheEnabled() && plan->central_values &&
        plan->central_values <= central_cap / sizeof(float)) {
        const size_t bytes = plan->central_values * sizeof(float);
        state->central_orbitals = (float *)SetH_OTF_LockedAlloc(
            bytes, reserve + plan->arena_without_central + tail, NULL);
        if (state->central_orbitals) state->central_bytes = bytes;
        else state->central_blocked = 1;
    }
    *arena_bytes = SetH_OTF_ArenaBytes(state, plan);
    unsigned char *arena = SetH_OTF_LockedAlloc(*arena_bytes + tail, reserve, free_bytes);
    if (!arena && state->central_orbitals) {
        SetH_OTF_DropCentral(state);
        *arena_bytes = plan->arena_bytes;
        arena = SetH_OTF_LockedAlloc(*arena_bytes + tail, reserve, free_bytes);
    }
    return arena;
}

static float *SetH_OTF_CentralTile(OpenMXHamiltonianGpuState *hamiltonian_state,
    const SetHOTFBatch *batch, unsigned char *arena)
{
    const SetHamOTFState *state = &hamiltonian_state->otf;
    float *tile = state->central_orbitals ? state->central_orbitals + batch->central_first
                                         : (float *)(void *)(arena + batch->o_o0);
    if (state->central_ready) return tile;
    if (OTF_Orbitals_Eval(hamiltonian_state->orbital_state, NULL, batch->na, batch->max_sphere,
                          (const OTF_Atom *)(void *)(arena + batch->o_a_items),
                          (const int *)(void *)(arena + batch->o_a_npts),
                          (const size_t *)(void *)(arena + batch->o_a_ioff),
                          (const size_t *)(void *)(arena + batch->o_a_ooff),
                          (const size_t *)(void *)(arena + batch->o_a_soff), NULL, state->d_gla, state->d_cla,
                          tile) != 0) return NULL;
    return tile;
}

/* page-locked while the rank's page-locked bytes stay within the cap, else
   pageable; NULL only when both fail */
static void *SetH_OTF_HostAlloc(OpenMXHamiltonianGpuState *hamiltonian_state, size_t bytes, int *pinned)
{
    const size_t cap = openmx_env_mib_bytes_at(OPENMX_ENV_SETHAM_ONTHEFLY_PINNED_MB, 1024);
    void *p = NULL;

    if (bytes == 0) bytes = 1;
    *pinned = 0;
    if (hamiltonian_state->pinned_bytes <= cap && bytes <= cap - hamiltonian_state->pinned_bytes) {
        OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);
        if (hipHostMalloc(&p, bytes, 0) == hipSuccess && p != NULL) {
            *pinned = 1;
            hamiltonian_state->pinned_bytes += bytes;
            return p;
        }
        (void)hipGetLastError();
        p = NULL;
    }
    return malloc(bytes);
}

static void SetH_OTF_HostFree(OpenMXHamiltonianGpuState *hamiltonian_state, void *p, int pinned, size_t bytes)
{
    if (p == NULL) return;
    if (bytes == 0) bytes = 1;
    if (pinned) {
        (void)hipHostFree(p);
        (void)hipGetLastError();
        hamiltonian_state->pinned_bytes = (bytes <= hamiltonian_state->pinned_bytes) ? hamiltonian_state->pinned_bytes - bytes : 0;
    }
    else free(p);
}

static void SetH_OTF_FreePlan(OpenMXHamiltonianGpuState *hamiltonian_state, SetHOTFPlan *pl)
{
    int b;

    if (pl->batch != NULL) {
        for (b = 0; b < pl->batch_count; b++)
            SetH_OTF_HostFree(hamiltonian_state, pl->batch[b].desc, pl->batch[b].desc_pinned, pl->batch[b].o_nc);
        free(pl->batch);
    }
    SetH_OTF_HostFree(hamiltonian_state, pl->dyn, pl->dyn_pinned, sizeof(double) * pl->dyn_count);
    SetH_OTF_HostFree(hamiltonian_state, pl->bounce, pl->bounce_pinned, sizeof(double) * pl->bounce_count);
    memset(pl, 0, sizeof(*pl));
}

/* the plans and the point lists: with a new geometry (Set_Orbitals_Grid)
   and whenever the on-the-fly state goes */
static void SetH_OTF_ReleasePlans(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    OpenMXGridDeviceScope previous = OpenMX_GridDeviceEnter(&hamiltonian_state->affinity);

    SetH_OTF_FreePlan(hamiltonian_state, &hamiltonian_state->plans[0]);
    SetH_OTF_FreePlan(hamiltonian_state, &hamiltonian_state->plans[1]);
    SetH_OTF_HostFree(hamiltonian_state, hamiltonian_state->static_plan.nc, hamiltonian_state->static_plan.nc_pinned, sizeof(int) * hamiltonian_state->static_plan.nc_count);
    free(hamiltonian_state->static_plan.atom_nc);
    SetH_OTF_HostFree(hamiltonian_state, hamiltonian_state->static_plan.vstage, hamiltonian_state->static_plan.vstage_pinned,
                      sizeof(double) * hamiltonian_state->static_plan.vstage_count);
    memset(&hamiltonian_state->static_plan, 0, sizeof(hamiltonian_state->static_plan));
    OpenMX_GridDeviceLeave(previous);
}

static int SetH_OTF_EnsureStatic(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    size_t count = 0;
    int Mc_AN;

    if (hamiltonian_state->static_plan.ready && hamiltonian_state->static_plan.matomnum == Matomnum) return 1;
    SetH_OTF_ReleasePlans(hamiltonian_state);
    hamiltonian_state->static_plan.atom_nc = (size_t *)malloc(sizeof(size_t) * (size_t)(Matomnum + 2));
    if (hamiltonian_state->static_plan.atom_nc == NULL) return 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        int h_AN;

        hamiltonian_state->static_plan.atom_nc[Mc_AN] = count;
        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) count += (size_t)NumOLG[Mc_AN][h_AN];
    }
    hamiltonian_state->static_plan.atom_nc[Matomnum + 1] = count;
    hamiltonian_state->static_plan.nc = (int *)SetH_OTF_HostAlloc(hamiltonian_state, sizeof(int) * count, &hamiltonian_state->static_plan.nc_pinned);
    if (hamiltonian_state->static_plan.nc == NULL) {
        SetH_OTF_ReleasePlans(hamiltonian_state);
        return 0;
    }
    hamiltonian_state->static_plan.nc_count = count;
    count = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        int h_AN;

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            const int NOLG = NumOLG[Mc_AN][h_AN];
            if (0 < NOLG) memcpy(hamiltonian_state->static_plan.nc + count, GListTAtoms1[Mc_AN][h_AN], sizeof(int) * (size_t)NOLG);
            count += (size_t)NOLG;
        }
    }
    hamiltonian_state->static_plan.matomnum = Matomnum;
    hamiltonian_state->static_plan.ready = 1;
    return 1;
}

/* the device bytes of a batch of kind 0 (matrix elements: the potential at
   the overlap points) or 1 (density: the density of the atoms' spheres) */
static size_t SetH_OTF_KindBatchBytes(int kind, int a0, int a1, int spin_count)
{
    size_t image, bh, bn, bo0, bo1, sph = 0;
    int np, mn, ms, mo, a;

    Set_Hamiltonian_OTF_BatchSizes(a0, a1, spin_count, &image, &bh, &bn, &bo0, &bo1, &np, &mn, &ms, &mo);
    if (kind == 0)
        return image + SETH_OTF_ALIGN((size_t)spin_count * bn * sizeof(double)) + SETH_OTF_ALIGN(bo0 * sizeof(float)) +
               SETH_OTF_ALIGN(bo1 * sizeof(float));
    for (a = a0; a < a1; a++) sph += (size_t)GridN_Atom[M2G[a]];
    return image + SETH_OTF_ALIGN((size_t)np * sizeof(size_t)) + SETH_OTF_ALIGN((size_t)spin_count * sph * sizeof(double)) +
           SETH_OTF_ALIGN(bo0 * sizeof(float)) + SETH_OTF_ALIGN(bo1 * sizeof(float));
}

/* the plan of kind 0 or 1 for this geometry, NULL when the host memory for
   it cannot be had */
static SetHOTFPlan *SetH_OTF_GetPlan(OpenMXHamiltonianGpuState *hamiltonian_state, int kind, int spin_count)
{
    SetHOTFPlan *pl = &hamiltonian_state->plans[kind];
    const SetHamOTFState *st = &hamiltonian_state->otf;
    const size_t budget = Set_Hamiltonian_OTF_Budget(kind);
    int *first = NULL;
    int count = 0, Mc_AN, b;
    size_t dyn_at = 0, max_bounce = 0;

    if (pl->valid && pl->matomnum == Matomnum && pl->spin_count == spin_count && pl->budget == budget) return pl;
    SetH_OTF_FreePlan(hamiltonian_state, pl);
    if (!SetH_OTF_EnsureStatic(hamiltonian_state)) return NULL;

    /* the batches: consecutive atoms while their arena fits the budget,
       at least one atom each */
    first = (int *)malloc(sizeof(int) * (size_t)(Matomnum + 2));
    if (first == NULL) return NULL;
    Mc_AN = 1;
    while (Mc_AN <= Matomnum) {
        int a1 = Mc_AN + 1;

        while (a1 <= Matomnum && SetH_OTF_KindBatchBytes(kind, Mc_AN, a1 + 1, spin_count) <= budget) a1++;
        first[count++] = Mc_AN;
        Mc_AN = a1;
    }
    first[count] = Matomnum + 1;
    pl->batch = (SetHOTFBatch *)calloc((size_t)count, sizeof(SetHOTFBatch));
    if (pl->batch == NULL) {
        free(first);
        return NULL;
    }
    pl->batch_count = count;
    pl->kind = kind;
    pl->matomnum = Matomnum;
    pl->spin_count = spin_count;
    pl->budget = budget;

    for (b = 0; b < count; b++) {
        SetHOTFBatch *bt = &pl->batch[b];
        size_t image_bytes, pos = 0, h_at = 0, n_at = 0, o0_at = 0, o1_at = 0, s_at = 0;
        int ia = 0, ip = 0;
        OTF_Atom *a_items, *p_items;
        int *a_npts, *p_npts, *no0, *no1;
        size_t *a_ioff, *a_ooff, *a_soff, *p_ioff, *p_ooff, *p_soff, *hoff, *o0off, *denoff = NULL;

        bt->a0 = first[b];
        bt->a1 = first[b + 1];
        bt->na = bt->a1 - bt->a0;
        Set_Hamiltonian_OTF_BatchSizes(bt->a0, bt->a1, spin_count, &image_bytes, &bt->bh, &bt->bn, &bt->bo0,
                                       &bt->bo1, &bt->np, &bt->max_nolg, &bt->max_sphere, &bt->max_output);
        for (Mc_AN = bt->a0; Mc_AN < bt->a1; Mc_AN++) bt->sph += (size_t)GridN_Atom[M2G[Mc_AN]];
        bt->dyn_first = dyn_at;
        bt->nc_first = hamiltonian_state->static_plan.atom_nc[bt->a0];
        bt->sph_first = st->atom_sph[bt->a0];
        bt->central_first = pl->central_values;
        pl->central_values += bt->bo0;
#define SETH_OTF_SEC(off, bytes) do { (off) = pos; pos += SETH_OTF_ALIGN(bytes); } while (0)
        SETH_OTF_SEC(bt->o_a_items, (size_t)bt->na * sizeof(OTF_Atom));
        SETH_OTF_SEC(bt->o_a_npts, (size_t)bt->na * sizeof(int));
        SETH_OTF_SEC(bt->o_a_ioff, (size_t)bt->na * sizeof(size_t));
        SETH_OTF_SEC(bt->o_a_ooff, (size_t)bt->na * sizeof(size_t));
        SETH_OTF_SEC(bt->o_a_soff, (size_t)bt->na * sizeof(size_t));
        SETH_OTF_SEC(bt->o_p_items, (size_t)bt->np * sizeof(OTF_Atom));
        SETH_OTF_SEC(bt->o_p_npts, (size_t)bt->np * sizeof(int));
        SETH_OTF_SEC(bt->o_p_ioff, (size_t)bt->np * sizeof(size_t));
        SETH_OTF_SEC(bt->o_p_ooff, (size_t)bt->np * sizeof(size_t));
        SETH_OTF_SEC(bt->o_p_soff, (size_t)bt->np * sizeof(size_t));
        SETH_OTF_SEC(bt->o_no0, (size_t)bt->np * sizeof(int));
        SETH_OTF_SEC(bt->o_no1, (size_t)bt->np * sizeof(int));
        SETH_OTF_SEC(bt->o_hoff, (size_t)bt->np * sizeof(size_t));
        SETH_OTF_SEC(bt->o_o0off, (size_t)bt->np * sizeof(size_t));
        if (kind == 1) SETH_OTF_SEC(bt->o_denoff, (size_t)bt->np * sizeof(size_t));
        SETH_OTF_SEC(bt->o_nc, bt->bn * sizeof(int));
        SETH_OTF_SEC(bt->o_dyn, bt->bh * sizeof(double));
        /* device only */
        if (kind == 0) SETH_OTF_SEC(bt->o_vb, (size_t)spin_count * bt->bn * sizeof(double));
        else SETH_OTF_SEC(bt->o_den, (size_t)spin_count * bt->sph * sizeof(double));
        SETH_OTF_SEC(bt->o_o1, bt->bo1 * sizeof(float));
        SETH_OTF_SEC(bt->o_o0, bt->bo0 * sizeof(float));
#undef SETH_OTF_SEC
        bt->end = pos;
        if (pl->arena_bytes < pos) pl->arena_bytes = pos;
        if (pl->arena_without_central < bt->o_o0) pl->arena_without_central = bt->o_o0;
        if (kind == 1 && max_bounce < (size_t)spin_count * bt->sph) max_bounce = (size_t)spin_count * bt->sph;
        dyn_at += bt->bh;

        bt->desc = (unsigned char *)SetH_OTF_HostAlloc(hamiltonian_state, bt->o_nc, &bt->desc_pinned);
        if (bt->desc == NULL) goto fail;
        a_items = (OTF_Atom *)(void *)(bt->desc + bt->o_a_items);
        a_npts = (int *)(void *)(bt->desc + bt->o_a_npts);
        a_ioff = (size_t *)(void *)(bt->desc + bt->o_a_ioff);
        a_ooff = (size_t *)(void *)(bt->desc + bt->o_a_ooff);
        a_soff = (size_t *)(void *)(bt->desc + bt->o_a_soff);
        p_items = (OTF_Atom *)(void *)(bt->desc + bt->o_p_items);
        p_npts = (int *)(void *)(bt->desc + bt->o_p_npts);
        p_ioff = (size_t *)(void *)(bt->desc + bt->o_p_ioff);
        p_ooff = (size_t *)(void *)(bt->desc + bt->o_p_ooff);
        p_soff = (size_t *)(void *)(bt->desc + bt->o_p_soff);
        no0 = (int *)(void *)(bt->desc + bt->o_no0);
        no1 = (int *)(void *)(bt->desc + bt->o_no1);
        hoff = (size_t *)(void *)(bt->desc + bt->o_hoff);
        o0off = (size_t *)(void *)(bt->desc + bt->o_o0off);
        if (kind == 1) denoff = (size_t *)(void *)(bt->desc + bt->o_denoff);

        for (Mc_AN = bt->a0; Mc_AN < bt->a1; Mc_AN++, ia++) {
            const int Gc_AN = M2G[Mc_AN];
            const int Cwan = WhatSpecies[Gc_AN];
            const int NO0 = Spe_Total_NO[Cwan];
            const size_t atom_o0 = o0_at, atom_den = s_at;
            int h_AN;

            if (bt->max_no < NO0) bt->max_no = NO0;
            memset(&a_items[ia], 0, sizeof(OTF_Atom));
            a_items[ia].wan = Cwan;
            a_items[ia].no = NO0;
            a_items[ia].gx = Gxyz[Gc_AN][1];
            a_items[ia].gy = Gxyz[Gc_AN][2];
            a_items[ia].gz = Gxyz[Gc_AN][3];
            a_npts[ia] = GridN_Atom[Gc_AN];
            a_ioff[ia] = 0;
            a_ooff[ia] = atom_o0;
            a_soff[ia] = st->atom_sph[Mc_AN];
            o0_at += (size_t)GridN_Atom[Gc_AN] * (size_t)NO0;
            s_at += (size_t)GridN_Atom[Gc_AN];

            for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++, ip++) {
                const int Gh_AN = natn[Gc_AN][h_AN];
                const int Rnh = ncn[Gc_AN][h_AN];
                const int Hwan = WhatSpecies[Gh_AN];
                const int NO1 = Spe_Total_NO[Hwan];
                const int NOLG = NumOLG[Mc_AN][h_AN];

                if (bt->max_no < NO1) bt->max_no = NO1;
                memset(&p_items[ip], 0, sizeof(OTF_Atom));
                p_items[ip].wan = Hwan;
                p_items[ip].no = NO1;
                p_items[ip].gx = Gxyz[Gh_AN][1];
                p_items[ip].gy = Gxyz[Gh_AN][2];
                p_items[ip].gz = Gxyz[Gh_AN][3];
                p_items[ip].ax = atv[Rnh][1];
                p_items[ip].ay = atv[Rnh][2];
                p_items[ip].az = atv[Rnh][3];
                p_npts[ip] = NOLG;
                p_ioff[ip] = n_at;
                p_ooff[ip] = o1_at;
                p_soff[ip] = st->atom_sph[Mc_AN];
                no0[ip] = NO0;
                no1[ip] = NO1;
                hoff[ip] = h_at;
                o0off[ip] = atom_o0;
                if (kind == 1) denoff[ip] = atom_den;
                n_at += (size_t)NOLG;
                o1_at += (size_t)NOLG * (size_t)NO1;
                h_at += (size_t)spin_count * (size_t)NO0 * (size_t)NO1;
            }
        }
    }
    free(first);
    first = NULL;

    pl->dyn_count = dyn_at;
    pl->dyn = (double *)SetH_OTF_HostAlloc(hamiltonian_state, sizeof(double) * dyn_at, &pl->dyn_pinned);
    if (pl->dyn == NULL) goto fail;
    if (kind == 1) {
        pl->bounce_count = max_bounce;
        pl->bounce = (double *)SetH_OTF_HostAlloc(hamiltonian_state, sizeof(double) * max_bounce, &pl->bounce_pinned);
        if (pl->bounce == NULL) goto fail;
    }
    pl->valid = 1;
    return pl;

fail:
    free(first);
    SetH_OTF_FreePlan(hamiltonian_state, pl);
    return NULL;
}

/* the H (kind 0, from H) or DM (kind 1, from CDM) blocks of every pair of
   the rank into the plan, in the order of its batches */
static void SetH_OTF_PackBlocks(SetHOTFPlan *pl, double *****src)
{
    const int spin_count = pl->spin_count;
    size_t at = 0;
    int Mc_AN;

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        const int NO0 = Spe_Total_NO[WhatSpecies[Gc_AN]];
        int h_AN;

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            const int NO1 = Spe_Total_NO[WhatSpecies[natn[Gc_AN][h_AN]]];
            int spin, i;

            for (spin = 0; spin < spin_count; spin++) {
                for (i = 0; i < NO0; i++) {
                    memcpy(pl->dyn + at, src[spin][Mc_AN][h_AN][i], sizeof(double) * (size_t)NO1);
                    at += (size_t)NO1;
                }
            }
        }
    }
}

/* the batch's descriptors, point lists and H/DM blocks into the arena */
static int SetH_OTF_Upload(OpenMXHamiltonianGpuState *hamiltonian_state, const SetHOTFPlan *pl, const SetHOTFBatch *bt, unsigned char *arena)
{
    if (hipMemcpy(arena, bt->desc, bt->o_nc, hipMemcpyHostToDevice) != hipSuccess) return 0;
    if (0 < bt->bn && hipMemcpy(arena + bt->o_nc, hamiltonian_state->static_plan.nc + bt->nc_first, sizeof(int) * bt->bn,
                                hipMemcpyHostToDevice) != hipSuccess) return 0;
    if (0 < bt->bh && hipMemcpy(arena + bt->o_dyn, pl->dyn + bt->dyn_first, sizeof(double) * bt->bh,
                                hipMemcpyHostToDevice) != hipSuccess) return 0;
    return 1;
}

/* the rank's potential grid, through a page-locked staging array */
static int SetH_OTF_UploadPotential(OpenMXHamiltonianGpuState *hamiltonian_state, double *d_vgrid, int spin_count, size_t vgrid_len)
{
    const size_t count = (size_t)spin_count * vgrid_len;
    int spin;

    if (count == 0) return 1;
    if (hamiltonian_state->static_plan.vstage_count < count) {
        SetH_OTF_HostFree(hamiltonian_state, hamiltonian_state->static_plan.vstage, hamiltonian_state->static_plan.vstage_pinned,
                          sizeof(double) * hamiltonian_state->static_plan.vstage_count);
        hamiltonian_state->static_plan.vstage_count = 0;
        hamiltonian_state->static_plan.vstage = (double *)SetH_OTF_HostAlloc(hamiltonian_state, sizeof(double) * count, &hamiltonian_state->static_plan.vstage_pinned);
        if (hamiltonian_state->static_plan.vstage == NULL) return 0;
        hamiltonian_state->static_plan.vstage_count = count;
    }
    for (spin = 0; spin < spin_count; spin++)
        memcpy(hamiltonian_state->static_plan.vstage + (size_t)spin * vgrid_len, Vpot_Grid[spin], sizeof(double) * vgrid_len);
    return hipMemcpy(d_vgrid, hamiltonian_state->static_plan.vstage, sizeof(double) * count, hipMemcpyHostToDevice) == hipSuccess;
}

/* 1 when this rank's matrix elements were computed on the device; 0 leaves
   them untouched for the table or CPU path.  Rank-local. */
static int Calc_MatrixElements_dVH_Vxc_VNA_OnTheFly(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, int Cnt_kind, int myid, const OpenMXElectronicViews *electronic)
{
  double *****H=electronic->H;

    const int spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);
    const size_t vgrid_len = (size_t)My_NumGridC;
    SetHamOTFState *st = &hamiltonian_state->otf;
    SetHOTFPlan *pl;
    int b = 0, batch_count = 0, Mc_AN;
    size_t free_bytes = 0, arena_bytes = 0, hall_at = 0;
    unsigned char *arena = NULL;
    double *d_vgrid = NULL;
    int ok = 0;
    /* OPENMX_SETHAM_TIMING=1: a stdout line per call; OPENMX_BAND_PROFILE=1:
       the NVIDIA version's SETHOTFPROF line on stderr; either synchronizes
       the device at every stage so that its time lands in its own stage
       (plan: the plan lookup and the packing of the H blocks; alloc: the
       arena under the node's lock, including the wait for it) */

    const int stdout_timing = (openmx_env_flag_at(OPENMX_ENV_SETHAM_TIMING, 0));
    const int timing = stdout_timing || SetH_ProfileEnabled();
    double t_plan = 0.0, t_alloc = 0.0, t_pack = 0.0, t_eval = 0.0, t_kernel = 0.0, t_unpack = 0.0;
    double t_mark = 0.0, t_now = 0.0, t_start = 0.0;
#define SETH_OTF_TIME(acc) do { if (timing) { hipDeviceSynchronize(); dtime(&t_now); (acc) += t_now - t_mark; t_mark = t_now; } } while (0)

    if (Cnt_kind != 0 || Matomnum <= 0 || !Set_Hamiltonian_OTF_Enabled() ||
        !Set_Hamiltonian_MatrixElements_OpenMP_Enabled() || !Set_Hamiltonian_OTF_Rank_Selected()) return 0;
    if (!Set_Orbitals_Grid_OTF_Prepare(hamiltonian_state->orbital_state, atomic) || !Set_Hamiltonian_OTF_Ensure(hamiltonian_state, atomic)) return 0;
    if (timing) { dtime(&t_mark); t_start = t_mark; }
    pl = SetH_OTF_GetPlan(hamiltonian_state, 0, spin_count);
    if (pl == NULL) return 0;
    batch_count = pl->batch_count;

    /* the H blocks of every pair: the input of the batches and, in place,
       their results, written back to H only once all of them have
       completed (a failure leaves H untouched for the caller's path) */
    SetH_OTF_PackBlocks(pl, H);
    SETH_OTF_TIME(t_plan);

    /* the arena and the rank's potential grid behind it, one allocation */
    arena = SetH_OTF_AllocateArena(hamiltonian_state, pl,
        SETH_OTF_ALIGN(sizeof(double) * (size_t)spin_count * (vgrid_len ? vgrid_len : 1)),
        &arena_bytes, &free_bytes);
    if (arena == NULL) goto done;
    SETH_OTF_TIME(t_alloc);
    d_vgrid = (double *)(void *)(arena + arena_bytes);
    if (!SetH_OTF_UploadPotential(hamiltonian_state, d_vgrid, spin_count, vgrid_len)) goto done;
    SETH_OTF_TIME(t_pack);

    for (b = 0; b < batch_count; b++) {
        const SetHOTFBatch *bt = &pl->batch[b];

        if (!SetH_OTF_Upload(hamiltonian_state, pl, bt, arena)) goto done;
        SETH_OTF_TIME(t_pack);
        const float *central = SetH_OTF_CentralTile(hamiltonian_state, bt, arena);
        if (!central) goto done;
        const OTF_PotentialGather potential={st->d_mgla,d_vgrid,(double *)(void *)(arena + bt->o_vb),
                                            vgrid_len,bt->bn,GridVol,spin_count};
        if (OTF_Orbitals_Eval_Potential(hamiltonian_state->orbital_state, NULL, bt->np, bt->max_nolg,
                              (const OTF_Atom *)(void *)(arena + bt->o_p_items),
                              (const int *)(void *)(arena + bt->o_p_npts),
                              (const size_t *)(void *)(arena + bt->o_p_ioff),
                              (const size_t *)(void *)(arena + bt->o_p_ooff),
                              (const size_t *)(void *)(arena + bt->o_p_soff),
                              (const int *)(void *)(arena + bt->o_nc), st->d_gla, st->d_cla,
                              (float *)(void *)(arena + bt->o_o1), &potential) != 0) goto done;
        SETH_OTF_TIME(t_eval);
        if (Set_Hamiltonian_Hip_MatrixElements_Device(
                bt->np, spin_count, bt->max_output, bt->max_no, bt->max_nolg, bt->bh, bt->bn,
                (const int *)(void *)(arena + bt->o_no0), (const int *)(void *)(arena + bt->o_no1),
                (const int *)(void *)(arena + bt->o_p_npts), (const size_t *)(void *)(arena + bt->o_hoff),
                (const size_t *)(void *)(arena + bt->o_p_ioff), (const size_t *)(void *)(arena + bt->o_o0off),
                (const size_t *)(void *)(arena + bt->o_p_ooff), (const int *)(void *)(arena + bt->o_nc),
                (const double *)(void *)(arena + bt->o_vb), central,
                (const float *)(void *)(arena + bt->o_o1), (double *)(void *)(arena + bt->o_dyn)) != 0) goto done;
        SETH_OTF_TIME(t_kernel);
        if (0 < bt->bh && hipMemcpy(pl->dyn + bt->dyn_first, arena + bt->o_dyn, sizeof(double) * bt->bh,
                                    hipMemcpyDeviceToHost) != hipSuccess) goto done;
        SETH_OTF_TIME(t_unpack);
    }

    /* every batch completed: the H blocks back */
    hall_at = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        const int NO0 = atomic->species.orbitals[WhatSpecies[Gc_AN]];
        int h_AN;

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            const int NO1 = atomic->species.orbitals[WhatSpecies[natn[Gc_AN][h_AN]]];
            int spin, i;

            for (spin = 0; spin < spin_count; spin++) {
                for (i = 0; i < NO0; i++) {
                    memcpy(H[spin][Mc_AN][h_AN][i], pl->dyn + hall_at, sizeof(double) * (size_t)NO1);
                    hall_at += (size_t)NO1;
                }
            }
        }
    }
    SETH_OTF_TIME(t_unpack);
    st->central_ready = st->central_orbitals != NULL;
    ok = 1;
    if (stdout_timing) {
        printf("<Set_Hamiltonian> on-the-fly rank %d: plan %.3f alloc %.3f pack %.3f eval %.3f kernel %.3f "
               "unpack %.3f total %.3f s (%d batches)\n", myid, t_plan, t_alloc, t_pack, t_eval, t_kernel, t_unpack,
               t_now - t_start, batch_count);
        fflush(stdout);
    }
    if (SetH_ProfileEnabled()) {
        fprintf(stderr, "SETHOTFPROF id=%d batches=%d cpu_pairs=0 workspace_mib=%.1f "
                        "pack=%.3f eval=%.3f device=%.3f unpack=%.3f cpu=0.000 total=%.3f\n",
                myid, batch_count, (double)arena_bytes / (1024.0 * 1024.0), t_plan + t_alloc + t_pack, t_eval,
                t_kernel, t_unpack, t_now - t_start);
    }
#undef SETH_OTF_TIME
    if (myid == Host_ID && 2 <= level_stdout) {


        const size_t drift = hamiltonian_state->me_workspace < arena_bytes ? arena_bytes - hamiltonian_state->me_workspace
                                                              : hamiltonian_state->me_workspace - arena_bytes;
        if (hamiltonian_state->me_batches != batch_count || hamiltonian_state->me_workspace / 16 < drift || (3 <= level_stdout && drift != 0)) {
            printf("<Set_Hamiltonian> GPU on-the-fly orbital tiles: %d batch(es) of %.1f MiB on rank %d, %s "
                   "evaluation, %s plan\n", batch_count, (double)arena_bytes / (1024.0 * 1024.0), myid,
                   OTF_Orbitals_DoubleFloat(hamiltonian_state->orbital_state) ? "double-float" : "FP64",
                   SetH_OTF_PlanCacheEnabled() ? "cached" : "per-call");
            fflush(stdout);
            hamiltonian_state->me_workspace = arena_bytes;
            hamiltonian_state->me_batches = batch_count;
        }
    }

done:
    if (!ok && myid == Host_ID) {
        if (2 <= level_stdout) {
            fprintf(stderr, "Set_Hamiltonian: rank %d: the on-the-fly matrix elements failed in batch %d of %d; "
                    "the table or CPU path takes over\n", myid, b + 1, batch_count);
            fflush(stderr);
        }
    }
    if (arena != NULL) hipFree(arena);   /* d_vgrid lies inside */
    if (st->central_orbitals && !st->central_ready) SetH_OTF_DropCentral(st);
    (void)hipGetLastError();
    if (!SetH_OTF_PlanCacheEnabled()) SetH_OTF_FreePlan(hamiltonian_state, &hamiltonian_state->plans[0]);
    return ok;
}
