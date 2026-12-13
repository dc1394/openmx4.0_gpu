/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

static void Calc_MatrixElements_dVH_Vxc_VNA_OpenMP(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXGridWorkspace *grid, const OpenMXAtomicViews *atomic, int Cnt_kind, const OpenMXElectronicViews *electronic);
static void Set_Hamiltonian_Base_OpenMP(const OpenMXVnaMatrixViews *vna, int SCF_iter, double *****H0, double *****HNL, double *****H, const OpenMXElectronicViews *electronic);
static size_t Set_Hamiltonian_Base_OpenMP_DeviceBytes(int SCF_iter, int myid);
static size_t Set_Hamiltonian_MatrixElements_OpenMP_DeviceBytes(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind, int myid);
int Set_Hamiltonian_Hip_MatrixElements(
    int pair_count, int spin_count, int max_output_count, int max_no, int max_nolg,
    size_t total_h, size_t total_nolg, size_t total_orbs0, size_t total_orbs1,
    const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
    const size_t *pair_h_offset, const size_t *pair_nolg_offset,
    const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset, const int *nolg_Nc,
    const double *vpotbuf, const float *orbs0buf, const float *orbs1buf, double *hbuf);
int Set_Hamiltonian_Hip_MatrixElements_Resident(
    int pair_count, int spin_count, int max_output_count, int max_no, int max_nolg,
    size_t total_h, size_t total_nolg,
    const int *d_pair_NO0, const int *d_pair_NO1, const int *d_pair_NOLG,
    const size_t *d_pair_h_offset, const size_t *d_pair_nolg_offset,
    const size_t *d_pair_orbs0_offset, const size_t *d_pair_orbs1_offset, const int *d_nolg_Nc,
    const float *d_orbs0buf, const float *d_orbs1buf,
    const double *vpotbuf, double *hbuf);

static int Set_Hamiltonian_OpenMP_Rank_Selected = 1;

static size_t Set_Hamiltonian_ME_ResidentBytes(OpenMXHamiltonianGpuState *hamiltonian_state);
void Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(OpenMXHamiltonianGpuState *hamiltonian_state);

#include "orbs_otf_hip.h"
int Set_Orbitals_Grid_OTF_Prepare(OpenMXOrbitalGpuState *orbital_state, const OpenMXAtomicViews *atomic);
void Set_Orbitals_Grid_OTF_Release(OpenMXOrbitalGpuState *orbital_state);
void Set_Hamiltonian_OTF_Release(OpenMXHamiltonianGpuState *hamiltonian_state);
static void Set_Hamiltonian_OTF_ReleaseDevice(OpenMXHamiltonianGpuState *hamiltonian_state);
static size_t Set_Hamiltonian_OTF_DeviceBytes(OpenMXHamiltonianGpuState *hamiltonian_state);

/* OPENMX_OTF_CHECK=1: the first table build of a geometry also evaluates
   every table entry with the device orbital evaluator (orbs_otf_hip.cu)
   and reports the largest difference on each rank */
static void Set_Hamiltonian_OTF_Check(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, int pair_count, const int *pair_Mc_AN, const int *pair_h_AN,
                                      const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG,
                                      const size_t *pair_nolg_offset, const size_t *pair_orbs1_offset,
                                      const int *nolg_Nc, size_t total_nolg,
                                      const Type_Orbs_Grid *orbs0buf, size_t total_orbs0,
                                      const Type_Orbs_Grid *orbs1buf, size_t total_orbs1, int myid)
{
    OTF_Atom *atoms = NULL;
    int *npts = NULL, *gla = NULL, *cla = NULL;
    size_t *idx_off = NULL, *out_off = NULL, *sph_off = NULL, *atom_sph = NULL, *atom_o0 = NULL;
    size_t sph_total = 0, o0 = 0;
    float *h0 = NULL, *h1 = NULL;
    void *d_atoms = NULL, *d_npts = NULL, *d_idx_off = NULL, *d_out_off = NULL, *d_sph_off = NULL;
    void *d_gla = NULL, *d_cla = NULL, *d_nc = NULL, *d_o0 = NULL, *d_o1 = NULL;
    int Mc_AN, pair, max_atom = 1, max_pair = 1, ok = 0;
    double max0 = 0.0, max1 = 0.0, ref0 = 0.0, ref1 = 0.0;
    size_t diff0 = 0, diff1 = 0, k;

    if (!Set_Orbitals_Grid_OTF_Prepare(hamiltonian_state->orbital_state, atomic)) {
        printf("<OTF check> rank %d: no device orbital tables\n", myid);
        fflush(stdout);
        return;
    }
    atom_sph = (size_t *)malloc(sizeof(size_t) * (size_t)(Matomnum + 2));
    atom_o0 = (size_t *)malloc(sizeof(size_t) * (size_t)(Matomnum + 2));
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        atom_sph[Mc_AN] = sph_total;
        atom_o0[Mc_AN] = o0;
        sph_total += (size_t)GridN_Atom[Gc_AN];
        o0 += (size_t)GridN_Atom[Gc_AN] * (size_t)atomic->species.orbitals[WhatSpecies[Gc_AN]];
        if (max_atom < GridN_Atom[Gc_AN]) max_atom = GridN_Atom[Gc_AN];
    }
    gla = (int *)malloc(sizeof(int) * (sph_total ? sph_total : 1));
    cla = (int *)malloc(sizeof(int) * (sph_total ? sph_total : 1));
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        int Nc;
        for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {
            gla[atom_sph[Mc_AN] + (size_t)Nc] = GridListAtom[Mc_AN][Nc];
            cla[atom_sph[Mc_AN] + (size_t)Nc] = CellListAtom[Mc_AN][Nc];
        }
    }
    {
        const int items = (Matomnum > pair_count) ? Matomnum : pair_count;
        atoms = (OTF_Atom *)calloc((size_t)(items ? items : 1), sizeof(OTF_Atom));
        npts = (int *)malloc(sizeof(int) * (size_t)(items ? items : 1));
        idx_off = (size_t *)malloc(sizeof(size_t) * (size_t)(items ? items : 1));
        out_off = (size_t *)malloc(sizeof(size_t) * (size_t)(items ? items : 1));
        sph_off = (size_t *)malloc(sizeof(size_t) * (size_t)(items ? items : 1));
    }
    h0 = (float *)malloc(sizeof(float) * (total_orbs0 ? total_orbs0 : 1));
    h1 = (float *)malloc(sizeof(float) * (total_orbs1 ? total_orbs1 : 1));

#define OTF_CK(call) do { if ((call) != hipSuccess) goto cleanup; } while (0)
    OTF_CK(OpenMXGpuMalloc(&d_atoms, sizeof(OTF_Atom) * (size_t)((Matomnum > pair_count) ? Matomnum : pair_count) + 64));
    OTF_CK(OpenMXGpuMalloc(&d_npts, sizeof(int) * (size_t)((Matomnum > pair_count) ? Matomnum : pair_count) + 64));
    OTF_CK(OpenMXGpuMalloc(&d_idx_off, sizeof(size_t) * (size_t)((Matomnum > pair_count) ? Matomnum : pair_count) + 64));
    OTF_CK(OpenMXGpuMalloc(&d_out_off, sizeof(size_t) * (size_t)((Matomnum > pair_count) ? Matomnum : pair_count) + 64));
    OTF_CK(OpenMXGpuMalloc(&d_sph_off, sizeof(size_t) * (size_t)((Matomnum > pair_count) ? Matomnum : pair_count) + 64));
    OTF_CK(OpenMXGpuMalloc(&d_gla, sizeof(int) * (sph_total ? sph_total : 1)));
    OTF_CK(OpenMXGpuMalloc(&d_cla, sizeof(int) * (sph_total ? sph_total : 1)));
    OTF_CK(OpenMXGpuMalloc(&d_nc, sizeof(int) * (total_nolg ? total_nolg : 1)));
    OTF_CK(OpenMXGpuMalloc(&d_o0, sizeof(float) * (total_orbs0 ? total_orbs0 : 1)));
    OTF_CK(OpenMXGpuMalloc(&d_o1, sizeof(float) * (total_orbs1 ? total_orbs1 : 1)));
    OTF_CK(hipMemcpy(d_gla, gla, sizeof(int) * sph_total, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_cla, cla, sizeof(int) * sph_total, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_nc, nolg_Nc, sizeof(int) * total_nolg, hipMemcpyHostToDevice));

    /* the central atoms over their spheres */
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const int Gc_AN = M2G[Mc_AN];
        const int Cwan = WhatSpecies[Gc_AN];
        OTF_Atom *a = &atoms[Mc_AN - 1];
        a->wan = Cwan;
        a->no = atomic->species.orbitals[Cwan];
        a->gx = Gxyz[Gc_AN][1]; a->gy = Gxyz[Gc_AN][2]; a->gz = Gxyz[Gc_AN][3];
        a->ax = a->ay = a->az = 0.0;
        npts[Mc_AN - 1] = GridN_Atom[Gc_AN];
        idx_off[Mc_AN - 1] = 0;
        out_off[Mc_AN - 1] = atom_o0[Mc_AN];
        sph_off[Mc_AN - 1] = atom_sph[Mc_AN];
    }
    OTF_CK(hipMemcpy(d_atoms, atoms, sizeof(OTF_Atom) * (size_t)Matomnum, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_npts, npts, sizeof(int) * (size_t)Matomnum, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_idx_off, idx_off, sizeof(size_t) * (size_t)Matomnum, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_out_off, out_off, sizeof(size_t) * (size_t)Matomnum, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_sph_off, sph_off, sizeof(size_t) * (size_t)Matomnum, hipMemcpyHostToDevice));
    if (OTF_Orbitals_Eval(hamiltonian_state->orbital_state, NULL, Matomnum, max_atom, (const OTF_Atom *)d_atoms, (const int *)d_npts,
                          (const size_t *)d_idx_off, (const size_t *)d_out_off, (const size_t *)d_sph_off, NULL,
                          (const int *)d_gla, (const int *)d_cla, (float *)d_o0) != 0) goto cleanup;
    OTF_CK(hipDeviceSynchronize());

    /* the neighbours at the pairs' overlap points */
    for (pair = 0; pair < pair_count; pair++) {
        const int Mc = pair_Mc_AN[pair], h_AN = pair_h_AN[pair];
        const int Gc_AN = M2G[Mc];
        const int Gh_AN = natn[Gc_AN][h_AN];
        const int Rnh = ncn[Gc_AN][h_AN];
        OTF_Atom *a = &atoms[pair];
        a->wan = WhatSpecies[Gh_AN];
        a->no = pair_NO1[pair];
        a->gx = Gxyz[Gh_AN][1]; a->gy = Gxyz[Gh_AN][2]; a->gz = Gxyz[Gh_AN][3];
        a->ax = atv[Rnh][1]; a->ay = atv[Rnh][2]; a->az = atv[Rnh][3];
        npts[pair] = pair_NOLG[pair];
        idx_off[pair] = pair_nolg_offset[pair];
        out_off[pair] = pair_orbs1_offset[pair];
        sph_off[pair] = atom_sph[Mc];
        if (max_pair < pair_NOLG[pair]) max_pair = pair_NOLG[pair];
    }
    OTF_CK(hipMemcpy(d_atoms, atoms, sizeof(OTF_Atom) * (size_t)pair_count, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_npts, npts, sizeof(int) * (size_t)pair_count, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_idx_off, idx_off, sizeof(size_t) * (size_t)pair_count, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_out_off, out_off, sizeof(size_t) * (size_t)pair_count, hipMemcpyHostToDevice));
    OTF_CK(hipMemcpy(d_sph_off, sph_off, sizeof(size_t) * (size_t)pair_count, hipMemcpyHostToDevice));
    if (OTF_Orbitals_Eval(hamiltonian_state->orbital_state, NULL, pair_count, max_pair, (const OTF_Atom *)d_atoms, (const int *)d_npts,
                          (const size_t *)d_idx_off, (const size_t *)d_out_off, (const size_t *)d_sph_off,
                          (const int *)d_nc, (const int *)d_gla, (const int *)d_cla, (float *)d_o1) != 0) goto cleanup;
    OTF_CK(hipDeviceSynchronize());
    OTF_CK(hipMemcpy(h0, d_o0, sizeof(float) * total_orbs0, hipMemcpyDeviceToHost));
    OTF_CK(hipMemcpy(h1, d_o1, sizeof(float) * total_orbs1, hipMemcpyDeviceToHost));
#undef OTF_CK
    for (k = 0; k < total_orbs0; k++) {
        const double d = fabs((double)h0[k] - (double)orbs0buf[k]);
        if (d > 0.0) diff0++;
        if (max0 < d) max0 = d;
        if (ref0 < fabs((double)orbs0buf[k])) ref0 = fabs((double)orbs0buf[k]);
    }
    for (k = 0; k < total_orbs1; k++) {
        const double d = fabs((double)h1[k] - (double)orbs1buf[k]);
        if (d > 0.0) diff1++;
        if (max1 < d) max1 = d;
        if (ref1 < fabs((double)orbs1buf[k])) ref1 = fabs((double)orbs1buf[k]);
    }
    ok = 1;
    printf("<OTF check> rank %d (%s): central atoms %zu values, %zu differ, max |diff| %.3e (max |value| %.3e); "
           "neighbours %zu values, %zu differ, max |diff| %.3e (max |value| %.3e)\n",
           myid, OTF_Orbitals_DoubleFloat(hamiltonian_state->orbital_state) ? "double-float" : "FP64", total_orbs0, diff0, max0, ref0,
           total_orbs1, diff1, max1, ref1);
    fflush(stdout);

cleanup:
    if (!ok) {
        printf("<OTF check> rank %d: device evaluation failed\n", myid);
        fflush(stdout);
    }
    hipFree(d_atoms); hipFree(d_npts); hipFree(d_idx_off); hipFree(d_out_off); hipFree(d_sph_off);
    hipFree(d_gla); hipFree(d_cla); hipFree(d_nc); hipFree(d_o0); hipFree(d_o1);
    openmx_gpu_consume_oom();
    free(atoms); free(npts); free(idx_off); free(out_off); free(sph_off); free(atom_sph); free(atom_o0);
    free(gla); free(cla); free(h0); free(h1);
}


static int Set_Hamiltonian_ME_Associate(OpenMXHamiltonianGpuState *hamiltonian_state, void *host, size_t bytes)
{
    void *dev = NULL;
    int ompdev = omp_get_default_device();
    if (bytes == 0) return 1;
    OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);
    if (OpenMXGpuMalloc(&dev, bytes) != hipSuccess) return 0;
    if (hipMemcpy(dev, host, bytes, hipMemcpyHostToDevice) != hipSuccess ||
        omp_target_associate_ptr(host, dev, bytes, 0, ompdev) != 0) {
        hipFree(dev);
        return 0;
    }
    return 1;
}

static void Set_Hamiltonian_ME_Disassociate(void *host)
{
    int ompdev;
    void *dev;
    if (host == NULL) return;
    ompdev = omp_get_default_device();
    dev = omp_get_mapped_ptr(host, ompdev);
    if (dev != NULL) {
        omp_target_disassociate_ptr(host, ompdev);
        hipFree(dev);
    }
}

int Band_DFT_NonCol_GpuSwitchNum(void);

/* mirrors the noncollinear band path's own GPU/CPU decision so the demote
   choice below tracks the solver that actually runs */
static int Set_Hamiltonian_NonColGpuEigensolverActive(void)
{
    int basis_count = 0;

    if (scf_eigen_lib_flag != GPUSOLVER || Solver != 3 || SpinP_switch != 3) {
        return 0;
    }

    for (int GA_AN = 1; GA_AN <= atomnum; GA_AN++) {
        basis_count += Spe_Total_CNO[WhatSpecies[GA_AN]];
    }
    return Band_DFT_NonCol_GpuSwitchNum() <= 2*basis_count;
}

/* set when a dense eigensolver found the device too full while the
   orbital tables were resident (Set_Hamiltonian_DemoteResidency): from then
   on the tables are uploaded per call and freed after it, so that the
   eigensolver keeps the room (OPENMX_SETHAM_DEMOTE_ON_PRESSURE=0 keeps
   them resident) */


static int Set_Hamiltonian_ME_KeepDeviceResident(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    if (hamiltonian_state->residency_demoted) return 0;
    return !(Set_Hamiltonian_NonColGpuEigensolverActive() &&
             openmx_env_flag_at(OPENMX_ENV_NC_EIGEN_DEMOTE_SETHAM, 1));
}

/* every rank of a dense eigensolver whose memory test failed: the resident
   orbital tables go now and stay off the device for the rest of the run;
   rank-local, returns the device bytes released on this rank */
size_t Set_Hamiltonian_DemoteResidency(OpenMXHamiltonianGpuState *hamiltonian_state)
{

    size_t released;

    if (!hamiltonian_state->demote_checked) {

        hamiltonian_state->demote_enabled = (openmx_env_flag_at(OPENMX_ENV_SETHAM_DEMOTE_ON_PRESSURE, 1));
        hamiltonian_state->demote_checked = 1;
    }
    if (!hamiltonian_state->demote_enabled) return 0;
    released = Set_Hamiltonian_ME_ResidentBytes(hamiltonian_state);
    hamiltonian_state->residency_demoted = 1;
    if (0 < released) Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(hamiltonian_state);
    /* the on-the-fly state too (the sphere indices of the local atoms and
       the PAO tables): idle during the eigensolver, rebuilt lazily by the
       next Set_Hamiltonian or Set_Density_Grid; the batch plans are host
       memory of this geometry and stay */
    released += Set_Hamiltonian_OTF_DeviceBytes(hamiltonian_state);
    Set_Hamiltonian_OTF_ReleaseDevice(hamiltonian_state);
    Set_Orbitals_Grid_OTF_Release(hamiltonian_state->orbital_state);
    return released;
}

void Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(OpenMXHamiltonianGpuState *hamiltonian_state)
{
    OpenMXGridDeviceScope previous = OpenMX_GridDeviceEnter(&hamiltonian_state->affinity);

    SetHamiltonianMETableCache *c = &hamiltonian_state->cache;
    Set_Hamiltonian_ME_Disassociate(c->pair_NO0);
    Set_Hamiltonian_ME_Disassociate(c->pair_NO1);
    Set_Hamiltonian_ME_Disassociate(c->pair_NOLG);
    Set_Hamiltonian_ME_Disassociate(c->nolg_MN);
    Set_Hamiltonian_ME_Disassociate(c->nolg_Nc);
    Set_Hamiltonian_ME_Disassociate(c->pair_h_offset);
    Set_Hamiltonian_ME_Disassociate(c->pair_nolg_offset);
    Set_Hamiltonian_ME_Disassociate(c->pair_orbs0_offset);
    Set_Hamiltonian_ME_Disassociate(c->pair_orbs1_offset);
    Set_Hamiltonian_ME_Disassociate(c->orbs0buf);
    Set_Hamiltonian_ME_Disassociate(c->orbs1buf);
    free(c->pair_Mc_AN); free(c->pair_h_AN); free(c->pair_NO0); free(c->pair_NO1);
    free(c->pair_NOLG); free(c->nolg_MN); free(c->nolg_Nc);
    free(c->pair_h_offset); free(c->pair_nolg_offset);
    free(c->pair_orbs0_offset); free(c->pair_orbs1_offset);
    free(c->orbs0buf); free(c->orbs1buf);
    memset(c, 0, sizeof(*c));
    OpenMX_GridDeviceLeave(previous);
}

int Set_Hamiltonian_MatrixElementsTables_Ready(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind)
{ return hamiltonian_state->cache.ready && hamiltonian_state->cache.cnt_kind==Cnt_kind; }

int Set_Hamiltonian_GetMatrixElementsTables(OpenMXHamiltonianGpuState *hamiltonian_state, int Cnt_kind, SetHamiltonianMETables *tables)
{
    if (tables==NULL) return 0;
    memset(tables,0,sizeof(*tables));
    if (!Set_Hamiltonian_MatrixElementsTables_Ready(hamiltonian_state, Cnt_kind)) return 0;
    if (hamiltonian_state->cache.t.orbs0_resident || hamiltonian_state->cache.t.orbs1_resident ||
        hamiltonian_state->cache.t.nolg_resident || hamiltonian_state->cache.t.meta_resident)
        OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);
    *tables = hamiltonian_state->cache.t;
    return 1;
}

void Set_Hamiltonian_Set_OpenMP_Rank_Selected(int selected)
{
    Set_Hamiltonian_OpenMP_Rank_Selected = selected ? 1 : 0;
}

int Set_Hamiltonian_OpenMP_Rank_Is_Selected(void)
{
    return Set_Hamiltonian_OpenMP_Rank_Selected;
}
