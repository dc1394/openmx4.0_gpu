/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

/* Calc_MatrixElements_dVH_Vxc_VNA_OpenMP on the tables the previous call left
   resident on the device (Set_Hamiltonian_ME_CacheReusable): nothing is
   rebuilt or re-uploaded except the potential and the output, so an
   iteration moves the vpotbuf/hbuf arrays instead of the multi-GB orbital
   tables, and the resident copies earn their keep instead of merely
   waiting for Force3. */
static void Calc_MatrixElements_dVH_Vxc_VNA_OpenMP_Resident(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXGridWorkspace *grid, int Cnt_kind, const OpenMXElectronicViews *electronic)
{
    OpenMX_GridDeviceCapture(&hamiltonian_state->affinity);

  double *****CntH=electronic->CntH;
  double *****H=electronic->H;

    const SetHamiltonianMETableCache *c = &hamiltonian_state->cache;
    const int ompdev = omp_get_default_device();
    const int spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);
    const int pair_count = c->t.pair_count;
    const size_t total_h = c->t.total_h;
    const size_t total_nolg = c->t.total_nolg;
    const int *pair_Mc_AN = c->pair_Mc_AN;
    const int *pair_h_AN = c->pair_h_AN;
    const int *pair_NO0 = c->pair_NO0;
    const int *pair_NO1 = c->pair_NO1;
    const int *pair_NOLG = c->pair_NOLG;
    const int *nolg_MN = c->nolg_MN;
    const size_t *pair_h_offset = c->pair_h_offset;
    const size_t *pair_nolg_offset = c->pair_nolg_offset;
    const size_t *pair_orbs0_offset = c->pair_orbs0_offset;
    const size_t *pair_orbs1_offset = c->pair_orbs1_offset;
    const Type_Orbs_Grid *orbs0buf = c->orbs0buf;
    const Type_Orbs_Grid *orbs1buf = c->orbs1buf;
    int max_output_count = 0, max_no = 0, max_nolg = 0;
    int myid, pair, spin;
    size_t k;
    double *hbuf, *vpotbuf;

    MPI_Comm_rank(mpi_comm_level1, &myid);

    for (pair = 0; pair < pair_count; pair++) {
        int count = spin_count * pair_NO0[pair] * pair_NO1[pair];
        if (max_output_count < count) max_output_count = count;
        if (max_no < pair_NO0[pair]) max_no = pair_NO0[pair];
        if (max_no < pair_NO1[pair]) max_no = pair_NO1[pair];
        if (max_nolg < pair_NOLG[pair]) max_nolg = pair_NOLG[pair];
    }

    hbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * total_h, "openmp hbuf", myid);
    vpotbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * (size_t)spin_count * total_nolg,
                                               "openmp vpotbuf", myid);

    for (pair = 0; pair < pair_count; pair++) {
        const int Mc_AN = pair_Mc_AN[pair];
        const int h_AN = pair_h_AN[pair];
        const int NO0 = pair_NO0[pair];
        const int NO1 = pair_NO1[pair];
        const size_t mat_size = (size_t)NO0 * (size_t)NO1;
        const size_t h_off = pair_h_offset[pair];
        int i, j;

        for (spin = 0; spin < spin_count; spin++) {
            for (i = 0; i < NO0; i++) {
                for (j = 0; j < NO1; j++) {
                    size_t idx = h_off + (size_t)spin * mat_size + (size_t)i * (size_t)NO1 + (size_t)j;
                    hbuf[idx] = (Cnt_kind == 0) ? H[spin][Mc_AN][h_AN][i][j] : CntH[spin][Mc_AN][h_AN][i][j];
                }
            }
        }
    }

    for (spin = 0; spin < spin_count; spin++) {
        const double *vpot = Vpot_Grid[spin];
        double *dst = vpotbuf + (size_t)spin * total_nolg;

        for (k = 0; k < total_nolg; k++) {
            dst[k] = GridVol * vpot[nolg_MN[k]];
        }
    }

    if (Set_Hamiltonian_Hip_MatrixElements_Resident(
            pair_count, spin_count, max_output_count, max_no, max_nolg, total_h, total_nolg,
            (const int *)omp_get_mapped_ptr((void *)pair_NO0, ompdev),
            (const int *)omp_get_mapped_ptr((void *)pair_NO1, ompdev),
            (const int *)omp_get_mapped_ptr((void *)pair_NOLG, ompdev),
            (const size_t *)omp_get_mapped_ptr((void *)pair_h_offset, ompdev),
            (const size_t *)omp_get_mapped_ptr((void *)pair_nolg_offset, ompdev),
            (const size_t *)omp_get_mapped_ptr((void *)pair_orbs0_offset, ompdev),
            (const size_t *)omp_get_mapped_ptr((void *)pair_orbs1_offset, ompdev),
            (const int *)omp_get_mapped_ptr((void *)c->nolg_Nc, ompdev),
            (const float *)omp_get_mapped_ptr((void *)orbs0buf, ompdev),
            (const float *)omp_get_mapped_ptr((void *)orbs1buf, ompdev),
            vpotbuf, hbuf) != 0) {
        /* the device call failed (no room while other ranks hold the
           device): the host path, whose blocked loops are an order of
           magnitude faster than a scan of the packed tables; it adds to H
           itself, so the packed results are not written back */
        OpenMX_Grid_Hamiltonian_CPU(grid, Cnt_kind, electronic);
        free(vpotbuf);
        free(hbuf);
        return;
    }

    if (total_h > 0) hamiltonian_state->matrix_elements_gpu_used = 1;

    for (pair = 0; pair < pair_count; pair++) {
        const int Mc_AN = pair_Mc_AN[pair];
        const int h_AN = pair_h_AN[pair];
        const int NO0 = pair_NO0[pair];
        const int NO1 = pair_NO1[pair];
        const size_t mat_size = (size_t)NO0 * (size_t)NO1;
        const size_t h_off = pair_h_offset[pair];
        int i, j;

        for (spin = 0; spin < spin_count; spin++) {
            for (i = 0; i < NO0; i++) {
                for (j = 0; j < NO1; j++) {
                    size_t idx = h_off + (size_t)spin * mat_size + (size_t)i * (size_t)NO1 + (size_t)j;
                    if (Cnt_kind == 0) {
                        H[spin][Mc_AN][h_AN][i][j] = hbuf[idx];
                    } else {
                        CntH[spin][Mc_AN][h_AN][i][j] = hbuf[idx];
                    }
                }
            }
        }
    }

    free(vpotbuf);
    free(hbuf);
}

static void Calc_MatrixElements_dVH_Vxc_VNA_OpenMP(OpenMXHamiltonianGpuState *hamiltonian_state, OpenMXGridWorkspace *grid, const OpenMXAtomicViews *atomic, int Cnt_kind, const OpenMXElectronicViews *electronic)
{
  double *****CntH=electronic->CntH;
  double *****H=electronic->H;

    int Mc_AN, Gc_AN, h_AN, Gh_AN, Mh_AN, Cwan, Hwan;
    int numprocs, myid;
    int spin_count, pair_count, pair;
    int *pair_Mc_AN, *pair_h_AN, *pair_NO0, *pair_NO1, *pair_NOLG;
    int *nolg_MN, *nolg_Nc;
    size_t *pair_h_offset, *pair_nolg_offset, *pair_orbs0_offset, *pair_orbs1_offset;
    size_t total_h, total_nolg, total_nolg_all, total_orbs0, total_orbs1;
    size_t packed_total_h, packed_total_orbs0, packed_total_orbs1;
    int max_output_count = 0, max_no = 0, max_nolg = 0, host_done = 0;
    double *hbuf, *vpotbuf;
    Type_Orbs_Grid *orbs0buf, *orbs1buf;

    MPI_Comm_size(mpi_comm_level1, &numprocs);
    MPI_Comm_rank(mpi_comm_level1, &myid);
    (void)numprocs;

    if (Set_Hamiltonian_ME_CacheReusable(hamiltonian_state, Cnt_kind)) {
        Calc_MatrixElements_dVH_Vxc_VNA_OpenMP_Resident(hamiltonian_state, grid, Cnt_kind, electronic);
        return;
    }
    Set_Hamiltonian_Invalidate_OpenMP_MatrixElements_Cache(hamiltonian_state);

    if (Cnt_kind != 0 && Cnt_kind != 1) {
        Set_Hamiltonian_abort("Calc_MatrixElements_dVH_Vxc_VNA_OpenMP", "Cnt_kind must be 0 or 1", myid);
    }

    if (SpinP_switch != 0 && SpinP_switch != 1 && SpinP_switch != 3) {
        Set_Hamiltonian_abort("Calc_MatrixElements_dVH_Vxc_VNA_OpenMP", "SpinP_switch must be 0, 1, or 3", myid);
    }

    spin_count = (SpinP_switch == 3) ? 4 : (SpinP_switch + 1);

    pair_count = 0;
    total_h = 0;
    total_nolg = 0;
    total_orbs0 = 0;
    total_orbs1 = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        Gc_AN = M2G[Mc_AN];
        Cwan = WhatSpecies[Gc_AN];

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int NO0, NO1, NOLG;

            Gh_AN = natn[Gc_AN][h_AN];
            Hwan = WhatSpecies[Gh_AN];
            NOLG = NumOLG[Mc_AN][h_AN];

            if (Cnt_kind == 0) {
                NO0 = atomic->species.orbitals[Cwan];
                NO1 = atomic->species.orbitals[Hwan];
            } else {
                NO0 = atomic->species.contracted_orbitals[Cwan];
                NO1 = atomic->species.contracted_orbitals[Hwan];
            }

            total_h += (size_t)spin_count * (size_t)NO0 * (size_t)NO1;
            if (max_output_count < spin_count * NO0 * NO1) max_output_count = spin_count * NO0 * NO1;
            if (max_no < NO0) max_no = NO0;
            if (max_no < NO1) max_no = NO1;
            if (max_nolg < NOLG) max_nolg = NOLG;
            total_nolg += (size_t)NOLG;
            total_orbs1 += (size_t)NOLG * (size_t)NO1;
            pair_count++;
        }
        /* the central atom's orbitals once per point of its sphere (the
           pairs select their overlap points through nolg_Nc) */
        total_orbs0 += (size_t)GridN_Atom[Gc_AN] *
                       (size_t)((Cnt_kind == 0) ? atomic->species.orbitals[Cwan] : atomic->species.contracted_orbitals[Cwan]);
    }

    pair_Mc_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openmp pair_Mc_AN", myid);
    pair_h_AN = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openmp pair_h_AN", myid);
    pair_NO0 = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openmp pair_NO0", myid);
    pair_NO1 = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openmp pair_NO1", myid);
    pair_NOLG = (int *)Set_Hamiltonian_malloc(sizeof(int) * (size_t)pair_count, "openmp pair_NOLG", myid);
    pair_h_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openmp pair_h_offset", myid);
    pair_nolg_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openmp pair_nolg_offset", myid);
    pair_orbs0_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openmp pair_orbs0_offset", myid);
    pair_orbs1_offset =
        (size_t *)Set_Hamiltonian_malloc(sizeof(size_t) * (size_t)pair_count, "openmp pair_orbs1_offset", myid);
    hbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * total_h, "openmp hbuf", myid);
    vpotbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * (size_t)spin_count * total_nolg, "openmp vpotbuf", myid);
    orbs0buf =
        (Type_Orbs_Grid *)Set_Hamiltonian_malloc(sizeof(Type_Orbs_Grid) * total_orbs0, "openmp orbs0buf", myid);
    orbs1buf =
        (Type_Orbs_Grid *)Set_Hamiltonian_malloc(sizeof(Type_Orbs_Grid) * total_orbs1, "openmp orbs1buf", myid);
    nolg_MN = (int *)Set_Hamiltonian_malloc(sizeof(int) * total_nolg, "openmp nolg_MN", myid);
    nolg_Nc = (int *)Set_Hamiltonian_malloc(sizeof(int) * total_nolg, "openmp nolg_Nc", myid);

    total_nolg_all = total_nolg;
    packed_total_h = total_h;
    packed_total_orbs0 = total_orbs0;
    packed_total_orbs1 = total_orbs1;

    pair = 0;
    total_h = 0;
    total_nolg = 0;
    total_orbs0 = 0;
    total_orbs1 = 0;
    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
        const size_t atom_orbs0_offset = total_orbs0;

        Gc_AN = M2G[Mc_AN];
        Cwan = WhatSpecies[Gc_AN];

        {
            const int NO0 = (Cnt_kind == 0) ? atomic->species.orbitals[Cwan] : atomic->species.contracted_orbitals[Cwan];
            int Nc, i;

            for (Nc = 0; Nc < GridN_Atom[Gc_AN]; Nc++) {
                for (i = 0; i < NO0; i++) {
                    orbs0buf[atom_orbs0_offset + (size_t)Nc * (size_t)NO0 + (size_t)i] = Orbs_Grid[Mc_AN][Nc][i];
                }
            }
            total_orbs0 += (size_t)GridN_Atom[Gc_AN] * (size_t)NO0;
        }

        for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
            int NO0, NO1, NOLG;
            size_t mat_size;
            int spin, i, j, Nog;

            Gh_AN = natn[Gc_AN][h_AN];
            Mh_AN = F_G2M[Gh_AN];
            Hwan = WhatSpecies[Gh_AN];
            NOLG = NumOLG[Mc_AN][h_AN];

            if (Cnt_kind == 0) {
                NO0 = atomic->species.orbitals[Cwan];
                NO1 = atomic->species.orbitals[Hwan];
            } else {
                NO0 = atomic->species.contracted_orbitals[Cwan];
                NO1 = atomic->species.contracted_orbitals[Hwan];
            }

            mat_size = (size_t)NO0 * (size_t)NO1;

            pair_Mc_AN[pair] = Mc_AN;
            pair_h_AN[pair] = h_AN;
            pair_NO0[pair] = NO0;
            pair_NO1[pair] = NO1;
            pair_NOLG[pair] = NOLG;
            pair_h_offset[pair] = total_h;
            pair_nolg_offset[pair] = total_nolg;
            pair_orbs0_offset[pair] = atom_orbs0_offset;
            pair_orbs1_offset[pair] = total_orbs1;

            for (spin = 0; spin < spin_count; spin++) {
                for (i = 0; i < NO0; i++) {
                    for (j = 0; j < NO1; j++) {
                        size_t idx = total_h + (size_t)spin * mat_size + (size_t)i * (size_t)NO1 + (size_t)j;
                        hbuf[idx] = (Cnt_kind == 0) ? H[spin][Mc_AN][h_AN][i][j] : CntH[spin][Mc_AN][h_AN][i][j];
                    }
                }
            }

            for (Nog = 0; Nog < NOLG; Nog++) {
                int Nc = GListTAtoms1[Mc_AN][h_AN][Nog];
                int MN = MGridListAtom[Mc_AN][Nc];
                int Nh = GListTAtoms2[Mc_AN][h_AN][Nog];
                Type_Orbs_Grid *orbs1 = (G2ID[Gh_AN] == myid) ? Orbs_Grid[Mh_AN][Nh] : Orbs_Grid_FNAN[Mc_AN][h_AN][Nog];

                nolg_MN[total_nolg + (size_t)Nog] = MN;
                nolg_Nc[total_nolg + (size_t)Nog] = Nc;

                for (j = 0; j < NO1; j++) {
                    orbs1buf[total_orbs1 + (size_t)Nog * (size_t)NO1 + (size_t)j] = orbs1[j];
                }
                for (spin = 0; spin < spin_count; spin++) {
                    vpotbuf[(size_t)spin * total_nolg_all + total_nolg + (size_t)Nog] =
                        GridVol * Vpot_Grid[spin][MN];
                }
            }

            total_h += (size_t)spin_count * mat_size;
            total_nolg += (size_t)NOLG;
            total_orbs1 += (size_t)NOLG * (size_t)NO1;
            pair++;
        }
    }

    {

        if (openmx_env_flag_at(OPENMX_ENV_OTF_CHECK, 0) && Cnt_kind == 0) {
            Set_Hamiltonian_OTF_Check(hamiltonian_state, atomic, pair_count, pair_Mc_AN, pair_h_AN, pair_NO0, pair_NO1, pair_NOLG,
                                      pair_nolg_offset, pair_orbs1_offset, nolg_Nc, total_nolg_all,
                                      orbs0buf, packed_total_orbs0, orbs1buf, packed_total_orbs1, myid);
        }
    }

    if (Set_Hamiltonian_Hip_MatrixElements(
            pair_count, spin_count, max_output_count, max_no, max_nolg,
            packed_total_h, total_nolg_all, packed_total_orbs0, packed_total_orbs1,
            pair_NO0, pair_NO1, pair_NOLG, pair_h_offset, pair_nolg_offset,
            pair_orbs0_offset, pair_orbs1_offset, nolg_Nc, vpotbuf,
            (const float *)orbs0buf, (const float *)orbs1buf, hbuf) != 0) {
        /* the device call failed: the host path (blocked loops, it adds to
           H itself) instead of a scan of the packed tables; the tables
           are still cached below */
        OpenMX_Grid_Hamiltonian_CPU(grid, Cnt_kind, electronic);
        host_done = 1;
    }

    if (!host_done && packed_total_h > 0) hamiltonian_state->matrix_elements_gpu_used = 1;

    for (pair = 0; pair < pair_count && !host_done; pair++) {
        int NO0 = pair_NO0[pair];
        int NO1 = pair_NO1[pair];
        int spin, i, j;
        size_t mat_size = (size_t)NO0 * (size_t)NO1;
        size_t h_off = pair_h_offset[pair];
        Mc_AN = pair_Mc_AN[pair];
        h_AN = pair_h_AN[pair];

        for (spin = 0; spin < spin_count; spin++) {
            for (i = 0; i < NO0; i++) {
                for (j = 0; j < NO1; j++) {
                    size_t idx = h_off + (size_t)spin * mat_size + (size_t)i * (size_t)NO1 + (size_t)j;
                    if (Cnt_kind == 0) {
                        H[spin][Mc_AN][h_AN][i][j] = hbuf[idx];
                    } else {
                        CntH[spin][Mc_AN][h_AN][i][j] = hbuf[idx];
                    }
                }
            }
        }
    }

    {
        SetHamiltonianMETableCache *c = &hamiltonian_state->cache;
        const int keep_device_resident = Set_Hamiltonian_ME_KeepDeviceResident(hamiltonian_state);
        int resident_ok = 0;

        c->ready = 1; c->cnt_kind = Cnt_kind;
        c->pair_Mc_AN=pair_Mc_AN; c->pair_h_AN=pair_h_AN;
        c->pair_NO0=pair_NO0; c->pair_NO1=pair_NO1; c->pair_NOLG=pair_NOLG;
        c->nolg_MN=nolg_MN; c->nolg_Nc=nolg_Nc;
        c->pair_h_offset=pair_h_offset; c->pair_nolg_offset=pair_nolg_offset;
        c->pair_orbs0_offset=pair_orbs0_offset; c->pair_orbs1_offset=pair_orbs1_offset;
        c->orbs0buf=orbs0buf; c->orbs1buf=orbs1buf;

        c->t.pair_count=pair_count; c->t.total_h=packed_total_h;
        c->t.total_nolg=total_nolg_all; c->t.total_orbs0=packed_total_orbs0;
        c->t.total_orbs1=packed_total_orbs1;
        c->t.pair_Mc_AN=pair_Mc_AN; c->t.pair_h_AN=pair_h_AN;
        c->t.pair_NO0=pair_NO0; c->t.pair_NO1=pair_NO1; c->t.pair_NOLG=pair_NOLG;
        c->t.nolg_MN=nolg_MN; c->t.nolg_Nc=nolg_Nc;
        c->t.pair_h_offset=pair_h_offset; c->t.pair_nolg_offset=pair_nolg_offset;
        c->t.pair_orbs0_offset=pair_orbs0_offset; c->t.pair_orbs1_offset=pair_orbs1_offset;
        c->t.orbs0buf=orbs0buf; c->t.orbs1buf=orbs1buf;

        if (keep_device_resident) {
            resident_ok = 1;
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, pair_NO0,sizeof(int)*(size_t)pair_count);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, pair_NO1,sizeof(int)*(size_t)pair_count);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, pair_NOLG,sizeof(int)*(size_t)pair_count);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, nolg_MN,sizeof(int)*total_nolg_all);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, nolg_Nc,sizeof(int)*total_nolg_all);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, pair_h_offset,sizeof(size_t)*(size_t)pair_count);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, pair_nolg_offset,sizeof(size_t)*(size_t)pair_count);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, pair_orbs0_offset,sizeof(size_t)*(size_t)pair_count);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, pair_orbs1_offset,sizeof(size_t)*(size_t)pair_count);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, orbs0buf,sizeof(Type_Orbs_Grid)*packed_total_orbs0);
            resident_ok = resident_ok && Set_Hamiltonian_ME_Associate(hamiltonian_state, orbs1buf,sizeof(Type_Orbs_Grid)*packed_total_orbs1);
        }
        c->t.meta_resident=resident_ok; c->t.nolg_resident=resident_ok;
        c->t.orbs0_resident=resident_ok; c->t.orbs1_resident=resident_ok;
        if (keep_device_resident && !resident_ok) {
            /* no room for the resident tables: from the next call on this
               rank takes the on-the-fly tiles rather than building and
               uploading the tables for every call */
            hamiltonian_state->residency_demoted = 1;
        }
        if (!resident_ok) {
            /* An allocation or association may fail after earlier entries
               succeeded.  Do not leave those partial mappings live merely
               because the aggregate resident flags are false. */
            Set_Hamiltonian_ME_Disassociate(pair_NO0);
            Set_Hamiltonian_ME_Disassociate(pair_NO1);
            Set_Hamiltonian_ME_Disassociate(pair_NOLG);
            Set_Hamiltonian_ME_Disassociate(nolg_MN);
            Set_Hamiltonian_ME_Disassociate(nolg_Nc);
            Set_Hamiltonian_ME_Disassociate(pair_h_offset);
            Set_Hamiltonian_ME_Disassociate(pair_nolg_offset);
            Set_Hamiltonian_ME_Disassociate(pair_orbs0_offset);
            Set_Hamiltonian_ME_Disassociate(pair_orbs1_offset);
            Set_Hamiltonian_ME_Disassociate(orbs0buf);
            Set_Hamiltonian_ME_Disassociate(orbs1buf);
            c->t.meta_resident=c->t.nolg_resident=0;
            c->t.orbs0_resident=c->t.orbs1_resident=0;
        }
        if (!keep_device_resident && myid == Host_ID) {

            if (openmx_env_flag_at(OPENMX_ENV_BAND_CACHE_TRACE, 0)) {
                printf("<DFT> Set_Hamiltonian orbital-table residency skipped for NC eigensolver\n");
                fflush(stdout);
            }
        }
    }
    free(vpotbuf);
    free(hbuf);
}
