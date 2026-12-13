/* Private to Set_Orbitals_Grid.c. Included after the shared declarations. */

/* The device working set of Set_Orbitals_Grid_GPU on this rank: its staging
   arena (the per-atom maxima; keep in sync with the layout there) plus the
   species' tables that Set_Orbitals_Grid_OTF_Prepare uploads (the FP64
   radial tables, a double-float copy of the radial functions and the cell
   translations). */
static size_t SOG_device_need_Hip(const OpenMXAtomicViews *atomic,int myid)
{
  size_t max_pts=0,max_chi=0,max_fpts=0,max_fchi=0,rv_cnt=0,rwf_cnt=0,pos=0,cnt;
  int npair_cap=0;
  for (int Mc_AN=1;Mc_AN<=Matomnum;Mc_AN++) {
    size_t fpts=0,fchi=0;
    int npair=0;
    const int Gc_AN=M2G[Mc_AN];
    const int NO0=atomic->species.orbitals[WhatSpecies[Gc_AN]];
    if (max_pts<(size_t)GridN_Atom[Gc_AN]) max_pts=(size_t)GridN_Atom[Gc_AN];
    cnt=(size_t)GridN_Atom[Gc_AN]*(size_t)NO0;
    if (max_chi<cnt) max_chi=cnt;
    for (int h_AN=0;h_AN<=FNAN[Gc_AN];h_AN++) {
      const int Gh_AN=natn[Gc_AN][h_AN];
      if (G2ID[Gh_AN]!=myid && 0<NumOLG[Mc_AN][h_AN]) {
        if ((size_t)NumOLG[Mc_AN][h_AN]>(size_t)INT_MAX-fpts) return SIZE_MAX;
        fpts+=(size_t)NumOLG[Mc_AN][h_AN];
        fchi+=(size_t)NumOLG[Mc_AN][h_AN]*(size_t)atomic->species.orbitals[WhatSpecies[Gh_AN]];
        npair++;
      }
    }
    if (max_fpts<fpts) max_fpts=fpts;
    if (max_fchi<fchi) max_fchi=fchi;
    if (npair_cap<npair) npair_cap=npair;
  }
  if (npair_cap<1) npair_cap=1;
  if (0<Matomnum) {
    (void)SOG_arena_off(&pos,sizeof(int)*(max_pts==0 ? 1 : max_pts));
    (void)SOG_arena_off(&pos,sizeof(int)*(max_pts==0 ? 1 : max_pts));
    (void)SOG_arena_off(&pos,sizeof(int)*(max_fpts==0 ? 1 : max_fpts));
    (void)SOG_arena_off(&pos,sizeof(OTF_Atom)*(size_t)npair_cap);
    (void)SOG_arena_off(&pos,sizeof(int)*(size_t)npair_cap);
    (void)SOG_arena_off(&pos,sizeof(size_t)*(size_t)npair_cap);
    (void)SOG_arena_off(&pos,sizeof(size_t)*(size_t)npair_cap);
    (void)SOG_arena_off(&pos,sizeof(size_t)*(size_t)npair_cap);
    cnt=max_chi<max_fchi ? max_fchi : max_chi;
    (void)SOG_arena_off(&pos,sizeof(float)*(cnt==0 ? 1 : cnt));
  }
  for (int w=0;w<SpeciesNum;w++) {
    for (int L0=0;L0<=OTF_L0MAX;L0++) {
      const int nb=L0<=atomic->species.basis_lmax[w] ? atomic->species.basis[(size_t)w*atomic->species.angular_channels+(size_t)L0] : 0;
      rwf_cnt+=(size_t)nb*(size_t)atomic->species.pao_mesh[w];
    }
    rv_cnt+=(size_t)atomic->species.pao_mesh[w];
  }
  return pos+sizeof(double)*(rv_cnt+2*rwf_cnt+3*((size_t)TCpyCell+1));
}

/* returns 1 when the whole update ran on the device; 0 keeps the host path
   (which then rewrites every value) */
static int Set_Orbitals_Grid_GPU(OpenMXOrbitalGpuState *orbital_state, const OpenMXAtomicViews *atomic)
{
  int myid;
  int Mc_AN, Gc_AN, Cwan, h_AN, Gh_AN, Hwan, Rnh, NO0, NO1;
  int npair_cap;
  size_t max_pts = 0, max_chi = 0, max_fpts = 0, max_fchi = 0, cnt;
  float *chi_host = NULL;
  int *nog_host = NULL, *pair_hAN = NULL;
  unsigned char *desc_host = NULL, *arena = NULL;
  OTF_Atom *atom_host;
  int *npts_host;
  size_t *ioff_host, *ooff_host, *soff_host;
  size_t pos = 0, arena_bytes, desc_bytes;
  size_t o_gla, o_cla, o_nog, o_dsc, o_atm, o_npt, o_iof, o_oof, o_sof, o_chi;
  double Stime_atom, Etime_atom;

  MPI_Comm_rank(mpi_comm_level1, &myid);

  /* nothing to evaluate on this rank */
  if (Matomnum <= 0) return 1;

  /* the species' tables on the device: those of the on-the-fly tiles,
     which keep them for this geometry */
  if (!Set_Orbitals_Grid_OTF_Prepare(orbital_state, atomic)) {
    if (!orbital_state->table_notice_done) {
      orbital_state->table_notice_done = 1;
      fprintf(stderr, "Set_Orbitals_Grid: device orbital tables unavailable; using the host path.\n");
      fflush(stderr);
    }
    return 0;
  }

  /* ---- per-atom staging maxima ---- */

  npair_cap = 0;
  for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {
    size_t fpts = 0, fchi = 0;
    int npair = 0;

    Gc_AN = M2G[Mc_AN];
    Cwan = WhatSpecies[Gc_AN];
    NO0 = atomic->species.orbitals[Cwan];

    if (max_pts < (size_t)GridN_Atom[Gc_AN]) max_pts = (size_t)GridN_Atom[Gc_AN];
    cnt = (size_t)GridN_Atom[Gc_AN] * (size_t)NO0;
    if (max_chi < cnt) max_chi = cnt;

    for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {
      Gh_AN = natn[Gc_AN][h_AN];
      if (G2ID[Gh_AN] != myid && 0 < NumOLG[Mc_AN][h_AN]) {
        NO1 = atomic->species.orbitals[WhatSpecies[Gh_AN]];
        /* Per-pair point offsets and the evaluation count use the int ABI. */
        if ((size_t)NumOLG[Mc_AN][h_AN]>(size_t)INT_MAX-fpts) return 0;
        fpts += (size_t)NumOLG[Mc_AN][h_AN];
        fchi += (size_t)NumOLG[Mc_AN][h_AN] * (size_t)NO1;
        npair++;
      }
    }
    if (max_fpts < fpts) max_fpts = fpts;
    if (max_fchi < fchi) max_fchi = fchi;
    if (npair_cap < npair) npair_cap = npair;
  }
  if (npair_cap < 1) npair_cap = 1;

  /* ---- one arena claim covers the staging; the item descriptors of
     OTF_Orbitals_Eval_FP64 go up as one copy of desc_host ---- */

  o_gla = SOG_arena_off(&pos, sizeof(int) * (max_pts == 0 ? 1 : max_pts));
  o_cla = SOG_arena_off(&pos, sizeof(int) * (max_pts == 0 ? 1 : max_pts));
  o_nog = SOG_arena_off(&pos, sizeof(int) * (max_fpts == 0 ? 1 : max_fpts));
  o_dsc = pos;
  o_atm = SOG_arena_off(&pos, sizeof(OTF_Atom) * (size_t)npair_cap);
  o_npt = SOG_arena_off(&pos, sizeof(int) * (size_t)npair_cap);
  o_iof = SOG_arena_off(&pos, sizeof(size_t) * (size_t)npair_cap);
  o_oof = SOG_arena_off(&pos, sizeof(size_t) * (size_t)npair_cap);
  o_sof = SOG_arena_off(&pos, sizeof(size_t) * (size_t)npair_cap);
  desc_bytes = pos - o_dsc;
  cnt = (max_chi < max_fchi ? max_fchi : max_chi);
  o_chi = SOG_arena_off(&pos, sizeof(float) * (cnt == 0 ? 1 : cnt));
  arena_bytes = pos;

  chi_host = (float*)malloc(sizeof(float) * (cnt == 0 ? 1 : cnt));
  nog_host = (int*)malloc(sizeof(int) * (max_fpts == 0 ? 1 : max_fpts));
  pair_hAN = (int*)malloc(sizeof(int) * (size_t)npair_cap);
  desc_host = (unsigned char*)calloc(desc_bytes, 1);

  if (chi_host == NULL || nog_host == NULL || pair_hAN == NULL || desc_host == NULL) goto host_fallback;

  atom_host = (OTF_Atom*)(void*)(desc_host + (o_atm - o_dsc));
  npts_host = (int*)(void*)(desc_host + (o_npt - o_dsc));
  ioff_host = (size_t*)(void*)(desc_host + (o_iof - o_dsc));
  ooff_host = (size_t*)(void*)(desc_host + (o_oof - o_dsc));
  soff_host = (size_t*)(void*)(desc_host + (o_sof - o_dsc));

  arena = (unsigned char*)SOG_arena_try(arena_bytes);
  if (arena == NULL) {
    if (!orbital_state->fail_notice_done && 2 <= level_stdout) {
      orbital_state->fail_notice_done = 1;
      fprintf(stderr,
              "Set_Orbitals_Grid: %.1f MiB of device staging unavailable; using the host path.\n",
              (double)arena_bytes / (1024.0 * 1024.0));
      fflush(stderr);
    }
    goto host_fallback;
  }

  {
    const int *d_gla = (const int*)(const void*)(arena + o_gla);
    const int *d_cla = (const int*)(const void*)(arena + o_cla);
    const int *d_nog = (const int*)(const void*)(arena + o_nog);
    const OTF_Atom *d_atm = (const OTF_Atom*)(const void*)(arena + o_atm);
    const int *d_npt = (const int*)(const void*)(arena + o_npt);
    const size_t *d_iof = (const size_t*)(const void*)(arena + o_iof);
    const size_t *d_oof = (const size_t*)(const void*)(arena + o_oof);
    const size_t *d_sof = (const size_t*)(const void*)(arena + o_sof);
    float *d_chi = (float*)(void*)(arena + o_chi);

    for (Mc_AN = 1; Mc_AN <= Matomnum; Mc_AN++) {

      int npts, npair, max_nolg;
      size_t fpts, fchi;

      dtime(&Stime_atom);

      Gc_AN = M2G[Mc_AN];
      Cwan = WhatSpecies[Gc_AN];
      NO0 = atomic->species.orbitals[Cwan];
      npts = GridN_Atom[Gc_AN];

      /* ---- part 1: the atom's own orbitals on its grid ---- */

      if (0 < npts) {

        int Nc, i;

        atom_host[0].wan = Cwan;
        atom_host[0].no = NO0;
        atom_host[0].gx = Gxyz[Gc_AN][1];
        atom_host[0].gy = Gxyz[Gc_AN][2];
        atom_host[0].gz = Gxyz[Gc_AN][3];
        atom_host[0].ax = 0.0;
        atom_host[0].ay = 0.0;
        atom_host[0].az = 0.0;
        npts_host[0] = npts;
        ioff_host[0] = 0;
        ooff_host[0] = 0;
        soff_host[0] = 0;

        if (hipMemcpy((void*)d_gla, GridListAtom[Mc_AN], sizeof(int) * (size_t)npts,
                      hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy((void*)d_cla, CellListAtom[Mc_AN], sizeof(int) * (size_t)npts,
                      hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(arena + o_dsc, desc_host, desc_bytes, hipMemcpyHostToDevice) != hipSuccess ||
            OTF_Orbitals_Eval_FP64(orbital_state, NULL, 1, npts, d_atm, d_npt, d_iof, d_oof, d_sof, NULL,
                                   d_gla, d_cla, d_chi) != 0 ||
            hipMemcpy(chi_host, d_chi, sizeof(float) * (size_t)npts * (size_t)NO0,
                      hipMemcpyDeviceToHost) != hipSuccess) goto device_failure;

#pragma omp parallel for private(i)
        for (Nc = 0; Nc < npts; Nc++) {
          const float *src = chi_host + (size_t)Nc * (size_t)NO0;
          Type_Orbs_Grid *dst = Orbs_Grid[Mc_AN][Nc];

          for (i = 0; i < NO0; i++) dst[i] = src[i];
        }
      }

      /* ---- part 2: remote neighbours on the shared grid points (indices
         into the atom's own grid lists, still on the device) ---- */

      npair = 0;
      max_nolg = 0;
      fpts = 0;
      fchi = 0;
      for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

        Gh_AN = natn[Gc_AN][h_AN];

        if (G2ID[Gh_AN] != myid && 0 < NumOLG[Mc_AN][h_AN]) {

          const int nolg = NumOLG[Mc_AN][h_AN];

          Rnh = ncn[Gc_AN][h_AN];
          Hwan = WhatSpecies[Gh_AN];
          NO1 = atomic->species.orbitals[Hwan];

          atom_host[npair].wan = Hwan;
          atom_host[npair].no = NO1;
          atom_host[npair].gx = Gxyz[Gh_AN][1];
          atom_host[npair].gy = Gxyz[Gh_AN][2];
          atom_host[npair].gz = Gxyz[Gh_AN][3];
          atom_host[npair].ax = atv[Rnh][1];
          atom_host[npair].ay = atv[Rnh][2];
          atom_host[npair].az = atv[Rnh][3];
          npts_host[npair] = nolg;
          ioff_host[npair] = fpts;
          ooff_host[npair] = fchi;
          soff_host[npair] = 0;
          pair_hAN[npair] = h_AN;
          memcpy(nog_host + fpts, GListTAtoms1[Mc_AN][h_AN], sizeof(int) * (size_t)nolg);
          if (max_nolg < nolg) max_nolg = nolg;

          fpts += (size_t)nolg;
          fchi += (size_t)nolg * (size_t)NO1;
          npair++;
        }
      }

      if (0 < npair) {

        int p;

        if (hipMemcpy((void*)d_nog, nog_host, sizeof(int) * fpts, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(arena + o_dsc, desc_host, desc_bytes, hipMemcpyHostToDevice) != hipSuccess ||
            OTF_Orbitals_Eval_FP64(orbital_state, NULL, npair, max_nolg, d_atm, d_npt, d_iof, d_oof, d_sof, d_nog,
                                   d_gla, d_cla, d_chi) != 0 ||
            hipMemcpy(chi_host, d_chi, sizeof(float) * fchi, hipMemcpyDeviceToHost) != hipSuccess)
          goto device_failure;

        for (p = 0; p < npair; p++) {

          const int nolg = npts_host[p];
          const float *base = chi_host + ooff_host[p];
          Type_Orbs_Grid **dst_rows = Orbs_Grid_FNAN[Mc_AN][pair_hAN[p]];
          int Nog, j;

          NO1 = atom_host[p].no;

#pragma omp parallel for private(j)
          for (Nog = 0; Nog < nolg; Nog++) {
            const float *src = base + (size_t)Nog * (size_t)NO1;
            Type_Orbs_Grid *dst = dst_rows[Nog];

            for (j = 0; j < NO1; j++) dst[j] = src[j];
          }
        }
      }

      dtime(&Etime_atom);
      time_per_atom[Gc_AN] += Etime_atom - Stime_atom;
    }
  }

  hipFree(arena);
  free(chi_host); free(nog_host); free(pair_hAN); free(desc_host);

  if (!orbital_state->active_notice_done) {
    orbital_state->active_notice_done = 1;
    if (openmx_env_flag_at(OPENMX_ENV_ORBS_GRID_GPU_VERBOSE, 0) && myid == Host_ID) {
      fprintf(stderr, "Set_Orbitals_Grid: GPU path active\n");
      fflush(stderr);
    }
  }
  return 1;

device_failure:
  if (!orbital_state->device_notice_done) {
    orbital_state->device_notice_done = 1;
    fprintf(stderr, "Set_Orbitals_Grid: a device call failed; using the host path.\n");
    fflush(stderr);
  }
  openmx_gpu_consume_oom();
  hipFree(arena);

host_fallback:
  free(chi_host); free(nog_host); free(pair_hAN); free(desc_host);
  return 0;
}




/***********************************************************************
   The on-the-fly orbital tiles (orbs_otf_hip.h): the species' PAO tables,
   the cell translations and the grid frame on the device, for the grid
   integrals that evaluate the orbitals of each batch of atom pairs
   instead of holding the multi-GiB tables.  Built by the table build
   above or on first use, and released with every new set of orbitals (a
   new geometry).  OPENMX_ORBS_EVAL_PRECISION=df|fp64 selects the
   evaluation of the tiles (the tables are always FP64); the default is
   double-float on GPUs whose FP32 rate is at least 8 times their FP64
   rate.
***********************************************************************/

extern int openmx_gpu_fp32_fp64_ratio(void);

/* set when this rank cannot evaluate the orbitals on the device (an
   ineligible basis or device, tables outside the evaluator) and kept
   until the next release; a failed allocation or transfer is not, so that
   a rank short of device memory for a moment tries again at the next call
   instead of staying on the host for the rest of the geometry */


static int SOG_otf_double_float(void)
{
  const char *value;

  if (!openmx_fp32_enabled()) return 0;
  value = openmx_env_at(OPENMX_ENV_ORBS_EVAL_PRECISION);

  if (value != NULL && value[0] != '\0') {
    if (strcmp(value, "fp64") == 0 || strcmp(value, "FP64") == 0 || strcmp(value, "64") == 0 ||
        strcmp(value, "double") == 0) return 0;
    return 1;
  }
  return 8 <= openmx_gpu_fp32_fp64_ratio();
}

void Set_Orbitals_Grid_OTF_Release(OpenMXOrbitalGpuState *orbital_state)
{
  OTF_Orbitals_Release(orbital_state);
  orbital_state->unavailable = 0;
  orbital_state->fp32_enabled = -1;
}

/* 1 when the device tables are ready (built now if needed); rank-local */
int Set_Orbitals_Grid_OTF_Prepare(OpenMXOrbitalGpuState *orbital_state, const OpenMXAtomicViews *atomic)
{
  OTF_HostTables t;
  size_t *rv_off_h = NULL, *rwf_base_h = NULL;
  int *sp_mesh_h = NULL, *sp_maxl_h = NULL, *sp_nb_h = NULL;
  double *pao_rv = NULL, *pao_rwf = NULL, *atv_flat = NULL;
  size_t rv_cnt = 0, rwf_cnt = 0, r;
  int w, L0, Mul0, i, rc, ok = 0;

  if (OTF_Orbitals_Ready(orbital_state)) {
    if (orbital_state->fp32_enabled == openmx_fp32_enabled()) return 1;
    Set_Orbitals_Grid_OTF_Release(orbital_state);
  }
  if (orbital_state->unavailable) return 0;
  if (!SOG_gpu_eligible(0)) {
    orbital_state->unavailable = 1;
    return 0;
  }

  /* a failed host allocation is retried by the next call */
  rv_off_h = (size_t*)malloc(sizeof(size_t) * (size_t)(SpeciesNum + 1));
  rwf_base_h = (size_t*)malloc(sizeof(size_t) * (size_t)(SpeciesNum + 1));
  sp_mesh_h = (int*)malloc(sizeof(int) * (size_t)SpeciesNum);
  sp_maxl_h = (int*)malloc(sizeof(int) * (size_t)SpeciesNum);
  sp_nb_h = (int*)malloc(sizeof(int) * (size_t)SpeciesNum * (OTF_L0MAX + 1));
  if (!rv_off_h || !rwf_base_h || !sp_mesh_h || !sp_maxl_h || !sp_nb_h) goto done;
  for (w = 0; w < SpeciesNum; w++) {
    rv_off_h[w] = rv_cnt;
    rwf_base_h[w] = rwf_cnt;
    sp_mesh_h[w] = atomic->species.pao_mesh[w];
    sp_maxl_h[w] = atomic->species.basis_lmax[w];
    for (L0 = 0; L0 <= OTF_L0MAX; L0++) {
      int nb = (L0 <= atomic->species.basis_lmax[w] ? atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(L0)] : 0);
      sp_nb_h[w * (OTF_L0MAX + 1) + L0] = nb;
      rwf_cnt += (size_t)nb * (size_t)atomic->species.pao_mesh[w];
    }
    rv_cnt += (size_t)atomic->species.pao_mesh[w];
  }
  rv_off_h[SpeciesNum] = rv_cnt;
  rwf_base_h[SpeciesNum] = rwf_cnt;
  pao_rv = (double*)malloc(sizeof(double) * (rv_cnt == 0 ? 1 : rv_cnt));
  pao_rwf = (double*)malloc(sizeof(double) * (rwf_cnt == 0 ? 1 : rwf_cnt));
  atv_flat = (double*)malloc(sizeof(double) * ((size_t)TCpyCell + 1) * 3);
  if (!pao_rv || !pao_rwf || !atv_flat) goto done;
  for (w = 0; w < SpeciesNum; w++) {
    size_t rpos = rwf_base_h[w];
    for (i = 0; i < atomic->species.pao_mesh[w]; i++) pao_rv[rv_off_h[w] + (size_t)i] = openmx_radial_row2(&atomic->pao_radii,w)[i];
    for (L0 = 0; L0 <= atomic->species.basis_lmax[w]; L0++)
      for (Mul0 = 0; Mul0 < atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(L0)]; Mul0++)
        for (i = 0; i < atomic->species.pao_mesh[w]; i++) pao_rwf[rpos++] = openmx_radial_row4(&atomic->orbitals,w,L0,Mul0)[i];
  }
  for (r = 0; r <= (size_t)TCpyCell; r++) {
    atv_flat[3 * r + 0] = atv[r][1];
    atv_flat[3 * r + 1] = atv[r][2];
    atv_flat[3 * r + 2] = atv[r][3];
  }

  memset(&t, 0, sizeof(t));
  t.species = SpeciesNum;
  t.rv_off = rv_off_h;
  t.rwf_base = rwf_base_h;
  t.mesh = sp_mesh_h;
  t.maxl = sp_maxl_h;
  t.nb = sp_nb_h;
  t.rv = pao_rv;
  t.rwf = pao_rwf;
  t.rv_count = rv_cnt;
  t.rwf_count = rwf_cnt;
  t.atv = atv_flat;
  t.atv_rows = (size_t)TCpyCell + 1;
  t.ng23 = Ngrid2 * Ngrid3;
  t.ng3 = Ngrid3;
  for (i = 0; i < 3; i++) {
    t.g[i][0] = gtv[i + 1][1];
    t.g[i][1] = gtv[i + 1][2];
    t.g[i][2] = gtv[i + 1][3];
    t.org[i] = Grid_Origin[i + 1];
  }
  rc = OTF_Orbitals_Upload(orbital_state, &t, SOG_otf_double_float());
  /* tables outside the evaluator stay so until the next geometry; a
     failed device allocation or transfer (rc 0) is retried by the next
     call */
  if (rc < 0) orbital_state->unavailable = 1;
  ok = (0 < rc);
  if (ok) orbital_state->fp32_enabled = openmx_fp32_enabled();

done:
  free(rv_off_h); free(rwf_base_h); free(sp_mesh_h); free(sp_maxl_h); free(sp_nb_h);
  free(pao_rv); free(pao_rwf); free(atv_flat);
  return ok;
}
