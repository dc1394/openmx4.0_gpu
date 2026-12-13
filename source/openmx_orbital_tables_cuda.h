/* Private to Set_Orbitals_Grid.c. Included after the shared declarations. */

#pragma acc routine seq
static void SOG_point_eval_df(int wan, int no, double gx, double gy, double gz,
                              double ax, double ay, double az, int GNc, int GRc,
                              const double *atvf, const double *rv_all, const double *rwf_all,
                              const float *rwd_all, const float *mcd_all, const float *spl,
                              const size_t *rv_off, const size_t *rwf_base,
                              const int *sp_mesh, const int *sp_maxl, const int *sp_nb,
                              int ng23, int ng3,
                              double g11, double g12, double g13,
                              double g21, double g22, double g23,
                              double g31, double g32, double g33,
                              double org1, double org2, double org3,
                              float *out)
{
    /* Get_Grid_XYZ in FP64: the small difference of large coordinates */
    const int n1 = GNc / ng23;
    const int n2 = (GNc - n1 * ng23) / ng3;
    const int n3 = GNc - n1 * ng23 - n2 * ng3;

    const double x = ((double)n1 * g11 + (double)n2 * g21 + (double)n3 * g31 + org1)
                     + atvf[3 * (size_t)GRc + 0] - gx - ax;
    const double y = ((double)n1 * g12 + (double)n2 * g22 + (double)n3 * g32 + org2)
                     + atvf[3 * (size_t)GRc + 1] - gy - ay;
    const double z = ((double)n1 * g13 + (double)n2 * g23 + (double)n3 * g33 + org3)
                     + atvf[3 * (size_t)GRc + 2] - gz - az;

    const int mesh = sp_mesh[wan];
    const int maxl = sp_maxl[wan];
    const double *rv = rv_all + rv_off[wan];
    const float *mcd = mcd_all + SOG_MCD_STRIDE * rv_off[wan];
    const SOG_df one = SOG_df_mk(1.0f, 0.0f), zero = SOG_df_mk(0.0f, 0.0f);
    const SOG_df xd = SOG_df_dbl(x), yd = SOG_df_dbl(y), zd = SOG_df_dbl(z);
    const SOG_df dum = SOG_df_add(SOG_df_mul(xd, xd), SOG_df_mul(yd, yd));
    const SOG_df r = SOG_df_sqrt(SOG_df_add(dum, SOG_df_mul(zd, zd)));
    const SOG_df r1 = SOG_df_sqrt(dum);
    const double R = (double)r.hi + (double)r.lo;
    const double R1 = (double)r1.hi + (double)r1.lo;
    SOG_df siQ, coQ, siP, coP;
    SOG_df h2, dum1, dum2, dum3, dum4, y1, y2, y12, y22;
    size_t rrow;
    int m, Mul0, i1;

    if (rv[mesh - 1] < R) {
      /* outside the PAO mesh: every orbital is zero */
      for (i1 = 0; i1 < no; i1++) out[i1] = 0.0f;
      return;
    }
    if (R < rv[0]) {
      /* inside the first mesh point: the cubic extrapolation, in FP64 */
      SOG_point_eval(wan, no, gx, gy, gz, ax, ay, az, GNc, GRc, atvf, rv_all, rwf_all, rv_off, rwf_base,
                     sp_mesh, sp_maxl, sp_nb, ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33,
                     org1, org2, org3, out);
      return;
    }

    /* xyz2spherical without the angles (see SOG_point_eval) */
    {
      const double Min_r = 10e-15;

      if (Min_r <= R) {
        if (R < fabs(z)) { coQ = SOG_df_mk(z < 0.0 ? -1.0f : 1.0f, 0.0f); siQ = zero; }
        else {
          const SOG_df ir = SOG_df_div(one, r);
          coQ = SOG_df_mul(zd, ir);
          siQ = SOG_df_mul(r1, ir);
        }
        if (Min_r <= R1) {
          if (R1 < fabs(y)) { siP = SOG_df_mk(y < 0.0 ? -1.0f : 1.0f, 0.0f); coP = zero; }
          else {
            const SOG_df ir1 = SOG_df_div(one, r1);
            siP = SOG_df_mul(yd, ir1);
            coP = SOG_df_mul(xd, ir1);
          }
        }
        else {
          siP = zero;
          coP = one;
        }
      }
      else {
        coQ = zero;
        siQ = one;
        siP = zero;
        coP = one;
      }
    }

    /* the first mesh index with rv[m] >= R: an FP32 estimate from the
       logarithmic mesh, then the exact neighbours (FP64 compares) */
    {
      const float x0 = spl[2 * wan], dx = spl[2 * wan + 1];

      m = (int)((logf(r.hi) - x0) / dx) + 1;
      if (m < 1) m = 1;
      if (mesh - 1 < m) m = mesh - 1;
      while (1 < m && R <= rv[m - 1]) m--;
      while (m < mesh - 1 && rv[m] < R) m++;
    }
    {
      const float *mc = mcd + SOG_MCD_STRIDE * m;
      const SOG_df rvm1 = SOG_df_mk(mc[-SOG_MCD_STRIDE], mc[-SOG_MCD_STRIDE + 1]);

      h2 = SOG_df_mk(mc[2], mc[3]);
      dum1 = SOG_df_mk(mc[4], mc[5]);
      dum2 = SOG_df_mk(mc[6], mc[7]);
      dum3 = SOG_df_mk(mc[8], mc[9]);
      dum4 = SOG_df_mk(mc[10], mc[11]);
      y1 = SOG_df_div(SOG_df_sub(r, rvm1), h2);
      y2 = SOG_df_sub(y1, one);
      y12 = SOG_df_mul(y1, y1);
      y22 = SOG_df_mul(y2, y2);
    }

    /* Chi = RF * AF per (L0, Mul0, M0), in the order of SOG_point_eval */
    rrow = rwf_base[wan];
    i1 = 0;
    {
      const int nb = sp_nb[wan * (SOG_L0MAX + 1) + 0];
      const SOG_df c00 = SOG_df_mk(0.282094806432724f, -1.4658845692849809e-08f);

      for (Mul0 = 0; Mul0 < nb; Mul0++) {
        const SOG_df RF = SOG_radial_df(rwd_all + 2 * rrow, m, mesh, h2, dum1, dum2, dum3, dum4, y1, y2, y12, y22);
        rrow += (size_t)mesh;
        out[i1++] = SOG_df_mul(RF, c00).hi;
      }
    }
    if (1 <= maxl) {
      const int nb = sp_nb[wan * (SOG_L0MAX + 1) + 1];
      const SOG_df c1 = SOG_df_mk(0.48860251903533936f, -7.1324195438648985e-09f);
      const SOG_df d = SOG_df_mul(c1, siQ);
      const SOG_df A0 = SOG_df_mul(d, coP);
      const SOG_df A1 = SOG_df_mul(d, siP);
      const SOG_df A2 = SOG_df_mul(c1, coQ);

      for (Mul0 = 0; Mul0 < nb; Mul0++) {
        const SOG_df RF = SOG_radial_df(rwd_all + 2 * rrow, m, mesh, h2, dum1, dum2, dum3, dum4, y1, y2, y12, y22);
        rrow += (size_t)mesh;
        out[i1 + 0] = SOG_df_mul(RF, A0).hi;
        out[i1 + 1] = SOG_df_mul(RF, A1).hi;
        out[i1 + 2] = SOG_df_mul(RF, A2).hi;
        i1 += 3;
      }
    }
    if (2 <= maxl) {
      const int nb = sp_nb[wan * (SOG_L0MAX + 1) + 2];
      const SOG_df c20 = SOG_df_mk(0.946174681186676f, 1.4570884054876387e-08f);
      const SOG_df c21 = SOG_df_mk(0.31539157032966614f, -5.077146258969378e-09f);
      const SOG_df c22 = SOG_df_mk(0.5462742447853088f, -2.948926791646045e-08f);
      const SOG_df c23 = SOG_df_mk(1.0925484895706177f, -5.89785358329209e-08f);
      const SOG_df s2 = SOG_df_mul(siQ, siQ);
      const SOG_df d2 = SOG_df_mul(c23, SOG_df_mul(siQ, coQ));
      const SOG_df A0 = SOG_df_sub(SOG_df_mul(c20, SOG_df_mul(coQ, coQ)), c21);
      const SOG_df A1 = SOG_df_mul(SOG_df_mul(c22, s2), SOG_df_sub(one, SOG_df_mulf(SOG_df_mul(siP, siP), 2.0f)));
      const SOG_df A2 = SOG_df_mul(SOG_df_mul(c23, s2), SOG_df_mul(siP, coP));
      const SOG_df A3 = SOG_df_mul(d2, coP);
      const SOG_df A4 = SOG_df_mul(d2, siP);

      for (Mul0 = 0; Mul0 < nb; Mul0++) {
        const SOG_df RF = SOG_radial_df(rwd_all + 2 * rrow, m, mesh, h2, dum1, dum2, dum3, dum4, y1, y2, y12, y22);
        rrow += (size_t)mesh;
        out[i1 + 0] = SOG_df_mul(RF, A0).hi;
        out[i1 + 1] = SOG_df_mul(RF, A1).hi;
        out[i1 + 2] = SOG_df_mul(RF, A2).hi;
        out[i1 + 3] = SOG_df_mul(RF, A3).hi;
        out[i1 + 4] = SOG_df_mul(RF, A4).hi;
        i1 += 5;
      }
    }
    if (3 <= maxl) {
      const int nb = sp_nb[wan * (SOG_L0MAX + 1) + 3];
      const SOG_df c30 = SOG_df_mk(0.37317633628845215f, -3.6983360818254596e-09f);
      const SOG_df c31 = SOG_df_mk(0.4570457935333252f, 5.931140911741295e-09f);
      const SOG_df c33 = SOG_df_mk(1.4453057050704956f, 1.6249783740818202e-08f);
      const SOG_df c34 = SOG_df_mk(2.890611410140991f, 3.249955682349537e-08f);
      const SOG_df c35 = SOG_df_mk(0.5900436043739319f, -1.4447287810526177e-08f);
      const SOG_df cQ2 = SOG_df_mul(coQ, coQ);
      const SOG_df sQ2 = SOG_df_mul(siQ, siQ);
      const SOG_df sQ3 = SOG_df_mul(sQ2, siQ);
      const SOG_df cP2 = SOG_df_mul(coP, coP);
      const SOG_df sP2 = SOG_df_mul(siP, siP);
      const SOG_df five_cQ2_m1 = SOG_df_sub(SOG_df_mulf(cQ2, 5.0f), one);
      const SOG_df A0 = SOG_df_mul(c30, SOG_df_mul(coQ, SOG_df_sub(SOG_df_mulf(cQ2, 5.0f), SOG_df_mk(3.0f, 0.0f))));
      const SOG_df A1 = SOG_df_mul(c31, SOG_df_mul(SOG_df_mul(coP, siQ), five_cQ2_m1));
      const SOG_df A2 = SOG_df_mul(c31, SOG_df_mul(SOG_df_mul(siP, siQ), five_cQ2_m1));
      const SOG_df A3 = SOG_df_mul(c33, SOG_df_mul(SOG_df_mul(sQ2, coQ), SOG_df_sub(cP2, sP2)));
      const SOG_df A4 = SOG_df_mul(c34, SOG_df_mul(SOG_df_mul(sQ2, coQ), SOG_df_mul(siP, coP)));
      const SOG_df A5 = SOG_df_mul(c35, SOG_df_mul(sQ3, SOG_df_mul(coP, SOG_df_sub(SOG_df_mulf(cP2, 4.0f), SOG_df_mk(3.0f, 0.0f)))));
      const SOG_df A6 = SOG_df_mul(c35, SOG_df_mul(sQ3, SOG_df_mul(siP, SOG_df_sub(SOG_df_mk(3.0f, 0.0f), SOG_df_mulf(sP2, 4.0f)))));

      for (Mul0 = 0; Mul0 < nb; Mul0++) {
        const SOG_df RF = SOG_radial_df(rwd_all + 2 * rrow, m, mesh, h2, dum1, dum2, dum3, dum4, y1, y2, y12, y22);
        rrow += (size_t)mesh;
        out[i1 + 0] = SOG_df_mul(RF, A0).hi;
        out[i1 + 1] = SOG_df_mul(RF, A1).hi;
        out[i1 + 2] = SOG_df_mul(RF, A2).hi;
        out[i1 + 3] = SOG_df_mul(RF, A3).hi;
        out[i1 + 4] = SOG_df_mul(RF, A4).hi;
        out[i1 + 5] = SOG_df_mul(RF, A5).hi;
        out[i1 + 6] = SOG_df_mul(RF, A6).hi;
        i1 += 7;
      }
    }
}

/* One launch evaluates every grid point of one atom (part 1:
   single_pair && identity_idx, pairs[0] describes the atom itself) or
   every overlap point of all remote neighbours of one atom (part 2). */
static void SOG_gpu_eval(int npts, int identity_idx, int single_pair,
                         const int *nog, const int *ppr, const SOG_GpuPair *pairs,
                         const int *gla, const int *cla, const double *atvf,
                         const double *rv_all, const double *rwf_all,
                         const size_t *rv_off, const size_t *rwf_base,
                         const int *sp_mesh, const int *sp_maxl, const int *sp_nb,
                         int ng23, int ng3,
                         double g11, double g12, double g13,
                         double g21, double g22, double g23,
                         double g31, double g32, double g33,
                         double org1, double org2, double org3,
                         float *chi)
{
  int ip;
#pragma acc parallel loop gang vector vector_length(128) \
  deviceptr(nog, ppr, pairs, gla, cla, atvf, rv_all, rwf_all, rv_off, rwf_base, \
            sp_mesh, sp_maxl, sp_nb, chi)
  for (ip = 0; ip < npts; ip++) {
    const int pair = (single_pair ? 0 : ppr[ip]);
    const SOG_GpuPair pr = pairs[pair];
    const int Nc = (identity_idx ? ip : nog[ip]);
    float *out = chi + pr.out + (size_t)(ip - pr.pt0) * (size_t)pr.no;
    SOG_point_eval(pr.wan, pr.no, pr.gx, pr.gy, pr.gz, pr.ax, pr.ay, pr.az, gla[Nc], cla[Nc],
                   atvf, rv_all, rwf_all, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb,
                   ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33, org1, org2, org3, out);
  }
}
/* returns 1 when the whole update ran on the device; 0 keeps the host path */
static int Set_Orbitals_Grid_GPU_Part(const OpenMXAtomicViews *atomic, int first, int last, int myid)
{
  static _Thread_local int fail_notice_done = 0, active_notice_done = 0;
  int Mc_AN, Gc_AN, Cwan, h_AN, Gh_AN, Hwan, Rnh, NO0, NO1;
  int w, L0, Mul0, i, npair_cap;
  size_t max_pts = 0, max_chi = 0, max_fpts = 0, max_fchi = 0;
  size_t rv_cnt = 0, rwf_cnt = 0, atv_rows, r, cnt;
  size_t *rv_off_h = NULL, *rwf_base_h = NULL;
  int *sp_mesh_h = NULL, *sp_maxl_h = NULL, *sp_nb_h = NULL;
  double *pao_rv = NULL, *pao_rwf = NULL, *atv_flat = NULL;
  float *chi_host = NULL;
  int *ppr_host = NULL, *pair_hAN = NULL;
  SOG_GpuPair *pair_host = NULL;
  unsigned char *arena = NULL;
  size_t pos = 0, arena_bytes;
  size_t o_rv, o_rwf, o_rvo, o_rwb, o_spm, o_spx, o_spb, o_atv;
  size_t o_gla, o_cla, o_nog, o_ppr, o_prs, o_chi;
  double Stime_atom, Etime_atom;

  const int ng23 = Ngrid2 * Ngrid3;
  const int ng3 = Ngrid3;
  const double g11 = gtv[1][1], g12 = gtv[1][2], g13 = gtv[1][3];
  const double g21 = gtv[2][1], g22 = gtv[2][2], g23 = gtv[2][3];
  const double g31 = gtv[3][1], g32 = gtv[3][2], g33 = gtv[3][3];
  const double org1 = Grid_Origin[1], org2 = Grid_Origin[2], org3 = Grid_Origin[3];


  /* ---- per-atom staging maxima ---- */

  npair_cap = 0;
  for (Mc_AN = first; Mc_AN < last; Mc_AN++) {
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

  /* ---- flatten the PAO radial tables and atv ---- */

  rv_off_h = (size_t*)malloc(sizeof(size_t) * (size_t)(SpeciesNum + 1));
  rwf_base_h = (size_t*)malloc(sizeof(size_t) * (size_t)(SpeciesNum + 1));
  sp_mesh_h = (int*)malloc(sizeof(int) * (size_t)SpeciesNum);
  sp_maxl_h = (int*)malloc(sizeof(int) * (size_t)SpeciesNum);
  sp_nb_h = (int*)malloc(sizeof(int) * (size_t)SpeciesNum * (SOG_L0MAX + 1));

  if (rv_off_h == NULL || rwf_base_h == NULL || sp_mesh_h == NULL ||
      sp_maxl_h == NULL || sp_nb_h == NULL) goto host_fallback;

  for (w = 0; w < SpeciesNum; w++) {
    rv_off_h[w] = rv_cnt;
    rwf_base_h[w] = rwf_cnt;
    sp_mesh_h[w] = atomic->species.pao_mesh[w];
    sp_maxl_h[w] = atomic->species.basis_lmax[w];
    for (L0 = 0; L0 <= SOG_L0MAX; L0++) {
      int nb = (L0 <= atomic->species.basis_lmax[w] ? atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(L0)] : 0);

      sp_nb_h[w * (SOG_L0MAX + 1) + L0] = nb;
      rwf_cnt += (size_t)nb * (size_t)atomic->species.pao_mesh[w];
    }
    rv_cnt += (size_t)atomic->species.pao_mesh[w];
  }
  rv_off_h[SpeciesNum] = rv_cnt;
  rwf_base_h[SpeciesNum] = rwf_cnt;

  pao_rv = (double*)malloc(sizeof(double) * (rv_cnt == 0 ? 1 : rv_cnt));
  pao_rwf = (double*)malloc(sizeof(double) * (rwf_cnt == 0 ? 1 : rwf_cnt));
  atv_rows = (size_t)TCpyCell + 1;
  atv_flat = (double*)malloc(sizeof(double) * atv_rows * 3);
  chi_host = (float*)malloc(sizeof(float) * ((max_chi < max_fchi ? max_fchi : max_chi) == 0 ? 1 :
                                             (max_chi < max_fchi ? max_fchi : max_chi)));
  ppr_host = (int*)malloc(sizeof(int) * (max_fpts == 0 ? 1 : max_fpts));
  pair_hAN = (int*)malloc(sizeof(int) * (size_t)npair_cap);
  pair_host = (SOG_GpuPair*)malloc(sizeof(SOG_GpuPair) * (size_t)npair_cap);

  if (pao_rv == NULL || pao_rwf == NULL || atv_flat == NULL || chi_host == NULL ||
      ppr_host == NULL || pair_hAN == NULL || pair_host == NULL) goto host_fallback;

  for (w = 0; w < SpeciesNum; w++) {
    size_t rpos = rwf_base_h[w];

    for (i = 0; i < atomic->species.pao_mesh[w]; i++) {
      pao_rv[rv_off_h[w] + (size_t)i] = openmx_radial_row2(&atomic->pao_radii,w)[i];
    }
    for (L0 = 0; L0 <= atomic->species.basis_lmax[w]; L0++) {
      for (Mul0 = 0; Mul0 < atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(L0)]; Mul0++) {
        for (i = 0; i < atomic->species.pao_mesh[w]; i++) {
          pao_rwf[rpos++] = openmx_radial_row4(&atomic->orbitals,w,L0,Mul0)[i];
        }
      }
    }
  }

  for (r = 0; r < atv_rows; r++) {
    atv_flat[3 * r + 0] = atv[r][1];
    atv_flat[3 * r + 1] = atv[r][2];
    atv_flat[3 * r + 2] = atv[r][3];
  }

  /* ---- one arena claim covers the whole footprint ---- */

  o_rv = SOG_arena_off(&pos, sizeof(double) * (rv_cnt == 0 ? 1 : rv_cnt));
  o_rwf = SOG_arena_off(&pos, sizeof(double) * (rwf_cnt == 0 ? 1 : rwf_cnt));
  o_rvo = SOG_arena_off(&pos, sizeof(size_t) * (size_t)(SpeciesNum + 1));
  o_rwb = SOG_arena_off(&pos, sizeof(size_t) * (size_t)(SpeciesNum + 1));
  o_spm = SOG_arena_off(&pos, sizeof(int) * (size_t)SpeciesNum);
  o_spx = SOG_arena_off(&pos, sizeof(int) * (size_t)SpeciesNum);
  o_spb = SOG_arena_off(&pos, sizeof(int) * (size_t)SpeciesNum * (SOG_L0MAX + 1));
  o_atv = SOG_arena_off(&pos, sizeof(double) * atv_rows * 3);
  o_gla = SOG_arena_off(&pos, sizeof(int) * (max_pts == 0 ? 1 : max_pts));
  o_cla = SOG_arena_off(&pos, sizeof(int) * (max_pts == 0 ? 1 : max_pts));
  o_nog = SOG_arena_off(&pos, sizeof(int) * (max_fpts == 0 ? 1 : max_fpts));
  o_ppr = SOG_arena_off(&pos, sizeof(int) * (max_fpts == 0 ? 1 : max_fpts));
  o_prs = SOG_arena_off(&pos, sizeof(SOG_GpuPair) * (size_t)npair_cap);
  cnt = (max_chi < max_fchi ? max_fchi : max_chi);
  o_chi = SOG_arena_off(&pos, sizeof(float) * (cnt == 0 ? 1 : cnt));
  arena_bytes = pos;

  arena = (unsigned char*)SOG_arena_try(arena_bytes);
  if (arena == NULL) {
    if (!fail_notice_done && 2 <= level_stdout) {
      fail_notice_done = 1;
      fprintf(stderr,
              "Set_Orbitals_Grid: %.1f MiB of device staging unavailable; trying distributed capacity recovery.\n",
              (double)arena_bytes / (1024.0 * 1024.0));
      fflush(stderr);
    }
    goto host_fallback;
  }

  acc_memcpy_to_device(arena + o_rv, pao_rv, sizeof(double) * (rv_cnt == 0 ? 1 : rv_cnt));
  acc_memcpy_to_device(arena + o_rwf, pao_rwf, sizeof(double) * (rwf_cnt == 0 ? 1 : rwf_cnt));
  acc_memcpy_to_device(arena + o_rvo, rv_off_h, sizeof(size_t) * (size_t)(SpeciesNum + 1));
  acc_memcpy_to_device(arena + o_rwb, rwf_base_h, sizeof(size_t) * (size_t)(SpeciesNum + 1));
  acc_memcpy_to_device(arena + o_spm, sp_mesh_h, sizeof(int) * (size_t)SpeciesNum);
  acc_memcpy_to_device(arena + o_spx, sp_maxl_h, sizeof(int) * (size_t)SpeciesNum);
  acc_memcpy_to_device(arena + o_spb, sp_nb_h, sizeof(int) * (size_t)SpeciesNum * (SOG_L0MAX + 1));
  acc_memcpy_to_device(arena + o_atv, atv_flat, sizeof(double) * atv_rows * 3);

  {
    const int *d_gla = (const int*)(const void*)(arena + o_gla);
    const int *d_cla = (const int*)(const void*)(arena + o_cla);
    const int *d_nog = (const int*)(const void*)(arena + o_nog);
    const int *d_ppr = (const int*)(const void*)(arena + o_ppr);
    const SOG_GpuPair *d_prs = (const SOG_GpuPair*)(const void*)(arena + o_prs);
    const double *d_atv = (const double*)(const void*)(arena + o_atv);
    const double *d_rv = (const double*)(const void*)(arena + o_rv);
    const double *d_rwf = (const double*)(const void*)(arena + o_rwf);
    const size_t *d_rvo = (const size_t*)(const void*)(arena + o_rvo);
    const size_t *d_rwb = (const size_t*)(const void*)(arena + o_rwb);
    const int *d_spm = (const int*)(const void*)(arena + o_spm);
    const int *d_spx = (const int*)(const void*)(arena + o_spx);
    const int *d_spb = (const int*)(const void*)(arena + o_spb);
    float *d_chi = (float*)(void*)(arena + o_chi);

    for (Mc_AN = first; Mc_AN < last; Mc_AN++) {

      int npts, npair;
      size_t fpts, fchi;

      dtime(&Stime_atom);

      Gc_AN = M2G[Mc_AN];
      Cwan = WhatSpecies[Gc_AN];
      NO0 = atomic->species.orbitals[Cwan];
      npts = GridN_Atom[Gc_AN];

      /* ---- part 1: the atom's own orbitals on its grid ---- */

      if (0 < npts) {

        int Nc;

        acc_memcpy_to_device((void*)d_gla, GridListAtom[Mc_AN], sizeof(int) * (size_t)npts);
        acc_memcpy_to_device((void*)d_cla, CellListAtom[Mc_AN], sizeof(int) * (size_t)npts);

        pair_host[0].wan = Cwan;
        pair_host[0].no = NO0;
        pair_host[0].pt0 = 0;
        pair_host[0].pad = 0;
        pair_host[0].out = 0;
        pair_host[0].gx = Gxyz[Gc_AN][1];
        pair_host[0].gy = Gxyz[Gc_AN][2];
        pair_host[0].gz = Gxyz[Gc_AN][3];
        pair_host[0].ax = 0.0;
        pair_host[0].ay = 0.0;
        pair_host[0].az = 0.0;
        acc_memcpy_to_device((void*)d_prs, pair_host, sizeof(SOG_GpuPair));

        SOG_gpu_eval(npts, 1, 1, d_nog, d_ppr, d_prs, d_gla, d_cla, d_atv,
                     d_rv, d_rwf, d_rvo, d_rwb, d_spm, d_spx, d_spb,
                     ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33,
                     org1, org2, org3, d_chi);

        acc_memcpy_from_device(chi_host, d_chi, sizeof(float) * (size_t)npts * (size_t)NO0);

#pragma omp parallel for if(!omp_in_parallel()) private(i)
        for (Nc = 0; Nc < npts; Nc++) {
          const float *src = chi_host + (size_t)Nc * (size_t)NO0;
          Type_Orbs_Grid *dst = Orbs_Grid[Mc_AN][Nc];

          for (i = 0; i < NO0; i++) dst[i] = src[i];
        }
      }

      /* ---- part 2: remote neighbours on the shared grid points ---- */

      npair = 0;
      fpts = 0;
      fchi = 0;
      for (h_AN = 0; h_AN <= FNAN[Gc_AN]; h_AN++) {

        Gh_AN = natn[Gc_AN][h_AN];

        if (G2ID[Gh_AN] != myid && 0 < NumOLG[Mc_AN][h_AN]) {

          const int nolg = NumOLG[Mc_AN][h_AN];
          size_t k;

          Rnh = ncn[Gc_AN][h_AN];
          Hwan = WhatSpecies[Gh_AN];
          NO1 = atomic->species.orbitals[Hwan];

          pair_host[npair].wan = Hwan;
          pair_host[npair].no = NO1;
          pair_host[npair].pt0 = (int)fpts;
          pair_host[npair].pad = 0;
          pair_host[npair].out = fchi;
          pair_host[npair].gx = Gxyz[Gh_AN][1];
          pair_host[npair].gy = Gxyz[Gh_AN][2];
          pair_host[npair].gz = Gxyz[Gh_AN][3];
          pair_host[npair].ax = atv[Rnh][1];
          pair_host[npair].ay = atv[Rnh][2];
          pair_host[npair].az = atv[Rnh][3];
          pair_hAN[npair] = h_AN;

          acc_memcpy_to_device((void*)(d_nog + fpts), GListTAtoms1[Mc_AN][h_AN],
                               sizeof(int) * (size_t)nolg);
          for (k = 0; k < (size_t)nolg; k++) ppr_host[fpts + k] = npair;

          fpts += (size_t)nolg;
          fchi += (size_t)nolg * (size_t)NO1;
          npair++;
        }
      }

      if (0 < npair) {

        int p;

        acc_memcpy_to_device((void*)d_ppr, ppr_host, sizeof(int) * fpts);
        acc_memcpy_to_device((void*)d_prs, pair_host, sizeof(SOG_GpuPair) * (size_t)npair);

        SOG_gpu_eval((int)fpts, 0, 0, d_nog, d_ppr, d_prs, d_gla, d_cla, d_atv,
                     d_rv, d_rwf, d_rvo, d_rwb, d_spm, d_spx, d_spb,
                     ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33,
                     org1, org2, org3, d_chi);

        acc_memcpy_from_device(chi_host, d_chi, sizeof(float) * fchi);

        for (p = 0; p < npair; p++) {

          const int nolg = NumOLG[Mc_AN][pair_hAN[p]];
          const float *base = chi_host + pair_host[p].out;
          Type_Orbs_Grid **dst_rows = Orbs_Grid_FNAN[Mc_AN][pair_hAN[p]];
          int Nog, j;

          NO1 = pair_host[p].no;

#pragma omp parallel for if(!omp_in_parallel()) private(j)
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

  acc_free(arena);
  /* return the arena to CUDA instead of the process-local freelist, so
     the other ranks sharing this device can actually use the memory */
  if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
  free(rv_off_h); free(rwf_base_h); free(sp_mesh_h); free(sp_maxl_h); free(sp_nb_h);
  free(pao_rv); free(pao_rwf); free(atv_flat); free(chi_host);
  free(ppr_host); free(pair_hAN); free(pair_host);

  if (!active_notice_done) {
    active_notice_done = 1;
    if (openmx_env_flag_at(OPENMX_ENV_ORBS_GRID_GPU_VERBOSE, 0) && myid == Host_ID) {
      fprintf(stderr, "Set_Orbitals_Grid: GPU path active\n");
      fflush(stderr);
    }
  }
  return 1;

host_fallback:
  free(rv_off_h); free(rwf_base_h); free(sp_mesh_h); free(sp_maxl_h); free(sp_nb_h);
  free(pao_rv); free(pao_rwf); free(atv_flat); free(chi_host);
  free(ppr_host); free(pair_hAN); free(pair_host);
  return 0;
}





typedef struct {
  OpenMXGpuWorkers workers;
  const OpenMXAtomicViews *atomic;
  int myid;
} SOG_TableWork;

static int SOG_table_worker(void *opaque, int worker, int phase)
{
  SOG_TableWork *work=(SOG_TableWork*)opaque;
  if (phase!=OPENMX_GPU_WORKER_EXECUTE) return 1;
  const int first=1+(int)openmx_gpu_worker_cut(work->workers.items,worker,work->workers.count);
  const int last=1+(int)openmx_gpu_worker_cut(work->workers.items,worker+1,work->workers.count);
  /* Disjoint atoms, with overwrite semantics. A failed staging claim
     leaves the original whole-table CPU overwrite as a valid fallback. */
  return Set_Orbitals_Grid_GPU_Part(work->atomic, first,last,work->myid);
}
