/* Private to Set_Orbitals_Grid.c. Included after the shared declarations. */

/* ---------------------------------------------------------------------
   On-the-fly orbital tiles for the grid integrals (orbs_grid_gpu.h): the
   species' PAO tables, the cell translations and the grid frame stay on
   the device; Set_Hamiltonian evaluates the orbitals of each batch of
   atom pairs from them instead of holding the multi-GiB tables.
   --------------------------------------------------------------------- */
struct OpenMXOrbitalGpuState {
  OpenMXNativeResources *resources;
  int initialized;
  SOG_DeviceTables devices[OPENMX_GPU_WORKERS_MAX];
  int fp32_modes[OPENMX_GPU_WORKERS_MAX];
};
static int SOG_cache_device(void)
{
  int device=-1;
  if (cudaGetDevice(&device)!=cudaSuccess || device<0 || device>=OPENMX_GPU_WORKERS_MAX) {
    fprintf(stderr,"SOG: invalid CUDA device for orbital-table cache.\n");
    exit(EXIT_FAILURE);
  }
  return device;
}
#define SOG_dev orbital_state->devices[SOG_cache_device()]
#define SOG_dev_fp32_enabled orbital_state->fp32_modes[SOG_cache_device()]


/* OPENMX_ORBS_EVAL_PRECISION: "df" or "fp64" for the on-the-fly
   tiles.  Native FP64 avoids the error-free FP32 transformations on A100
   and other devices with a fast FP64 pipeline.  Match the grid-integral
   policy: use DF only when FP64 throughput is at least eight times lower.
   scf.fp32.enable off overrides this policy.  Otherwise an explicit
   environment setting wins; failed probes conservatively use FP64. */
static int SOG_eval_double_float(void)
{
  const char *value;

  if (!openmx_fp32_enabled()) return 0;
  value = openmx_env_at(OPENMX_ENV_ORBS_EVAL_PRECISION);
  if (value != NULL && value[0] != '\0') {
    if (strcmp(value, "fp64") == 0 || strcmp(value, "FP64") == 0 || strcmp(value, "64") == 0 ||
        strcmp(value, "double") == 0) return 0;
    return 1;
  }
  {
    int device = 0, perf_ratio = 0;
    return cudaGetDevice(&device) == cudaSuccess &&
           cudaDeviceGetAttribute(&perf_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device) == cudaSuccess &&
           perf_ratio >= 8;
  }
}

void SOG_Device_Release(OpenMXOrbitalGpuState *orbital_state)
{
  if (SOG_dev.arena != NULL) {
    OpenMX_Resource_AccFree(orbital_state->resources, SOG_dev.arena);
    if (cudaDeviceSynchronize() == cudaSuccess) acc_clear_freelists();
  }
  memset(&SOG_dev, 0, sizeof(SOG_dev));
  SOG_dev_fp32_enabled = -1;
}

/* Release every cache without initializing a GPU on a CPU-only run. */
void SOG_Device_ReleaseAll(OpenMXOrbitalGpuState *orbital_state)
{
  int saved_cuda=-1,saved_acc=-1,have_saved=0;
  acc_device_t saved_type=acc_device_none;
  for (int device=0;device<OPENMX_GPU_WORKERS_MAX;device++) {
    if (orbital_state->devices[device].arena!=NULL) {
      if (!have_saved) {
        (void)cudaGetDevice(&saved_cuda);
        saved_type=acc_get_device_type();saved_acc=acc_get_device_num(saved_type);
        have_saved=1;
      }
      if (cudaSetDevice(device)!=cudaSuccess) {
        fprintf(stderr,"SOG: cannot bind device %d to release its orbital cache.\n",device);
        exit(EXIT_FAILURE);
      }
      acc_set_device_num(device,acc_device_nvidia);
      SOG_Device_Release(orbital_state);
    } else {
      memset(orbital_state->devices+device,0,sizeof(orbital_state->devices[device]));
      orbital_state->fp32_modes[device]=-1;
    }
  }
  if (have_saved) {
    acc_set_device_num(saved_acc,saved_type);
    if (saved_cuda>=0) (void)cudaSetDevice(saved_cuda);
  }
}

int SOG_Device_Prepare(OpenMXOrbitalGpuState *orbital_state, const OpenMXAtomicViews *atomic)
{
  int w, L0, Mul0, i;
  size_t rv_cnt = 0, rwf_cnt = 0, atv_rows, r, pos = 0;
  size_t *rv_off_h = NULL, *rwf_base_h = NULL;
  int *sp_mesh_h = NULL, *sp_maxl_h = NULL, *sp_nb_h = NULL;
  double *pao_rv = NULL, *pao_rwf = NULL, *atv_flat = NULL;
  float *rwd_h = NULL, *mcd_h = NULL, *spl_h = NULL;
  size_t o_rv, o_rwf, o_rvo, o_rwb, o_spm, o_spx, o_spb, o_atv, o_rwd, o_mcd, o_spl;
  unsigned char *arena;

  if (SOG_dev.ready) {
    if (SOG_dev_fp32_enabled == openmx_fp32_enabled()) return 1;
    SOG_Device_Release(orbital_state);
  }
  if (SOG_dev.unavailable) return 0;
  if (!SOG_gpu_eligible(0)) { SOG_dev.unavailable = 1; return 0; }
  SOG_dev.eval_df = SOG_eval_double_float();

  rv_off_h = (size_t*)malloc(sizeof(size_t) * (size_t)(SpeciesNum + 1));
  rwf_base_h = (size_t*)malloc(sizeof(size_t) * (size_t)(SpeciesNum + 1));
  sp_mesh_h = (int*)malloc(sizeof(int) * (size_t)SpeciesNum);
  sp_maxl_h = (int*)malloc(sizeof(int) * (size_t)SpeciesNum);
  sp_nb_h = (int*)malloc(sizeof(int) * (size_t)SpeciesNum * (SOG_L0MAX + 1));
  if (!rv_off_h || !rwf_base_h || !sp_mesh_h || !sp_maxl_h || !sp_nb_h) goto host_fallback;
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
  if (!pao_rv || !pao_rwf || !atv_flat) goto host_fallback;
  for (w = 0; w < SpeciesNum; w++) {
    size_t rpos = rwf_base_h[w];
    for (i = 0; i < atomic->species.pao_mesh[w]; i++) pao_rv[rv_off_h[w] + (size_t)i] = openmx_radial_row2(&atomic->pao_radii,w)[i];
    for (L0 = 0; L0 <= atomic->species.basis_lmax[w]; L0++)
      for (Mul0 = 0; Mul0 < atomic->species.basis[(size_t)(w)*atomic->species.angular_channels+(L0)]; Mul0++)
        for (i = 0; i < atomic->species.pao_mesh[w]; i++) pao_rwf[rpos++] = openmx_radial_row4(&atomic->orbitals,w,L0,Mul0)[i];
  }
  for (r = 0; r < atv_rows; r++) {
    atv_flat[3 * r + 0] = atv[r][1];
    atv_flat[3 * r + 1] = atv[r][2];
    atv_flat[3 * r + 2] = atv[r][3];
  }
  /* Native FP64 never reads the DF mesh/spline representation.  Avoid
     constructing, transferring and retaining that duplicate on A100. */
  if (SOG_dev.eval_df) {
    /* the double-float tables: every radial value as (hi, lo), and per
       mesh point rv, h2 and the spline weights dum1..dum4 of SOG_point_eval
       as (hi, lo); the ends m = 1 and m = mesh - 1 (unreachable while the
       atom's cutoff lies inside the mesh) take the host's corrected h1 / h3 */
    rwd_h = (float*)malloc(sizeof(float) * 2 * (rwf_cnt == 0 ? 1 : rwf_cnt));
    mcd_h = (float*)malloc(sizeof(float) * SOG_MCD_STRIDE * (rv_cnt == 0 ? 1 : rv_cnt));
    spl_h = (float*)malloc(sizeof(float) * 2 * (size_t)SpeciesNum);
    if (!rwd_h || !mcd_h || !spl_h) goto host_fallback;
    for (r = 0; r < rwf_cnt; r++) {
      const float hi = (float)pao_rwf[r];
      rwd_h[2 * r] = hi;
      rwd_h[2 * r + 1] = (float)(pao_rwf[r] - (double)hi);
    }
    for (w = 0; w < SpeciesNum; w++) {
      const int mesh = atomic->species.pao_mesh[w];
      const double *rvw = pao_rv + rv_off_h[w];
      float *mc = mcd_h + SOG_MCD_STRIDE * rv_off_h[w];
      int m;

      spl_h[2 * w] = (float)log(rvw[0]);
      spl_h[2 * w + 1] = (float)((log(rvw[mesh - 1]) - log(rvw[0])) / (double)(mesh - 1));
      for (m = 0; m < mesh; m++, mc += SOG_MCD_STRIDE) {
        double v[6], h1, h2, h3, dum;
        int q;

        for (q = 0; q < SOG_MCD_STRIDE; q++) mc[q] = 0.0f;
        v[0] = rvw[m];
        if (m < 1) {
          mc[0] = (float)v[0];
          mc[1] = (float)(v[0] - (double)mc[0]);
          continue;
        }
        h2 = rvw[m] - rvw[m - 1];
        h1 = (2 <= m) ? rvw[m - 1] - rvw[m - 2] : 0.0;
        h3 = (m <= mesh - 2) ? rvw[m + 1] - rvw[m] : 0.0;
        if (m == 1) h1 = -(h2 + h3);
        if (m == mesh - 1) h3 = -(h1 + h2);
        v[1] = h2;
        dum = h1 + h2;
        v[2] = h1 / h2 / dum;
        v[3] = h2 / h1 / dum;
        dum = h2 + h3;
        v[4] = h2 / h3 / dum;
        v[5] = h3 / h2 / dum;
        for (q = 0; q < 6; q++) {
          const float hi = (float)v[q];
          mc[2 * q] = hi;
          mc[2 * q + 1] = (float)(v[q] - (double)hi);
        }
      }
    }
  }
  o_rv = SOG_arena_off(&pos, sizeof(double) * (rv_cnt == 0 ? 1 : rv_cnt));
  o_rwf = SOG_arena_off(&pos, sizeof(double) * (rwf_cnt == 0 ? 1 : rwf_cnt));
  o_rvo = SOG_arena_off(&pos, sizeof(size_t) * (size_t)(SpeciesNum + 1));
  o_rwb = SOG_arena_off(&pos, sizeof(size_t) * (size_t)(SpeciesNum + 1));
  o_spm = SOG_arena_off(&pos, sizeof(int) * (size_t)SpeciesNum);
  o_spx = SOG_arena_off(&pos, sizeof(int) * (size_t)SpeciesNum);
  o_spb = SOG_arena_off(&pos, sizeof(int) * (size_t)SpeciesNum * (SOG_L0MAX + 1));
  o_atv = SOG_arena_off(&pos, sizeof(double) * atv_rows * 3);
  o_rwd = o_mcd = o_spl = 0;
  if (SOG_dev.eval_df) {
    o_rwd = SOG_arena_off(&pos, sizeof(float) * 2 * (rwf_cnt == 0 ? 1 : rwf_cnt));
    o_mcd = SOG_arena_off(&pos, sizeof(float) * SOG_MCD_STRIDE * (rv_cnt == 0 ? 1 : rv_cnt));
    o_spl = SOG_arena_off(&pos, sizeof(float) * 2 * (size_t)SpeciesNum);
  }
  arena = (unsigned char*)SOG_arena_try(pos);
  if (arena == NULL) goto host_fallback;
  if (!OpenMX_Resource_Adopt(orbital_state->resources, OPENMX_RESOURCE_ACC, arena,
      OpenMX_Resource_AccFreeCallback, NULL)) {
    acc_free(arena);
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
  if (SOG_dev.eval_df) {
    acc_memcpy_to_device(arena + o_rwd, rwd_h, sizeof(float) * 2 * (rwf_cnt == 0 ? 1 : rwf_cnt));
    acc_memcpy_to_device(arena + o_mcd, mcd_h, sizeof(float) * SOG_MCD_STRIDE * (rv_cnt == 0 ? 1 : rv_cnt));
    acc_memcpy_to_device(arena + o_spl, spl_h, sizeof(float) * 2 * (size_t)SpeciesNum);
  }
  SOG_dev.arena = arena;
  SOG_dev.bytes = pos;
  SOG_dev.rv = (const double*)(const void*)(arena + o_rv);
  SOG_dev.rwf = (const double*)(const void*)(arena + o_rwf);
  SOG_dev.rvo = (const size_t*)(const void*)(arena + o_rvo);
  SOG_dev.rwb = (const size_t*)(const void*)(arena + o_rwb);
  SOG_dev.spm = (const int*)(const void*)(arena + o_spm);
  SOG_dev.spx = (const int*)(const void*)(arena + o_spx);
  SOG_dev.spb = (const int*)(const void*)(arena + o_spb);
  SOG_dev.atv = (const double*)(const void*)(arena + o_atv);
  SOG_dev.rwd = SOG_dev.eval_df ? (const float*)(const void*)(arena + o_rwd) : NULL;
  SOG_dev.mcd = SOG_dev.eval_df ? (const float*)(const void*)(arena + o_mcd) : NULL;
  SOG_dev.spl = SOG_dev.eval_df ? (const float*)(const void*)(arena + o_spl) : NULL;
  SOG_dev.ng23 = Ngrid2 * Ngrid3;
  SOG_dev.ng3 = Ngrid3;
  for (i = 0; i < 3; i++) {
    SOG_dev.g[i][0] = gtv[i + 1][1];
    SOG_dev.g[i][1] = gtv[i + 1][2];
    SOG_dev.g[i][2] = gtv[i + 1][3];
    SOG_dev.org[i] = Grid_Origin[i + 1];
  }
  SOG_dev_fp32_enabled = openmx_fp32_enabled();
  SOG_dev.ready = 1;
  free(rv_off_h); free(rwf_base_h); free(sp_mesh_h); free(sp_maxl_h); free(sp_nb_h);
  free(pao_rv); free(pao_rwf); free(atv_flat); free(rwd_h); free(mcd_h); free(spl_h);
  return 1;

host_fallback:
  free(rv_off_h); free(rwf_base_h); free(sp_mesh_h); free(sp_maxl_h); free(sp_nb_h);
  free(pao_rv); free(pao_rwf); free(atv_flat); free(rwd_h); free(mcd_h); free(spl_h);
  return 0;
}

const char *SOG_Device_EvalPrecisionName(OpenMXOrbitalGpuState *orbital_state)
{
  return SOG_dev.eval_df && openmx_fp32_enabled() ? "double-float" : "FP64";
}

const SOG_DeviceTables *SOG_Device_Tables(OpenMXOrbitalGpuState *orbital_state)
{
  return SOG_dev.ready ? &SOG_dev : NULL;
}

size_t SOG_Device_Bytes(OpenMXOrbitalGpuState *orbital_state)
{
  return SOG_dev.ready ? SOG_dev.bytes : 0;
}

/* The orbitals of the neighbour of every pair at the pair's overlap points:
   pair p has NOLG[p] points, the k-th at the central atom's sphere index
   nolg_Nc[nolg_off[p] + k] (its global grid index and cell in gla / cla at
   gla_off[p] + that index), and writes no[p] values per point from
   out[out_off[p] + k * no[p]]. */
static void SOG_Device_EvalPairTiles_Part(const SOG_DeviceTables *t,int pair_count, int max_points, const SOG_GpuPair *pairs, const int *pair_NOLG,
                              const size_t *nolg_off, const size_t *out_off, const size_t *gla_off,
                              const int *nolg_Nc, const int *gla, const int *cla, float *out,
                              const int *mgla, int *MN)
{
  const double *atvf = t->atv, *rv_all = t->rv, *rwf_all = t->rwf;
  const size_t *rv_off = t->rvo, *rwf_base = t->rwb;
  const int *sp_mesh = t->spm, *sp_maxl = t->spx, *sp_nb = t->spb;
  const int ng23 = t->ng23, ng3 = t->ng3;
  const double g11 = t->g[0][0], g12 = t->g[0][1], g13 = t->g[0][2];
  const double g21 = t->g[1][0], g22 = t->g[1][1], g23 = t->g[1][2];
  const double g31 = t->g[2][0], g32 = t->g[2][1], g33 = t->g[2][2];
  const double org1 = t->org[0], org2 = t->org[1], org3 = t->org[2];

  if (!t->ready || pair_count <= 0) return;
  /* Use more gangs for long overlaps when there are few pairs in the batch.
     Each slice owns a contiguous span of point rows and writes it once. */
  const int point_slices = max_points > 0 ? 1 + (max_points - 1) / 1024 : 1;
  const int pair_slices = 1 + 255 / pair_count;
  int slices = point_slices < pair_slices ? point_slices : pair_slices;
  if (slices > 8) slices = 8;
  const int gather = MN != NULL;
  int p, slice;
  if (t->eval_df && openmx_fp32_enabled()) {
    openmx_fp32_note_use(OPENMX_FP32_ORBITAL_TILES);
    const float *rwd_all = t->rwd, *mcd_all = t->mcd, *spl = t->spl;
#pragma acc parallel loop gang collapse(2) vector_length(128) \
  deviceptr(pairs, pair_NOLG, nolg_off, out_off, gla_off, nolg_Nc, gla, cla, out, mgla, MN, \
            atvf, rv_all, rwf_all, rwd_all, mcd_all, spl, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb)
    for (p = 0; p < pair_count; p++)
      for (slice = 0; slice < slices; slice++) {
        const SOG_GpuPair pr = pairs[p];
        const int nolg = pair_NOLG[p];
        const size_t noff = nolg_off[p], ooff = out_off[p], goff = gla_off[p];
        const size_t first = (size_t)nolg * slice / slices;
        const size_t last = (size_t)nolg * (slice + 1) / slices;
#pragma acc loop vector
        for (size_t k = first; k < last; k++) {
          const size_t point = noff + k;
          const size_t grid = goff + (size_t)nolg_Nc[point];
          if (gather) MN[point] = mgla[grid];
          SOG_point_eval_df(pr.wan, pr.no, pr.gx, pr.gy, pr.gz, pr.ax, pr.ay, pr.az,
                            gla[grid], cla[grid],
                            atvf, rv_all, rwf_all, rwd_all, mcd_all, spl, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb,
                            ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33, org1, org2, org3,
                            out + ooff + k * (size_t)pr.no);
        }
      }
    return;
  }
#pragma acc parallel loop gang collapse(2) vector_length(128) \
  deviceptr(pairs, pair_NOLG, nolg_off, out_off, gla_off, nolg_Nc, gla, cla, out, mgla, MN, \
            atvf, rv_all, rwf_all, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb)
  for (p = 0; p < pair_count; p++)
    for (slice = 0; slice < slices; slice++) {
      const SOG_GpuPair pr = pairs[p];
      const int nolg = pair_NOLG[p];
      const size_t noff = nolg_off[p], ooff = out_off[p], goff = gla_off[p];
      const size_t first = (size_t)nolg * slice / slices;
      const size_t last = (size_t)nolg * (slice + 1) / slices;
#pragma acc loop vector
      for (size_t k = first; k < last; k++) {
        const size_t point = noff + k;
        const size_t grid = goff + (size_t)nolg_Nc[point];
        if (gather) MN[point] = mgla[grid];
        SOG_point_eval(pr.wan, pr.no, pr.gx, pr.gy, pr.gz, pr.ax, pr.ay, pr.az,
                       gla[grid], cla[grid],
                       atvf, rv_all, rwf_all, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb,
                       ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33, org1, org2, org3,
                       out + ooff + k * (size_t)pr.no);
      }
    }
}

/* The orbitals of one atom (pair: its species, orbital count and position,
   no shift) at all npts points of its sphere (gla / cla), no values per
   point from out */
static void SOG_Device_EvalAtomTile_Part(const SOG_DeviceTables *t,const SOG_GpuPair *pair, int npts, const int *gla, const int *cla, float *out)
{
  const double *atvf = t->atv, *rv_all = t->rv, *rwf_all = t->rwf;
  const size_t *rv_off = t->rvo, *rwf_base = t->rwb;
  const int *sp_mesh = t->spm, *sp_maxl = t->spx, *sp_nb = t->spb;
  const int ng23 = t->ng23, ng3 = t->ng3;
  const double g11 = t->g[0][0], g12 = t->g[0][1], g13 = t->g[0][2];
  const double g21 = t->g[1][0], g22 = t->g[1][1], g23 = t->g[1][2];
  const double g31 = t->g[2][0], g32 = t->g[2][1], g33 = t->g[2][2];
  const double org1 = t->org[0], org2 = t->org[1], org3 = t->org[2];
  const SOG_GpuPair pr = *pair;
  int ip;

  if (!t->ready || npts <= 0) return;
  if (t->eval_df && openmx_fp32_enabled()) {
    openmx_fp32_note_use(OPENMX_FP32_ORBITAL_TILES);
    const float *rwd_all = t->rwd, *mcd_all = t->mcd, *spl = t->spl;
#pragma acc parallel loop gang vector vector_length(128) \
  deviceptr(gla, cla, out, atvf, rv_all, rwf_all, rwd_all, mcd_all, spl, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb)
    for (ip = 0; ip < npts; ip++) {
      SOG_point_eval_df(pr.wan, pr.no, pr.gx, pr.gy, pr.gz, 0.0, 0.0, 0.0, gla[ip], cla[ip],
                        atvf, rv_all, rwf_all, rwd_all, mcd_all, spl, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb,
                        ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33, org1, org2, org3,
                        out + (size_t)ip * (size_t)pr.no);
    }
    return;
  }
#pragma acc parallel loop gang vector vector_length(128) \
  deviceptr(gla, cla, out, atvf, rv_all, rwf_all, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb)
  for (ip = 0; ip < npts; ip++) {
    SOG_point_eval(pr.wan, pr.no, pr.gx, pr.gy, pr.gz, 0.0, 0.0, 0.0, gla[ip], cla[ip],
                   atvf, rv_all, rwf_all, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb,
                   ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33, org1, org2, org3,
                   out + (size_t)ip * (size_t)pr.no);
  }
}

/* One compact pair chunk, distributed across the device by grid point.
   The descriptor is on the host, all arrays on the device; nolg_Nc maps
   chunk rows back to the central atom's sphere.  PairTiles assigns a gang
   per pair and would leave nearly the whole GPU idle for a single chunk. */
static void SOG_Device_EvalPairChunk_Part(const SOG_DeviceTables *t,const SOG_GpuPair *pair, int npts, const int *nolg_Nc,
                              const int *gla, const int *cla, float *out)
{
  const double *atvf = t->atv, *rv_all = t->rv, *rwf_all = t->rwf;
  const size_t *rv_off = t->rvo, *rwf_base = t->rwb;
  const int *sp_mesh = t->spm, *sp_maxl = t->spx, *sp_nb = t->spb;
  const int ng23 = t->ng23, ng3 = t->ng3;
  const double g11 = t->g[0][0], g12 = t->g[0][1], g13 = t->g[0][2];
  const double g21 = t->g[1][0], g22 = t->g[1][1], g23 = t->g[1][2];
  const double g31 = t->g[2][0], g32 = t->g[2][1], g33 = t->g[2][2];
  const double org1 = t->org[0], org2 = t->org[1], org3 = t->org[2];
  const SOG_GpuPair pr = *pair;
  int ip;

  if (!t->ready || npts <= 0) return;
  if (t->eval_df && openmx_fp32_enabled()) {
    openmx_fp32_note_use(OPENMX_FP32_ORBITAL_TILES);
    const float *rwd_all = t->rwd, *mcd_all = t->mcd, *spl = t->spl;
#pragma acc parallel loop gang vector vector_length(128) \
  deviceptr(nolg_Nc, gla, cla, out, atvf, rv_all, rwf_all, rwd_all, mcd_all, spl, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb)
    for (ip = 0; ip < npts; ip++) {
      SOG_point_eval_df(pr.wan, pr.no, pr.gx, pr.gy, pr.gz, pr.ax, pr.ay, pr.az, gla[nolg_Nc[ip]], cla[nolg_Nc[ip]],
                        atvf, rv_all, rwf_all, rwd_all, mcd_all, spl, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb,
                        ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33, org1, org2, org3,
                        out + (size_t)ip * (size_t)pr.no);
    }
    return;
  }
#pragma acc parallel loop gang vector vector_length(128) \
  deviceptr(nolg_Nc, gla, cla, out, atvf, rv_all, rwf_all, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb)
  for (ip = 0; ip < npts; ip++) {
    SOG_point_eval(pr.wan, pr.no, pr.gx, pr.gy, pr.gz, pr.ax, pr.ay, pr.az, gla[nolg_Nc[ip]], cla[nolg_Nc[ip]],
                   atvf, rv_all, rwf_all, rv_off, rwf_base, sp_mesh, sp_maxl, sp_nb,
                   ng23, ng3, g11, g12, g13, g21, g22, g23, g31, g32, g33, org1, org2, org3,
                   out + (size_t)ip * (size_t)pr.no);
  }
}

typedef struct {
  OpenMXGpuWorkers workers;
  SOG_DeviceTables table;
  int kind,n,max_points;
  const SOG_GpuPair *pairs;
  SOG_GpuPair pair,*host_pairs;
  const int *count,*nc,*gla,*cla;
  const size_t *noff,*ooff,*goff;
  int *host_count,*host_nc;
  size_t *host_noff,*host_ooff,*host_goff,nc_extent;
  float *out;
  struct {
    OpenMXGpuReadView view[10];
    SOG_DeviceTables table;
    size_t first,last,gfirst,glast,obase,oend;
    size_t *ooff,*goff;
    float *out;
  } device[OPENMX_GPU_WORKERS_MAX];
} SOG_TileWork;

static int SOG_tile_worker(void *opaque,int worker,int phase)
{
  SOG_TileWork *w=(SOG_TileWork*)opaque;
  const size_t first=openmx_gpu_worker_cut(w->workers.items,worker,w->workers.count);
  const size_t last=openmx_gpu_worker_cut(w->workers.items,worker+1,w->workers.count),n=last-first;
  if (phase==OPENMX_GPU_WORKER_PREPARE) {
    w->device[worker].first=first;w->device[worker].last=last;
    if (!openmx_gpu_read_view(&w->device[worker].view[0],w->table.arena,w->table.bytes)) return 0;
    SOG_DeviceTables *t=&w->device[worker].table;
    *t=w->table;t->arena=(unsigned char*)w->device[worker].view[0].pointer;
#define SOG_TILE_FIELD(field,type) t->field=w->table.field?(const type*)(t->arena+((const unsigned char*)w->table.field-w->table.arena)):NULL
    SOG_TILE_FIELD(rv,double);SOG_TILE_FIELD(rwf,double);SOG_TILE_FIELD(atv,double);
    SOG_TILE_FIELD(rvo,size_t);SOG_TILE_FIELD(rwb,size_t);
    SOG_TILE_FIELD(spm,int);SOG_TILE_FIELD(spx,int);SOG_TILE_FIELD(spb,int);
    SOG_TILE_FIELD(rwd,float);SOG_TILE_FIELD(mcd,float);SOG_TILE_FIELD(spl,float);
#undef SOG_TILE_FIELD
    size_t gfirst=0,glast=0,obase=0,oend=0;
    if (w->kind==0) {
      gfirst=(size_t)-1;obase=(size_t)-1;
      size_t *offsets=(size_t*)malloc(2*n*sizeof(size_t));
      if (!offsets) return 0;
      for (size_t p=first;p<last;p++) {
        if (w->host_goff[p]<gfirst) gfirst=w->host_goff[p];
        if (w->host_ooff[p]<obase) obase=w->host_ooff[p];
        size_t end=w->host_ooff[p]+(size_t)w->host_count[p]*w->host_pairs[p].no;
        if (end>oend) oend=end;
        for (int q=0;q<w->host_count[p];q++) {
          size_t gend=w->host_goff[p]+(size_t)w->host_nc[w->host_noff[p]+q]+1;
          if (gend>glast) glast=gend;
        }
      }
      if (glast<gfirst) glast=gfirst;
      for (size_t p=first;p<last;p++) {
        offsets[p-first]=w->host_ooff[p]-obase;
        offsets[n+p-first]=w->host_goff[p]-gfirst;
      }
      int ok=OpenMXGpuMalloc((void**)&w->device[worker].ooff,2*n*sizeof(size_t))==cudaSuccess;
      if (ok) {
        w->device[worker].goff=w->device[worker].ooff+n;
        ok=cudaMemcpy(w->device[worker].ooff,offsets,2*n*sizeof(size_t),cudaMemcpyHostToDevice)==cudaSuccess;
      }
      free(offsets);
      if (!ok ||
          !openmx_gpu_read_view(&w->device[worker].view[1],w->pairs+first,n*sizeof(SOG_GpuPair)) ||
          !openmx_gpu_read_view(&w->device[worker].view[2],w->count+first,n*sizeof(int)) ||
          !openmx_gpu_read_view(&w->device[worker].view[3],w->noff+first,n*sizeof(size_t)) ||
          !openmx_gpu_read_view(&w->device[worker].view[4],w->nc,w->nc_extent*sizeof(int))) return 0;
    } else {
      obase=first*(size_t)w->pair.no;oend=last*(size_t)w->pair.no;
      if (w->kind==1) {gfirst=first;glast=last;}
      else {
        for (size_t p=first;p<last;p++) if ((size_t)w->host_nc[p]+1>glast) glast=(size_t)w->host_nc[p]+1;
        if (!openmx_gpu_read_view(&w->device[worker].view[4],w->nc+first,n*sizeof(int))) return 0;
      }
    }
    w->device[worker].obase=obase;w->device[worker].oend=oend;
    w->device[worker].gfirst=gfirst;w->device[worker].glast=glast;
    if (!openmx_gpu_read_view(&w->device[worker].view[5],w->gla+gfirst,(glast-gfirst)*sizeof(int)) ||
        !openmx_gpu_read_view(&w->device[worker].view[6],w->cla+gfirst,(glast-gfirst)*sizeof(int))) return 0;
    return OpenMXGpuMalloc((void**)&w->device[worker].out,((oend>obase)?oend-obase:1)*sizeof(float))==cudaSuccess;
  }
  if (phase==OPENMX_GPU_WORKER_EXECUTE) {
    const SOG_DeviceTables *t=&w->device[worker].table;
    OpenMXGpuReadView *v=w->device[worker].view;
    if (w->kind==0) SOG_Device_EvalPairTiles_Part(t,(int)n,w->max_points,
      (const SOG_GpuPair*)v[1].pointer,(const int*)v[2].pointer,(const size_t*)v[3].pointer,
      w->device[worker].ooff,w->device[worker].goff,(const int*)v[4].pointer,
      (const int*)v[5].pointer,(const int*)v[6].pointer,w->device[worker].out,NULL,NULL);
    else if (w->kind==1) SOG_Device_EvalAtomTile_Part(t,&w->pair,(int)n,
      (const int*)v[5].pointer,(const int*)v[6].pointer,w->device[worker].out);
    else SOG_Device_EvalPairChunk_Part(t,&w->pair,(int)n,(const int*)v[4].pointer,
      (const int*)v[5].pointer,(const int*)v[6].pointer,w->device[worker].out);
  } else if (phase==OPENMX_GPU_WORKER_COMMIT) {
    if (w->kind==0) {
      for (size_t p=first;p<last;p++)
        if (!openmx_gpu_copy_device(w->out+w->host_ooff[p],
            w->device[worker].out+(w->host_ooff[p]-w->device[worker].obase),
            (size_t)w->host_count[p]*w->host_pairs[p].no*sizeof(float))) return 0;
    } else return openmx_gpu_copy_device(w->out+w->device[worker].obase,w->device[worker].out,
      (w->device[worker].oend-w->device[worker].obase)*sizeof(float));
  } else if (phase==OPENMX_GPU_WORKER_RELEASE) {
    for (int i=0;i<10;i++) openmx_gpu_read_view_release(&w->device[worker].view[i]);
    if (w->device[worker].out) (void)cudaFree(w->device[worker].out);
    if (w->device[worker].ooff) (void)cudaFree(w->device[worker].ooff);
  }
  return 1;
}

static int SOG_tiles_distribute(OpenMXOrbitalGpuState *orbital_state, SOG_TileWork *w)
{
  if (w->n<=0 || !SOG_dev.ready) return 0;
  openmx_gpu_workers_local(&w->workers,(size_t)w->n);
  if (w->workers.count<=1) return 0;
  w->table=SOG_dev;
  int ok=cudaDeviceSynchronize()==cudaSuccess;
  if (w->kind==0 && ok) {
    size_t n=(size_t)w->n;
    w->host_pairs=(SOG_GpuPair*)malloc(n*sizeof(SOG_GpuPair));
    w->host_count=(int*)malloc(n*sizeof(int));
    w->host_noff=(size_t*)malloc(3*n*sizeof(size_t));
    ok=w->host_pairs && w->host_count && w->host_noff;
    if (ok) {
      w->host_ooff=w->host_noff+n;w->host_goff=w->host_noff+2*n;
      ok=cudaMemcpy(w->host_pairs,w->pairs,n*sizeof(SOG_GpuPair),cudaMemcpyDeviceToHost)==cudaSuccess &&
         cudaMemcpy(w->host_count,w->count,n*sizeof(int),cudaMemcpyDeviceToHost)==cudaSuccess &&
         cudaMemcpy(w->host_noff,w->noff,n*sizeof(size_t),cudaMemcpyDeviceToHost)==cudaSuccess &&
         cudaMemcpy(w->host_ooff,w->ooff,n*sizeof(size_t),cudaMemcpyDeviceToHost)==cudaSuccess &&
         cudaMemcpy(w->host_goff,w->goff,n*sizeof(size_t),cudaMemcpyDeviceToHost)==cudaSuccess;
      for (size_t p=0;ok && p<n;p++) {
        if (w->host_count[p]<0 || w->host_pairs[p].no<0) {ok=0;break;}
        size_t end=w->host_noff[p]+(size_t)w->host_count[p];
        if (end>w->nc_extent) w->nc_extent=end;
      }
    }
  } else if (w->kind==2) w->nc_extent=(size_t)w->n;
  if (ok && w->nc_extent) {
    w->host_nc=(int*)malloc(w->nc_extent*sizeof(int));
    ok=w->host_nc && cudaMemcpy(w->host_nc,w->nc,w->nc_extent*sizeof(int),cudaMemcpyDeviceToHost)==cudaSuccess;
    /* Compact pair layouts may leave padding between valid Nc slices.
       Inspect only entries referenced by a pair, never unused padding. */
    if (w->kind==0) {
      for (int p=0;ok && p<w->n;p++)
        for (int k=0;k<w->host_count[p];k++)
          if (w->host_nc[w->host_noff[p]+(size_t)k]<0) {ok=0;break;}
    } else {
      for (size_t p=0;ok && p<w->nc_extent;p++) if (w->host_nc[p]<0) ok=0;
    }
  }
  if (ok) ok=openmx_gpu_workers_run(&w->workers,SOG_tile_worker,w,
    w->kind==0?"orbital-pair-tiles":w->kind==1?"orbital-atom-tile":"orbital-pair-chunk");
  free(w->host_nc);free(w->host_noff);free(w->host_count);free(w->host_pairs);
  return ok;
}

int SOG_Device_EvalPairTiles(OpenMXOrbitalGpuState *orbital_state, int n,int max_points,const SOG_GpuPair *pairs,const int *count,
    const size_t *noff,const size_t *ooff,const size_t *goff,const int *nc,
    const int *gla,const int *cla,float *out,const int *mgla,int *MN)
{
  SOG_TileWork w={0};w.n=n;w.max_points=max_points;w.pairs=pairs;w.count=count;w.noff=noff;w.ooff=ooff;w.goff=goff;
  w.nc=nc;w.gla=gla;w.cla=cla;w.out=out;
  if (SOG_tiles_distribute(orbital_state, &w)) return 0;
  SOG_Device_EvalPairTiles_Part(&SOG_dev,n,max_points,pairs,count,noff,ooff,goff,nc,gla,cla,out,mgla,MN);
  return n>0 && SOG_dev.ready && MN!=NULL;
}

void SOG_Device_EvalAtomTile(OpenMXOrbitalGpuState *orbital_state, const SOG_GpuPair *pair,int n,const int *gla,const int *cla,float *out)
{
  SOG_TileWork w={0};w.kind=1;w.n=n;w.pair=*pair;w.gla=gla;w.cla=cla;w.out=out;
  if (!SOG_tiles_distribute(orbital_state, &w)) SOG_Device_EvalAtomTile_Part(&SOG_dev,pair,n,gla,cla,out);
}

void SOG_Device_EvalPairChunk(OpenMXOrbitalGpuState *orbital_state, const SOG_GpuPair *pair,int n,const int *nc,
    const int *gla,const int *cla,float *out)
{
  SOG_TileWork w={0};w.kind=2;w.n=n;w.pair=*pair;w.nc=nc;w.gla=gla;w.cla=cla;w.out=out;
  if (!SOG_tiles_distribute(orbital_state, &w)) SOG_Device_EvalPairChunk_Part(&SOG_dev,pair,n,nc,gla,cla,out);
}
