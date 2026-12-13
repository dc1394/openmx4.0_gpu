/* Private to Set_ProExpn_VNA.c. Included after the shared declarations. */

static int SetPro_HVNA_GpuBegin(const OpenMXReciprocalViews *reciprocal, SetProGpuContext *g,
                                const float *local,size_t local_elements,
                                const OpenMXVnaPreparation *preparation, int Num_RVNA, int *host_vote)
{
  int Mc_AN,node_ranks = 1,node_rank = 0;
  size_t free_bytes = 0,total_bytes = 0;
  MPI_Comm node_comm = MPI_COMM_NULL;
  int allow_turns;

  *host_vote = 0;

  memset(g,0,sizeof(*g));
  g->num_proj = (List_YOUSO[35]+1)*(List_YOUSO[35]+1)*List_YOUSO[34];
  g->num_rvna = Num_RVNA;
  g->flat_host = local;
  g->flat_count = local_elements;

  int requested=scf_eigen_lib_flag==GPUSOLVER && SetPro_gpu_stage_enabled(OPENMX_ENV_SETPRO_HVNA_GPU);
  MPI_Allreduce(MPI_IN_PLACE,&requested,1,MPI_INT,MPI_MIN,mpi_comm_level1);
  if (!requested) return 0;
  /* OPENMX_SETPRO_HVNA_TURNS=0: admit the batch only when every rank of
     the node fits on the device at once (no rank turns) */
  allow_turns = openmx_env_flag_at(OPENMX_ENV_SETPRO_HVNA_TURNS,1);

  node_comm=openmx_gpu_bound_group(mpi_comm_level1);
  MPI_Comm_size(node_comm,&node_ranks);
  MPI_Comm_rank(node_comm,&node_rank);
  if (node_ranks<1) node_ranks = 1;
  const int ready=hipDeviceSynchronize()==hipSuccess;
  MPI_Barrier(node_comm);

  for (Mc_AN=Matomnum+1; Mc_AN<=Matomnum+MatomnumF; Mc_AN++){
    int Gc_AN = F_M2G[Mc_AN];
    int tno = Spe_Total_NO[WhatSpecies[Gc_AN]];

    g->halo_count += (size_t)(FNAN[Gc_AN]+1)*(size_t)tno*(size_t)g->num_proj;
  }

  const size_t flat_capacity=local_elements ? local_elements : 1;
  const size_t halo_capacity=g->halo_count ? g->halo_count : 1;
  if (!ready || OpenMX_GpuMemGetInfo(&free_bytes,&total_bytes)!=hipSuccess) free_bytes = 0;
  {
    const size_t reserve = (size_t)256*1024*1024;
    size_t items = 0, kslots = 0, outputs = 0;
    unsigned long long need, max_need, available = free_bytes, min_available;
    int admitted = 0, fit, global_fit, local_turns;

    /* Count the same arrays mapped by GpuRun; the previous fixed transient
       allowance underestimated large neighbour tables. */
    for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++) {
      int gc = M2G[Mc_AN];
      int tno = Spe_Total_NO[WhatSpecies[gc]];
      for (int j=0; j<=FNAN[gc]; ++j) {
        ++items;
        outputs += (size_t)tno * Spe_Total_NO[WhatSpecies[natn[gc][j]]];
        for (int kk=0; kk<=FNAN[gc]; ++kk)
          if (0<=RMI1[Mc_AN][j][kk]) ++kslots;
      }
    }
    if (kslots==0) kslots = 1;
    need = (flat_capacity+halo_capacity)*sizeof(float)
         + items*(4*sizeof(int) + sizeof(size_t))
         + outputs*(sizeof(int) + sizeof(double))
         + kslots*(2*sizeof(size_t) + 2*sizeof(int))
         + (size_t)SpeciesNum*Num_RVNA*sizeof(double) + (size_t)Num_RVNA*sizeof(int)
         + (size_t)64*1024*1024;
    MPI_Allreduce(&need,&max_need,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,node_comm);
    MPI_Allreduce(&available,&min_available,1,MPI_UNSIGNED_LONG_LONG,MPI_MIN,node_comm);
    if (min_available>reserve) {
      unsigned long long count = (min_available-reserve)/max_need;
      admitted = count<(unsigned)node_ranks ? (int)count : node_ranks;
    }
    {
      /* Host SIMD vote (every rank, same point): this rank's archives and
         batch arrays against its share of the node's device budget, the
         figures of this admission. The rank turns are this path's pieces:
         up to OPENMX_HOST_SIMD_MAX_PIECES turns keep running; a working set
         that exceeds the device even alone (need > free - reserve) would
         leave only the capacity variant, so the stage counts as one the
         device cannot hold. A full device admits every rank unchanged. */
      const size_t alone = min_available>reserve ? (size_t)(min_available-reserve) : 0;
      const size_t stage_need = (size_t)need>alone ? SIZE_MAX : (size_t)need;
      if (OpenMX_HostSimdStageOnHost("Set_ProExpn_VNA: HVNA",stage_need,alone/(size_t)node_ranks)) {
        SetPro_note("HVNA GPU archives","%.0f MiB per rank, %d of %d node ranks per turn: host SIMD HVNA",
                    (double)need/1048576.0,admitted,node_ranks);
        MPI_Comm_free(&node_comm);
        memset(g,0,sizeof(*g));
        *host_vote = 1;
        return 0;
      }
    }
    fit = admitted>0 && (allow_turns || admitted==node_ranks);
    local_turns = fit ? (node_ranks+admitted-1)/admitted : 0;
    {
      /* Bound the new halo storage and batch tables by half of the available RAM. */
      unsigned long long host_kib = SetPro_host_available_kib(),min_host,total_need;
      unsigned long long host_need = need-flat_capacity*sizeof(float);

      MPI_Allreduce(&host_kib,&min_host,1,MPI_UNSIGNED_LONG_LONG,MPI_MIN,node_comm);
      MPI_Allreduce(&host_need,&total_need,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,node_comm);
      if (min_host<=ULLONG_MAX/512ULL && total_need>min_host*512ULL) fit = 0;
    }
    /* All ranks must enter the same turn barriers, including empty ranks. */
    MPI_Allreduce(&fit,&global_fit,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    SetPro_note("HVNA GPU admission",
                "need %.0f MiB (node max %.0f), node min free %.0f MiB, %d of %d rank(s) per turn, "
                "%d turn(s), fit %d (global %d)",
                (double)need/1048576.0,(double)max_need/1048576.0,(double)min_available/1048576.0,
                admitted,node_ranks,local_turns,fit,global_fit);
    if (!global_fit){
      if (!fit && 3<=level_stdout){
        fprintf(stderr,
                "Set_ProExpn_VNA HVNA GPU: %.2f GiB free for %d rank(s) but %.2f GiB needed per rank; CPU fallback.\n",
                (double)free_bytes/(1024.0*1024.0*1024.0),node_ranks,(double)need/(1024.0*1024.0*1024.0));
        fflush(stderr);
      }
      else if (!fit && node_rank==0 && 2<=level_stdout){
        fprintf(stderr,
                "Set_ProExpn_VNA HVNA GPU: %.3f GiB maximum per rank, %.3f GiB device free; "
                "insufficient device/host budget or rank turns disabled; CPU fallback.\n",
                (double)max_need/1073741824.0,(double)min_available/1073741824.0);
        fflush(stderr);
      }
      MPI_Comm_free(&node_comm);
      memset(g,0,sizeof(*g));
      return 0;
    }
    g->turn = node_rank/admitted;
    MPI_Allreduce(&local_turns,&g->turns,1,MPI_INT,MPI_MAX,mpi_comm_level1);
    if (node_rank==0 && local_turns>1) {
      if (2 <= level_stdout) {
          fprintf(stderr,"Set_ProExpn_VNA HVNA GPU: %d rank(s) per turn, %d turns, %.3f GiB maximum per rank.\n",
                  admitted,local_turns,(double)max_need/1073741824.0);
          fflush(stderr);
      }
    }
  }
  MPI_Comm_free(&node_comm);

  const OpenMXHvnaInput layout_input = {
    atomnum,Matomnum,MatomnumF,M2G,F_M2G,WhatSpecies,FNAN,reciprocal->vps.neutral_energies
  };
  char layout_error[256];
  if (!SetPro_HVNA_LayoutCreate(g,preparation,&layout_input,layout_error,sizeof(layout_error))) {
    SetPro_gpu_abort(layout_error);
  }
  g->host_archive = 1;
  g->halo_host = (float*)malloc(sizeof(float)*halo_capacity);

  /* Agree on the halo allocation over level1:
     every rank must enter the same turn barriers, so a rank that cannot
     hold its halo sends all ranks to the CPU path. */
  {
    int allocated = g->halo_host!=NULL,all_allocated;

    MPI_Allreduce(&allocated,&all_allocated,1,MPI_INT,MPI_MIN,mpi_comm_level1);
    if (!all_allocated){
      if (!allocated){
        if (2 <= level_stdout) {
          fprintf(stderr,"Set_ProExpn_VNA HVNA GPU: the %.3f GiB host halo could not be allocated; "
                  "CPU fallback on every rank.\n",(double)(sizeof(float)*halo_capacity)/1073741824.0);
          fflush(stderr);
        }
      }
      free(g->halo_host);
      openmx_core_hvna_destroy(g->layout);
      memset(g,0,sizeof(*g));
      return 0;
    }
  }

  SetPro_note("HVNA GPU archives","local archive %.0f MiB, halo archive %.0f MiB on the host "
              "(mapped in turn %d of %d)",
              (double)g->flat_count*sizeof(float)/1048576.0,
              (double)g->halo_count*sizeof(float)/1048576.0,g->turn+1,g->turns);

  g->enabled = 1;
  return 1;
}

static void SetPro_HVNA_GpuEnd(SetProGpuContext *g)
{
  if (!g->enabled) return;
  free(g->halo_host);
  openmx_core_hvna_destroy(g->layout);
  memset(g,0,sizeof(*g));
}

/* the unified batch over every (local atom, neighbour) pair */
static void SetPro_HVNA_GpuRun(SetProGpuContext *g, double ****HVNA)
{
  const int fp32 = 1 /* Preserve upstream float projector products. */;
  const int num_proj = g->num_proj;
  const int num_rvna = g->num_rvna;
  int Mc_AN,j,k;
  int nitems = 0,kslots = 0;
  size_t out_count = 0;
  int *item_atom,*item_j,*item_koff,*item_kn,*item_tnoC,*item_tnoH,*out_item;
  size_t *item_out;
  size_t *krowA,*krowB;
  int *krow_halo,*krow_ene;
  double *out;
  int p;
  size_t opos = 0;
  int kpos = 0;
  int host_simd_done = 0;
  double hvna_t0,hvna_t1;

  /* count */
  for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
    int Gc_AN = M2G[Mc_AN];
    int tnoC = Spe_Total_NO[WhatSpecies[Gc_AN]];

    for (j=0; j<=FNAN[Gc_AN]; j++){
      int tnoH = Spe_Total_NO[WhatSpecies[natn[Gc_AN][j]]];

      nitems++;
      out_count += (size_t)tnoC*(size_t)tnoH;
      for (k=0; k<=FNAN[Gc_AN]; k++){
        if (0<=RMI1[Mc_AN][j][k]) kslots++;
      }
    }
  }

  if (nitems==0) return;

  dtime(&hvna_t0);
  SetPro_note("HVNA GPU batch begin","%d (atom,neighbour) items, %d k slots, %.0f MiB of outputs",
              nitems,kslots,(double)out_count*sizeof(double)/1048576.0);

  item_atom = (int*)SetPro_checked_malloc(sizeof(int)*(size_t)nitems);
  item_j = (int*)SetPro_checked_malloc(sizeof(int)*(size_t)nitems);
  item_koff = (int*)SetPro_checked_malloc(sizeof(int)*(size_t)nitems);
  item_kn = (int*)SetPro_checked_malloc(sizeof(int)*(size_t)nitems);
  item_tnoC = (int*)SetPro_checked_malloc(sizeof(int)*(size_t)nitems);
  item_tnoH = (int*)SetPro_checked_malloc(sizeof(int)*(size_t)nitems);
  item_out = (size_t*)SetPro_checked_malloc(sizeof(size_t)*(size_t)nitems);
  out_item = (int*)SetPro_checked_malloc(sizeof(int)*(out_count==0 ? 1 : out_count));
  krowA = (size_t*)SetPro_checked_malloc(sizeof(size_t)*(size_t)(kslots==0 ? 1 : kslots));
  krowB = (size_t*)SetPro_checked_malloc(sizeof(size_t)*(size_t)(kslots==0 ? 1 : kslots));
  krow_halo = (int*)SetPro_checked_malloc(sizeof(int)*(size_t)(kslots==0 ? 1 : kslots));
  krow_ene = (int*)SetPro_checked_malloc(sizeof(int)*(size_t)(kslots==0 ? 1 : kslots));
  out = (double*)SetPro_checked_malloc(sizeof(double)*(out_count==0 ? 1 : out_count));

  /* build */
  p = 0;
  for (Mc_AN=1; Mc_AN<=Matomnum; Mc_AN++){
    int Gc_AN = M2G[Mc_AN];
    int tnoC = Spe_Total_NO[WhatSpecies[Gc_AN]];

    for (j=0; j<=FNAN[Gc_AN]; j++){
      int jg = natn[Gc_AN][j];
      int Mj_AN = F_G2M[jg];
      int tnoH = Spe_Total_NO[WhatSpecies[jg]];

      item_atom[p] = Mc_AN;
      item_j[p] = j;
      item_koff[p] = kpos;
      item_tnoC[p] = tnoC;
      item_tnoH[p] = tnoH;
      item_out[p] = opos;
      for (int idx=0; idx<tnoC*tnoH; idx++) out_item[opos+(size_t)idx] = p;
      opos += (size_t)tnoC*(size_t)tnoH;

      for (k=0; k<=FNAN[Gc_AN]; k++){
        int kl = RMI1[Mc_AN][j][k];

        if (kl<0) continue;
        krowA[kpos] = g->mck_off[g->mck_base[Mc_AN]+k];
        krow_ene[kpos] = WhatSpecies[natn[Gc_AN][k]]*num_rvna;
        if (Mj_AN<=Matomnum){
          krowB[kpos] = g->mck_off[g->mck_base[Mj_AN]+kl];
          krow_halo[kpos] = 0;
        }
        else{
          krowB[kpos] = g->halo_off[g->halo_base[Mj_AN-Matomnum]+kl];
          krow_halo[kpos] = 1;
        }
        kpos++;
      }
      item_kn[p] = kpos - item_koff[p];
      p++;
    }
  }

  if (p!=nitems || kpos!=kslots || opos!=out_count){
    SetPro_gpu_abort("Set_ProExpn_VNA GPU: inconsistent batch.");
  }

  /* One explicit device arena instead of "omp target data" maps: a failed
     claim then falls back to the same contraction on the host (the archives
     are host arrays here) instead of aborting every rank, and no collective
     is needed inside the turn. */
  {
    const float *flat = g->flat_host;
    const float *halo = g->halo_host;
    const double *ene = g->ene;
    const int *l2p1 = g->l2p1;
    const size_t flat_len = (g->flat_count==0 ? 1 : g->flat_count);
    const size_t halo_len = (g->halo_count==0 ? 1 : g->halo_count);
    const size_t ene_len = (size_t)SpeciesNum*(size_t)num_rvna;
    const size_t items_c = (size_t)nitems;
    const size_t kslots_c = (size_t)(kslots==0 ? 1 : kslots);
    const size_t out_c = out_count;
    const size_t out_n = (out_count==0 ? 1 : out_count);
    size_t asz = 0;
    size_t o_flat,o_halo,o_koff,o_kn,o_tnoH,o_iout,o_oitem,o_krowA,o_krowB,o_khalo,o_kene,o_ene,o_l2p1,o_out;
    char *arena;
    int on_device = 0;

    o_flat = SetPro_arena_off(&asz,sizeof(float)*flat_len);
    o_halo = SetPro_arena_off(&asz,sizeof(float)*halo_len);
    o_koff = SetPro_arena_off(&asz,sizeof(int)*items_c);
    o_kn = SetPro_arena_off(&asz,sizeof(int)*items_c);
    o_tnoH = SetPro_arena_off(&asz,sizeof(int)*items_c);
    o_iout = SetPro_arena_off(&asz,sizeof(size_t)*items_c);
    o_oitem = SetPro_arena_off(&asz,sizeof(int)*out_n);
    o_krowA = SetPro_arena_off(&asz,sizeof(size_t)*kslots_c);
    o_krowB = SetPro_arena_off(&asz,sizeof(size_t)*kslots_c);
    o_khalo = SetPro_arena_off(&asz,sizeof(int)*kslots_c);
    o_kene = SetPro_arena_off(&asz,sizeof(int)*kslots_c);
    o_ene = SetPro_arena_off(&asz,sizeof(double)*ene_len);
    o_l2p1 = SetPro_arena_off(&asz,sizeof(int)*(size_t)num_rvna);
    o_out = SetPro_arena_off(&asz,sizeof(double)*out_n);

    arena = (char*)SetPro_device_try(asz);
    if (arena!=NULL){
      on_device =
           (!g->flat_count || hipMemcpy(arena+o_flat,flat,sizeof(float)*flat_len,hipMemcpyHostToDevice)==hipSuccess)
        && (!g->halo_count || hipMemcpy(arena+o_halo,halo,sizeof(float)*halo_len,hipMemcpyHostToDevice)==hipSuccess)
        && hipMemcpy(arena+o_koff,item_koff,sizeof(int)*items_c,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_kn,item_kn,sizeof(int)*items_c,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_tnoH,item_tnoH,sizeof(int)*items_c,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_iout,item_out,sizeof(size_t)*items_c,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_oitem,out_item,sizeof(int)*out_c,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_krowA,krowA,sizeof(size_t)*kslots_c,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_krowB,krowB,sizeof(size_t)*kslots_c,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_khalo,krow_halo,sizeof(int)*kslots_c,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_kene,krow_ene,sizeof(int)*kslots_c,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_ene,ene,sizeof(double)*ene_len,hipMemcpyHostToDevice)==hipSuccess
        && hipMemcpy(arena+o_l2p1,l2p1,sizeof(int)*(size_t)num_rvna,hipMemcpyHostToDevice)==hipSuccess;

      if (on_device){
        const float *flat_d = (const float*)(void*)(arena+o_flat);
        const float *halo_d = (const float*)(void*)(arena+o_halo);
        const int *koff_d = (const int*)(void*)(arena+o_koff);
        const int *kn_d = (const int*)(void*)(arena+o_kn);
        const int *tnoH_d = (const int*)(void*)(arena+o_tnoH);
        const size_t *iout_d = (const size_t*)(void*)(arena+o_iout);
        const int *oitem_d = (const int*)(void*)(arena+o_oitem);
        const size_t *krowA_d = (const size_t*)(void*)(arena+o_krowA);
        const size_t *krowB_d = (const size_t*)(void*)(arena+o_krowB);
        const int *khalo_d = (const int*)(void*)(arena+o_khalo);
        const int *kene_d = (const int*)(void*)(arena+o_kene);
        const double *ene_d = (const double*)(void*)(arena+o_ene);
        const int *l2p1_d = (const int*)(void*)(arena+o_l2p1);
        double *out_d = (double*)(void*)(arena+o_out);

#pragma omp target teams distribute parallel for thread_limit(256) \
        firstprivate(fp32) \
        is_device_ptr(flat_d, halo_d, koff_d, kn_d, tnoH_d, iout_d, oitem_d, \
                      krowA_d, krowB_d, khalo_d, kene_d, ene_d, l2p1_d, out_d)
        for (size_t oe=0; oe<out_c; oe++){
          out_d[oe] = SetPro_HVNA_element(oe,num_proj,num_rvna,flat_d,halo_d,oitem_d,
                                          koff_d,kn_d,tnoH_d,iout_d,krowA_d,krowB_d,
                                          khalo_d,kene_d,ene_d,l2p1_d,fp32);
        }

        on_device = hipMemcpy(out,arena+o_out,sizeof(double)*out_c,hipMemcpyDeviceToHost)==hipSuccess;
        if (on_device && out_c > 0) g->used_gpu = 1;
      }
      (void)hipFree(arena);
    }

    if (!on_device){
      openmx_gpu_consume_oom();
      if (2 <= level_stdout) {
          fprintf(stderr,"Set_ProExpn_VNA HVNA GPU: the %.1f MiB device batch could not be staged in this "
                  "rank's turn; contracting on the host.\n",(double)asz/1048576.0);
          fflush(stderr);
      }

      /* under the host SIMD policy: the CPU pass's SIMD contraction from the
         host archives, written to HVNA directly (rank-local) */
      if (OpenMX_HostSimdMode()!=OPENMX_HOST_SIMD_LEGACY) {
        SetPro_HVNA_HostArchives(g,HVNA);
        host_simd_done = 1;
      }
      else {
#pragma omp parallel for schedule(static)
      for (size_t oe=0; oe<out_c; oe++){
        out[oe] = SetPro_HVNA_element(oe,num_proj,num_rvna,flat,halo,out_item,
                                      item_koff,item_kn,item_tnoH,item_out,krowA,krowB,
                                      krow_halo,krow_ene,ene,l2p1,fp32);
      }
      }
    }
  }

  /* damping and store, exactly as the host loops do (the host SIMD
     recovery has written HVNA itself) */

  for (p=0; p<(host_simd_done ? 0 : nitems); p++){
    int mc = item_atom[p];
    int j2 = item_j[p];
    int Gc_AN = M2G[mc];
    int jg = natn[Gc_AN][j2];
    int tnoC = item_tnoC[p];
    int tnoH = item_tnoH[p];
    size_t out_off = item_out[p];
    double rcut = Spe_Atom_Cut1[WhatSpecies[Gc_AN]] + Spe_Atom_Cut1[WhatSpecies[jg]];
    double dmp = dampingF(rcut,Dis[Gc_AN][j2]);
    int m,n;

    for (m=0; m<tnoC; m++){
      for (n=0; n<tnoH; n++){
        HVNA[mc][j2][m][n] = dmp*out[out_off + (size_t)m*tnoH + n];
      }
    }
  }

  free(out);
  free(krow_ene);
  free(krow_halo);
  free(krowB);
  free(krowA);
  free(item_out);
  free(item_tnoH);
  free(item_tnoC);
  free(out_item);
  free(item_kn);
  free(item_koff);
  free(item_j);
  free(item_atom);

  dtime(&hvna_t1);
  SetPro_note("HVNA GPU batch end","%.2f s",hvna_t1-hvna_t0);
}




static void SetProCapacity_gpu_abort(const char *message)
{
  openmx_gpu_fatal(message, __FILE__, __LINE__);
}

static void *SetProCapacity_checked_malloc(size_t size)
{
  void *ptr;

  if (size==0) size = 1;
  ptr = malloc(size);
  if (ptr==NULL){
    SetProCapacity_gpu_abort("Set_ProExpn_VNA: malloc failed for the GPU batch.");
  }
  return ptr;
}



/* OPENMX_SETPRO_VERBOSE=1: every rank reports each device stage of this
   file (the admission figures, the batch sizes, the elapsed time) together
   with the device memory free at that moment, on stderr */
static int SetProCapacity_verbose(void)
{
    return openmx_env_flag_at(OPENMX_ENV_SETPRO_VERBOSE, 0);
}

static double SetProCapacity_free_mib(void)
{
  size_t free_bytes = 0,total_bytes = 0;

  /* a CPU run must not create a CUDA context for a diagnostic */
  if (scf_eigen_lib_flag!=GPUSOLVER) return -1.0;
  if (OpenMX_GpuMemGetInfo(&free_bytes,&total_bytes)!=hipSuccess) return -1.0;
  return (double)free_bytes/1048576.0;
}

/* kept out of line: nvc 26.9 miscompiles the inlined copies (an undefined
   value for the formatted buffer in its LLVM IR) */
static void SetProCapacity_note(const char *stage, const char *fmt, ...) __attribute__((noinline));
static void SetProCapacity_note(const char *stage, const char *fmt, ...)
{
  char detail[512];
  va_list ap;
  int myid;

  if (!SetProCapacity_verbose()) return;
  va_start(ap,fmt);
  vsnprintf(detail,sizeof(detail),fmt,ap);
  va_end(ap);
  if (openmx_gpu_worker_device()>=0) myid=0;
  else MPI_Comm_rank(mpi_comm_level1,&myid);
  {
    const double mib = SetProCapacity_free_mib();

    if (mib<0.0) fprintf(stderr,"<Set_ProExpn_VNA> rank %d %s: %s\n",myid,stage,detail);
    else fprintf(stderr,"<Set_ProExpn_VNA> rank %d %s: %s; device free %.0f MiB\n",myid,stage,detail,mib);
  }
  fflush(stderr);
}
