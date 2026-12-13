/* Private to Krylov.c. Included after the shared declarations. */

/* Run-boundary reset (between -runtest/-runtestL inputs): also return the
   per-thread GPU workspaces, whose sizes derive from the previous system.
   Idempotent; called from serial code, never inside the OpenMP regions
   that use the pool. */
static void Krylov_Release_GPU_Caches(KrylovState *state)
{
  int i;

  for (i=0; i<state->gpu_ws_pool_size; i++){
    Krylov_GPU_Workspace_Free(state, &state->gpu_ws_pool[i]);
  }
  openmx_core_native_free(state->resources,state->gpu_ws_pool);
  state->gpu_ws_pool = NULL;
  state->gpu_ws_pool_size = 0;

  Krylov_Release_GPU_KUCache(state);

  /* Preflight creates this group collectively; calculation teardown is
     collective on the same ranks and runs before MPI finalization. */
  if (state->GPU_Preflight_device_comm != MPI_COMM_NULL) {
    MPI_Comm_free(&state->GPU_Preflight_device_comm);
  }
}

/* keep_free: device memory the preflight of this call has already claimed
   for the solves themselves, summed over the device_ranks ranks sharing
   the GPU.  The cache is sized from what is left beyond that and the
   reserve; otherwise it would starve the very solves it accelerates. */
static void Krylov_KUCache_Prepare(KrylovState *state, int matomnum, int nspin, const int *Msize,
                                   const int *Msize3, int scf_iter,
                                   int device_ranks, unsigned long long keep_free)
{


  size_t nslot = (size_t)nspin*(size_t)(matomnum+1);
  size_t free_bytes=0,total_bytes=0,reserve=(size_t)4096*1024*1024;
  size_t budget,used=0;
  int admitted=0;

  if (!openmx_env_flag_at(OPENMX_ENV_KRYLOV_GPU_KU_CACHE, 1)) return;
  reserve = openmx_env_mib_bytes_at(OPENMX_ENV_KRYLOV_GPU_KU_RESERVE_MB, reserve / (1024ULL * 1024ULL));
  if (state->kucache.state==1 && state->kucache.matomnum==matomnum &&
      state->kucache.nspin==nspin){
    int same=1;
    for (int spin=0;spin<nspin;spin++) for (int a=1;a<=matomnum;a++){
      size_t s=(size_t)spin*(size_t)(matomnum+1)+(size_t)a;
      if (state->kucache.dim_n[s]!=0 &&
          (state->kucache.dim_n[s]!=Msize[a] || state->kucache.dim_m[s]!=Msize3[a])) same=0;
    }
    if (same){
      if (scf_iter<=1) memset(state->kucache.valid,0,sizeof(int)*nslot);
      return;
    }
    Krylov_Release_GPU_KUCache(state);
  }
  if (state->kucache.state==-1) return;

  state->kucache.dim_n=(int*)openmx_core_native_malloc(state->resources,nslot,sizeof(int),1);
  state->kucache.dim_m=(int*)openmx_core_native_malloc(state->resources,nslot,sizeof(int),1);
  state->kucache.valid=(int*)openmx_core_native_malloc(state->resources,nslot,sizeof(int),1);
  state->kucache.off=(size_t*)openmx_core_native_malloc(state->resources,nslot,sizeof(size_t),1);
  if (state->kucache.dim_n==NULL || state->kucache.dim_m==NULL ||
      state->kucache.valid==NULL || state->kucache.off==NULL){
    fprintf(stderr,"Krylov: could not allocate KU-cache tables.\n");
    MPI_Abort(MPI_COMM_WORLD,1);
  }

  if (device_ranks<1) device_ranks=1;
  if (OpenMX_GpuMemGetInfo(&free_bytes,&total_bytes)!=hipSuccess){
    (void)hipGetLastError();
    Krylov_Release_GPU_KUCache(state);
    state->kucache.state=-1;
    return;
  }
  reserve += (size_t)keep_free;
  budget=free_bytes>reserve ? (free_bytes-reserve)/(size_t)device_ranks : 0;
  for (int spin=0;spin<nspin;spin++) for (int a=1;a<=matomnum;a++){
    size_t slot=(size_t)spin*(size_t)(matomnum+1)+(size_t)a;
    size_t elems=(size_t)Msize[a]*(size_t)Msize3[a];
    size_t bytes=elems*sizeof(double);
    if (bytes>budget || used*sizeof(double)>budget-bytes) continue;
    state->kucache.dim_n[slot]=Msize[a];
    state->kucache.dim_m[slot]=Msize3[a];
    state->kucache.off[slot]=used;
    used+=elems;
    admitted++;
  }
  if (used!=0 && OpenMX_Resource_GpuMalloc(state->resources,(void**)&state->kucache.d_arena,used*sizeof(double))!=hipSuccess){
    (void)hipGetLastError();
    Krylov_Release_GPU_KUCache(state);
    state->kucache.state=-1;
    return;
  }
  state->kucache.state=1;
  state->kucache.matomnum=matomnum;
  state->kucache.nspin=nspin;
  state->kucache.arena_elems=used;

  if (2<=level_stdout && 0<admitted){
    int myid=-1;
    MPI_Comm_rank(mpi_comm_level1,&myid);
    if (myid==Host_ID){
      printf("<Krylov> GPU KU-cache: rank %d keeps %d of %d basis panels on the device (%.1f MiB)\n",
             myid,admitted,(int)(nslot-(size_t)nspin),(double)(used*sizeof(double))/(1024.0*1024.0));
      fflush(stdout);
    }
  }
}

/*
  Device-memory preflight of one Krylov call.  The projected solves of the
  ranks sharing a GPU run concurrently, so the estimate is summed over
  those ranks and compared with the free memory of the device: the growth
  of the per-thread device buffers (H_DC, KU and the product, the largest
  local atom), the MAGMA workspace of the projected eigenproblem, the
  per-thread GEMMul8 workspace of the products, and a per-rank reserve for
  the BLAS library workspaces (OPENMX_KRYLOV_GPU_RESERVE_MB, default
  512 MiB).  It runs at every call
  because the free memory shrinks over the SCF loop (mixing history, ...),
  before the KU cache of the call is sized so that the cache only takes
  what the solves leave over, and its verdict is collective over the ranks
  of the device so that they take the same path.  The default reserve is
  deliberately generous: the failure it guards against is not a returned
  error but the process exiting inside hipBLASLt.
*/
static void Krylov_GPU_Preflight(KrylovState *state, int matomnum, const int *Msize, const int *Msize3)
{




  const double MiB = 1024.0*1024.0;
  size_t free_bytes = 0, total_bytes = 0;
  size_t nn_max = 0, nm_max = 0, mm_max = 0, m3_max = 0, n_max = 0;
  size_t growth = 0, magma_bytes, lib_bytes, gemmul8_bytes = 0, need_rank;
  unsigned long long need_local, need_total, free_local, free_min;
  int myid, Mc_AN, t;

  state->gpu_fits = 1;
  state->gpu_need_total = 0;
  if (!Krylov_GPU_Enabled(state)) return;

  state->GPU_Preflight_reserve_bytes = openmx_env_mib_bytes_at(OPENMX_ENV_KRYLOV_GPU_RESERVE_MB,
      state->GPU_Preflight_reserve_bytes / (1024ULL * 1024ULL));

  if (state->GPU_Preflight_device_comm == MPI_COMM_NULL){
    MPI_Comm node_comm;
    MPI_Comm_split_type(mpi_comm_level1, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    if (hipGetDevice(&state->GPU_Preflight_hip_device) != hipSuccess) state->GPU_Preflight_hip_device = 0;
    MPI_Comm_split(node_comm, state->GPU_Preflight_hip_device, 0, &state->GPU_Preflight_device_comm);
    MPI_Comm_free(&node_comm);
    MPI_Comm_size(state->GPU_Preflight_device_comm, &state->gpu_device_ranks);
  }

  for (Mc_AN=1; Mc_AN<=matomnum; Mc_AN++){
    size_t n = (size_t)Msize[Mc_AN], m3 = (size_t)Msize3[Mc_AN];
    if (nn_max < n*n)   nn_max = n*n;
    if (nm_max < n*m3)  nm_max = n*m3;
    if (mm_max < m3*m3) mm_max = m3*m3;
    if (m3_max < m3)    m3_max = m3;
    if (n_max < n)      n_max = n;
  }

  /* buffers already grown in an earlier call are not needed again */
  for (t=0; t<state->gpu_ws_pool_size; t++){
    const Krylov_GPU_Workspace *ws = &state->gpu_ws_pool[t];
    size_t a = nn_max > mm_max ? nn_max : mm_max;
    if (ws->d_A_count < a)      growth += a - ws->d_A_count;
    if (ws->d_B_count < nm_max) growth += nm_max - ws->d_B_count;
    if (ws->d_C_count < nm_max) growth += nm_max - ws->d_C_count;
  }
  growth *= sizeof(double);

  /* magma_dsyevdx_gpu: lddc*n plus the tridiagonalization panels */
  magma_bytes = sizeof(double)*(2*m3_max*m3_max + 256*m3_max);
  /* Measured on a 16 GB gfx1200 with n=492, m=320 (operands of ~2 MB):
     the solves crashed inside hipBLASLt with 171 MiB per rank available
     and held with 313 MiB, so the library side costs a fixed 200-300 MiB
     per rank regardless of the operand size -- that is what the reserve
     covers.  Four copies of the largest operand are added on top so the
     margin also grows with the cluster size. */
  lib_bytes = 4*sizeof(double)*nn_max;

  /* The GEMMul8 workspace of the device GEMMs (C=H*u1, u1^T*C, the back
     transformation): the bridge keeps one per stream, i.e. per thread of
     the pool, grown to the largest product the thread has run, and it is
     allocated inside the GEMM call, where hipBLASLt would terminate the
     process if the memory ran out.  0 when the products are native
     (bridge architecture policy, OPENMX_KRYLOV_GEMMUL8=0,
     scf.gemmul8.enable off, GEMMUL8_DISABLE*). */
  if (state->gpu_gemmul8){
    size_t per_thread = 0;

    for (Mc_AN=1; Mc_AN<=matomnum; Mc_AN++){
      const int n = Msize[Mc_AN], m3 = Msize3[Mc_AN];
      const int shape[3][3] = {{n,m3,n}, {m3,m3,n}, {m3,n,m3}};
      int s;

      for (s=0; s<3; s++){
        size_t bytes;
        if ((double)shape[s][0]*(double)shape[s][1]*(double)shape[s][2] < state->gpu_dgemm_min_flops)
          continue;
        bytes = openmx_gemmul8DWorkspaceSize(shape[s][0], shape[s][1], shape[s][2]);
        if (per_thread < bytes) per_thread = bytes;
      }
    }
    gemmul8_bytes = per_thread*(size_t)state->gpu_ws_pool_size;
  }
  need_rank = growth + magma_bytes + lib_bytes + gemmul8_bytes + state->GPU_Preflight_reserve_bytes;

  /* the workspaces still held from an earlier call (of any GEMMul8 user of
     this rank) are returned first and counted in full above; the barrier
     makes every rank of the device measure after all of them did so */
  if (gemmul8_bytes != 0) openmx_gemmul8ReleaseWorkspaces();
  MPI_Barrier(state->GPU_Preflight_device_comm);

  if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != hipSuccess){
    (void)hipGetLastError();
    free_bytes = 0;
  }

  need_local = (unsigned long long)need_rank;
  free_local = (unsigned long long)free_bytes;
  MPI_Allreduce(&need_local, &need_total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, state->GPU_Preflight_device_comm);
  MPI_Allreduce(&free_local, &free_min,   1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, state->GPU_Preflight_device_comm);

  state->gpu_fits = (need_total <= free_min);
  state->gpu_need_total = need_total;

  if (!state->gpu_fits){
    /* a cache kept from an earlier call would only pin memory the other
       stages need now; a later call that fits rebuilds it from scratch */
    Krylov_Release_GPU_KUCache(state);
    MPI_Comm_rank(mpi_comm_level1, &myid);
    if (myid == Host_ID && 2 <= level_stdout){
      fprintf(stderr,
              "Krylov: GPU device %d is shared by %d rank(s), has %.3f MiB free "
              "(%.3f MiB total on rank %d), but %.3f MiB is required for the GPU projected "
              "solves (largest local cluster n=%d, m=%d; %.3f MiB reserve and %.3f MiB "
              "GEMMul8 workspace on rank %d); switching to CPU path.\n",
              state->GPU_Preflight_hip_device, state->gpu_device_ranks, (double)free_min/MiB, (double)total_bytes/MiB,
              myid, (double)need_total/MiB, (int)n_max, (int)m3_max, (double)state->GPU_Preflight_reserve_bytes/MiB,
              (double)gemmul8_bytes/MiB, myid);
      fflush(stderr);
    }
  }
}

static const double *Krylov_KUCache_Get(KrylovState *state, Krylov_GPU_Workspace *ws,int spin,int Mc_AN,
                                        int n,int m3,int msize2,double ***Krylov_U,double *KU)
{
  size_t slot;
  double *dst;
  if (state->kucache.state!=1 || Mc_AN<1 || state->kucache.matomnum<Mc_AN ||
      spin<0 || state->kucache.nspin<=spin) return NULL;
  slot=(size_t)spin*(size_t)(state->kucache.matomnum+1)+(size_t)Mc_AN;
  if (state->kucache.dim_n[slot]!=n || state->kucache.dim_m[slot]!=m3) return NULL;
  dst=state->kucache.d_arena+state->kucache.off[slot];
  if (!state->kucache.valid[slot]){
    for (int i=0;i<n;i++) for (int j=0;j<m3;j++)
      KU[(size_t)j*(size_t)n+(size_t)i]=Krylov_U[spin][Mc_AN][j*msize2+i+1];
    wait_hipfunc(hipMemcpyAsync(dst,KU,sizeof(double)*(size_t)n*(size_t)m3,
                                hipMemcpyHostToDevice,ws->stream));
    wait_hipfunc(hipStreamSynchronize(ws->stream));
    state->kucache.valid[slot]=1;
  }
  return dst;
}

static int Krylov_ProjectedSolve_GPU(KrylovState *state, Krylov_GPU_Workspace *ws,int spin,int Mc_AN,
                                     const int *Msize,const int *Msize2,const int *Msize3,
                                     double ***Krylov_U,double ****EC_matrix,
                                     double *H_DC,double *KU,double *C,double *ko)
{
  const double *d_KU;
  int n=Msize[Mc_AN],m3=Msize3[Mc_AN],info,mout=0,eig_on_device=0;
  size_t nn=(size_t)n*(size_t)n;
  size_t nm=(size_t)n*(size_t)m3;
  size_t mm=(size_t)m3*(size_t)m3;
  hipblasStatus_t status;
  /* OPENMX_KRYLOV_GPU_PROFILE: the stage times of the fused path (the
     KRYFUSE line, plus pack, the compact panel the GPU eigensolver reads);
     with the profile on every stage ends with a stream
     synchronization so that the GPU time lands in its own stage */

  double t0=0.0,t1=0.0,t2=0.0,t3=0.0,t4=0.0,t5=0.0,t6=0.0,t7=0.0,t8=0.0;

  if (!Krylov_GPU_Usable(state, ws) || !state->gpu_fused) return 0;
  if ((double)n*(double)m3*(double)n<state->gpu_dgemm_min_flops ||
      (double)m3*(double)m3*(double)n<state->gpu_dgemm_min_flops ||
      (double)m3*(double)n*(double)m3<state->gpu_dgemm_min_flops) return 0;

  if (state->ProjectedSolve_GPU_profile<0){

    state->ProjectedSolve_GPU_profile=(openmx_env_flag_at(OPENMX_ENV_KRYLOV_GPU_PROFILE, 0));
  }
  if (state->ProjectedSolve_GPU_profile) dtime(&t0);

  /* a failed allocation or product hands the whole atom to the CPU path
     (return 0); nothing computed so far is reused there */
  if (!Krylov_GPU_EnsureHipblas(state, ws) ||
      !Krylov_GPU_EnsureDouble(state, &ws->d_A,&ws->d_A_count,nn>mm?nn:mm) ||
      !Krylov_GPU_EnsureDouble(state, &ws->d_C,&ws->d_C_count,nm)) return 0;
  d_KU=Krylov_KUCache_Get(state, ws,spin,Mc_AN,n,m3,Msize2[Mc_AN],Krylov_U,KU);
  if (d_KU==NULL){
    for (int i=0;i<n;i++) for (int j=0;j<m3;j++)
      KU[(size_t)j*(size_t)n+(size_t)i]=Krylov_U[spin][Mc_AN][j*Msize2[Mc_AN]+i+1];
    if (!Krylov_GPU_EnsureDouble(state, &ws->d_B,&ws->d_B_count,nm)) return 0;
    wait_hipfunc(hipMemcpyAsync(ws->d_B,KU,sizeof(double)*nm,hipMemcpyHostToDevice,ws->stream));
    d_KU=ws->d_B;
  }
  if (state->ProjectedSolve_GPU_profile){ wait_hipfunc(hipStreamSynchronize(ws->stream)); dtime(&t1); }
  wait_hipfunc(hipMemcpyAsync(ws->d_A,H_DC,sizeof(double)*nn,hipMemcpyHostToDevice,ws->stream));
  if (state->ProjectedSolve_GPU_profile){ wait_hipfunc(hipStreamSynchronize(ws->stream)); dtime(&t2); }
  /* C = H_DC * u1 */
  status=Krylov_GPU_DeviceDgemm(state, ws,HIPBLAS_OP_N,HIPBLAS_OP_N,n,m3,n,ws->d_A,n,d_KU,n,ws->d_C,n);
  if (status!=HIPBLAS_STATUS_SUCCESS){ Krylov_GPU_GemmFailed(state, ws,status,n,m3,n); return 0; }
  if (state->ProjectedSolve_GPU_profile){ wait_hipfunc(hipStreamSynchronize(ws->stream)); dtime(&t3); }
  /* u1^+ * H_DC * u1 (the projected Hamiltonian replaces H_DC on the host) */
  status=Krylov_GPU_DeviceDgemm(state, ws,HIPBLAS_OP_T,HIPBLAS_OP_N,m3,m3,n,d_KU,n,ws->d_C,n,ws->d_A,m3);
  if (status!=HIPBLAS_STATUS_SUCCESS){ Krylov_GPU_GemmFailed(state, ws,status,m3,m3,n); return 0; }
  if (state->ProjectedSolve_GPU_profile){ wait_hipfunc(hipStreamSynchronize(ws->stream)); dtime(&t4); }
  wait_hipfunc(hipMemcpyAsync(H_DC,ws->d_A,sizeof(double)*mm,hipMemcpyDeviceToHost,ws->stream));
  wait_hipfunc(hipStreamSynchronize(ws->stream));

  for (int i=0;i<(int)Krylov_U[spin][Mc_AN][0];i++) H_DC[i*m3+i]=1.0e3;
  for (int i=m3-1;0<=i;i--) for (int j=0;j<m3;j++)
    H_DC[(i+1)*(m3+1)+(j+1)]=H_DC[i*m3+j]+EC_matrix[spin][Mc_AN][i+1][j+1];
  if (state->ProjectedSolve_GPU_profile) dtime(&t5);

  /* diagonalize; the eigenvector panel ends up in ws->d_A either way.
     Below Krylov_gpu_eigen_min LAPACK solves it, as in Krylov_Eigen2 (the
     dispatch of the NVIDIA version). */
  if (state->gpu_eigen_min<=m3){
    /* The projected order can exceed the local basis after block rounding.
       KU holds only (Msize2+2)*m3 entries; use the square staging buffer
       for the compact column-major panel consumed by the eigensolver. */
    Krylov_GPU_EnsureHostMatrix(state, ws, mm);
    for (int i=0;i<m3;i++) for (int j=0;j<m3;j++) ws->h_A[(size_t)i*(size_t)m3+(size_t)j]=H_DC[(i+1)*(m3+1)+(j+1)];
    wait_hipfunc(hipMemcpyAsync(ws->d_A,ws->h_A,sizeof(double)*mm,hipMemcpyHostToDevice,ws->stream));
    wait_hipfunc(hipStreamSynchronize(ws->stream));
    if (state->ProjectedSolve_GPU_profile) dtime(&t6);
    info=openmx_magma_dsyevdx_gpu(m3,m3,ws->d_A,ko+1,&mout);
    eig_on_device=(info==0 && mout==m3);
    if (2<=level_stdout) {
      if (info!=0)
        fprintf(stderr,"Krylov: dense GPU eigensolver failed, info=%d; falling back to LAPACK.\n",info);
      else if (mout!=m3)
        fprintf(stderr,"Krylov: dense GPU eigensolver returned %d eigenpairs, expected %d; falling back to LAPACK.\n",
                mout,m3);
    }
  }
  else t6=t5;
  if (!eig_on_device){
    Eigen_lapack2(H_DC,m3+1,ko,m3,m3);
    wait_hipfunc(hipMemcpyAsync(ws->d_A,H_DC,sizeof(double)*mm,hipMemcpyHostToDevice,ws->stream));
  }
  if (state->ProjectedSolve_GPU_profile){ wait_hipfunc(hipStreamSynchronize(ws->stream)); dtime(&t7); }
  /* back transformation of eigenvectors: c = u1 * b */
  status=Krylov_GPU_DeviceDgemm(state, ws,HIPBLAS_OP_T,HIPBLAS_OP_T,m3,n,m3,ws->d_A,m3,d_KU,n,ws->d_C,m3);
  if (status!=HIPBLAS_STATUS_SUCCESS){
    /* H_DC no longer holds the input: this atom is finished on the CPU
       from the eigenvector panel (on the device after MAGMA) and the
       basis, as the per-call path would do it */
    const double alpha=1.0,beta=0.0;
    int lda=m3,ldb=n,ldc=m3;

    Krylov_GPU_GemmFailed(state, ws,status,m3,n,m3);
    if (eig_on_device){
      wait_hipfunc(hipMemcpyAsync(H_DC,ws->d_A,sizeof(double)*mm,hipMemcpyDeviceToHost,ws->stream));
      wait_hipfunc(hipStreamSynchronize(ws->stream));
    }
    for (int i=0;i<n;i++) for (int j=0;j<m3;j++)
      KU[(size_t)j*(size_t)n+(size_t)i]=Krylov_U[spin][Mc_AN][j*Msize2[Mc_AN]+i+1];
    F77_NAME(dgemm,DGEMM)("T","T",&m3,&n,&m3,(double*)&alpha,H_DC,&lda,KU,&ldb,(double*)&beta,C,&ldc);
    return 1;
  }
  wait_hipfunc(hipMemcpyAsync(C,ws->d_C,sizeof(double)*nm,hipMemcpyDeviceToHost,ws->stream));
  wait_hipfunc(hipStreamSynchronize(ws->stream));
  if (state->ProjectedSolve_GPU_profile){
    dtime(&t8);
    if (Mc_AN==1 && spin==0){
      /* This describes the GEMM policy, not a workspace fallback of an
         individual product. The common solver reports its actual backend
         and retries through GPUEIGENPROF. Query only after GPU work ran. */
      printf("KRYFUSE n=%d m3=%d ku=%.4f hup=%.4f g1=%.4f g2=%.4f h33=%.4f pack=%.4f eig=%.4f g3=%.4f tot=%.4f"
             " gemm_policy=%s eigensolver=%s\n",
             n,m3,t1-t0,t2-t1,t3-t2,t4-t3,t5-t4,t6-t5,t7-t6,t8-t7,t8-t0,
             (state->gpu_gemmul8 && openmx_gemmul8DgemmEnabled()) ? "gemmul8" : "native-fp64",
             eig_on_device ? "gpu-dispatch" : "lapack");
      fflush(stdout);
    }
  }
  return 1;
}
