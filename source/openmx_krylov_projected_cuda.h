/* Private to Krylov.c. Included after the shared declarations. */

/* Build (or re-validate) the arena.  Collective only through
   Krylov_NodeRanks(); every other decision is rank-local.  Must be called
   before the OpenMP atom loop. */
static void Krylov_KUCache_Prepare(KrylovState *state, int matomnum, int nspin, const int *Msize, const int *Msize3, int scf_iter)
{
  int rebuild = 0;
  int admitted = 0;
  int spin,Mc_AN;
  size_t nslot,slot,used_elems = 0;
  size_t free_bytes = 0,total_bytes = 0,budget_bytes;
  cudaError_t cuda_status;
  int node_ranks = Krylov_NodeRanks(state);

  if (state->kucache.state == -1) return;

  if (!Krylov_KUCache_Enabled()){
    state->kucache.state = -1;
    return;
  }

  nslot = (size_t)nspin*(size_t)(matomnum+1);

  if (state->kucache.state == 1){
    if (state->kucache.matomnum != matomnum || state->kucache.nspin != nspin){
      rebuild = 1;
    }
    else{
      for (spin=0; spin<nspin && !rebuild; spin++){
        for (Mc_AN=1; Mc_AN<=matomnum; Mc_AN++){
          slot = (size_t)spin*(size_t)(matomnum+1)+(size_t)Mc_AN;
          if (state->kucache.dim_n[slot] != 0 &&
              (state->kucache.dim_n[slot] != Msize[Mc_AN] ||
               state->kucache.dim_m[slot] != Msize3[Mc_AN])){
            rebuild = 1;
            break;
          }
        }
      }
    }

    if (!rebuild){
      /* the bases are regenerated while SCF_iter==1; drop stale panels */
      if (scf_iter <= 1){
        memset(state->kucache.valid,0,sizeof(int)*nslot);
      }
      return;
    }

    Krylov_Release_GPU_KUCache(state);
  }

  state->kucache.matomnum = matomnum;
  state->kucache.nspin = nspin;
  state->kucache.dim_n = (int*)openmx_core_native_malloc(state->resources,1,sizeof(int)*nslot,0);
  state->kucache.dim_m = (int*)openmx_core_native_malloc(state->resources,1,sizeof(int)*nslot,0);
  state->kucache.valid = (int*)openmx_core_native_malloc(state->resources,1,sizeof(int)*nslot,0);
  state->kucache.off = (size_t*)openmx_core_native_malloc(state->resources,1,sizeof(size_t)*nslot,0);
  if (state->kucache.dim_n == NULL || state->kucache.dim_m == NULL ||
      state->kucache.valid == NULL || state->kucache.off == NULL){
    fprintf(stderr,"Krylov: could not allocate the KU cache tables.\n");
    MPI_Abort(MPI_COMM_WORLD,1);
  }
  memset(state->kucache.dim_n,0,sizeof(int)*nslot);
  memset(state->kucache.dim_m,0,sizeof(int)*nslot);
  memset(state->kucache.valid,0,sizeof(int)*nslot);
  memset(state->kucache.off,0,sizeof(size_t)*nslot);

  cuda_status = OpenMX_GpuMemGetInfo(&free_bytes,&total_bytes);
  if (cuda_status != cudaSuccess){
    Krylov_Release_GPU_KUCache(state);
    state->kucache.state = -1;
    return;
  }

  budget_bytes = Krylov_KUCache_ReserveBytes();
  budget_bytes = (free_bytes > budget_bytes) ? (free_bytes - budget_bytes)/(size_t)node_ranks : 0;

  for (spin=0; spin<nspin; spin++){
    for (Mc_AN=1; Mc_AN<=matomnum; Mc_AN++){
      size_t elems = (size_t)Msize[Mc_AN]*(size_t)Msize3[Mc_AN];
      size_t bytes = elems*sizeof(double);

      slot = (size_t)spin*(size_t)(matomnum+1)+(size_t)Mc_AN;
      if (bytes > budget_bytes || used_elems*sizeof(double) > budget_bytes - bytes) continue;

      state->kucache.dim_n[slot] = Msize[Mc_AN];
      state->kucache.dim_m[slot] = Msize3[Mc_AN];
      state->kucache.off[slot] = used_elems;
      used_elems += elems;
      admitted++;
    }
  }

  if (0 < used_elems){
    cuda_status = OpenMX_Resource_GpuMalloc(state->resources,(void**)&state->kucache.d_arena,used_elems*sizeof(double));
    if (cuda_status != cudaSuccess){
      state->kucache.d_arena = NULL;
      Krylov_Release_GPU_KUCache(state);
      state->kucache.state = -1;
      return;
    }
  }

  state->kucache.arena_elems = used_elems;
  state->kucache.state = 1;

  if (0 < level_stdout && 0 < admitted){
    int myid = -1;

    MPI_Comm_rank(mpi_comm_level1,&myid);
    if (myid == Host_ID && 2 <= level_stdout){
      printf("<Krylov> GPU KU-cache: rank %d keeps %d of %d basis panels on the device (%.1f MiB)\n",
             myid,admitted,(int)(nslot-(size_t)nspin),
             (double)(used_elems*sizeof(double))/(1024.0*1024.0));
      fflush(stdout);
    }
  }
}

/* Return the device pointer of this atom's repacked basis, uploading it
   through the caller's KU buffer on the first use of the SCF cycle.  Only
   the thread that owns Mc_AN touches its slots, so no locking is needed. */
static const double *Krylov_KUCache_Get(KrylovState *state, Krylov_GPU_Workspace *ws, int spin, int Mc_AN,
                                        int n, int m3, int msize2, double ***Krylov_U, double *KU)
{
  Krylov_KUCache *kc = &state->kucache;
  size_t slot;
  double *dst;
  int i,j;

  if (kc->state != 1) return NULL;
  if (kc->matomnum < Mc_AN || kc->nspin <= spin) return NULL;

  slot = (size_t)spin*(size_t)(kc->matomnum+1)+(size_t)Mc_AN;
  if (kc->dim_n[slot] != n || kc->dim_m[slot] != m3) return NULL;

  dst = kc->d_arena + kc->off[slot];

  if (!kc->valid[slot]){
    for (i=0; i<n; i++){
      for (j=0; j<m3; j++){
        KU[j*n+i] = Krylov_U[spin][Mc_AN][j*msize2+i+1];
      }
    }
    wait_cudafunc(cudaMemcpyAsync(dst,KU,sizeof(double)*(size_t)n*(size_t)m3,
                                  cudaMemcpyHostToDevice,ws->stream));
    kc->valid[slot] = 1;
  }

  return dst;
}

/* Device-resident eigen solve of the corrected projected Hamiltonian; on
   success the eigenvectors are left in ws->d_A in exactly the layout the
   back-transform GEMM reads.  Returns 0 so the caller can run the LAPACK
   fallback (matching Krylov_Eigen2's behavior). */
static int Krylov_Eigen2_Device(KrylovState *state, Krylov_GPU_Workspace *ws, double *a, int csize, double *ko, int n)
{
  int i,j;
  int32_t info = 0;
  int64_t h_meig = n;
  size_t d_work_bytes = 0;
  size_t h_work_bytes = 0;
  cusolverEigMode_t jobz = CUSOLVER_EIG_MODE_VECTOR;
  cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;

  Krylov_GPU_EnsureGpusolver(state, ws);

  Krylov_GPU_EnsureHostMatrix(state, ws,(size_t)n*(size_t)n);
  Krylov_GPU_EnsureDouble(state, &ws->d_A, &ws->d_A_count, (size_t)n*(size_t)n);
  Krylov_GPU_EnsureDouble(state, &ws->d_W, &ws->d_W_count, (size_t)n);
  Krylov_GPU_EnsureInfo(state, &ws->d_info);

  for (i=0; i<n; i++){
    for (j=0; j<n; j++){
      ws->h_A[i*n+j] = a[(i+1)*csize+j+1];
    }
  }

  wait_cudafunc(cudaMemcpyAsync(ws->d_A, ws->h_A, sizeof(double)*(size_t)n*(size_t)n,
                                cudaMemcpyHostToDevice, ws->stream));

  OpenMXSolverWait(cusolverDnXsyevd_bufferSize(ws->gpusolver, NULL, jobz, uplo,
                                            n, CUDA_R_64F, ws->d_A, n,
                                            CUDA_R_64F, ws->d_W, CUDA_R_64F,
                                            &d_work_bytes, &h_work_bytes));

  Krylov_GPU_EnsureDeviceWork(state, ws,d_work_bytes);
  Krylov_GPU_EnsureHostWork(state, ws,h_work_bytes);

  OpenMXSolverWait(cusolverDnXsyevd(ws->gpusolver, NULL, jobz, uplo,
                                 n, CUDA_R_64F, ws->d_A, n,
                                 CUDA_R_64F, ws->d_W, CUDA_R_64F,
                                 ws->d_work, d_work_bytes,
                                 ws->h_work, h_work_bytes, ws->d_info));

  wait_cudafunc(cudaMemcpyAsync(ko+1, ws->d_W, sizeof(double)*(size_t)n,
                                cudaMemcpyDeviceToHost, ws->stream));
  wait_cudafunc(cudaMemcpyAsync(&info, ws->d_info, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, ws->stream));
  wait_cudafunc(cudaStreamSynchronize(ws->stream));

  if (info != 0 || h_meig != (int64_t)n){
    if (2 <= level_stdout) {
      fprintf(stderr,"Krylov: cusolverDnXsyevd failed, info=%d; falling back to LAPACK.\n",(int)info);
    }
    return 0;
  }

  return 1;
}

/* Fused per-atom projected solve: H_DC and the basis are shipped to the
   device once, the intermediates stay resident, and only the small
   projected Hamiltonian and the final eigenvector panel travel back.
   Every GEMM and the eigen dispatch match the per-call path bit for bit.
   Returns 0 when the caller must run the original per-call sequence. */
static int Krylov_ProjectedSolve_GPU(KrylovState *state, Krylov_GPU_Workspace *ws, int spin, int Mc_AN,
                                     const int *Msize, const int *Msize2, const int *Msize3,
                                     double ***Krylov_U, double ****EC_matrix,
                                     double *H_DC, double *KU, double *C, double *ko)
{
  const double alpha = 1.0;
  const double beta  = 0.0;
  const double *d_KU;
  int n  = Msize[Mc_AN];
  int m3 = Msize3[Mc_AN];
  size_t evec_count = (size_t)m3*(size_t)m3;
  size_t big_count;
  int i,j,m;

  const int profile = openmx_env_flag_at(OPENMX_ENV_KRYLOV_GPU_PROFILE, 0);
  double t0=0.0,t1=0.0,t2=0.0,t3=0.0,t4=0.0,t5=0.0,t6=0.0,t7=0.0;

  if (ws == NULL || !ws->active || !state->gpu_fused) return 0;

  /* only fuse when every GEMM would have gone to the GPU anyway */
  if ((double)n*(double)m3*(double)n   < state->gpu_dgemm_min_flops) return 0;
  if ((double)m3*(double)m3*(double)n < state->gpu_dgemm_min_flops) return 0;
  if ((double)m3*(double)n*(double)m3 < state->gpu_dgemm_min_flops) return 0;

  if (profile) dtime(&t0);

  Krylov_GPU_EnsureCublas(state, ws);

  big_count = (size_t)n*(size_t)n;
  if (big_count < evec_count) big_count = evec_count;
  Krylov_GPU_EnsureDouble(state, &ws->d_A, &ws->d_A_count, big_count);
  Krylov_GPU_EnsureDouble(state, &ws->d_C, &ws->d_C_count, (size_t)n*(size_t)m3);

  d_KU = Krylov_KUCache_Get(state, ws,spin,Mc_AN,n,m3,Msize2[Mc_AN],Krylov_U,KU);
  if (d_KU == NULL){
    for (i=0; i<n; i++){
      for (j=0; j<m3; j++){
        KU[j*n+i] = Krylov_U[spin][Mc_AN][j*Msize2[Mc_AN]+i+1];
      }
    }
    Krylov_GPU_EnsureDouble(state, &ws->d_B, &ws->d_B_count, (size_t)n*(size_t)m3);
    wait_cudafunc(cudaMemcpyAsync(ws->d_B, KU, sizeof(double)*(size_t)n*(size_t)m3,
                                  cudaMemcpyHostToDevice, ws->stream));
    d_KU = ws->d_B;
  }

  if (profile) dtime(&t1);

  wait_cudafunc(cudaMemcpyAsync(ws->d_A, H_DC, sizeof(double)*(size_t)n*(size_t)n,
                                cudaMemcpyHostToDevice, ws->stream));

  if (profile) dtime(&t2);

  /* C = H_DC * u1 */
  OpenMXBlasWait(openmx_gemmul8Dgemm(ws->cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, m3, n,
                                    &alpha, ws->d_A, n, d_KU, n, &beta, ws->d_C, n));

  if (profile) dtime(&t3);

  /* u1^+ * H_DC * u1 (the projected Hamiltonian replaces H_DC on the host) */
  OpenMXBlasWait(openmx_gemmul8Dgemm(ws->cublas, CUBLAS_OP_T, CUBLAS_OP_N, m3, m3, n,
                                    &alpha, d_KU, n, ws->d_C, n, &beta, ws->d_A, m3));

  if (profile) dtime(&t4);

  wait_cudafunc(cudaMemcpyAsync(H_DC, ws->d_A, sizeof(double)*evec_count,
                                cudaMemcpyDeviceToHost, ws->stream));
  wait_cudafunc(cudaStreamSynchronize(ws->stream));

  /* correction for ZeroNum */

  m = (int)Krylov_U[spin][Mc_AN][0];
  for (i=0; i<m; i++){
    H_DC[i*m3+i] = 1.0e+3;
  }

  /* H0 = u1^+ * H_DC * u1 + D */

  for (i=(m3-1); 0<=i; i--){
    for (j=0; j<m3; j++){
      H_DC[(i+1)*(m3+1)+(j+1)] = H_DC[i*m3+j] + EC_matrix[spin][Mc_AN][i+1][j+1];
    }
  }

  if (profile) dtime(&t5);

  /* diagonalize; the eigenvector panel ends up in ws->d_A either way */

  if (m3 < state->gpu_eigen_min || !Krylov_Eigen2_Device(state, ws,H_DC,m3+1,ko,m3)){
    Eigen_lapack2(H_DC,m3+1,ko,m3,m3);
    wait_cudafunc(cudaMemcpyAsync(ws->d_A, H_DC, sizeof(double)*evec_count,
                                  cudaMemcpyHostToDevice, ws->stream));
  }

  if (profile) dtime(&t6);

  /* back transformation of eigenvectors: c = u1 * b */

  OpenMXBlasWait(openmx_gemmul8Dgemm(ws->cublas, CUBLAS_OP_T, CUBLAS_OP_T, m3, n, m3,
                                    &alpha, ws->d_A, m3, d_KU, n, &beta, ws->d_C, m3));

  wait_cudafunc(cudaMemcpyAsync(C, ws->d_C, sizeof(double)*(size_t)m3*(size_t)n,
                                cudaMemcpyDeviceToHost, ws->stream));
  wait_cudafunc(cudaStreamSynchronize(ws->stream));

  if (profile){
    dtime(&t7);
    if (Mc_AN == 1 && spin == 0){
      printf("KRYFUSE n=%d m3=%d ku=%.4f hup=%.4f g1=%.4f g2=%.4f h33=%.4f eig=%.4f g3=%.4f tot=%.4f\n",
             n,m3,t1-t0,t2-t1,t3-t2,t4-t3,t5-t4,t6-t5,t7-t6,t7-t0);
      fflush(stdout);
    }
  }

  return 1;
}
