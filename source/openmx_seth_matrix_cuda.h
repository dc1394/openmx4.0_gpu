/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

static void Set_Hamiltonian_Prepare_OpenACC_MatrixElements(OpenMXHamiltonianGpuState *hamiltonian_state, SetHamiltonianMatrixElementsWork *work,
                                                            int Cnt_kind, int myid, const OpenMXElectronicViews *electronic)
{
  double *****CntH=electronic->CntH;
  double *****H=electronic->H;

    double start = 0.0, finish = 0.0;
    if (SetH_ProfileEnabled()) dtime(&start);

    SetHamiltonianMatrixElementsCache *cache =
        Set_Hamiltonian_Ensure_OpenACC_MatrixElements_Cache(hamiltonian_state, Cnt_kind, myid, 0);
    const int spin_count = cache->spin_count;
    const int pair_count = cache->pair_count;
    const size_t total_h = cache->total_h;
    const size_t vpot_len = (size_t)My_NumGridC;
    const size_t vpot_count = Set_Hamiltonian_checked_mul((size_t)spin_count, vpot_len,
                                                          "matrix-elements vpotgrid", myid);

    memset(work, 0, sizeof(*work));
    work->cache = cache;
    work->cnt_kind = Cnt_kind;
    work->myid = myid;
    work->cuda_kernel_supported = 1;
    if (pair_count == 0) return;

    work->hbuf = (double *)Set_Hamiltonian_malloc(sizeof(double) * total_h, "openacc hbuf", myid);
    work->vpotgrid = (double *)Set_Hamiltonian_malloc(sizeof(double) * vpot_count, "openacc vpotgrid", myid);

    for (int pair = 0; pair < pair_count; pair++) {
        int Mc_AN = cache->pair_Mc_AN[pair];
        int h_AN = cache->pair_h_AN[pair];
        int NO0 = cache->pair_NO0[pair];
        int NO1 = cache->pair_NO1[pair];
        size_t mat_size = (size_t)NO0 * (size_t)NO1;
        size_t h_off = cache->pair_h_offset[pair];

        if (work->max_no < NO0) work->max_no = NO0;
        if (work->max_no < NO1) work->max_no = NO1;
        if ((size_t)INT_MAX < (size_t)spin_count * mat_size) {
            work->cuda_kernel_supported = 0;
        }
        else if (work->max_output_count < (int)((size_t)spin_count * mat_size)) {
            work->max_output_count = (int)((size_t)spin_count * mat_size);
        }

        for (int spin = 0; spin < spin_count; spin++) {
            for (int i = 0; i < NO0; i++) {
                for (int j = 0; j < NO1; j++) {
                    size_t idx = h_off + (size_t)spin * mat_size + (size_t)i * (size_t)NO1 + (size_t)j;
                    work->hbuf[idx] =
                        (Cnt_kind == 0) ? H[spin][Mc_AN][h_AN][i][j] : CntH[spin][Mc_AN][h_AN][i][j];
                }
            }
        }
    }

    /* The device kernel gathers the potential directly through nolg_MN, so
       only the rank-local grid slice is staged: one contiguous row per spin.
       GridVol is applied inside the kernel with the same rounding order as
       the old host-side expansion. */
    for (int spin = 0; spin < spin_count; spin++) {
        memcpy(work->vpotgrid + (size_t)spin * vpot_len, Vpot_Grid[spin], sizeof(double) * vpot_len);
    }

    if (SetH_ProfileEnabled()) {
        dtime(&finish);
        work->pack_seconds = finish - start;
    }
}


typedef struct {
    OpenMXGpuWorkers workers;
    int pair_count;
    int spin_count;
    size_t total_h;
    size_t total_nolg;
    size_t total_orbs0;
    size_t total_orbs1;
    size_t vpot_len;
    size_t vpot_count;
    double grid_vol;
    int spin_switch;
    const int *pair_NO0;
    const int *pair_NO1;
    const int *pair_NOLG;
    const int *nolg_MN;
    const int *nolg_Nc;
    const size_t *pair_h_offset;
    const size_t *pair_nolg_offset;
    const size_t *pair_orbs0_offset;
    const size_t *pair_orbs1_offset;
    const Type_Orbs_Grid *orbs0buf;
    const Type_Orbs_Grid *orbs1buf;
    const double *vpotgrid;
    double *target,*output[OPENMX_GPU_WORKERS_MAX];
    OpenMXGpuReadView input[OPENMX_GPU_WORKERS_MAX][12];
} SetH_FallbackWork;

static int SetH_Fallback_worker(void *opaque,int worker,int phase)
{
    SetH_FallbackWork *w=(SetH_FallbackWork*)opaque;
    size_t first=openmx_gpu_worker_cut(w->total_h,worker,w->workers.count);
    size_t last=openmx_gpu_worker_cut(w->total_h,worker+1,w->workers.count);
    if (phase==OPENMX_GPU_WORKER_PREPARE) {
        if (!openmx_gpu_read_view(&w->input[worker][0],w->pair_NO0,(w->pair_count)*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][1],w->pair_NO1,(w->pair_count)*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][2],w->pair_NOLG,(w->pair_count)*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][3],w->nolg_MN,(w->total_nolg)*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][4],w->nolg_Nc,(w->total_nolg)*sizeof(int))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][5],w->pair_h_offset,(w->pair_count)*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][6],w->pair_nolg_offset,(w->pair_count)*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][7],w->pair_orbs0_offset,(w->pair_count)*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][8],w->pair_orbs1_offset,(w->pair_count)*sizeof(size_t))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][9],w->orbs0buf,(w->total_orbs0)*sizeof(Type_Orbs_Grid))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][10],w->orbs1buf,(w->total_orbs1)*sizeof(Type_Orbs_Grid))) return 0;
        if (!openmx_gpu_read_view(&w->input[worker][11],w->vpotgrid,(w->vpot_count)*sizeof(double))) return 0;
        if (OpenMXGpuMalloc((void**)&w->output[worker],(last-first)*sizeof(double))!=cudaSuccess) return 0;
        return openmx_gpu_copy_device(w->output[worker],w->target+first,(last-first)*sizeof(double));
    } else if (phase==OPENMX_GPU_WORKER_EXECUTE) {
    const int pair_count=w->pair_count;
    const int spin_count=w->spin_count;
    const size_t total_h=w->total_h;
    const size_t total_nolg=w->total_nolg;
    const size_t total_orbs0=w->total_orbs0;
    const size_t total_orbs1=w->total_orbs1;
    const size_t vpot_len=w->vpot_len;
    const size_t vpot_count=w->vpot_count;
    const double grid_vol=w->grid_vol;
    const int spin_switch=w->spin_switch;
    const int *pair_NO0=(const int*)w->input[worker][0].pointer;
    const int *pair_NO1=(const int*)w->input[worker][1].pointer;
    const int *pair_NOLG=(const int*)w->input[worker][2].pointer;
    const int *nolg_MN=(const int*)w->input[worker][3].pointer;
    const int *nolg_Nc=(const int*)w->input[worker][4].pointer;
    const size_t *pair_h_offset=(const size_t*)w->input[worker][5].pointer;
    const size_t *pair_nolg_offset=(const size_t*)w->input[worker][6].pointer;
    const size_t *pair_orbs0_offset=(const size_t*)w->input[worker][7].pointer;
    const size_t *pair_orbs1_offset=(const size_t*)w->input[worker][8].pointer;
    const Type_Orbs_Grid *orbs0buf=(const Type_Orbs_Grid*)w->input[worker][9].pointer;
    const Type_Orbs_Grid *orbs1buf=(const Type_Orbs_Grid*)w->input[worker][10].pointer;
    const double *vpotgrid=(const double*)w->input[worker][11].pointer;
    double *hbuf=w->output[worker];
#pragma acc parallel loop gang deviceptr(pair_NO0,pair_NO1,pair_NOLG,nolg_MN,nolg_Nc,pair_h_offset,pair_nolg_offset,pair_orbs0_offset,pair_orbs1_offset,orbs0buf,orbs1buf,vpotgrid,hbuf)
            for (int pair = 0; pair < pair_count; pair++) {
                int NO0 = pair_NO0[pair];
                int NO1 = pair_NO1[pair];
                int NOLG = pair_NOLG[pair];
                size_t mat_size = (size_t)NO0 * (size_t)NO1;
                size_t h_off = pair_h_offset[pair];
                size_t nolg_off = pair_nolg_offset[pair];
                size_t orbs0_off = pair_orbs0_offset[pair];
                size_t orbs1_off = pair_orbs1_offset[pair];

                if (h_off >= last || h_off+(size_t)spin_count*mat_size <= first) continue;
                const size_t begin = first > h_off ? first - h_off : 0;
                const size_t end = last - h_off < (size_t)spin_count * mat_size ?
                                   last - h_off : (size_t)spin_count * mat_size;
#pragma acc loop vector
                for (size_t e = begin; e < end; e++) {
                    int spin = (int)(e / mat_size);
                    size_t ij = e - (size_t)spin * mat_size;
                    int i = (int)(ij / (size_t)NO1);
                    int j = (int)(ij - (size_t)i * (size_t)NO1);
                    size_t hidx = h_off + e;
                    double sum = hbuf[hidx-first];

#pragma acc loop seq
                    for (int Nog = 0; Nog < NOLG; Nog++) {
                        sum += (grid_vol * vpotgrid[(size_t)spin * vpot_len +
                                                    (size_t)nolg_MN[nolg_off + (size_t)Nog]]) *
                               orbs0buf[orbs0_off + (size_t)nolg_Nc[nolg_off + (size_t)Nog] * (size_t)NO0 + (size_t)i] *
                               orbs1buf[orbs1_off + (size_t)Nog * (size_t)NO1 + (size_t)j];
                    }
                    hbuf[hidx-first] = sum;
                }
            }
    } else if (phase==OPENMX_GPU_WORKER_COMMIT) {
        return openmx_gpu_copy_device(w->target+first,w->output[worker],(last-first)*sizeof(double));
    } else if (phase==OPENMX_GPU_WORKER_RELEASE) {
        if (w->output[worker]) cudaFree(w->output[worker]);
        for (int i=0;i<12;i++) openmx_gpu_read_view_release(&w->input[worker][i]);
    }
    return 1;
}

static int SetH_Fallback_Distributed(int pair_count, int spin_count, size_t total_h, size_t total_nolg, size_t total_orbs0, size_t total_orbs1, size_t vpot_len, size_t vpot_count, double grid_vol, const int *pair_NO0, const int *pair_NO1, const int *pair_NOLG, const int *nolg_MN, const int *nolg_Nc, const size_t *pair_h_offset, const size_t *pair_nolg_offset, const size_t *pair_orbs0_offset, const size_t *pair_orbs1_offset, const Type_Orbs_Grid *orbs0buf, const Type_Orbs_Grid *orbs1buf, const double *vpotgrid, double *hbuf)
{
    SetH_FallbackWork w={0};
    openmx_gpu_workers_local(&w.workers,total_h);
    if (w.workers.count<2) return 0;
    w.pair_count=pair_count;
    w.spin_count=spin_count;
    w.total_h=total_h;
    w.total_nolg=total_nolg;
    w.total_orbs0=total_orbs0;
    w.total_orbs1=total_orbs1;
    w.vpot_len=vpot_len;
    w.vpot_count=vpot_count;
    w.grid_vol=grid_vol;
    w.spin_switch=SpinP_switch;
    w.pair_NO0=(const int*)acc_deviceptr((void*)pair_NO0);
    w.pair_NO1=(const int*)acc_deviceptr((void*)pair_NO1);
    w.pair_NOLG=(const int*)acc_deviceptr((void*)pair_NOLG);
    w.nolg_MN=(const int*)acc_deviceptr((void*)nolg_MN);
    w.nolg_Nc=(const int*)acc_deviceptr((void*)nolg_Nc);
    w.pair_h_offset=(const size_t*)acc_deviceptr((void*)pair_h_offset);
    w.pair_nolg_offset=(const size_t*)acc_deviceptr((void*)pair_nolg_offset);
    w.pair_orbs0_offset=(const size_t*)acc_deviceptr((void*)pair_orbs0_offset);
    w.pair_orbs1_offset=(const size_t*)acc_deviceptr((void*)pair_orbs1_offset);
    w.orbs0buf=(const Type_Orbs_Grid*)acc_deviceptr((void*)orbs0buf);
    w.orbs1buf=(const Type_Orbs_Grid*)acc_deviceptr((void*)orbs1buf);
    w.vpotgrid=(const double*)acc_deviceptr((void*)vpotgrid);
    w.target=(double*)acc_deviceptr(hbuf);
    return openmx_gpu_workers_run(&w.workers,SetH_Fallback_worker,&w,"Hamiltonian-fallback");
}

static int Set_Hamiltonian_Run_OpenACC_MatrixElements(OpenMXHamiltonianGpuState *hamiltonian_state, SetHamiltonianMatrixElementsWork *work)
{
    OpenMXGridStudy *s=&hamiltonian_state->grid_study;
    const SetHGridLayout layout={(size_t)My_NumGridC,GridVol,level_stdout};
    const int mode=OpenMX_GridKernelMode(s,OPENMX_SCF_GRID_H);
    if (!s->replay || mode!=2 || !work->cache->total_h)
        return SetH_IntegralOnce(hamiltonian_state,work,mode,NULL,0,layout);

    /* Preserve the incoming H blocks. Both dispatches see the same V and
       orbital tables. Only the production update is scattered into H. */
    const size_t n=work->cache->total_h;
    SetHamiltonianMatrixElementsWork reference=*work;
    reference.hbuf=(double*)malloc(n*sizeof(double));
    if (reference.hbuf) memcpy(reference.hbuf,work->hbuf,n*sizeof(double));
    const int ok=SetH_IntegralOnce(hamiltonian_state,work,mode,&s->h[0],0,layout);
    if (ok && reference.hbuf && SetH_IntegralOnce(hamiltonian_state,&reference,0,&s->h[1],1,layout) &&
        s->h[0].succeeded && s->h[1].succeeded)
        OpenMX_GridCompare(s,0,work->hbuf,reference.hbuf,n);
    free(reference.hbuf);
    return ok;
}

static int SetH_IntegralOnce(OpenMXHamiltonianGpuState *hamiltonian_state, SetHamiltonianMatrixElementsWork *work,
                             int precision_mode, OpenMXGridCost *cost, int replay, SetHGridLayout layout)
{
    SetHamiltonianMatrixElementsCache *cache = work->cache;
    const int spin_count = cache->spin_count;
    const int pair_count = cache->pair_count;
    const size_t total_h = cache->total_h;
    const size_t total_nolg = cache->total_nolg;
    const size_t total_orbs0 = cache->total_orbs0;
    const size_t total_orbs1 = cache->total_orbs1;
    const size_t vpot_len = layout.points;
    const size_t vpot_count = (size_t)spin_count * vpot_len;
    const double grid_vol = layout.volume;
    int *pair_NO0 = cache->pair_NO0;
    int *pair_NO1 = cache->pair_NO1;
    int *pair_NOLG = cache->pair_NOLG;
    int *nolg_MN = cache->nolg_MN;
    int *nolg_Nc = cache->nolg_Nc;
    size_t *pair_h_offset = cache->pair_h_offset;
    size_t *pair_nolg_offset = cache->pair_nolg_offset;
    size_t *pair_orbs0_offset = cache->pair_orbs0_offset;
    size_t *pair_orbs1_offset = cache->pair_orbs1_offset;
    Type_Orbs_Grid *orbs0buf = cache->orbs0buf;
    Type_Orbs_Grid *orbs1buf = cache->orbs1buf;
    double *hbuf = work->hbuf;
    double *vpotgrid = work->vpotgrid;
    double start = 0.0, finish = 0.0;

    if (pair_count == 0) return 1;
    if (SetH_ProfileEnabled()) dtime(&start);

    SetHGpuMapping maps[] = {
        {hbuf, sizeof(*hbuf) * total_h, 0},
        {pair_NO0, sizeof(*pair_NO0) * pair_count, 0},
        {pair_NO1, sizeof(*pair_NO1) * pair_count, 0},
        {pair_NOLG, sizeof(*pair_NOLG) * pair_count, 0},
        {nolg_MN, sizeof(*nolg_MN) * total_nolg, 0},
        {nolg_Nc, sizeof(*nolg_Nc) * total_nolg, 0},
        {pair_h_offset, sizeof(*pair_h_offset) * pair_count, 0},
        {pair_nolg_offset, sizeof(*pair_nolg_offset) * pair_count, 0},
        {pair_orbs0_offset, sizeof(*pair_orbs0_offset) * pair_count, 0},
        {pair_orbs1_offset, sizeof(*pair_orbs1_offset) * pair_count, 0},
        {orbs0buf, sizeof(*orbs0buf) * total_orbs0, 0},
        {orbs1buf, sizeof(*orbs1buf) * total_orbs1, 0},
        {vpotgrid, sizeof(*vpotgrid) * vpot_count, 0}
    };
    double t0=cost ? MPI_Wtime() : 0.0;
    if (!SetH_MapBatch(maps, 13, 1)) return 0;
    if (cost) {
        cost->mode=precision_mode;
        for (int i=0;i<13;i++) if (maps[i].created) cost->input+=maps[i].bytes;
        cost->h2d+=MPI_Wtime()-t0;
        t0=MPI_Wtime();
    }

#pragma acc data copy(hbuf[0:total_h])                                                                                      \
    copyin(pair_NO0[0:pair_count], pair_NO1[0:pair_count], pair_NOLG[0:pair_count],                                       \
           nolg_MN[0:total_nolg], nolg_Nc[0:total_nolg],                                                                   \
           pair_h_offset[0:pair_count], pair_nolg_offset[0:pair_count],                                                    \
           pair_orbs0_offset[0:pair_count], pair_orbs1_offset[0:pair_count],                                               \
           orbs0buf[0:total_orbs0], orbs1buf[0:total_orbs1], vpotgrid[0:vpot_count])
    {
        int cuda_status = 1;

        if (work->cuda_kernel_supported && Set_Hamiltonian_MatrixElements_CudaKernel_Enabled()) {
#pragma acc host_data use_device(hbuf, pair_NO0, pair_NO1, pair_NOLG, nolg_MN, nolg_Nc, pair_h_offset,                    \
                                 pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, orbs0buf, orbs1buf, vpotgrid)
            cuda_status = Set_Hamiltonian_Cuda_MatrixElements(
                pair_count, spin_count, vpot_len, grid_vol, work->max_no, work->max_output_count,
                pair_NO0, pair_NO1, pair_NOLG, nolg_MN, nolg_Nc, pair_h_offset, pair_nolg_offset,
                pair_orbs0_offset, pair_orbs1_offset, orbs0buf, orbs1buf, vpotgrid, hbuf, precision_mode);
            if (!cuda_status) {
                if (!replay) OpenMX_GridNote(&hamiltonian_state->grid_study,OPENMX_SCF_GRID_H,precision_mode);
                if (cost) ++cost->succeeded;
            }
            if (cuda_status < 0) {
                char message[160];
                snprintf(message, sizeof(message), "CUDA matrix-elements kernel failed with unrecoverable status %d", cuda_status);
                Set_Hamiltonian_abort("Set_Hamiltonian_Run_OpenACC_MatrixElements", message, work->myid);
            }
            if (cuda_status == 2) {
                /* Transient failure (typically device memory pressure).  The
                   kernel may have partially updated the device H blocks, so
                   restore them from the untouched host copy before redoing
                   this batch with the OpenACC kernel below. */

                if (hamiltonian_state->retry_reports < 3 && 2 <= layout.verbosity) {
                    hamiltonian_state->retry_reports++;
                    fprintf(stderr,
                            "<Set_Hamiltonian> rank %d: CUDA matrix-elements kernel failed transiently; redoing this batch with the OpenACC kernel.\n",
                            work->myid);
                    fflush(stderr);
                }
                acc_update_device(hbuf, sizeof(double) * total_h);
            }
        }

        if (cuda_status != 0) {
            if (!SetH_Fallback_Distributed(pair_count, spin_count, total_h, total_nolg, total_orbs0, total_orbs1, vpot_len, vpot_count, grid_vol, pair_NO0, pair_NO1, pair_NOLG, nolg_MN, nolg_Nc, pair_h_offset, pair_nolg_offset, pair_orbs0_offset, pair_orbs1_offset, orbs0buf, orbs1buf, vpotgrid, hbuf)) {
#pragma acc parallel loop gang present(hbuf[0:total_h], pair_NO0[0:pair_count], pair_NO1[0:pair_count],                    \
                                           nolg_MN[0:total_nolg], nolg_Nc[0:total_nolg],                                   \
                                           pair_NOLG[0:pair_count], pair_h_offset[0:pair_count],                            \
                                           pair_nolg_offset[0:pair_count], pair_orbs0_offset[0:pair_count],                 \
                                           pair_orbs1_offset[0:pair_count], orbs0buf[0:total_orbs0],                        \
                                           orbs1buf[0:total_orbs1], vpotgrid[0:vpot_count])
            for (int pair = 0; pair < pair_count; pair++) {
                int NO0 = pair_NO0[pair];
                int NO1 = pair_NO1[pair];
                int NOLG = pair_NOLG[pair];
                size_t mat_size = (size_t)NO0 * (size_t)NO1;
                size_t h_off = pair_h_offset[pair];
                size_t nolg_off = pair_nolg_offset[pair];
                size_t orbs0_off = pair_orbs0_offset[pair];
                size_t orbs1_off = pair_orbs1_offset[pair];

#pragma acc loop vector
                for (size_t e = 0; e < (size_t)spin_count * mat_size; e++) {
                    int spin = (int)(e / mat_size);
                    size_t ij = e - (size_t)spin * mat_size;
                    int i = (int)(ij / (size_t)NO1);
                    int j = (int)(ij - (size_t)i * (size_t)NO1);
                    size_t hidx = h_off + e;
                    double sum = hbuf[hidx];

#pragma acc loop seq
                    for (int Nog = 0; Nog < NOLG; Nog++) {
                        sum += (grid_vol * vpotgrid[(size_t)spin * vpot_len +
                                                    (size_t)nolg_MN[nolg_off + (size_t)Nog]]) *
                               orbs0buf[orbs0_off + (size_t)nolg_Nc[nolg_off + (size_t)Nog] * (size_t)NO0 + (size_t)i] *
                               orbs1buf[orbs1_off + (size_t)Nog * (size_t)NO1 + (size_t)j];
                    }
                    hbuf[hidx] = sum;
                }
            }
            }
        }
    }

    if (cost) {
        acc_wait_all();
        cost->kernel+=MPI_Wtime()-t0;
        t0=MPI_Wtime();
    }
    if (cudaMemcpy(hbuf, acc_deviceptr(hbuf), sizeof(*hbuf) * total_h,
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        Set_Hamiltonian_abort("Run_OpenACC_MatrixElements", "CUDA download failed", work->myid);
    if (cost) {
        cost->d2h+=MPI_Wtime()-t0;
        cost->output+=sizeof(*hbuf)*total_h;
    }
    SetH_UnmapBatch(maps, 13);

    if (SetH_ProfileEnabled()) {
        dtime(&finish);
        work->device_seconds += finish - start;
    }
    return 1;
}

static void Set_Hamiltonian_Finish_OpenACC_MatrixElements(SetHamiltonianMatrixElementsWork *work, const OpenMXElectronicViews *electronic)
{
  double *****CntH=electronic->CntH;
  double *****H=electronic->H;

    SetHamiltonianMatrixElementsCache *cache = work->cache;
    const int spin_count = cache->spin_count;
    const int pair_count = cache->pair_count;
    const int profile = SetH_ProfileEnabled() && !work->quiet_profile;
    double start = 0.0, finish = 0.0;

    if (profile) dtime(&start);
    for (int pair = 0; pair < pair_count; pair++) {
        int NO0 = cache->pair_NO0[pair];
        int NO1 = cache->pair_NO1[pair];
        size_t mat_size = (size_t)NO0 * (size_t)NO1;
        size_t h_off = cache->pair_h_offset[pair];
        int Mc_AN = cache->pair_Mc_AN[pair];
        int h_AN = cache->pair_h_AN[pair];

        for (int spin = 0; spin < spin_count; spin++) {
            for (int i = 0; i < NO0; i++) {
                for (int j = 0; j < NO1; j++) {
                    size_t idx = h_off + (size_t)spin * mat_size + (size_t)i * (size_t)NO1 + (size_t)j;
                    if (work->cnt_kind == 0) H[spin][Mc_AN][h_AN][i][j] = work->hbuf[idx];
                    else CntH[spin][Mc_AN][h_AN][i][j] = work->hbuf[idx];
                }
            }
        }
    }

    free(work->vpotgrid);
    free(work->hbuf);
    work->vpotgrid = NULL;
    work->hbuf = NULL;

    if (profile) {
        dtime(&finish);
        fprintf(stderr, "SETHMEPROF id=%d cache_pack=%.3f device=%.3f unpack=%.3f\n",
                work->myid, work->pack_seconds, work->device_seconds, finish - start);
        fflush(stderr);
    }
}
