/* Private to Set_Hamiltonian.c. Included after the shared declarations. */

int Set_Hamiltonian_Hip_OTF_Density(int pair_count, int max_nolg, int spin_count, int max_no, const int *d_no0,
                                    const int *d_no1,
                                    const int *d_nolg, const size_t *d_dmoff, const size_t *d_noff,
                                    const size_t *d_o0off, const size_t *d_o1off, const size_t *d_denoff,
                                    const int *d_nc, const double *d_dm, const float *d_o0, const float *d_o1,
                                    size_t den_stride, double *d_den);

/* The density of Set_Density_Grid on the fly: Tmp_Den_Grid[s][Mc_AN][Nc]
   += sum over the atom's pairs and their overlap points of
   CDM[s][Mc_AN][h_AN] phi0 phi1, with the orbitals evaluated on the device
   batch by batch as for the matrix elements.  Returns 1 when this rank's
   density was computed (Tmp_Den_Grid holds it), 0 when the caller's CPU
   loop is to compute it (Tmp_Den_Grid untouched).  Rank-local.
   OPENMX_DENSITY_GRID_ONTHEFLY=0 turns it off. */
/* rank-local: whether this rank can take the on-the-fly density (the
   caller agrees on it across the ranks before the single-owner service) */
int Set_Density_Grid_OTF_Possible(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, int Cnt_kind)
{


    /* without contraction (Cnt_switch 0) the contracted orbitals are the
       primitive ones, so Cnt_kind 1 (the call before the forces) is the
       same density */
    if (!openmx_env_flag_at(OPENMX_ENV_DENSITY_GRID_ONTHEFLY, 1) || (Cnt_kind != 0 && Cnt_kind != 1) ||
        Cnt_switch != 0 || !Set_Hamiltonian_OTF_Enabled() || !Set_Hamiltonian_MatrixElements_OpenMP_Enabled() ||
        !Set_Hamiltonian_OTF_Rank_Selected()) return 0;
    /* a rank without atoms has nothing to compute and must not hold the
       others back (the caller takes the minimum over the ranks) */
    if (Matomnum <= 0) return 1;
    return Set_Orbitals_Grid_OTF_Prepare(hamiltonian_state->orbital_state, atomic) && Set_Hamiltonian_OTF_Ensure(hamiltonian_state, atomic);
}

/* Plan before the density dispatch, as in the NVIDIA implementation.  This
   port batches whole atoms and already allows one atom to exceed the default
   workspace bound.  Use the very same cached arena size and allocation
   reserve as Run, rather than the NVIDIA pair-workspace accounting.  This
   check is rank-local; the locked allocation in Run remains authoritative
   when peer ranks allocate after this snapshot. */
int Set_Density_Grid_OTF_Prepare(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, int Cnt_kind, size_t *need_bytes, size_t *available_bytes)
{
    SetHamOTFState *state = &hamiltonian_state->otf;
    SetHOTFPlan *pl;
    size_t free_bytes = 0, total_bytes = 0;
    const size_t reserve = (size_t)256 * 1024 * 1024;

    *need_bytes = *available_bytes = 0;
    if (!Set_Density_Grid_OTF_Possible(hamiltonian_state, atomic, Cnt_kind)) return 0;
    if (Matomnum <= 0) return 1;
    pl = SetH_OTF_GetPlan(hamiltonian_state, 1, SpinP_switch + 1);
    if (pl == NULL) return 0;
    *need_bytes = SetH_OTF_ArenaBytes(state, pl);
    if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) return 0;
    *available_bytes = reserve < free_bytes ? free_bytes - reserve : 0;
    if (*need_bytes > *available_bytes && state->central_orbitals) {
        SetH_OTF_DropCentral(state);
        *need_bytes = pl->arena_bytes;
        if (OpenMX_GpuMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) return 0;
        *available_bytes = reserve < free_bytes ? free_bytes - reserve : 0;
    }
    return *need_bytes <= *available_bytes;
}

int Set_Density_Grid_OTF_Run(OpenMXHamiltonianGpuState *hamiltonian_state, const OpenMXAtomicViews *atomic, int Cnt_kind, double *****CDM, double ***Tmp_Den_Grid)
{
    const int spin_count = SpinP_switch + 1;
    SetHamOTFState *st = &hamiltonian_state->otf;

    SetHOTFPlan *pl = NULL;
    int batch_count = 0, Mc_AN, b = 0, written = 0, myid, ok = 0;
    size_t free_bytes = 0, arena_bytes = 0;
    unsigned char *arena = NULL;

    const int stdout_timing = (openmx_env_flag_at(OPENMX_ENV_SETHAM_TIMING, 0));
    const int timing = stdout_timing || SetH_ProfileEnabled();
    double t_plan = 0.0, t_alloc = 0.0, t_pack = 0.0, t_eval = 0.0, t_kernel = 0.0, t_unpack = 0.0;
    double t_mark = 0.0, t_now = 0.0, t_start = 0.0;
#define SDG_OTF_TIME(acc) do { if (timing) { hipDeviceSynchronize(); dtime(&t_now); (acc) += t_now - t_mark; t_mark = t_now; } } while (0)

    MPI_Comm_rank(mpi_comm_level1, &myid);
    if (Matomnum <= 0) return 1;   /* nothing to add on this rank */
    if (!openmx_env_flag_at(OPENMX_ENV_DENSITY_GRID_ONTHEFLY, 1) || (Cnt_kind != 0 && Cnt_kind != 1) ||
        Cnt_switch != 0 || !Set_Hamiltonian_OTF_Enabled() || !Set_Hamiltonian_MatrixElements_OpenMP_Enabled() ||
        !Set_Hamiltonian_OTF_Rank_Selected()) {

        if (!hamiltonian_state->density_noted && myid == Host_ID && openmx_env_flag_at(OPENMX_ENV_GPU_VERBOSE, 0)) {
            printf("<Set_Density_Grid> on-the-fly density not enabled here (Cnt_kind %d, Cnt_switch %d, selected %d)\n",
                   Cnt_kind, Cnt_switch, Set_Hamiltonian_OTF_Rank_Selected());
            fflush(stdout);
            hamiltonian_state->density_noted = 1;
        }
        return 0;
    }
    if (!Set_Orbitals_Grid_OTF_Prepare(hamiltonian_state->orbital_state, atomic) || !Set_Hamiltonian_OTF_Ensure(hamiltonian_state, atomic)) return 0;
    if (timing) { dtime(&t_mark); t_start = t_mark; }
    pl = SetH_OTF_GetPlan(hamiltonian_state, 1, spin_count);
    if (pl == NULL) return 0;
    batch_count = pl->batch_count;

    /* the DM blocks of every pair, as the H blocks of the matrix elements */
    SetH_OTF_PackBlocks(pl, CDM);
    SDG_OTF_TIME(t_plan);

    arena = SetH_OTF_AllocateArena(hamiltonian_state, pl, 0, &arena_bytes, &free_bytes);
    if (arena == NULL) {


        if (!hamiltonian_state->density_warned && 3 <= level_stdout) {
            printf("<Set_Density_Grid> rank %d: no room for the on-the-fly density (%.1f MiB free, %.1f MiB "
                   "needed with the reserve); CPU loop\n", myid, (double)free_bytes / 1048576.0,
                   (double)(arena_bytes + (size_t)256 * 1024 * 1024) / 1048576.0);
            fflush(stdout);
            hamiltonian_state->density_warned = 1;
        }
        goto done;
    }
    SDG_OTF_TIME(t_alloc);

    for (b = 0; b < batch_count; b++) {
        const SetHOTFBatch *bt = &pl->batch[b];

        if (!SetH_OTF_Upload(hamiltonian_state, pl, bt, arena) ||
            hipMemset(arena + bt->o_den, 0, (size_t)spin_count * bt->sph * sizeof(double)) != hipSuccess) goto done;
        SDG_OTF_TIME(t_pack);
        const float *central = SetH_OTF_CentralTile(hamiltonian_state, bt, arena);
        if (!central) goto done;
        if (OTF_Orbitals_Eval(hamiltonian_state->orbital_state, NULL, bt->np, bt->max_nolg, (const OTF_Atom *)(void *)(arena + bt->o_p_items),
                              (const int *)(void *)(arena + bt->o_p_npts),
                              (const size_t *)(void *)(arena + bt->o_p_ioff),
                              (const size_t *)(void *)(arena + bt->o_p_ooff),
                              (const size_t *)(void *)(arena + bt->o_p_soff),
                              (const int *)(void *)(arena + bt->o_nc), st->d_gla, st->d_cla,
                              (float *)(void *)(arena + bt->o_o1)) != 0) goto done;
        SDG_OTF_TIME(t_eval);
        if (Set_Hamiltonian_Hip_OTF_Density(bt->np, bt->max_nolg, spin_count, bt->max_no,
                                            (const int *)(void *)(arena + bt->o_no0),
                                            (const int *)(void *)(arena + bt->o_no1),
                                            (const int *)(void *)(arena + bt->o_p_npts),
                                            (const size_t *)(void *)(arena + bt->o_hoff),
                                            (const size_t *)(void *)(arena + bt->o_p_ioff),
                                            (const size_t *)(void *)(arena + bt->o_o0off),
                                            (const size_t *)(void *)(arena + bt->o_p_ooff),
                                            (const size_t *)(void *)(arena + bt->o_denoff),
                                            (const int *)(void *)(arena + bt->o_nc),
                                            (const double *)(void *)(arena + bt->o_dyn),
                                            central,
                                            (const float *)(void *)(arena + bt->o_o1), bt->sph,
                                            (double *)(void *)(arena + bt->o_den)) != 0) goto done;
        SDG_OTF_TIME(t_kernel);
        if (hipMemcpy(pl->bounce, arena + bt->o_den, sizeof(double) * (size_t)spin_count * bt->sph,
                      hipMemcpyDeviceToHost) != hipSuccess) goto done;
        /* Set_Density_Grid allocates Tmp_Den_Grid cleared and nothing else
           writes it before this path, so the batch's density goes in as it
           is (a failure clears what was written) */
        written = b + 1;
        for (int sp = 0; sp < spin_count; sp++) {
            for (Mc_AN = bt->a0; Mc_AN < bt->a1; Mc_AN++) {
                memcpy(Tmp_Den_Grid[sp][Mc_AN],
                       pl->bounce + (size_t)sp * bt->sph + (st->atom_sph[Mc_AN] - bt->sph_first),
                       sizeof(double) * (size_t)GridN_Atom[M2G[Mc_AN]]);
            }
        }
        SDG_OTF_TIME(t_unpack);
    }
    st->central_ready = st->central_orbitals != NULL;
    ok = 1;
    if (stdout_timing) {
        dtime(&t_now);
        printf("<Set_Density_Grid> on-the-fly rank %d: plan %.3f alloc %.3f pack %.3f eval %.3f kernel %.3f "
               "unpack %.3f total %.3f s (%d batches)\n", myid, t_plan, t_alloc, t_pack, t_eval, t_kernel, t_unpack,
               t_now - t_start, batch_count);
        fflush(stdout);
    }
    if (SetH_ProfileEnabled()) {
        dtime(&t_now);
        /* mode as the NVIDIA version prints it: 2 double-float, 0 FP64 */
        fprintf(stderr, "SETHOTFDENPROF id=%d batches=%d workspace_mib=%.1f mode=%d pack=%.3f eval=%.3f device=%.3f "
                        "total=%.3f\n", myid, batch_count, (double)arena_bytes / (1024.0 * 1024.0),
                OTF_Orbitals_DoubleFloat(hamiltonian_state->orbital_state) ? 2 : 0, t_plan + t_alloc + t_pack, t_eval, t_kernel + t_unpack,
                t_now - t_start);
    }
#undef SDG_OTF_TIME
    if (myid == Host_ID && 2 <= level_stdout) {


        const size_t drift = hamiltonian_state->density_workspace < arena_bytes ? arena_bytes - hamiltonian_state->density_workspace
                                                              : hamiltonian_state->density_workspace - arena_bytes;
        if (hamiltonian_state->density_batches != batch_count || hamiltonian_state->density_workspace / 16 < drift || (3 <= level_stdout && drift != 0)) {
            printf("<Set_Density_Grid> GPU on-the-fly orbital tiles: %d batch(es) of %.1f MiB on rank %d\n",
                   batch_count, (double)arena_bytes / (1024.0 * 1024.0), myid);
            fflush(stdout);
            hamiltonian_state->density_workspace = arena_bytes;
            hamiltonian_state->density_batches = batch_count;
        }
    }

done:
    if (!ok) {
        int bw;

        for (bw = 0; bw < written; bw++) {
            const SetHOTFBatch *bt = &pl->batch[bw];
            for (int sp = 0; sp < spin_count; sp++)
                for (Mc_AN = bt->a0; Mc_AN < bt->a1; Mc_AN++)
                    memset(Tmp_Den_Grid[sp][Mc_AN], 0, sizeof(double) * (size_t)GridN_Atom[M2G[Mc_AN]]);
        }
        if (arena != NULL && myid == Host_ID) {
            if (3 <= level_stdout) {
                fprintf(stderr, "Set_Density_Grid: rank %d: the on-the-fly density failed in batch %d of %d; CPU loop\n",
                        myid, b + 1, batch_count);
                fflush(stderr);
            }
        }
    }
    if (arena != NULL) hipFree(arena);
    if (st->central_orbitals && !st->central_ready) SetH_OTF_DropCentral(st);
    openmx_gpu_consume_oom();
    if (!SetH_OTF_PlanCacheEnabled()) SetH_OTF_FreePlan(hamiltonian_state, &hamiltonian_state->plans[1]);
    return ok;
}
