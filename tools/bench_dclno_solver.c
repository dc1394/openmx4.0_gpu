/* Synthetic DC-LNO crossover benchmark. Compile the same private solver
   functions and configuration as the application, including their state. */
#include "Divide_Conquer_LNO.c"

static void *bench_alloc(size_t count, size_t size, const char *label)
{
    void *p = malloc(DCLNO_CheckedArrayBytes(count, size, label));
    if (!p) DCLNO_AbortWithMessage(label);
    return p;
}

static double random_pair(int i, int j, int rank, uint64_t salt)
{
    uint64_t x = ((uint64_t)(i + 1) << 32) ^ (uint64_t)(j + 1);
    x ^= ((uint64_t)(rank + 1) * UINT64_C(0x9e3779b97f4a7c15)) ^ salt;
    x ^= x >> 30; x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27; x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return (double)(x >> 11) * 0x1.0p-53 - 0.5;
}

static void matrices(int n, int rank, double *S, double *H)
{
    /* Strict diagonal dominance gives SPD without an untimed O(n^3) setup. */
    memset(S, 0, sizeof(double) * (size_t)n * n);
    const double scale = 1.0 / sqrt((double)n);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < j; i++) {
            double s = 0.2 * scale * random_pair(i, j, rank, 17);
            S[(size_t)j*n+i] = S[(size_t)i*n+j] = s;
            S[(size_t)i*n+i] += fabs(s);
            S[(size_t)j*n+j] += fabs(s);
            H[(size_t)j*n+i] = H[(size_t)i*n+j] =
                2.0 * scale * random_pair(i, j, rank, 101);
        }
        H[(size_t)j*n+j] = -2.0 + 4.0 * (j + 0.5) / n;
    }
    for (int j = 0; j < n; j++) S[(size_t)j*n+j] += 1.0 + (double)j/n;
}

static double validate(int n, int k, const double *S, const double *H,
                       const double *w, double **C, const double *packed)
{
    const int selected[3] = {0, k/2, k-1};
    double hnorm = 0.0, snorm = 0.0, error = 0.0;
    double *sv = bench_alloc((size_t)3*n, sizeof(double), "validation S*v");
    for (size_t i = 0; i < (size_t)n*n; i++) {
        hnorm += H[i]*H[i]; snorm += S[i]*S[i];
    }
    hnorm = sqrt(hnorm); snorm = sqrt(snorm);
    for (int q = 0; q < 3; q++) {
        int col = selected[q];
        const double *v = packed ? packed + (size_t)col*n : C[col+1]+1;
        double residual = 0.0, vnorm = 0.0;
        for (int i = 0; i < n; i++) {
            double hv = 0.0, sum = 0.0;
            for (int j = 0; j < n; j++) {
                hv += H[(size_t)j*n+i]*v[j];
                sum += S[(size_t)j*n+i]*v[j];
            }
            sv[(size_t)q*n+i] = sum;
            double r = hv - w[col+1]*sum;
            residual += r*r; vnorm += v[i]*v[i];
        }
        double scale = (hnorm + fabs(w[col+1])*snorm)*sqrt(vnorm);
        /* The valid scalar fixture H=[0] has both scale and residual zero.
           A nonzero residual with zero scale must still fail validation. */
        double rel = scale > 0.0 ? sqrt(residual) / scale
                                : (residual == 0.0 ? 0.0 : INFINITY);
        if (!isfinite(rel)) DCLNO_AbortWithMessage("Non-finite eigenpair residual.");
        if (rel > error) error = rel;
        for (int p = 0; p <= q; p++) {
            const double *u = packed ? packed + (size_t)selected[p]*n : C[selected[p]+1]+1;
            double product = 0.0;
            for (int i = 0; i < n; i++) product += u[i]*sv[(size_t)q*n+i];
            double defect = fabs(product - (selected[p] == col ? 1.0 : 0.0));
            if (!isfinite(defect)) DCLNO_AbortWithMessage("Non-finite eigenvector normalization.");
            if (defect > error) error = defect;
        }
    }
    free(sv);
    return error;
}

static int positive(const char *text)
{
    char *end;
    long value = strtol(text, &end, 10);
    if (!*text || *end || value < 1 || value > 8192)
        DCLNO_AbortWithMessage("Expected an integer in 1..8192.");
    return (int)value;
}

int main(int argc, char **argv)
{
    int rank, ranks, n_only = 0, pair_only = -1, warmup = 2, repeats = 3;
    const int dimensions[] = {400, 600, 800, 1024, 1536, 2100};
    MPI_Init(&argc, &argv);
    mpi_comm_level1 = MPI_COMM_WORLD;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "--help")) {
            if (!rank) puts("Synthetic DC-LNO CPU/GPU benchmark: [--n N] [--pairs full|half] [--warmup N] [--repeats N]\n"
                            "Default dimensions 400,600,800,1024,1536,2100; full and half eigenpairs; 2 warmups, 3 measured solves.\n"
                            "Launch with the OpenMX benchmark's MPI binding, one BLAS thread, and MPS settings.\n"
                            "CPU reference, selected residuals/orthogonality, and production GPU memory gate are checked.\n"
                            "Use an external timeout; no production calculation or threshold is changed.");
            MPI_Finalize(); return 0;
        }
        if (a + 1 >= argc) DCLNO_AbortWithMessage("Missing option value.");
        if (!strcmp(argv[a], "--n")) n_only = positive(argv[++a]);
        else if (!strcmp(argv[a], "--warmup")) warmup = positive(argv[++a]);
        else if (!strcmp(argv[a], "--repeats")) repeats = positive(argv[++a]);
        else if (!strcmp(argv[a], "--pairs")) {
            a++;
            if (!strcmp(argv[a], "full")) pair_only = 0;
            else if (!strcmp(argv[a], "half")) pair_only = 1;
            else DCLNO_AbortWithMessage("--pairs requires full or half.");
        } else DCLNO_AbortWithMessage("Unknown benchmark option.");
    }

    char error_message[256];
    OpenMXCoreContext *core = openmx_core_create_host(error_message, sizeof(error_message));
    if (!core) DCLNO_AbortWithMessage(error_message);
    MYID_MPI_COMM_WORLD = rank;
    NUMPROCS_MPI_COMM_WORLD = ranks;
    scf_eigen_lib_flag_input = GPUSOLVER;
    DCLNOState *state = Divide_Conquer_LNO_Bind_Resources(core);
    DCLNO_GPUProxy_Init(state);
    int devices = state->ngpu;
    if (!rank) {
        puts("# SYNTHETIC matrices; production CPU/GPU solve functions; not a production threshold calibration");
        printf("# ranks=%d visible_devices=%d warmup=%d repeats=%d\n", ranks, devices, warmup, repeats);
#if OPENMX_GPU_HIP
        const char *names[] = {"OMP_NUM_THREADS", "BLIS_NUM_THREADS", "HIP_VISIBLE_DEVICES",
                               "OPENMX_MAGMA_OZAKI2", "OPENMX_GEMMUL8_DISABLE_D"};
#else
        const char *names[] = {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_MPS_PIPE_DIRECTORY",
                              "OPENMX_CUSOLVER_ALGORITHM", "OPENMX_GEMMUL8_DISABLE_D"};
#endif
        for (int i = 0; i < 5; i++) printf("# %s=%s\n", names[i], getenv(names[i]) ? getenv(names[i]) : "(unset)");
        puts("backend,n,requested,ranks,mean_rank_s,mean_slowest_rank_s,min_rank_s,max_rank_s,max_validation_error");
        fflush(stdout);
    }

    int failed = 0;
    for (int d = 0; d < (n_only ? 1 : 6); d++) {
        int n = n_only ? n_only : dimensions[d];
        size_t count = (size_t)n*n, bytes = count*sizeof(double);
        double *S0 = bench_alloc(count, sizeof(double), "original S");
        double *H0 = bench_alloc(count, sizeof(double), "original H");
        double *S = bench_alloc(count, sizeof(double), "S");
        double *H = bench_alloc(count, sizeof(double), "H");
        double *tmp = bench_alloc(count, sizeof(double), "CPU temporary");
        double *eig = bench_alloc(count, sizeof(double), "CPU eigenvectors");
        double *work = bench_alloc(1u+6u*n+2u*count, sizeof(double), "CPU eig workspace");
        INTEGER *iwork = bench_alloc(3u+5u*n, sizeof(INTEGER), "CPU integer workspace");
        double *w = bench_alloc(n+1u, sizeof(double), "eigenvalues");
        double *ref = bench_alloc(n+1u, sizeof(double), "reference eigenvalues");
        double **C = bench_alloc(n+1u, sizeof(double*), "CPU vector pointers");
        double *vectors = bench_alloc((size_t)(n+1)*(n+1), sizeof(double), "CPU vector values");
        for (int i = 0; i <= n; i++) C[i] = vectors + (size_t)i*(n+1);
        matrices(n, rank, S0, H0);
        for (int partial = 0; partial < 2; partial++) {
            if (pair_only >= 0 && pair_only != partial) continue;
            int k = partial && n > 1 ? n/2 : n;
            for (int gpu = 0; gpu < 2; gpu++) {
                if (gpu) {
                    MPI_Barrier(MPI_COMM_WORLD);
                    int fits = DCLNO_GpuGroupMemoryFits(state, n, 0), all_fit;
                    MPI_Allreduce(&fits, &all_fit, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                    if (!all_fit) {
                        if (!rank) printf("# SKIP GPU n=%d requested=%d: production memory budget\n", n, k);
                        continue;
                    }
                }
                double sum = 0.0, slow_sum = 0.0, smallest = 1e300, largest = 0.0;
                for (int rep = -warmup; rep < repeats; rep++) {
                    memcpy(S, S0, bytes); memcpy(H, H0, bytes);
                    MPI_Barrier(MPI_COMM_WORLD);
                    double begin = MPI_Wtime();
                    if (gpu) {
                        int info = DCLNO_Solve_Col_GpuSolver(state, n, k, S, H, w);
                        if (info != 0)
                            DCLNO_AbortWithMessage("GPU solve did not converge; CPU retries are excluded from GPU timings.");
                    }
                    else DCLNO_Solve_Col_Local(state, n, k, S, H, C, w, tmp, eig, work, iwork);
                    double seconds = MPI_Wtime() - begin, slow;
                    MPI_Allreduce(&seconds, &slow, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                    if (rep >= 0) {
                        sum += seconds; slow_sum += slow;
                        if (seconds < smallest) smallest = seconds;
                        if (seconds > largest) largest = seconds;
                    }
                }
                double error = validate(n, k, S0, H0, w, C, gpu ? H : NULL);
                if (!gpu) memcpy(ref+1, w+1, sizeof(double)*k);
                else for (int i = 1; i <= k; i++) {
                    double e = fabs(w[i]-ref[i]) / fmax(1.0, fabs(ref[i]));
                    if (!isfinite(e)) DCLNO_AbortWithMessage("Non-finite eigenvalue comparison.");
                    if (e > error) error = e;
                }
                double total, minimum, maximum, max_error;
                MPI_Allreduce(&sum, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&smallest, &minimum, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
                MPI_Allreduce(&largest, &maximum, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                MPI_Allreduce(&error, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                if (!rank) {
                    printf("%s,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.3e\n", gpu ? "GPU" : "CPU", n, k, ranks,
                           total/(ranks*repeats), slow_sum/repeats, minimum, maximum, max_error);
                    fflush(stdout);
                }
                if (max_error > 1e-9) failed = 1;
                if (gpu) {
                    openmx_gemmul8ReleaseWorkspaces();
                    DCLNO_GpuSolver_Destroy(state);
                }
            }
        }
        free(S0); free(H0); free(S); free(H); free(tmp); free(eig); free(work);
        free(iwork); free(w); free(ref); free(C); free(vectors);
    }
    openmx_core_destroy(core);
    MPI_Finalize();
    return failed;
}
