/* Compare the HIP Krylov projected solves with the host BLAS/LAPACK sequence. */
#include "Krylov.c"
#include <time.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); exit(2); } } while (0)

/* the CPU sequence of Krylov_Col (ws == NULL) or its per-call GPU path */
static void per_call(KrylovState *state, Krylov_GPU_Workspace *ws, int n, int m3, int msize2, double ***Ku, double ****EC,
                     double *H_DC, double *KU, double *C, double *ko)
{
    for (int i = 0; i < n; i++) for (int j = 0; j < m3; j++) KU[j*n+i] = Ku[0][1][j*msize2+i+1];
    Krylov_Dgemm(state, ws, HIPBLAS_OP_N, HIPBLAS_OP_N, n, m3, n, H_DC, n, KU, n, C, n);
    Krylov_Dgemm(state, ws, HIPBLAS_OP_T, HIPBLAS_OP_N, m3, m3, n, KU, n, C, n, H_DC, m3);
    for (int i = 0; i < (int)Ku[0][1][0]; i++) H_DC[i*m3+i] = 1.0e+3;
    for (int i = m3-1; 0 <= i; i--) for (int j = 0; j < m3; j++)
        H_DC[(i+1)*(m3+1)+(j+1)] = H_DC[i*m3+j] + EC[0][1][i+1][j+1];
    Krylov_Eigen2(state, ws, H_DC, m3+1, ko, m3, m3);
    Krylov_Dgemm(state, ws, HIPBLAS_OP_T, HIPBLAS_OP_T, m3, n, m3, H_DC, m3, KU, n, C, m3);
}

int main(int argc, char **argv)
{
    double worst = 0.0;
    int shapes[16][2], nshapes = 0, reps = 3;
    Krylov_GPU_Workspace *ws;

    for (int a = 1; a < argc; a++) {
        if (strncmp(argv[a], "--reps=", 7) == 0) { reps = atoi(argv[a] + 7); continue; }
        CHECK(nshapes < 16 && sscanf(argv[a], "%dx%d", &shapes[nshapes][0], &shapes[nshapes][1]) == 2);
        nshapes++;
    }
    if (nshapes == 0) {
        const int def[4][2] = {{500, 300}, {700, 420}, {900, 540}, {1100, 660}};
        memcpy(shapes, def, sizeof(def));
        nshapes = 4;
    }
    if (reps < 1) reps = 1;

    MPI_Init(&argc, &argv);
    mpi_comm_level1 = MPI_COMM_WORLD;
    MPI_Comm_rank(MPI_COMM_WORLD, &MYID_MPI_COMM_WORLD);
    MPI_Comm_size(MPI_COMM_WORLD, &NUMPROCS_MPI_COMM_WORLD);
    CHECK(NUMPROCS_MPI_COMM_WORLD == 1);
    scf_eigen_lib_flag = scf_eigen_lib_flag_input = GPUSOLVER;
    char error[256];
    OpenMXCoreContext *core = openmx_core_create_host(error, sizeof(error));
    if (!core) { fprintf(stderr, "%s\n", error); MPI_Abort(MPI_COMM_WORLD, 2); }
    KrylovState *state = Krylov_Bind_Resources(core);
    Krylov_GPU_InitOnce(state);
    Krylov_GPU_PreparePool(state, 1);
    ws = Krylov_GPU_GetWorkspace(state, 0);
    CHECK(ws != NULL && ws->active);
    for (int s = 0; s < nshapes; s++) {
        const int n = shapes[s][0], m3 = shapes[s][1], msize2 = n + 3, csize = n + 40;
        CHECK(n > 0 && n <= 32768 && m3 > 0 && m3 <= n);
        int Msize[2] = {1, n}, Msize2[2] = {1, msize2}, Msize3[2] = {1, m3};
        double *u = malloc(sizeof(double)*((size_t)msize2*m3 + 1)), *Ua[2], **Us[1], ***Ku;
        double **ecr = malloc(sizeof(double*)*(m3+1)), **Ea[2], ***Es[1], ****EC;
        double *H = malloc(sizeof(double)*(size_t)n*n), *H_DC = malloc(sizeof(double)*(size_t)csize*csize);
        double *KU = malloc(sizeof(double)*(size_t)(msize2+2)*m3);
        double *Cref = malloc(sizeof(double)*(size_t)csize*csize), *C = malloc(sizeof(double)*(size_t)csize*csize);
        double *koref = malloc(sizeof(double)*csize), *ko = malloc(sizeof(double)*csize);
        CHECK(n > 0 && m3 > 0 && m3 <= n && u && ecr && H && H_DC && KU && Cref && C && koref && ko);
        for (int j = 0; j < n; j++) for (int i = 0; i <= j; i++) {
            double v = (i == j) ? -1.0 + 2.0*i/n : 0.2*sin(1.0 + i + 2.3*j)*exp(-0.01*(j - i));
            H[(size_t)j*n+i] = v; H[(size_t)i*n+j] = v;
        }
        u[0] = 2.0;   /* ZeroNum */
        for (int j = 0; j < m3; j++) for (int i = 0; i < msize2; i++)
            u[j*msize2+i+1] = cos(0.3 + 1.7*i + 0.9*j*j)*exp(-0.002*abs(i - j)) + (i == j ? 1.0 : 0.0);
        for (int i = 0; i <= m3; i++) {
            ecr[i] = malloc(sizeof(double)*(m3+1));
            CHECK(ecr[i]);
        }
        for (int i = 0; i <= m3; i++) for (int j = 0; j <= i; j++)
            ecr[i][j] = ecr[j][i] = 0.02*cos(0.5*i + 1.1*j) + (i == j ? 0.01*i : 0.0);
        Ua[1] = u; Us[0] = Ua; Ku = Us; Ea[1] = ecr; Es[0] = Ea; EC = Es;
        memcpy(H_DC, H, sizeof(double)*(size_t)n*n);
        per_call(state, NULL, n, m3, msize2, Ku, EC, H_DC, KU, Cref, koref);
        /* The previous shape ends with hipBLAS, which disables GEMMul8 size queries. */
        openmx_gemmul8SetEnabled(1);
        printf("n=%5d m3=%4d GEMMul8 workspace (H*u1, u1^T*C, back transformation): %.1f / %.1f / %.1f MiB\n",
               n, m3, openmx_gemmul8DWorkspaceSize(n, m3, n)/1048576.0,
               openmx_gemmul8DWorkspaceSize(m3, m3, n)/1048576.0,
               openmx_gemmul8DWorkspaceSize(m3, n, m3)/1048576.0);
        for (int g8 = 1; g8 >= 0; g8--)
        for (int fused = 1; fused >= 0; fused--)
        for (int lapack = 0; lapack < 2; lapack++) {
            double t0, t1, best = 1e30, err = 0.0;
            openmx_gemmul8SetEnabled(g8);
            state->gpu_gemmul8 = g8;
            state->gpu_fused = fused;
            state->gpu_eigen_min = lapack ? m3 + 1 : 1;
            state->gpu_dgemm_min_flops = 0.0;
            Krylov_GPU_Preflight(state, 1, Msize, Msize3);
            CHECK(state->gpu_fits);
            for (int rep = 0; rep < reps; rep++) {
                memcpy(H_DC, H, sizeof(double)*(size_t)n*n);
                dtime(&t0);
                if (fused)
                    CHECK(Krylov_ProjectedSolve_GPU(state, ws, 0, 1, Msize, Msize2, Msize3, Ku, EC, H_DC, KU, C, ko));
                else
                    per_call(state, ws, n, m3, msize2, Ku, EC, H_DC, KU, C, ko);
                dtime(&t1);
                if (t1 - t0 < best) best = t1 - t0;
            }
            CHECK(state->gpu_fits);
            for (int k = 0; k < m3; k++) {
                double dot = 0.0, e = fabs(ko[k+1] - koref[k+1]);
                if (!(e <= err)) err = e;
                for (int j = 0; j < n; j++) dot += C[k + (size_t)j*m3]*Cref[k + (size_t)j*m3];
                for (int j = 0; j < n; j++) {
                    e = fabs(C[k + (size_t)j*m3] - (dot < 0 ? -1.0 : 1.0)*Cref[k + (size_t)j*m3]);
                    if (!(e <= err)) err = e;
                }
            }
            printf("n=%5d m3=%4d %-8s %-8s eig=%-6s max err %.2e  best time %.4f s (need %.1f MiB)\n", n, m3,
                   g8 ? "gemmul8" : "hipblas", fused ? "fused" : "per-call", lapack ? "lapack" : "magma",
                   err, best, state->gpu_need_total/1048576.0);
            fflush(stdout);
            if (!(err < 1e-8)) worst = 1.0;
        }
        for (int i = 0; i <= m3; i++) free(ecr[i]);
        free(u); free(ecr); free(H); free(H_DC); free(KU); free(Cref); free(C); free(koref); free(ko);
    }
    openmx_core_destroy(core);
    openmx_gemmul8ReleaseWorkspaces();
    MPI_Finalize();
    printf("%s\n", worst == 0.0 ? "PASS: every GPU route matches the CPU sequence"
                                : "FAIL: a GPU route differs from the CPU sequence");
    return worst == 0.0 ? 0 : 1;
}
