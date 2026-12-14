/* Check the HIP noncollinear DC-LNO solver against the LAPACK zhegv reference. */
#include "Divide_Conquer_LNO.c"
#include <time.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); exit(2); } } while (0)

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9*t.tv_nsec; }
static unsigned seed = 4242u;
static double probe_random(void) { seed = seed*1664525u + 1013904223u; return (double)(seed >> 8)/(double)(1u << 24) - 0.5; }

static void matrices(int nh, int kind, dcomplex *s, dcomplex *h)
{
    const int n = 2*nh;
    memset(s, 0, sizeof(dcomplex)*(size_t)nh*nh);
    memset(h, 0, sizeof(dcomplex)*(size_t)n*n);
    for (int j = 0; j < nh; j++)
        for (int i = j; i < nh; i++) {
            double v = (i == j) ? 1.2 + 0.3*probe_random() : 0.15*probe_random()*exp(-0.05*(i - j));
            s[(size_t)j*nh+i].r = v; s[(size_t)i*nh+j].r = v;
        }
    for (int b = 0; b < 2; b++)
        for (int j = 0; j < nh; j++)
            for (int i = j; i < nh; i++) {
                double v = (kind == 2 && b == 1) ? h[(size_t)j*n+i].r
                         : (i == j) ? -1.0 + 2.0*i/nh + 0.05*b : 0.2*probe_random()*exp(-0.03*(i - j));
                h[(size_t)(j + b*nh)*n + i + b*nh].r = v;
                h[(size_t)(i + b*nh)*n + j + b*nh].r = v;
            }
    if (kind == 0)
        for (int j = 0; j < nh; j++)
            for (int i = 0; i < nh; i++) {
                double re = 0.05*probe_random()*exp(-0.03*abs(i - j)), im = 0.05*probe_random()*exp(-0.03*abs(i - j));
                h[(size_t)(j + nh)*n + i].r = re; h[(size_t)(j + nh)*n + i].i = im;
                h[(size_t)i*n + j + nh].r = re;   h[(size_t)i*n + j + nh].i = -im;
            }
}

static void reference(int nh, const dcomplex *s, const dcomplex *h, double *w, dcomplex *x)
{
    int n = 2*nh, itype = 1, lwork = 64*n;
    dcomplex *b = calloc((size_t)n*n, sizeof(dcomplex)), *work = malloc(sizeof(dcomplex)*lwork);
    double *rwork = malloc(sizeof(double)*3*n);
    CHECK(b && work && rwork);
    int info;
    for (size_t i = 0; i < (size_t)n*n; i++) { x[i].r = h[i].r; x[i].i = -h[i].i; }
    for (int bk = 0; bk < 2; bk++)
        for (int j = 0; j < nh; j++)
            for (int i = 0; i < nh; i++) b[(size_t)(j + bk*nh)*n + i + bk*nh].r = s[(size_t)j*nh+i].r;
    zhegv_(&itype, "V", "L", &n, x, &n, b, &n, w, work, &lwork, rwork, &info);
    if (info != 0) { fprintf(stderr, "zhegv info %d\n", info); exit(1); }
    free(b); free(work); free(rwork);
}

static double projector_error(int n, int m, const dcomplex *xref, const dcomplex *hout)
{
    double worst = 0.0;
    for (int b = 0; b < n; b++)
        for (int a = 0; a < n; a++) {
            double r1 = 0, i1 = 0, r2 = 0, i2 = 0;
            for (int k = 0; k < m; k++) {
                dcomplex u = xref[(size_t)k*n + a], v = xref[(size_t)k*n + b];
                dcomplex p = hout[(size_t)a*n + k], q = hout[(size_t)b*n + k];
                r1 += u.r*v.r + u.i*v.i; i1 += u.r*v.i - u.i*v.r;
                r2 += p.r*q.r + p.i*q.i;     i2 += p.r*q.i - p.i*q.r;
            }
            double e = hypot(r1 - r2, i1 - i2);
            if (!(e <= worst)) worst = e;
        }
    return worst;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    mpi_comm_level1 = MPI_COMM_WORLD;
    MPI_Comm_rank(MPI_COMM_WORLD, &MYID_MPI_COMM_WORLD);
    MPI_Comm_size(MPI_COMM_WORLD, &NUMPROCS_MPI_COMM_WORLD);
    CHECK(NUMPROCS_MPI_COMM_WORLD == 1);
    scf_eigen_lib_flag = scf_eigen_lib_flag_input = GPUSOLVER;
    char error[256];
    OpenMXCoreContext *core = openmx_core_create_host(error, sizeof(error));
    if (!core) { fprintf(stderr, "%s\n", error); MPI_Abort(MPI_COMM_WORLD, 2); }
    DCLNOState *state = Divide_Conquer_LNO_Bind_Resources(core);
    const char *kname[3] = {"noncollinear", "real-blockdiag", "nonmagnetic"};
    int sizes[16], nsizes = 0, bad = 0;
    for (int i = 1; i < argc && nsizes < 16; i++) sizes[nsizes++] = atoi(argv[i]);
    if (nsizes == 0) { sizes[0] = 150; sizes[1] = 250; nsizes = 2; }
    for (int a = 0; a < nsizes; a++) {
        CHECK(sizes[a] >= 2 && sizes[a] <= 16384);
        const int nh = sizes[a], n = 2*nh;
        dcomplex *s = malloc(sizeof(dcomplex)*(size_t)nh*nh), *h = malloc(sizeof(dcomplex)*(size_t)n*n);
        dcomplex *hw = malloc(sizeof(dcomplex)*(size_t)n*n);
        dcomplex *x = malloc(sizeof(dcomplex)*(size_t)n*n);
        double *w = malloc(sizeof(double)*n), *ko = malloc(sizeof(double)*(n + 2));
        CHECK(s && h && hw && x && w && ko);
        for (int kind = 0; kind < 3; kind++) {
            seed = 1000u + 17u*(unsigned)kind + (unsigned)nh;
            matrices(nh, kind, s, h);
            reference(nh, s, h, w, x);
            for (int part = 0; part < 2; part++) {
                int n2 = part ? (int)(0.6*n) : n, status = 0;
                double tbest = 1e30, ew = 0.0, ep;
                if (n2 % 2) n2--;           /* whole degenerate pairs */
                for (int rep = 0; rep < 3; rep++) {
                    double t0;
                    memcpy(hw, h, sizeof(dcomplex)*(size_t)n*n);
                    for (int i = 0; i < n + 2; i++) ko[i] = NAN;
                    t0 = now();
                    status = DCLNO_Solve_NonCol_GpuSolver(state, n, nh, n2, 1, s, hw, ko);
                    if (now() - t0 < tbest) tbest = now() - t0;
                }
                for (int k = 0; k < n2; k++) {
                    double e = fabs(ko[k+1] - w[k]);
                    if (!(e <= ew)) ew = e;
                }
                ep = (status == 0) ? projector_error(n, n2, x, hw) : NAN;
                printf("NUM=%5d NUM2=%5d %-15s status=%d max|dlambda|=%.2e max|dP|=%.2e best time=%.4f s\n",
                       n, n2, kname[kind], status, ew, ep, tbest);
                fflush(stdout);
                if (!(status == 0 && ew < 1e-9 && ep < 1e-8)) bad++;
            }
        }
        DCLNO_GpuSolverZ_ReleaseDeviceMemory(state);
        openmx_gemmul8ReleaseWorkspaces();
        (void)openmx_hipsolver_release_workspace();
        free(s); free(h); free(hw); free(x); free(w); free(ko);
    }
    openmx_core_destroy(core);
    MPI_Finalize();
    printf("%s: %s\n", bad ? "FAIL" : "PASS",
           bad ? "the GPU solve differs from zhegv" : "the GPU solve matches zhegv in every case");
    return bad ? 1 : 0;
}
