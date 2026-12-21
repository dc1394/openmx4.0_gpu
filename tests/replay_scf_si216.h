/* Included by check_eigen_refine on CUDA. Reproduce a Si216 partial
   correction, including projections even when the basis is warm.
   Only read local captures from capture_scf_si216. */
#include "openmx_env.h"
#include <string.h>

extern long long openmx_gemmul8NativeCalls(int cplx);

static double replay_occupation(double e, int index, void *ctx)
{
    (void)index;
    const double *params = ctx;
    return 1. / (1. + exp(fmin(60., fmax(-60., (e - params[0]) * params[1]))));
}

static void replay_si216(EigenRefineDevice *dev, const char *path, const char *label)
{
    const int n = 5616, m = 1987;
    const size_t count = 2u * n * n, bytes = count * sizeof(double);
    const size_t block = (2u * n * m * sizeof(double) + 511) / 512 * 512;
    long products = openmx_env_long_at(OPENMX_ENV_EIGEN_REFINE_PRODUCTS, 7);
    CHECK((products == 5 || products == 7) && strlen(label) == 2 &&
          label[0] == '0' + products && (label[1] == 'a' || label[1] == 'b'));
    CHECK(!openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_ALL, 0));
    CHECK(openmx_env_flag_at(OPENMX_ENV_EIGEN_REFINE_COMPLEMENT, 1));
    double head[10];
    FILE *in = fopen(path, "rb");
    CHECK(in && fread(head, sizeof(double), 10, in) == 10);
    for (int i = 0; i < 10; ++i) CHECK(isfinite(head[i]));
    CHECK(head[0] == n && head[1] == m && head[2] == 1 && (head[3] == 0 || head[3] == 1));
    CHECK(head[4] == 2 && head[5] > 0. && head[8] > 0. && head[9] == 0.);
    size_t length = 2 * (count + n);
    double *input = host_alloc(length, sizeof(double), "Si216 snapshot");
    CHECK(fread(input, sizeof(double), length, in) == length);
    CHECK(fgetc(in) == EOF && !ferror(in) && fclose(in) == 0);
    const double *lam = input + n, *a = lam + n, *x = a + count;
    EigenRefineProblem p = {.n=n, .maxn=m, .cplx=1, .iterations=2, .warm=(int)head[3],
        .occupation=replay_occupation, .occupation_ctx=head+7, .region=3*block, .defaulted=1};
    EigenRefineState s = {.cplx=1, .capacity=n};
    GPU(cudaMalloc(&p.a, bytes));
    GPU(cudaMalloc(&p.x, bytes));
    GPU(cudaMalloc((void **)&p.w, m*sizeof(double)));
    GPU(cudaMalloc(&p.fp32, p.region));
    GPU(cudaMalloc((void **)&s.lam, n*sizeof(double)));
    GPU(cudaMalloc((void **)&s.occ, n*sizeof(double)));
    for (int i = 0; i < 3; ++i) {
        EigenRefineReport r = {0};
        GPU(cudaMemcpy(p.a, a, bytes, cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(p.x, x, bytes, cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(s.lam, lam, n*sizeof(double), cudaMemcpyHostToDevice));
        GPU(cudaMemset(p.fp32, 0xff, p.region));
        s.anorm = head[5];
        s.delta_cold = head[6];
        s.products_ready = 0;
        GPU(cudaDeviceSynchronize());
        long long native = openmx_gemmul8NativeCalls(1);
        double before = MPI_Wtime();
        int ok = openmx_eigen_refine_finish(&s, dev, &p, input, &r);
        GPU(cudaDeviceSynchronize());
        double elapsed = MPI_Wtime() - before;
        CHECK(ok == 1 && s.basis_valid && r.columns == m && openmx_gemmul8NativeCalls(1) == native);
        printf("Si216 %s %s rep=%d warm=%d rr=%d largest=%d seconds=%.9g\n",
               path, label, i, p.warm, r.rr_clusters, r.rr_largest, elapsed);
    }
    /* Reuse the host input after the last repetition. Keep the full
       complement for comparison, as well as all the occupied columns. */
    GPU(cudaMemcpy(input, p.w, m*sizeof(double), cudaMemcpyDeviceToHost));
    GPU(cudaMemcpy(input+m, p.x, bytes, cudaMemcpyDeviceToHost));
    char dest[4096];
    int chars = snprintf(dest, sizeof(dest), "%s.%s", path, label);
    CHECK(chars > 0 && (size_t)chars < sizeof(dest));
    FILE *out = fopen(dest, "wbx");
    CHECK(out && fwrite(input, sizeof(double), count+m, out) == count+m && fclose(out) == 0);
    openmx_eigen_refine_state_release(&s);
    GPU(cudaFree(p.fp32));
    GPU(cudaFree(p.a));
    GPU(cudaFree(p.x));
    GPU(cudaFree(p.w));
    free(input);
}
