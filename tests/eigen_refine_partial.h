/* Numerical control for run_eigen_refine_faults.py. Form Y^H Xc and Xr^H Xc
   explicitly, independently of the adjoint reuse in the production kernel. */
#ifndef OPENMX_TEST_EIGEN_REFINE_PARTIAL_H
#define OPENMX_TEST_EIGEN_REFINE_PARTIAL_H

static double fixed_occupation(double energy, int index, void *context)
{
    (void)energy;
    return ((const double *)context)[index - 1];
}

static void reference_block(double *g, const double *s, int rows, int cols, int first,
                            int width, const double *lam, const double *f, double delta)
{
    for (int col = 0; col < cols; ++col) {
        int j = first + col;
        for (int i = 0; i < rows; ++i) {
            double gap = lam[j] - lam[i];
            for (int d = 0; d < width; ++d) {
                int at = width * (i + col * rows) + d;
                double r = (d == 0 && i == j) - g[at];
                g[at] = fabs(gap) <= delta || fabs(f[i] - f[j]) < 1.e-12
                    ? r / 2 : (s[at] + lam[j] * r) / gap;
            }
        }
    }
}

static void partial(int cplx, int m, int warm, int rotate)
{
    enum { n = 7, capacity = 2 * n * n, steps = 2 };
    const int w = 1 + cplx, q = n - m, count = w * m * n;
    double a[capacity] = {0}, x[capacity] = {0}, expected[capacity], saved[capacity];
    double b1[capacity], b2[capacity], b3[capacity + 2];
    double g[capacity], s[capacity], y[capacity], gc[capacity], sc[capacity];
    double f[n] = {1, 1.e-12, 0, 0.5e-12}, lam[n], ref[n], occ[n], out[n];
    EigenRefineDevice dev = {.host_malloc = hmalloc, .resources = resources};
    EigenRefineState st = {0};
    EigenRefineReport rep = {0};
    EigenRefineProblem pb = {cplx,n,m,steps,0,warm,0,a,x,NULL,out,0,fixed_occupation,f};

    /* Slightly nonorthogonal input. At m=3 a close but empty pair
       straddles the cutoff and should not force an FP64 solve. */
    for (int j = 0; j < n; ++j) {
        ref[j] = lam[j] = m == 3 && j == 3 ? 3.0000001 : j + 1;
        a[w * (j * n + j)] = lam[j];
        for (int i = 0; i < n; ++i) {
            int at = w * (j * n + i);
            x[at] = (i == j) + (2 * i - j + 1) * 1.e-6;
            if (cplx) x[at + 1] = (3 * j + i - 2) * 2.e-6;
        }
    }
    memcpy(saved, a, sizeof(a));
    memcpy(expected, x, sizeof(x));
    st.anorm = n;
    st.delta_cold = 0.002;
    st.lam = lam;
    st.occ = occ;
    st.b1 = b1;
    st.b2 = b2;
    st.b3 = rotate ? b3 + 1 : NULL;
    st.products_ready = warm;
    for (int i = 1; i <= count; ++i) b3[i] = NAN;
    b3[0] = b3[count + 1] = -42;
    fault_call = native_after = rr_fault = 0;
    const int count_products = openmx_env_long_at(OPENMX_ENV_EIGEN_REFINE_PRODUCTS,7)==5 ? 5 : 7;
    if (warm) {
        /* Seven products retain Y. Poison it for the five-product test. */
        refine_gemm(&dev,cplx,CUBLAS_OP_N,CUBLAS_OP_N,n,m,n,a,n,x,n,0,y,n);
        refine_gemm(&dev,cplx,CUBLAS_OP_C,CUBLAS_OP_N,n,m,n,x,n,y,n,0,b2,n);
        if (rotate && count_products==7) memcpy(st.b3,y,count*sizeof(double));
        refine_gemm(&dev,cplx,CUBLAS_OP_C,CUBLAS_OP_N,n,m,n,x,n,x,n,0,b1,n);
    }
    gemm_calls = 0;
    CHECK(openmx_eigen_refine_finish(&st, &dev, &pb, f, &rep));
    CHECK(gemm_calls == (rotate ? count_products : 4) * steps - (warm ? 3 : 0));
    CHECK(rep.columns == m && rep.delta > 1.e-6 && rep.delta < 0.01);
    CHECK(!st.b1 && !st.b2 && !st.b3 && !st.products_ready && st.basis_valid);
    CHECK(b3[0] == -42 && b3[count + 1] == -42);

    for (int it = 0; it < steps; ++it) {
        refine_gemm(&dev,cplx,CUBLAS_OP_N,CUBLAS_OP_N,n,m,n,saved,n,expected,n,0,y,n);
        refine_gemm(&dev,cplx,CUBLAS_OP_C,CUBLAS_OP_N,n,m,n,expected,n,y,n,0,s,n);
        refine_gemm(&dev,cplx,CUBLAS_OP_C,CUBLAS_OP_N,n,m,n,expected,n,expected,n,0,g,n);
        for (int j = 0; j < m; ++j) {
            int jj = w * j * (n + 1);
            ref[j] = s[jj] / g[jj];
        }
        reference_block(g, s, n, m, 0, w, ref, f, rep.delta);
        if (rotate) {
            double *xc = expected + count;
            refine_gemm(&dev,cplx,CUBLAS_OP_C,CUBLAS_OP_N,m,q,n,y,n,xc,n,0,sc,m);
            refine_gemm(&dev,cplx,CUBLAS_OP_C,CUBLAS_OP_N,m,q,n,expected,n,xc,n,0,gc,m);
            reference_block(gc, sc, m, q, m, w, ref, f, rep.delta);
            refine_gemm(&dev,cplx,CUBLAS_OP_N,CUBLAS_OP_N,n,q,m,expected,n,gc,m,1,xc,n);
        }
        memcpy(y, expected, count * sizeof(double));
        refine_gemm(&dev,cplx,CUBLAS_OP_N,CUBLAS_OP_N,n,m,n,expected,n,g,n,1,y,n);
        memcpy(expected, y, count * sizeof(double));
    }
    for (int i = 0; i < n * n * w; ++i) CHECK(fabs(x[i] - expected[i]) < 1.e-14);
    for (int i = 0; i < m; ++i) CHECK(fabs(out[i] - ref[i]) < 1.e-14);
    CHECK(!memcmp(x, a, count * sizeof(double)));
    checks++;
}

/* Splitting a partially occupied pair must discard the warm basis, without
   overwriting the Hamiltonian or the caller's eigenvalue buffer. */
static void split_occupied(int cplx, int transient)
{
    const int w = 1 + cplx;
    double a[8] = {0}, saved[8], x[8] = {0}, b1[4], b2[4], b3[4];
    double lam[2] = {1, 1.0000001}, f[2] = {0.5, 0.5}, occ[2], out = -42;
    EigenRefineDevice dev = {.host_malloc = hmalloc, .resources = resources};
    EigenRefineState st = {.b1=b1, .b2=b2, .b3=b3, .lam=lam, .occ=occ,
                           .basis_valid=1, .anorm=lam[1], .delta_cold=1.e-5};
    EigenRefineProblem pb = {cplx,2,1,2,transient,1,0,a,x,NULL,&out,0,fixed_occupation,f};
    EigenRefineReport rep = {0};
    a[0] = lam[0];
    a[3*w] = lam[1];
    x[0] = x[3*w] = 0.8;
    x[w] = 0.6;
    x[2*w] = -0.6;
    memcpy(saved, a, sizeof(a));
    gemm_calls = fault_call = native_after = rr_fault = 0;
    CHECK(!openmx_eigen_refine_finish(&st, &dev, &pb, f, &rep));
    CHECK(!st.basis_valid && !st.b1 && !st.b2 && !st.b3);
    CHECK(rep.persistent == !transient);
    CHECK(!memcmp(saved, a, sizeof(a)) && out == -42);
    checks++;
}
#endif
