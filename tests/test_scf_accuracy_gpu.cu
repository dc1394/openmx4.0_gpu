// Direct CUDA / HIP check of the production reduction against an independent
// long-double host sum. Build instructions are in docs/ADAPTIVE_SCF.md.
#include "openmx_gpu_runtime.h"
#include "openmx_scf_accuracy_gpu.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
void check(OpenMXGpuError status)
{
    if (status != OPENMX_GPU_SUCCESS)
        throw std::runtime_error(OpenMXGpuGetErrorString(status));
}

struct Stream {
    OpenMXGpuStream value{};
    Stream() { check(OpenMXGpuStreamCreateWithFlags(&value, OPENMX_GPU_STREAM_NONBLOCKING)); }
    ~Stream() { (void)OpenMXGpuStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Release {
    void operator()(double *p) const noexcept { (void)OpenMXGpuFree(p); }
};

auto buffer(size_t size, const double *host = nullptr)
{
    double *p = nullptr;
    check(OpenMXGpuMalloc(&p, size * sizeof(double)));
    std::unique_ptr<double, Release> result(p);
    if (host) check(OpenMXGpuMemcpy(p, host, size * sizeof(double), OPENMX_GPU_COPY_HOST_TO_DEVICE));
    return result;
}

void compare(int n, int m, int width, bool two_pass, OpenMXGpuStream queue)
{
    using Real = long double;
    using Complex = std::complex<Real>;
    constexpr double beta = 80, mu = -0.031;
    std::vector<double> lam(n), levels(m), gram(width*n*m), projected(width*n*m);
    std::vector<Real> e(n), f(n);
    for (int i=0; i<n; ++i) {
        // Include exact degeneracies and a partially occupied close pair.
        lam[i] = mu + (i<m ? (i%11-5) : 34)/beta;
        if (i==1) lam[i] = lam[0] + 1.e-9;
        if (i<m) levels[i] = lam[i] + 3.e-6;
        e[i] = two_pass && i<m ? levels[i] : lam[i];
        f[i] = 1/(1+std::exp(beta*(e[i]-mu)));
    }

    std::array<Real,OPENMX_OA_MOMENTS> expected{};
    for (int j=0; j<m; ++j) {
        for (int i=0; i<n; ++i) {
            const int k = width*(i+n*j);
            gram[k] = (i==j) + (1+(i+j)%7)*2.e-7;
            projected[k] = (i==j ? lam[j] : 0.) + ((i+j)%13-6)*1.e-7;
            if (width==2) {
                gram[k+1] = ((i-j)%5)*1.e-7;
                projected[k+1] = ((i-j)%9)*3.e-7;
            }
            const Complex g(gram[k],width==2 ? gram[k+1] : 0.);
            const Complex b(projected[k],width==2 ? projected[k+1] : 0.);
            const Real gap = e[i]-e[j];
            const Real l = gap==0 ? -beta*f[i]*(1-f[i]) : (f[i]-f[j])/gap;
            const Complex err = b - (e[i]+e[j])*g/Real(2);
            const Complex p = l*err - (f[i]+f[j])*(g-Real(i==j))/Real(2);
            expected[OPENMX_OA_P2] += (i<m ? 1 : 2)*std::norm(p);
            if (i==j) {
                expected[OPENMX_OA_PL] += p.real()*l;
                expected[OPENMX_OA_L2] += l*l;
                expected[OPENMX_OA_LE] += l*err.real();
                expected[OPENMX_OA_L] += l;
                expected[OPENMX_OA_TRACE] += p.real();
            }
        }
    }
    for (int i=m; i<n; ++i) expected[OPENMX_OA_TAIL] += f[i];

    OpenMXScfTrial t{};
    t.beta = beta;
    t.mu = mu;
    if (two_pass) t.density_levels = levels.data();
    auto g = buffer(gram.size(),gram.data()), b = buffer(projected.size(),projected.data());
    auto d = buffer(n,lam.data()), scratch = buffer(m), pass = buffer(m);
    double observed[OPENMX_OA_MOMENTS];
    if (openmx_gpu_scf_moments(g.get(),b.get(),d.get(),width,n,m,scratch.get(),pass.get(),
                               &t,observed,queue) != 0)
        throw std::runtime_error("device reduction failed");
    for (int i=0; i<OPENMX_OA_MOMENTS; ++i) {
        const Real atol = i==OPENMX_OA_TAIL ? 1.e-23L : 2.e-13L;
        if (!(std::abs(observed[i]-expected[i]) <= atol+2.e-10L*std::abs(expected[i]))) {
            std::fprintf(stderr,"n=%d m=%d width=%d two_pass=%d moment=%d got %.16e expected %.16Le\n",
                         n,m,width,int(two_pass),i,observed[i],expected[i]);
            throw std::runtime_error("density error moment differs");
        }
    }
}
}

int main()
{
    try {
        Stream stream;
        for (int width : {1,2}) {
            for (bool two_pass : {false,true}) {
                compare(7,7,width,two_pass,nullptr);
                compare(37,20,width,two_pass,stream.value);
                compare(126,71,width,two_pass,stream.value);
                compare(971,907,width,two_pass,stream.value);
            }
        }
        std::puts("16 GPU projections agree with the host oracle");
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n", e.what());
        return 1;
    }
}
