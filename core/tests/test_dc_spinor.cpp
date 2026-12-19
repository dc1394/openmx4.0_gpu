#include "openmx_core_dc_spinor.h"
#include "openmx_core_solver_workspace.h"
#include "allocation_faults.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
void check(bool ok, const char* name)
{
    if (!ok) {
        std::fprintf(stderr,"noncollinear DC: %s\n",name);
        std::exit(1);
    }
}

void accumulate(dcomplex& sum, dcomplex z, double x)
{
    sum.r += z.r*x;
    sum.i += z.i*x;
}

void multiply(int transpose, int m, int n, int k, const dcomplex* a, int lda,
              const double* b, int ldb, dcomplex* c, int ldc)
{
    check(lda >= m && ldb >= (transpose ? n : k) && ldc >= m, "leading dimension");
    for (int j=0; j<n; ++j) {
        for (int i=0; i<m; ++i) {
            dcomplex value{};
            for (int l=0; l<k; ++l)
                accumulate(value,a[l*lda+i],b[transpose ? l*ldb+j : j*ldb+l]);
            c[j*ldc+i] = value;
        }
    }
}

bool close(dcomplex a, dcomplex b)
{
    return std::abs(a.r-b.r) < 1.e-11 && std::abs(a.i-b.i) < 1.e-11;
}

void solve(int n, int first)
{
    const int active = n-first+1, states = 2*active, ld = 2*n+3;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> t((n+2)*(n+2),nan);
    std::vector<dcomplex> h(ld*ld,{nan,nan}), c(h);
    for (int i=1; i<=n; ++i)
        for (int j=first; j<=n; ++j)
            t[i*(n+2)+j] = std::sin(2*i+3*j)/n;
    for (int i=1; i<=2*n; ++i)
        for (int j=1; j<=2*n; ++j)
            h[i*ld+j] = {std::cos(i+j),std::sin(i-j)};
    const auto original = h;
    const OpenMXDCSpinor p{n,first,t.data(),t.size(),h.data(),h.size(),c.data(),c.size()};
    check(openmx_dc_spinor_project(&p,multiply) == states,"projected rank");
    for (int row=0; row<states; ++row) {
        for (int col=0; col<states; ++col) {
            dcomplex sum{};
            for (int i=1; i<=n; ++i)
                for (int j=1; j<=n; ++j)
                    accumulate(sum,original[(i+(row%2)*n)*ld+j+(col%2)*n],
                               t[i*(n+2)+first+row/2]*t[j*(n+2)+first+col/2]);
            check(close(h[(row+1)*ld+col+1],sum),"T^T H T, including off-diagonal spin blocks");
        }
    }
    // Deliberately nonsymmetric columns detect a transpose or conjugation.
    std::fill(h.begin(),h.end(),dcomplex{nan,nan});
    for (int i=1; i<=states; ++i)
        for (int j=1; j<=states; ++j)
            h[i*ld+j] = {std::sin(i+4*j),std::cos(i-2*j)};
    std::fill(c.begin(),c.end(),dcomplex{nan,nan});
    check(openmx_dc_spinor_expand(&p,multiply) == states,"expanded rank");
    for (int i=0; i<2*n; ++i) {
        for (int j=1; j<=states; ++j) {
            dcomplex sum{};
            for (int k=0; k<active; ++k)
                accumulate(sum,h[(2*k+1+i/n)*ld+j],t[(i%n+1)*(n+2)+first+k]);
            check(close(c[(i+1)*ld+j],sum),"expanded eigenvectors");
        }
        check(std::isnan(c[(i+1)*ld+states+1].r),"discarded columns written");
    }
}

enum class Result { ok, query, short_work, nan_work, fail, unsorted, nan_value, nan_vector, wrong_norm };

dcomplex column(int i, int j, int n)
{
    return i == (j+1)%n ? dcomplex{0.6,0.8} : dcomplex{};
}

template<Result result>
void zheevd(char* job, char* triangle, int* size, dcomplex* a, int* ld, double* w,
            dcomplex* work, int* lw, double* real, int* lr, int* integers, int* li, int* info)
{
    const int n = *size;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check(*job=='V' && *triangle=='L' && n>=2 && n<=70 && *ld>=n+3,"LAPACK parameters");
    const int z = n*n+2*n+(n==2 ? 256 : 0), r = 1+5*n+2*n*n, k = 3+5*n;
    *info = 0;
    if (*lw == -1) {
        check(*lr==-1 && *li==-1,"partial query");
        work->r = result == Result::nan_work ? nan : z;
        *real = result == Result::short_work ? r-1 : r;
        *integers = k;
        if (result == Result::query) *info = -3;
        return;
    }
    check(*lw==std::max(z,n*n+64*(n+1)) && *lr==r && *li==k,"LAPACK work sizes");
    work[*lw-1] = {1,0};
    real[*lr-1] = 2;
    integers[*li-1] = 3;
    for (int j=0; j<n; ++j) {
        w[j] = j-1.5;
        for (int i=0; i<n; ++i) {
            auto& entry = a[j*(*ld)+i];
            check(close(entry,{double(i+j),double(i-j)}),"LAPACK input orientation");
            entry = column(i,j,n);
        }
    }
    // Simulate failures after both the input and the values were overwritten.
    if (result == Result::fail) *info = 7;
    if (result == Result::unsorted) w[n-1] = -2;
    if (result == Result::nan_value) w[n-1] = nan;
    if (result == Result::nan_vector) a[(n-1)*(*ld)].i = nan;
    if (result == Result::wrong_norm) a[(n-1)*(*ld)].r = 0.0;
}

int spectrum(OpenMXSolverInvocation* owner, void*, double* output)
{
    char error[128];
    auto test = [&](int worker, int n, int first, OpenMXDCZheevd* solver, bool success,
                    long budget=-1) {
        const int d = 2*(n-first+1), ld = 2*n+3;
        std::vector<double> t((n+2)*(n+2)), w(d+2,99);
        std::vector<dcomplex> h(ld*ld,{12,23}), c(h);
        for (int i=0; i<d; ++i)
            for (int j=0; j<d; ++j)
                h[(i+1)*ld+j+1] = {double(i+j),double(i-j)};
        const auto original = h;
        const OpenMXDCSpinor p{n,first,t.data(),t.size(),h.data(),h.size(),c.data(),c.size()};
        openmx::test::fail_allocation_after(budget);
        const int ok = openmx_dc_spinor_diagonalize(owner,worker,&p,w.data(),w.size(),solver,error,sizeof(error));
        openmx::test::fail_allocation_after(-1);
        check(ok==int(success) && (*error==0)==success,"diagonalization status");
        for (int i=0; i<ld; ++i)
            for (int j=0; j<ld; ++j) {
                const bool written = success && i>0 && i<=d && j>0 && j<=d;
                check(close(h[i*ld+j],written ? column(i-1,j-1,d) : original[i*ld+j]),
                      "partial eigenvectors or wrong orientation");
            }
        for (int i=0; i<d+2; ++i)
            check(w[i]==(success && i>0 && i<=d ? i-2.5 : 99),"partial eigenvalues");
    };
    const auto good = zheevd<Result::ok>;
    test(0,3,1,good,true);
    test(0,3,1,good,true,0); // No allocation after warmup.
    test(1,3,1,good,false,0); // Another worker needs its own storage.
    test(1,3,1,good,true);
    test(0,35,2,good,false,2); // Failure while growing the buffers.
    test(0,35,2,good,true);
    test(0,5,5,good,true,0);
    for (OpenMXDCZheevd* bad : {zheevd<Result::query>,zheevd<Result::short_work>,
            zheevd<Result::nan_work>,zheevd<Result::fail>,zheevd<Result::unsorted>,
            zheevd<Result::nan_value>,zheevd<Result::nan_vector>,zheevd<Result::wrong_norm>}) {
        test(0,5,2,bad,false);
        test(0,5,2,good,true);
    }
    test(0,1,1,nullptr,false);
    test(2,1,1,good,false);

    double s[9]{}, w[3]{};
    dcomplex h[25]{}, c[25]{};
    OpenMXDCSpinor p{1,1,s,9,h,25,c,25};
    check(!openmx_dc_spinor_diagonalize(nullptr,0,&p,w,3,good,error,sizeof(error)),"null scope");
    check(!openmx_dc_spinor_diagonalize(owner,0,&p,w,2,good,error,sizeof(error)),"short values");
    p.n = 16384; // The minimum real workspace exceeds the LP64 integer range.
    p.transform_count = p.h_count = p.c_count = std::numeric_limits<size_t>::max();
    check(!openmx_dc_spinor_diagonalize(owner,0,&p,w,p.h_count,good,error,sizeof(error)),
          "oversized LAPACK workspace");
    *output = 1;
    return 1;
}

void invalid()
{
    double s[9]{};
    dcomplex h[25]{}, c[25]{};
    const OpenMXDCSpinor p{1,1,s,9,h,25,c,25};
    check(!openmx_dc_spinor_project(nullptr,multiply) && !openmx_dc_spinor_expand(&p,nullptr),"null argument");
    for (int i=0; i<9; ++i) {
        auto bad = p;
        switch(i) {
            case 0: bad.n = INT_MAX; break;
            case 1: bad.first = 0; break;
            case 2: bad.first = 2; break;
            case 3: bad.h = c; break;
            case 4: bad.c = nullptr; break;
            case 5: --bad.c_count; break;
            case 6: --bad.transform_count; break;
            case 7: --bad.h_count; break;
            case 8: bad.transform = nullptr; break;
        }
        check(!openmx_dc_spinor_project(&bad,multiply) && !openmx_dc_spinor_expand(&bad,multiply),
              "invalid layout accepted");
    }
}
} // namespace

int main()
{
    invalid();
    double result{};
    char error[128];
    check(openmx_core_solver_run(2,spectrum,nullptr,&result,error,sizeof(error))==1 && result==1,error);
    for (int n : {1,2,5,17,35}) {
        solve(n,1);
        if (n>1) solve(n,2);
        if (n>2) solve(n,n);
    }
}
