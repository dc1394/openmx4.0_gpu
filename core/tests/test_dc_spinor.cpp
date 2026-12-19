#include "openmx_core_dc_spinor.h"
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
    for (int n : {1,2,5,17,35}) {
        solve(n,1);
        if (n>1) solve(n,2);
        if (n>2) solve(n,n);
    }
}
