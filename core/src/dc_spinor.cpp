#include "dc_spinor.hpp"
#include <openmx/core/tensor.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using openmx::core::element;
using Matrix = openmx::core::Tensor<dcomplex,2>::view_type;
using Transform = openmx::core::Tensor<double,2>::const_view_type;

// Each complex column is two real rows per entry. The expansion also
// skips every other spin row, so its BLAS leading dimension is 4*ld.
bool valid(const OpenMXDCSpinor* p)
{
    if (!p || !p->transform || !p->h || !p->c || p->h == p->c ||
        p->first < 1 || p->first > p->n || p->n > (INT_MAX/4-3)/2) return false;
    const std::size_t s = p->n+2, ld = 2*p->n+3;
    return s <= p->transform_count/s && ld <= p->h_count/ld && ld <= p->c_count/ld;
}

// H and C have no padding between complex components. Keep the order of
// the native solver's projected basis (up_1, down_1, up_2, down_2, ...).
// The intermediate after each multiply uses two contiguous spin blocks.
struct Spinor {
    int n, active, ld;
    Transform t;
    Matrix h, c;

    explicit Spinor(const OpenMXDCSpinor& p)
        : n(p.n), active(n-p.first+1), ld(2*n+3),
          t(p.transform,n+2,n+2), h(p.h,ld,ld), c(p.c,ld,ld) {}

    void project(OpenMXDCProduct product) const
    {
        const double* right = &element(t,1,n-active+1);
        // In column-major storage the rows of H are the columns of H^T.
        // Multiply from the right twice, with an ordinary transpose
        // between products. No complex conjugation occurs at either step.
        for (int spin=0; spin<2; ++spin)
            product(1,2*n,active,n, &element(h,1+spin*n,1),ld, right,n+2,
                    &element(c,1+spin*active,1),ld);
        constexpr int block = 32;
        for (int i=0; i<2*active; i+=block)
            for (int j=0; j<2*n; j+=block)
                for (int r=i; r<std::min(i+block,2*active); ++r)
                    for (int col=j; col<std::min(j+block,2*n); ++col)
                        element(h,1+col,1+r) = element(c,1+r,1+col);

        for (int spin=0; spin<2; ++spin)
            product(1,2*active,active,n, &element(h,1+spin*n,1),ld, right,n+2,
                    &element(c,1+spin*active,1),ld);
        // C now holds T^T H T in column-major order. Restore row-major
        // order and interleave both spin axes when handing it to LAPACK.
        for (int i=0; i<active; i+=block)
            for (int j=0; j<active; j+=block)
                for (int r=i; r<std::min(i+block,active); ++r)
                    for (int col=j; col<std::min(j+block,active); ++col)
                        for (int s=0; s<2; ++s)
                            for (int u=0; u<2; ++u)
                                element(h,1+2*r+s,1+2*col+u) =
                                    element(c,1+col+u*active,1+r+s*active);
    }

    void expand(OpenMXDCProduct product) const
    {
        for (int spin=0; spin<2; ++spin)
            product(0,2*active,n,active, &element(h,1+spin,1),2*ld,
                    &element(t,1,n-active+1),n+2, &element(c,1+spin*n,1),ld);
    }
};
} // namespace

extern "C" int openmx_dc_spinor_project(const OpenMXDCSpinor* p, OpenMXDCProduct product)
{
    if (!product || !valid(p)) return 0;
    const Spinor spinor(*p);
    spinor.project(product);
    return 2*spinor.active;
}

extern "C" int openmx_dc_spinor_expand(const OpenMXDCSpinor* p, OpenMXDCProduct product)
{
    if (!product || !valid(p)) return 0;
    const Spinor spinor(*p);
    spinor.expand(product);
    return 2*spinor.active;
}

namespace openmx::core::dc {
namespace {
int checked_query(double size, std::int64_t minimum)
{
    if (!std::isfinite(size) || size < minimum || size > INT_MAX)
        throw std::length_error("invalid ZHEEVD workspace query");
    return static_cast<int>(std::ceil(size));
}

void transpose(Matrix out, Matrix in, int n)
{
    constexpr int block = 32;
    for (int i=1; i<=n; i+=block)
        for (int j=1; j<=n; j+=block)
            for (int r=i; r<std::min(i+block,n+1); ++r)
                for (int c=j; c<std::min(j+block,n+1); ++c)
                    element(out,c,r) = element(in,r,c);
}
} // namespace

void diagonalize(std::unique_ptr<Workspace>& owner, const OpenMXDCSpinor& p,
                 double* values, std::size_t count, OpenMXDCZheevd* solve)
{
    if (!valid(&p) || !values || !solve)
        throw std::invalid_argument("invalid DC diagonalization input");
    const std::int64_t dim = 2*(p.n-p.first+1);
    if (count <= static_cast<std::size_t>(dim))
        throw std::invalid_argument("short DC eigenvalue array");
    // LAPACK also calculates the minimum work lengths internally in
    // Fortran INTEGER. Reject overflow before even doing the query.
    const auto complex_min = dim*dim+2*dim;
    const auto real_min = 1+5*dim+2*dim*dim;
    const auto int_min = 3+5*dim;
    if (real_min > INT_MAX)
        throw std::length_error("DC spectrum exceeds LP64 ZHEEVD workspace");

    const Spinor spinor(p);
    int n = static_cast<int>(dim), ld = spinor.ld;
    int lwork=-1, lrwork=-1, liwork=-1, info=0;
    dcomplex* a = &element(spinor.c,1,1);
    char vectors='V', lower='L';
    dcomplex z{};
    double r=0, unused=0;
    int i=0;
    solve(&vectors,&lower,&n,a,&ld,&unused,&z,&lwork,&r,&lrwork,&i,&liwork,&info);
    if (info) throw std::runtime_error("ZHEEVD query failed with INFO="+std::to_string(info));
    lwork = checked_query(z.r,complex_min);
    lrwork = checked_query(r,real_min);
    liwork = checked_query(i,int_min);
    // Some providers return only n*n + 2*n. After reserving the dense
    // matrix that leaves little room for a blocked back-transformation.
    // Retain larger vendor recommendations. The real_min check above
    // also bounds this length for all supported matrix sizes.
    const auto blocked = dim*dim+64*(dim+1);
    lwork = std::max(lwork,static_cast<int>(blocked));
    const auto real_count = static_cast<std::size_t>(lrwork)+n;
    if (!owner || owner->complex_work.size() < static_cast<std::size_t>(lwork) ||
        owner->real_work.size() < real_count ||
        owner->int_work.size() < static_cast<std::size_t>(liwork)) {
        owner.reset();
        owner = std::make_unique<Workspace>(lwork,real_count,liwork);
    }

    // Stage in the now disposable C, with its original leading dimension.
    // Only publish a complete spectrum. A retry must see the original H.
    transpose(spinor.c,spinor.h,n);
    double* w = owner->real_work.data()+lrwork;
    solve(&vectors,&lower,&n,a,&ld,w,owner->complex_work.data(),&lwork,
          owner->real_work.data(),&lrwork,owner->int_work.data(),&liwork,&info);
    if (info) throw std::runtime_error("ZHEEVD failed with INFO="+std::to_string(info));
    for (int col=0; col<n; ++col) {
        if (!std::isfinite(w[col]) || (col && w[col]<w[col-1]))
            throw std::runtime_error("invalid DC eigenvalues");
        double norm = 0;
        for (int row=0; row<n; ++row) {
            const auto q = element(spinor.c,col+1,row+1);
            norm += q.r*q.r + q.i*q.i;
        }
        // The columns of a Hermitian eigensystem must have unit norm.
        // Allow for the roundoff of the reduction over n complex entries.
        if (!std::isfinite(norm) || std::abs(norm-1) > 64*n*std::numeric_limits<double>::epsilon())
            throw std::runtime_error("invalid DC eigenvector");
    }
    transpose(spinor.h,spinor.c,n);
    std::copy_n(w,n,values+1);
}
} // namespace openmx::core::dc
