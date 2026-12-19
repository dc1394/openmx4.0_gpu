#include "openmx_core_dc_spinor.h"
#include <openmx/core/tensor.hpp>

#include <algorithm>
#include <climits>
#include <cstddef>

namespace {
using openmx::core::element;
using Matrix = openmx::core::Tensor<dcomplex,2>::view_type;
using Transform = openmx::core::Tensor<double,2>::const_view_type;

// Each complex column is two real rows per entry. The expansion also
// skips every other spin row, so its BLAS leading dimension is 4*ld.
bool valid(const OpenMXDCSpinor* p, OpenMXDCProduct product)
{
    if (!p || !product || !p->transform || !p->h || !p->c || p->h == p->c ||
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
    if (!valid(p,product)) return 0;
    const Spinor spinor(*p);
    spinor.project(product);
    return 2*spinor.active;
}

extern "C" int openmx_dc_spinor_expand(const OpenMXDCSpinor* p, OpenMXDCProduct product)
{
    if (!valid(p,product)) return 0;
    const Spinor spinor(*p);
    spinor.expand(product);
    return 2*spinor.active;
}
