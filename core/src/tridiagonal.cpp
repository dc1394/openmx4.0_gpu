#include "tridiagonal.hpp"
#include "eigensystem.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace openmx::core::eigen {
namespace {
bool full_spectrum(int method)
{
    return method==OPENMX_DSTEDC || method==OPENMX_DSTEQR;
}
}

OverwriteTensor<double,2> tridiagonal(const OpenMXTridiagonalOps& ops, int n, int wanted,
    bool vectors, double tolerance, double* d, double* e, double* w, int first)
{
    if (!d || !e || !w || n<1 || n>INT_MAX/18 || wanted<1 || wanted>n ||
        first<1 || first>n-wanted+1 || !std::isfinite(tolerance) || tolerance<0)
        throw std::invalid_argument("invalid tridiagonal eigenproblem");

    // QR and divide-and-conquer compute the complete spectrum. Only the
    // requested columns pass through the subsequent back-transformation.
    const bool full = full_spectrum(ops.method);
    const std::int64_t dc_work = 1 + 4LL*n + std::int64_t(n)*n;
    if (vectors && ops.method==OPENMX_DSTEDC && dc_work>INT_MAX)
        throw std::length_error("DSTEDC workspace exceeds LP64");

    const std::size_t size = n;
    int ld = vectors ? n : 1;
    const std::size_t columns = vectors ? (full ? n : wanted) : 1;
    OverwriteTensor<double,2> z({columns,static_cast<std::size_t>(ld)});
    int info=0, last=first+wanted-1, found=0;
    char job = vectors ? 'V' : 'N', comp = vectors ? 'I' : 'N', range='I';
    double vl=0, vu=0;
    switch (ops.method) {
    case OPENMX_DSTEGR: {
        if (!ops.gr) throw std::invalid_argument("missing DSTEGR");
        int lr=18*n, li=10*n;
        OverwriteTensor<double,1> real({18*size});
        OverwriteTensor<int,1> ints({12*size});
        ops.gr(&job,&range,&n,d,e,&vl,&vu,&first,&last,&tolerance,&found,w,z.data(),&ld,
               ints.data()+li,real.data(),&lr,ints.data(),&li,&info);
        break;
    }
    case OPENMX_DSTEDC: {
        if (!ops.dc) throw std::invalid_argument("missing DSTEDC");
        int lr=vectors ? static_cast<int>(dc_work) : 1, li=vectors ? 3+5*n : 1;
        OverwriteTensor<double,1> real({static_cast<std::size_t>(lr)});
        OverwriteTensor<int,1> ints({static_cast<std::size_t>(li)});
        ops.dc(&comp,&n,d,e,z.data(),&ld,real.data(),&lr,ints.data(),&li,&info);
        break;
    }
    case OPENMX_DSTEVX: {
        if (!ops.vx) throw std::invalid_argument("missing DSTEVX");
        OverwriteTensor<double,1> real({5*size});
        OverwriteTensor<int,1> ints({6*size});
        ops.vx(&job,&range,&n,d,e,&vl,&vu,&first,&last,&tolerance,&found,w,z.data(),&ld,
               real.data(),ints.data(),ints.data()+5*size,&info);
        break;
    }
    case OPENMX_DSTEQR: {
        if (!ops.qr) throw std::invalid_argument("missing DSTEQR");
        OverwriteTensor<double,1> real({vectors ? 2*size : 1});
        ops.qr(&comp,&n,d,e,z.data(),&ld,real.data(),&info);
        break;
    }
    default:
        throw std::invalid_argument("unknown tridiagonal solver");
    }
    if (info)
        throw std::runtime_error("tridiagonal solver failed with INFO="+std::to_string(info));
    if (full) std::copy_n(d+(first-1),wanted,w);
    else if (found!=wanted) throw std::runtime_error("incomplete tridiagonal spectrum");
    return z;
}

namespace {
void range(const OpenMXTridiagonalRange& p, const OpenMXTridiagonalOps& ops)
{
    if (p.n<1 || p.n>INT_MAX/18 || p.first<1 || p.last<p.first || p.last>p.n ||
        !p.diagonal || (p.n>1 && !p.off_diagonal) || !p.values || !p.store)
        throw std::invalid_argument("invalid tridiagonal range");

    // LAPACK may overwrite both input arrays and requires room for n
    // eigenvalues even when this rank owns a single state.
    const std::size_t n=p.n;
    const int count=p.last-p.first+1;
    OverwriteTensor<double,2> buffers({3,n});
    auto* d=buffers.data();
    auto* e=d+n;
    auto* w=e+n;
    std::copy_n(p.diagonal,n,d);
    if (n>1) std::copy_n(p.off_diagonal,n-1,e);
    e[n-1]=0;
    std::fill_n(w,count,std::numeric_limits<double>::quiet_NaN());
    auto z=tridiagonal(ops,p.n,count,true,p.tolerance,d,e,w,p.first);
    const auto* first=z.data()+(full_spectrum(ops.method) ? (p.first-1)*n : 0);
    if (!valid_spectrum(w,first,p.n,p.n,count))
        throw std::runtime_error("invalid tridiagonal eigenpairs");
    std::copy_n(w,count,p.values);
    p.store(p.context,p.first,count,first,p.n);
}
}
} // namespace openmx::core::eigen

extern "C" int openmx_core_tridiagonal_range(const OpenMXTridiagonalRange* p,
    const OpenMXTridiagonalOps* ops, char* error, size_t capacity)
{
    if (error && capacity) *error=0;
    try {
        if (!p || !ops) throw std::invalid_argument("missing tridiagonal solver arguments");
        openmx::core::eigen::range(*p,*ops);
        return 1;
    } catch (const std::exception& e) {
        if (error && capacity) std::snprintf(error,capacity,"%s",e.what());
    } catch (...) {
        if (error && capacity) std::snprintf(error,capacity,"tridiagonal solver failed");
    }
    return 0;
}
