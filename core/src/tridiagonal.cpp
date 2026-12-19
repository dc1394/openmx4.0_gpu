#include "tridiagonal.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace openmx::core::eigen {
OverwriteTensor<double,2> tridiagonal(const OpenMXTridiagonalOps& ops, int n, int wanted,
    bool vectors, double tolerance, double* d, double* e, double* w)
{
    if (!d || !e || !w || n<1 || n>INT_MAX/18 || wanted<1 || wanted>n ||
        !std::isfinite(tolerance) || tolerance<0)
        throw std::invalid_argument("invalid tridiagonal eigenproblem");

    // QR and divide-and-conquer compute the complete spectrum. Only the
    // requested columns pass through the subsequent back-transformation.
    const bool full = ops.method==OPENMX_DSTEDC || ops.method==OPENMX_DSTEQR;
    const std::int64_t dc_work = 1 + 4LL*n + std::int64_t(n)*n;
    if (vectors && ops.method==OPENMX_DSTEDC && dc_work>INT_MAX)
        throw std::length_error("DSTEDC workspace exceeds LP64");

    const std::size_t size = n;
    int ld = vectors ? n : 1;
    const std::size_t columns = vectors ? (full ? n : wanted) : 1;
    OverwriteTensor<double,2> z({columns,static_cast<std::size_t>(ld)});
    int info=0, first=1, last=wanted, found=0;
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
    if (full) std::copy_n(d,wanted,w);
    else if (found!=wanted) throw std::runtime_error("incomplete tridiagonal spectrum");
    return z;
}
} // namespace openmx::core::eigen
