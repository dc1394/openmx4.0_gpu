#include "openmx_core_hermitian.h"
#include "eigensystem.hpp"
#include "tridiagonal.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace openmx::core::eigen {
namespace {
using Matrix = OverwriteTensor<dcomplex,2>;
using Row = OverwriteTensor<dcomplex,1>::view_type;

int work_size(double query, int minimum)
{
    if (!std::isfinite(query) || query<1 || query>INT_MAX)
        throw std::length_error("invalid Hermitian workspace query");
    return std::max(minimum,static_cast<int>(std::ceil(query)));
}

// The caller can supply non-contiguous PAO rows. Resolve them once before
// entering any destructive solver, then transpose in cache-sized tiles.
class Rows {
    std::vector<Row> rows_;
    static constexpr int tile = 32;
public:
    explicit Rows(const OpenMXHermitianProblem& p)
    {
        rows_.reserve(p.n);
        for (int i=0; i<p.n; ++i) {
            auto* row = p.row(p.matrix,i);
            if (!row) throw std::invalid_argument("missing Hermitian matrix row");
            rows_.emplace_back(row,p.n);
        }
    }

    void pack(Matrix& a, int n) const
    {
        auto view = a.view();
        for (int j=0; j<n; j+=tile)
            for (int i=0; i<n; ++i)
                for (int k=j; k<std::min(n,j+tile); ++k)
                    element(view,k,i) = element(rows_[i],k);
    }

    void publish(const Matrix& z, int n, int wanted) const
    {
        auto view = z.view();
        for (int j=0; j<wanted; j+=tile)
            for (int i=0; i<n; ++i)
                for (int k=j; k<std::min(wanted,j+tile); ++k)
                    element(rows_[i],k) = element(view,k,i);
    }
};

bool select(const OpenMXHermitianProblem& p, OpenMXZheevx* solve, Matrix& a, Matrix& z, double* w)
{
    int n=p.n, ld=n, ldz=p.vectors ? n : 1, first=1, last=p.wanted;
    int found=0, info=0, lwork=-1;
    const std::size_t size=n;
    char job=p.vectors ? 'V' : 'N', range='I', lower='L';
    double vl=0, vu=0, tolerance=p.tolerance;
    OverwriteTensor<double,1> real({7*size});
    OverwriteTensor<int,1> ints({6*size});
    auto run = [&](dcomplex* work) {
        solve(&job,&range,&lower,&n,a.data(),&ld,&vl,&vu,&first,&last,&tolerance,&found,w,
              z.data(),&ldz,work,&lwork,real.data(),ints.data(),ints.data()+5*size,&info);
    };
    dcomplex query{};
    run(&query);
    if (info || !std::isfinite(query.r) || query.r<1 || query.r>INT_MAX) return false;
    lwork = std::max(2*n,static_cast<int>(std::ceil(query.r)));
    OverwriteTensor<dcomplex,1> work({static_cast<std::size_t>(lwork)});
    run(work.data());
    return !info && found==p.wanted;
}

void householder(const OpenMXHermitianProblem& p, const OpenMXHermitianOps& ops,
                 Matrix& a, Matrix& z, double* w)
{
    if (!ops.reduce || (p.vectors && !ops.transform))
        throw std::invalid_argument("missing Hermitian retry operations");
    int n=p.n, wanted=p.wanted, ld=n, info=0, length=-1;
    const std::size_t size=n;
    char lower='L', left='L', normal='N';
    OverwriteTensor<dcomplex,1> tau({size});
    OverwriteTensor<double,1> diagonals({2*size});
    double* d=diagonals.data();
    double* e=d+size;
    e[n-1]=0; // DSTEGR needs n entries even though ZHETRD writes n-1.
    auto reduce = [&](dcomplex* work) {
        ops.reduce(&lower,&n,a.data(),&ld,d,e,tau.data(),work,&length,&info);
        if (info) throw std::runtime_error("ZHETRD failed with INFO="+std::to_string(info));
    };
    auto transform = [&](dcomplex* work) {
        ops.transform(&left,&lower,&normal,&n,&wanted,a.data(),&ld,tau.data(),z.data(),&ld,
                      work,&length,&info);
        if (info) throw std::runtime_error("ZUNMTR failed with INFO="+std::to_string(info));
    };
    dcomplex query{};
    reduce(&query);
    int capacity=work_size(query.r,n);
    if (p.vectors) {
        transform(&query);
        capacity=std::max(capacity,work_size(query.r,wanted));
    }
    length=capacity;
    OverwriteTensor<dcomplex,1> work({static_cast<std::size_t>(capacity)});
    reduce(work.data());
    {
        auto real=tridiagonal(ops.retry,n,wanted,p.vectors,p.tolerance,d,e,w);
        if (!p.vectors) return;
        for (std::size_t k=0; k<z.size(); ++k) z.data()[k]={real.data()[k],0};
    }
    transform(work.data());
}

void solve(const OpenMXHermitianProblem& p, const OpenMXHermitianOps& ops)
{
    // Leave room for blocked LAPACK implementations to calculate the
    // workspace query in LP64 before any size is returned to the caller.
    if (!p.matrix || !p.row || !p.values || p.n<1 || p.n>INT_MAX/128 ||
        p.wanted<1 || p.wanted>p.n || (p.vectors!=0 && p.vectors!=1) ||
        !std::isfinite(p.tolerance) || p.tolerance<0 || (!ops.select && !ops.device))
        throw std::invalid_argument("invalid Hermitian eigenproblem");
    const std::size_t size=p.n;
    const std::size_t columns=p.vectors ? p.wanted : 1, rows=p.vectors ? size : 1;
    Rows original(p);
    Matrix a({size,size});
    OverwriteTensor<double,1> values({size});
    double* w=values.data();
    auto stage = [&] {
        original.pack(a,p.n);
        std::fill_n(w,p.wanted,std::numeric_limits<double>::quiet_NaN());
    };
    auto publish = [&](const Matrix& vectors) {
        if (!valid_spectrum(w,p.vectors ? vectors.data() : nullptr,p.n,p.n,p.wanted)) return false;
        if (p.vectors) original.publish(vectors,p.n,p.wanted);
        std::copy_n(w,p.wanted,p.values);
        return true;
    };
    stage();
    if (ops.device) {
        if (!ops.device(a.data(),w,p.n,p.wanted) && publish(a)) return;
    } else {
        Matrix z({columns,rows});
        if (select(p,ops.select,a,z,w) && publish(z)) return;
    }

    // The primary solver may have destroyed both its input and its output.
    // Reuse the packed matrix but re-read every entry from the original.
    stage();
    Matrix z({columns,rows});
    householder(p,ops,a,z,w);
    if (!publish(z)) throw std::runtime_error("invalid Hermitian eigenpairs after retry");
}
} // namespace
} // namespace openmx::core::eigen

extern "C" int openmx_core_hermitian_lowest(const OpenMXHermitianProblem* p,
    const OpenMXHermitianOps* ops, char* error, size_t capacity)
{
    if (error && capacity) *error=0;
    try {
        if (!p || !ops) throw std::invalid_argument("missing Hermitian solver arguments");
        openmx::core::eigen::solve(*p,*ops);
        return 1;
    } catch (const std::exception& e) {
        if (error && capacity) std::snprintf(error,capacity,"%s",e.what());
    } catch (...) {
        if (error && capacity) std::snprintf(error,capacity,"Hermitian solver failed");
    }
    return 0;
}
