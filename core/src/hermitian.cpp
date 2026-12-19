#include "openmx_core_hermitian.h"
#include "openmx_core_symmetric.h"
#include "eigensystem.hpp"
#include "tridiagonal.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace openmx::core::eigen {
namespace {
template<class T> using Matrix = OverwriteTensor<T,2>;

double real_part(double x) { return x; }
double real_part(dcomplex z) { return z.r; }

int work_size(double query, int minimum)
{
    if (!std::isfinite(query) || query<1 || query>INT_MAX)
        throw std::length_error("invalid eigensolver workspace query");
    return std::max(minimum,static_cast<int>(std::ceil(query)));
}

// Resolve potentially disjoint native PAO rows before the first destructive
// call. In particular, the packed Krylov result overlaps its padded input.
template<class T>
class Rows {
    using Row = typename OverwriteTensor<T,1>::view_type;
    std::vector<Row> rows_;
    static constexpr int tile = 32;
public:
    template<class Problem>
    explicit Rows(const Problem& p)
    {
        rows_.reserve(p.n);
        for (int i=0; i<p.n; ++i) {
            auto* row = p.row(p.matrix,i);
            if (!row) throw std::invalid_argument("missing eigensolver matrix row");
            rows_.emplace_back(row,p.n);
        }
    }

    void pack(Matrix<T>& a, int n, bool device) const
    {
        auto view = a.view();
        if constexpr (std::is_same_v<T,double>) {
            // Native symmetric solvers have always used the upper triangle
            // as LAPACK's lower. The opposite half can be uninitialized.
            for (int i=0; i<n; ++i)
                std::copy_n(rows_[i].data_handle()+i,n-i,&element(view,i,i));
            // Device input diagnostics inspect both halves.
            if (device)
                for (int j=0; j<n; j+=tile)
                    for (int i=j+1; i<n; ++i)
                        for (int k=j; k<std::min(i,j+tile); ++k)
                            element(view,i,k)=element(rows_[k],i);
        } else {
            for (int j=0; j<n; j+=tile)
                for (int i=0; i<n; ++i)
                    for (int k=j; k<std::min(n,j+tile); ++k)
                        element(view,k,i)=element(rows_[i],k);
        }
    }

    void publish(const Matrix<T>& z, int n, int wanted, T* packed) const
    {
        if (packed) {
            std::copy_n(z.data(),static_cast<std::size_t>(n)*wanted,packed);
            return;
        }
        auto view = z.view();
        for (int j=0; j<wanted; j+=tile)
            for (int i=0; i<n; ++i)
                for (int k=j; k<std::min(wanted,j+tile); ++k)
                    element(rows_[i],k)=element(view,k,i);
    }
};

template<class T, class Problem, class Select>
bool select(const Problem& p, Select* driver, Matrix<T>& a, Matrix<T>& z, double* w, bool vectors)
{
    constexpr bool complex_matrix=std::is_same_v<T,dcomplex>;
    int n=p.n, ld=n, ldz=vectors ? n : 1, first=1, last=p.wanted;
    int found=0, info=0, lwork=-1;
    const std::size_t size=n;
    char job=vectors ? 'V' : 'N', range='I', lower='L';
    double vl=0, vu=0, tolerance=p.tolerance;
    OverwriteTensor<double,1> real({complex_matrix ? 7*size : 0});
    OverwriteTensor<int,1> ints({6*size});
    auto run = [&](T* work) {
        if constexpr (complex_matrix)
            driver(&job,&range,&lower,&n,a.data(),&ld,&vl,&vu,&first,&last,&tolerance,&found,w,
                   z.data(),&ldz,work,&lwork,real.data(),ints.data(),ints.data()+5*size,&info);
        else
            driver(&job,&range,&lower,&n,a.data(),&ld,&vl,&vu,&first,&last,&tolerance,&found,w,
                   z.data(),&ldz,work,&lwork,ints.data(),ints.data()+5*size,&info);
    };
    T query{};
    run(&query);
    const double length=real_part(query);
    if (info || !std::isfinite(length) || length<1 || length>INT_MAX) return false;
    lwork=work_size(length,complex_matrix ? 2*n : 8*n);
    OverwriteTensor<T,1> work({static_cast<std::size_t>(lwork)});
    run(work.data());
    return !info && found==p.wanted;
}

bool full_spectrum(OpenMXDsyevd* driver, int n, Matrix<double>& a, double* w)
{
    // Even a workspace query may overflow an LP64 DSYEVD for large n.
    const auto minimum=n==1 ? 1LL : 1LL+6LL*n+2LL*n*n;
    if (minimum>INT_MAX) return false;
    char job='V', lower='L';
    int ld=n, info=0, lw=-1, li=-1, iq=0;
    double query=0;
    driver(&job,&lower,&n,a.data(),&ld,w,&query,&lw,&iq,&li,&info);
    if (info || !std::isfinite(query) || query<1 || query>INT_MAX || iq<1) return false;
    lw=work_size(query,static_cast<int>(minimum));
    li=std::max(iq,n==1 ? 1 : 3+5*n);
    try {
        OverwriteTensor<double,1> work({static_cast<std::size_t>(lw)});
        OverwriteTensor<int,1> ints({static_cast<std::size_t>(li)});
        driver(&job,&lower,&n,a.data(),&ld,w,work.data(),&lw,ints.data(),&li,&info);
    } catch (const std::bad_alloc&) {
        // DSYEVX has a smaller peak allocation.
        return false;
    }
    return !info;
}

bool orthogonal(const double* z, int n, int wanted)
{
    // Check adjacent states (including nearby degeneracies) and sample
    // separated pairs as in the native driver. Bound the number of samples
    // so that host validation of a device result stays O(n * wanted).
    const int step=std::max(20,(wanted+31)/32);
    auto pair_ok = [&](int first,int second) {
        const double* a=z+static_cast<std::size_t>(first)*n;
        const double* b=z+static_cast<std::size_t>(second)*n;
        double dot=0;
        for (int i=0; i<n; ++i) dot+=a[i]*b[i];
        return std::abs(dot)<=1.e-5;
    };
    for (int j=1; j<wanted; ++j)
        if (!pair_ok(j-1,j)) return false;
    for (int j=step; j<wanted; j+=step)
        for (int i=0; i<j; i+=step)
            if (!pair_ok(i,j)) return false;
    return true;
}

template<class T, class Problem, class Ops>
Matrix<T> householder(const Problem& p, const Ops& ops, Matrix<T>& a, double* w, bool vectors)
{
    constexpr bool complex_matrix=std::is_same_v<T,dcomplex>;
    if (!ops.reduce || (vectors && !ops.transform))
        throw std::invalid_argument("missing Householder operations");
    int n=p.n, wanted=p.wanted, ld=n, info=0, length=-1;
    const std::size_t size=n;
    char lower='L', left='L', normal='N';
    OverwriteTensor<T,1> tau({size});
    OverwriteTensor<double,1> diagonals({2*size});
    double* d=diagonals.data();
    double* e=d+size;
    e[n-1]=0; // DSTEGR needs n entries even though reduction writes n-1.
    auto reduce = [&](T* work) {
        ops.reduce(&lower,&n,a.data(),&ld,d,e,tau.data(),work,&length,&info);
        if (info) throw std::runtime_error(std::string(complex_matrix ? "ZHETRD" : "DSYTRD")+
                                           " failed with INFO="+std::to_string(info));
    };
    auto transform = [&](T* z, T* work) {
        ops.transform(&left,&lower,&normal,&n,&wanted,a.data(),&ld,tau.data(),z,&ld,
                      work,&length,&info);
        if (info) throw std::runtime_error(std::string(complex_matrix ? "ZUNMTR" : "DORMTR")+
                                           " failed with INFO="+std::to_string(info));
    };
    T query{}, dummy{};
    reduce(&query);
    int capacity=work_size(real_part(query),n);
    if (vectors) {
        transform(&dummy,&query);
        capacity=std::max(capacity,work_size(real_part(query),wanted));
    }
    length=capacity;
    OverwriteTensor<T,1> work({static_cast<std::size_t>(capacity)});
    reduce(work.data());
    // DORMTR can consume the tridiagonal solver's columns directly.
    Matrix<T> z({0,0});
    {
        // DSYEVX/ZHEEVX already tried inverse iteration at the caller's
        // absolute tolerance. Repeating it can fail on small-scale spectra
        // (e.g. the inertia tensor of a single atom). Use LAPACK's
        // recommended twice-the-safe-minimum tolerance for that retry.
        double tolerance=p.tolerance;
        if (ops.retry.method==OPENMX_DSTEVX && (ops.select || ops.device) && tolerance>0)
            tolerance=std::min(tolerance,2*std::numeric_limits<double>::min());
        auto real=tridiagonal(ops.retry,n,wanted,vectors,tolerance,d,e,w);
        if (!vectors) return z;
        if constexpr (complex_matrix) {
            z=Matrix<T>({static_cast<std::size_t>(wanted),size});
            for (std::size_t k=0; k<z.size(); ++k) z.data()[k]={real.data()[k],0};
        } else {
            z=std::move(real);
        }
    }
    transform(z.data(),work.data());
    return z;
}

template<class T, class Problem, class Ops>
void solve(const Problem& p, const Ops& ops, bool vectors, T* packed)
{
    if (!p.matrix || !p.row || !p.values || p.n<1 || p.n>INT_MAX/128 ||
        p.wanted<1 || p.wanted>p.n || !std::isfinite(p.tolerance) || p.tolerance<0)
        throw std::invalid_argument("invalid eigenproblem");
    const std::size_t size=p.n;
    Rows<T> original(p);
    Matrix<T> a({size,size});
    OverwriteTensor<double,1> values({size});
    double* w=values.data();
    auto stage = [&](bool device) {
        original.pack(a,p.n,device);
        std::fill_n(w,p.wanted,std::numeric_limits<double>::quiet_NaN());
    };
    auto publish = [&](const Matrix<T>& z) {
        if (!valid_spectrum(w,vectors ? z.data() : nullptr,p.n,p.n,p.wanted)) return false;
        if constexpr (std::is_same_v<T,double>)
            if (!orthogonal(z.data(),p.n,p.wanted)) return false;
        if (vectors) original.publish(z,p.n,p.wanted,packed);
        std::copy_n(w,p.wanted,p.values);
        return true;
    };
    if (ops.device) {
        stage(true);
        if (!ops.device(a.data(),w,p.n,p.wanted) && publish(a)) return;
    } else {
        if constexpr (std::is_same_v<T,double>) {
            if (ops.full && p.n==p.wanted) {
                stage(false);
                if (full_spectrum(ops.full,p.n,a,w) && publish(a)) return;
            }
        }
        if (ops.select) {
            stage(false);
            Matrix<T> z({vectors ? static_cast<std::size_t>(p.wanted) : 1,vectors ? size : 1});
            if (select(p,ops.select,a,z,w,vectors) && publish(z)) return;
        }
    }

    // A failed primary solver may have destroyed every input and output.
    stage(false);
    auto z=householder(p,ops,a,w,vectors);
    if (!publish(z)) throw std::runtime_error("invalid eigenpairs after Householder solve");
}

template<class Operation>
int checked(Operation operation, char* error, size_t capacity)
{
    if (error && capacity) *error=0;
    try {
        operation();
        return 1;
    } catch (const std::exception& e) {
        if (error && capacity) std::snprintf(error,capacity,"%s",e.what());
    } catch (...) {
        if (error && capacity) std::snprintf(error,capacity,"eigensolver failed");
    }
    return 0;
}
} // namespace
} // namespace openmx::core::eigen

extern "C" int openmx_core_hermitian_lowest(const OpenMXHermitianProblem* p,
    const OpenMXHermitianOps* ops, char* error, size_t capacity)
{
    return openmx::core::eigen::checked([&]{
        if (!p || !ops || (p->vectors!=0 && p->vectors!=1) || (!ops->select && !ops->device))
            throw std::invalid_argument("invalid Hermitian solver arguments");
        openmx::core::eigen::solve<dcomplex>(*p,*ops,p->vectors,nullptr);
    },error,capacity);
}

extern "C" int openmx_core_symmetric_lowest(const OpenMXSymmetricProblem* p,
    const OpenMXSymmetricOps* ops, char* error, size_t capacity)
{
    return openmx::core::eigen::checked([&]{
        if (!p || !ops) throw std::invalid_argument("missing symmetric solver arguments");
        openmx::core::eigen::solve<double>(*p,*ops,true,p->packed);
    },error,capacity);
}
