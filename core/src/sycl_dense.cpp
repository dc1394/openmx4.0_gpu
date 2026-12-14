#include <openmx/core/sycl_dense.hpp>
#include <oneapi/mkl/blas.hpp>
#include <oneapi/mkl/lapack.hpp>
#include <cstdint>
#include <stdexcept>

namespace openmx::core {
namespace mkl=oneapi::mkl;
namespace {
template<class View>
void check(const View& a) {
  if(!a.data() || !a.size() || !a.span_is_contiguous() ||
     a.size()>size_t(INT64_MAX)/sizeof(double))
    throw std::invalid_argument("SYCL dense matrix must be nonempty and contiguous");
}
}
SyclDense::SyclDense(const Execution& exec):exec_(exec) {
  const auto device=exec_.sycl_queue().get_device();
  if(!device.has(sycl::aspect::fp64) || !device.has(sycl::aspect::usm_device_allocations))
    throw std::runtime_error("SYCL dense kernels require FP64 and device USM");
}
void SyclDense::multiply(const Matrix::const_type& a,const Matrix::const_type& b,const Matrix& c) const {
  check(a);check(b);check(c);
  if(a.extent(1)!=b.extent(0) || c.extent(0)!=a.extent(0) || c.extent(1)!=b.extent(1) ||
     a.data()==c.data() || b.data()==c.data())
    throw std::invalid_argument("invalid SYCL GEMM operands");
  auto& queue=exec_.sycl_queue();
  if(!queue.is_in_order())exec_.fence();
  mkl::blas::column_major::gemm(queue,mkl::transpose::nontrans,mkl::transpose::nontrans,
      a.extent(0),b.extent(1),a.extent(1),1.,a.data(),a.stride(1),b.data(),b.stride(1),
      0.,c.data(),c.stride(1)).wait_and_throw();
}
void SyclDense::eigensolve(const Matrix& a,const Vector& values) {
  check(a);check(values);
  if(a.extent(1)!=a.extent(0) || values.extent(0)!=a.extent(0) || values.data()==a.data())
    throw std::invalid_argument("invalid SYCL eigensystem shape");
  auto& queue=exec_.sycl_queue();
  constexpr auto job=mkl::job::vec;
  constexpr auto triangle=mkl::uplo::lower;
  const std::int64_t n=a.extent(0),lda=a.stride(1);
  const auto size=mkl::lapack::syevd_scratchpad_size<double>(queue,job,triangle,n,lda);
  if(size<0 || size>INT64_MAX/std::int64_t(sizeof(double)))
    throw std::length_error("invalid oneMKL scratchpad size");
  if(size_t(size)>scratch_.extent(0))
    scratch_=Vector(Kokkos::view_alloc(exec_,Kokkos::WithoutInitializing,"SYCL syevd scratch"),size);
  if(!queue.is_in_order())exec_.fence();
  mkl::lapack::syevd(queue,job,triangle,n,a.data(),lda,values.data(),scratch_.data(),size).wait_and_throw();
}
}
