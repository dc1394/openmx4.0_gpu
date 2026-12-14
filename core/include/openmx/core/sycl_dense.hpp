#pragma once
#include <Kokkos_Core.hpp>

namespace openmx::core {
// Optional oneMKL adapter. One instance per queue and caller. Matrices are
// contiguous, column major and allocated in the queue's USM memory space.
// Calls finish before returning so the scratch storage can be safely reused.
class SyclDense {
 public:
  using Execution=Kokkos::SYCL;
  using Matrix=Kokkos::View<double**,Kokkos::LayoutLeft,Execution>;
  using Vector=Kokkos::View<double*,Execution>;
  explicit SyclDense(const Execution& exec);
  SyclDense(const SyclDense&)=delete;
  SyclDense& operator=(const SyclDense&)=delete;
  // C = A B. C must be disjoint from both inputs.
  void multiply(const Matrix::const_type& a,const Matrix::const_type& b,const Matrix& c) const;
  // Lower triangle of A in, eigenvectors by column and ascending values out.
  void eigensolve(const Matrix& a,const Vector& values);
 private:
  Execution exec_;
  Vector scratch_;
};
}
