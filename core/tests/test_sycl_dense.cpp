#include <openmx/core/sycl_dense.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

using Dense=openmx::core::SyclDense;
void require(bool ok,const char* message) {
  if(!ok)throw std::runtime_error(message);
}

int main() {
  Kokkos::ScopeGuard owner(Kokkos::InitializationSettings().set_disable_warnings(true));
  Dense::Execution exec;
  Dense dense(exec);
  for(int n:{3,5,2,5}) {
    Dense::Matrix a("A",n,n),q("Q",n,n),aq("AQ",n,n);
    Dense::Vector values("E",n);
    auto h=Kokkos::create_mirror(a);
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)
      h(i,j)=i==j ? 2. : (std::abs(i-j)==1 ? -1. : 0.);
    Kokkos::deep_copy(exec,a,h);
    Kokkos::deep_copy(exec,q,a);
    dense.eigensolve(q,values);
    dense.multiply(a,q,aq);
    const auto e=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),values);
    const auto x=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),q);
    const auto y=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),aq);
    for(int j=0;j<n;++j) {
      const double exact=2.-2.*std::cos(std::acos(-1.)*(j+1)/(n+1));
      require(std::abs(exact-e(j))<1.e-12,"incorrect eigenvalue");
      for(int i=0;i<n;++i) {
        require(std::abs(y(i,j)-e(j)*x(i,j))<1.e-12,"eigenvector residual");
        double dot=0.;
        for(int k=0;k<n;++k)dot+=x(k,i)*x(k,j);
        require(std::abs(dot-(i==j))<1.e-12,"nonorthogonal eigenvectors");
      }
    }
    try {dense.multiply(a,q,a);}
    catch(const std::invalid_argument&) {continue;}
    throw std::runtime_error("aliased GEMM accepted");
  }
  std::cout<<exec.sycl_queue().get_device().get_info<sycl::info::device::name>()
           <<" SYCL FP64 GEMM + SYEVD PASS\n";
}
