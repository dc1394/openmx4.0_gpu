#include <Kokkos_Core.hpp>
#include "../../source/openmx_band_overlap_gpu.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
struct Entry { double x,y; };

void run(int n) {
  const int count=10;
  const double cutoff=1.e-6;
  Kokkos::View<double*> spectrum("overlap spectrum",count*n);
  Kokkos::View<Entry*> vectors("overlap vectors",count*n*n);
  Kokkos::View<int*> info("solver status",count);
  auto w=Kokkos::create_mirror(spectrum);
  auto v=Kokkos::create_mirror(vectors);
  auto s=Kokkos::create_mirror(info);
  for(int i=0;i<count*n;++i)w(i)=1.;
  for(int i=0;i<count*n*n;++i)v(i)=Entry{.5,-.75};
  for(int k=0;k<count;++k)s(k)=0;
  w(0)=std::nextafter(1.e-5,1.);      // just inside the permitted condition number
  w(n)=1.e-5;                          // relative boundary
  for(int i=0;i<n;++i)w(2*n+i)=cutoff; // absolute boundary
  w(3*n+n-1)=std::numeric_limits<double>::infinity();
  w(4*n+n/2)=std::numeric_limits<double>::quiet_NaN();
  w(5*n)=-1.;
  w(6*n)=0.;
  w(7*n+1)=.5;                         // unordered
  s(8)=-7;                             // preserve a solver failure
  w(10*n-1)=4.;
  Kokkos::deep_copy(spectrum,w);
  Kokkos::deep_copy(vectors,v);
  Kokkos::deep_copy(info,s);
  openmx::band::check_and_scale_overlap<<<count,128>>>(n,cutoff,vectors.data(),spectrum.data(),info.data());
  Kokkos::fence();
  Kokkos::deep_copy(v,vectors);
  Kokkos::deep_copy(s,info);
  for(int k=0;k<count;++k) {
    const bool accepted=k==0 || k==9;
    if((s(k)==0)!=accepted || (k==8 && s(k)!=-7))throw std::runtime_error("incorrect overlap status");
    for(int i=0;i<n*n;++i) {
      const Entry x=v(k*n*n+i);
      const double scale=accepted ? 1./std::sqrt(w(k*n+i/n)) : 1.;
      if(!(std::abs(x.x-.5*scale)<1.e-12 && std::abs(x.y+.75*scale)<1.e-12))
        throw std::runtime_error("incorrect overlap scaling or modified rejected matrix");
    }
  }
}
}

int main() {
  Kokkos::ScopeGuard runtime(Kokkos::InitializationSettings().set_disable_warnings(true));
  for(int n:{2,7,26,openmx::band::jacobi_max_order})run(n);
}
