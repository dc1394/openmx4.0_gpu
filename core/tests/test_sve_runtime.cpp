#include "openmx_core_grid.h"
#include "host_simd_runtime.hpp"
#include "host_grid_kernels.hpp"
#include <algorithm>
#include <array>
#include <iostream>

extern "C" int openmx_test_abi_sve128();
extern "C" int openmx_test_abi_sve256();
extern "C" int openmx_test_abi_sve512();

// Exercise the production dispatch table, including a partial last vector
// and zero-padded output. Dyadic inputs admit an exact scalar comparison.
static int packed_grid(int mode,int bits) {
  using openmx::core::host::openmx_host_grid_kernels;
  const auto* kernels=openmx_host_grid_kernels(mode);
  const auto* scalar=openmx_host_grid_kernels(OPENMX_GRID_SCALAR);
  if(!kernels || !scalar || kernels->width!=bits/64)return 1;
  constexpr int points=19,rows=5,columns=15,extent=16,spins=4;
  std::array<double,points*rows> a;
  std::array<double,points*columns> b;
  std::array<double,points*spins> w;
  std::array<double,spins*extent*extent> expected,actual;
  int seed=0;
  auto next=[&]{return ((++seed*7)%31-15)*.125;};
  std::generate(a.begin(),a.end(),next);
  std::generate(b.begin(),b.end(),next);
  std::generate(w.begin(),w.end(),next);
  expected.fill(1.);
  actual.fill(-1.);
  OpenMXGridPackedHamiltonian task{rows,columns,points,spins,extent,.25,
                                  a.data(),b.data(),w.data(),expected.data()};
  scalar->packed_hamiltonian(task);
  task.output=actual.data();
  kernels->packed_hamiltonian(task);
  return actual==expected ? 0 : 1;
}

int main() {
  int executed=0,result=0;
  auto run=[&](int mode,int bits,int (*test)()) {
    if(!openmx::core::host::openmx_host_simd_usable(mode)) {
      std::cout<<"SVE"<<bits<<": unavailable at the current thread VL; not executed\n";
      return;
    }
    ++executed;
    const int status=test() | packed_grid(mode,bits);result|=status;
    std::cout<<"SVE"<<bits<<": "<<(status?"FAIL":"PASS")<<'\n';
  };
#ifdef OPENMX_HOST_SIMD_SVE128
  run(OPENMX_GRID_SVE128,128,openmx_test_abi_sve128);
#endif
#ifdef OPENMX_HOST_SIMD_SVE256
  run(OPENMX_GRID_SVE256,256,openmx_test_abi_sve256);
#endif
#ifdef OPENMX_HOST_SIMD_SVE512
  run(OPENMX_GRID_SVE512,512,openmx_test_abi_sve512);
#endif
  if(executed>1)return 1; // fixed-size variants require an exact VL match
  return executed?result:77;
}
