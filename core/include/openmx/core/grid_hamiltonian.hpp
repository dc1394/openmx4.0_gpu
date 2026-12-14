#pragma once
#include <Kokkos_Core.hpp>
#include <openmx_core_grid.h>
#include <openmx_core_grid_element.h>
#include <limits>
#include <stdexcept>

namespace openmx::core {
// Submit an already packed task on the caller's queue. All data reside in
// Exec::memory_space and must survive until the queue completes. The packer
// supplies normalized offsets and pair shapes bounded by extent. Never read
// device metadata on the host or create an implicit execution context.
template<class Exec>
void submit_grid_hamiltonian(const Exec& exec,const OpenMXGridHamiltonianBatch& b) {
  if(!b.count)return;
  if((b.spins!=1 && b.spins!=2 && b.spins!=4) || b.extent<=0 ||
     !b.pairs || !b.left_offset || !b.right_offset || !b.potential_offset ||
     !b.left || !b.right || !b.potential || !b.output)
    throw std::invalid_argument("invalid device Hamiltonian batch");
  using Memory=typename Exec::memory_space;
  using Borrowed=Kokkos::MemoryTraits<Kokkos::Unmanaged>;
  using Offsets=Kokkos::View<const size_t*,Memory,Borrowed>;
  const size_t extent=b.extent;
  const int spins=b.spins;
  const double volume=b.volume;
  if(b.count>size_t(PTRDIFF_MAX)/sizeof(double)/spins/extent/extent ||
     b.count>size_t(PTRDIFF_MAX)/sizeof(OpenMXGridPairShape))
    throw std::length_error("device Hamiltonian batch overflow");
  const Kokkos::View<const OpenMXGridPairShape*,Memory,Borrowed> pairs(b.pairs,b.count);
  const Offsets pa(b.left_offset,b.count+1),pb(b.right_offset,b.count+1),pw(b.potential_offset,b.count+1);
  const Kokkos::View<double****,Kokkos::LayoutRight,Memory,Borrowed> result(
      b.output,b.count,spins,extent,extent);
  const auto *left=b.left,*right=b.right,*potential=b.potential;
  const size_t plane=extent*extent,stride=plane*spins;
  using Range=Kokkos::RangePolicy<Exec,Kokkos::IndexType<size_t>>;
  Kokkos::parallel_for("OpenMX::grid_hamiltonian",Range(exec,0,b.count*stride),
      KOKKOS_LAMBDA(size_t e) {
        const size_t n=e/stride;
        const int spin=int((e%stride)/plane),i=int((e%plane)/extent),j=int(e%extent);
        const auto p=pairs(n);
        result(n,spin,i,j)=openmx_grid_hamiltonian_element(p.n0,p.n1,p.points,spins,volume,
            left+pa(n),right+pb(n),potential+pw(n),spin,i,j);
      });
}
} // namespace openmx::core
