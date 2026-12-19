#pragma once

namespace openmx::core {
// A zero-based ScaLAPACK axis with source process zero. The caller
// validates the positive block size and process count once per grid.
struct CyclicAxis {
  int block, processes;

  int owner(int global) const noexcept { return (global/block)%processes; }

  // Number of entries owned by rank in [0,end). Avoid block*processes,
  // which need not fit in an int even if the matrix extent does.
  int count(int end, int rank) const noexcept {
    const int blocks = end/block;
    const int next = blocks%processes;
    return (blocks/processes)*block + (rank < next ? block : rank == next ? end%block : 0);
  }

  int local(int global, int rank) const noexcept {
    return owner(global) == rank ? (global/block/processes)*block+global%block : -1;
  }

  // local_index must lie in [0,count(extent,rank)).
  int global(int local_index, int rank) const noexcept {
    return (local_index/block*processes+rank)*block + local_index%block;
  }
};
} // namespace openmx::core
