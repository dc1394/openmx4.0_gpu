#ifndef OPENMX_IO_UNFOLDING_HPP
#define OPENMX_IO_UNFOLDING_HPP

// The band unfolding keywords of an OpenMX input (see unfolding.h).

#include "unfolding.h"

#include <vector>

namespace openmx::io {

struct UnfoldingInput {
  OpenMXIoUnfolding settings{};
  std::vector<int> atom_map;                       // Unfolding.Map, atom_count entries
  std::vector<OpenMXIoUnfoldingKPoint> kpoints;    // <Unfolding.kpoint, kpoint_count entries
  std::vector<OpenMXIoUnfoldingSegment> path;      // <UnfoldBand.kpath, path_count entries
};

// Reads the keywords in the order of the original Input_std(), with its
// defaults and messages. Without Unfolding.Map, every atom is its own atom of
// the reference cell. Returns the number of format errors, which the original
// reader counted and reported at the end of the input, or -1 where it stopped
// at once: a negative or overflowing Unfolding.Nkpoint or UnfoldBand.Nkpath,
// or a line of <Unfolding.kpoint or <UnfoldBand.kpath that cannot be read.
// `out` receives what was read in every case.
int read_unfolding(OpenMXKeywordFiles* files, const OpenMXIoUnfoldingCell& cell,
                   const OpenMXIoUnfoldingStreams& streams, UnfoldingInput& out);

}  // namespace openmx::io

#endif
