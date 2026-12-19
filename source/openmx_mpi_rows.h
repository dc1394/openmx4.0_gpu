#ifndef OPENMX_MPI_ROWS_H
#define OPENMX_MPI_ROWS_H

#include <limits.h>
#include <stdint.h>
#include <stddef.h>
#include <mpi.h>

/* One-based inclusive row ranges from openmx_eigenvector_ranges, optionally
   expanded to pairs of spinor rows. All ranks use the same partition, stride
   and window. Empty ranks still participate, including when a window cuts
   through the middle of a row. MPI displacements are relative to the window. */
static inline void OpenMX_RowByteWindow(size_t stride, const int *first, const int *last,
    int ranks, size_t begin, size_t end, int *counts, int *offsets)
{
  for (int r = 0; r < ranks; ++r) {
    counts[r] = offsets[r] = 0;
    if (last[r] < first[r]) continue;
    size_t lo = (size_t)(first[r] - 1) * stride;
    size_t hi = (size_t)last[r] * stride;
    if (lo < begin) lo = begin;
    if (hi > end) hi = end;
    if (hi > lo) {
      counts[r] = (int)(hi - lo);
      offsets[r] = (int)(lo - begin);
    }
  }
}

/* data starts at the first physical row. The stride includes initialized
   padding. All row counts and byte offsets are checked before conversion
   to MPI's int arguments. Scratch arrays have ranks elements each. */
static inline int OpenMX_AllgatherRows(void *data, int rows, size_t stride,
    const int *first, const int *last, int ranks, int *counts, int *offsets,
    int window_bytes, MPI_Comm comm)
{
  if (rows < 0 || ranks <= 0 || window_bytes <= 0 || !stride || (size_t)rows > SIZE_MAX/stride)
    return MPI_ERR_COUNT;
  int assigned = 0;
  for (int r = 0; r < ranks; ++r) {
    if (last[r] < first[r]) continue;
    if (first[r] < 1 || first[r] - 1 != assigned || last[r] > rows) return MPI_ERR_COUNT;
    assigned = last[r];
  }
  if (assigned != rows) return MPI_ERR_COUNT;
  if (ranks == 1) return MPI_SUCCESS;
  const size_t bytes = (size_t)rows * stride;
  for (size_t begin = 0; begin < bytes;) {
    const size_t left = bytes - begin;
    const size_t end = left > (size_t)window_bytes ? begin + (size_t)window_bytes : bytes;
    OpenMX_RowByteWindow(stride, first, last, ranks, begin, end, counts, offsets);
    const int rc = MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_BYTE, (unsigned char *)data + begin,
                                  counts, offsets, MPI_BYTE, comm);
    if (rc != MPI_SUCCESS) return rc;
    begin = end;
  }
  return MPI_SUCCESS;
}
#endif
