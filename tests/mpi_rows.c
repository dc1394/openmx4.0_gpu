#include "openmx_mpi_rows.h"
#include "openmx_core_partition.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(e) do { if (!(e)) { fprintf(stderr, "rank %d, line %d: %s\n", rank, __LINE__, #e); \
  MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int ranks, rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  int *first = calloc((size_t)ranks * 4, sizeof(int));
  CHECK(first);
  int *last = first + ranks, *counts = last + ranks, *offsets = counts + ranks;
  for (int n = 0; n <= 9; ++n) {
    for (int pair = 1; pair <= 2; ++pair) {
      CHECK(openmx_eigenvector_ranges(n, ranks, first, last, ranks));
      for (int r = 0; r < ranks; ++r) {
        first[r] = (first[r] - 1)*pair + 1;
        last[r] *= pair;
      }
      const int rows = n*pair;
      const int windows[] = {11, 47, INT_MAX};
      for (int w = 0; w < 3; ++w) {
        unsigned char data[18*17 + 2];
        memset(data, 0xff, sizeof(data));
        for (int i = first[rank]; i <= last[rank]; ++i)
          for (int j = 0; j < 17; ++j) data[1+(i-1)*17+j] = (unsigned char)(i+j);
        CHECK(OpenMX_AllgatherRows(data+1, rows, 17, first, last, ranks, counts, offsets,
                                  windows[w], MPI_COMM_WORLD) == MPI_SUCCESS);
        CHECK(data[0] == 0xff && data[1+rows*17] == 0xff);
        for (int i = 1; i <= rows; ++i)
          for (int j = 0; j < 17; ++j) CHECK(data[1+(i-1)*17+j] == i+j);
        unsigned char local[sizeof(data)];
        memset(local, 0xff, sizeof(local));
        const int owned = first[rank] > last[rank] ? 0 : last[rank]-first[rank]+1;
        CHECK(OpenMX_ScatterRows(rank ? NULL : data+1, rank && owned ? local+1 : NULL,
                                rows, 17, first, last, rank, ranks, counts, offsets,
                                windows[w], MPI_COMM_WORLD) == MPI_SUCCESS);
        CHECK(local[0] == 0xff && local[1+owned*17] == 0xff);
        if (rank)
          for (int i = 0; i < owned; ++i)
            for (int j = 0; j < 17; ++j) CHECK(local[1+i*17+j] == first[rank]+i+j);
      }
    }
  }
  CHECK(OpenMX_AllgatherRows(NULL, 2, SIZE_MAX, first, last, ranks, counts, offsets,
                            INT_MAX, MPI_COMM_WORLD) == MPI_ERR_COUNT);
  CHECK(OpenMX_ScatterRows(NULL, NULL, 2, SIZE_MAX, first, last, rank, ranks, counts, offsets,
                          INT_MAX, MPI_COMM_WORLD) == MPI_ERR_COUNT);
  first[0] = 2;
  CHECK(OpenMX_AllgatherRows(NULL, 18, 1, first, last, ranks, counts, offsets,
                            INT_MAX, MPI_COMM_WORLD) == MPI_ERR_COUNT);

  /* An intersection past INT_MAX, without a multi-gigabyte allocation. */
  const int starts[] = {1,2,3,1}, stops[] = {1,2,3,-2};
  int sizes[4], displacements[4];
  const size_t stride = (size_t)INT_MAX/2 + 1;
  OpenMX_RowByteWindow(stride, starts, stops, 4, 2*stride-9, 2*stride+5, sizes, displacements);
  CHECK(!sizes[0] && sizes[1] == 9 && sizes[2] == 5 && !sizes[3]);
  CHECK(displacements[1] == 0 && displacements[2] == 9 && displacements[3] == 0);
  free(first);
  MPI_Finalize();
  return 0;
}
