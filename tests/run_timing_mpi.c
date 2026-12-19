/* Exercise the production reductions on independent and reordered ranks. */
#include "openmx_common.h"
#include <assert.h>

int MYID_MPI_COMM_WORLD, level_stdout;

static void check(MPI_Comm comm)
{
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  OpenMXTimings times = {{0}};
  OpenMXTimeReport report;
  times.seconds[OPENMX_TIME_TOTAL] = 2.e10 + rank;
  times.seconds[OPENMX_TIME_DFT] = 100.0 + rank;
  times.seconds[OPENMX_TIME_OLP_KIN] = 250.0 - rank;
  times.seconds[OPENMX_TIME_FFT] = 3.0 * rank;
  times.seconds[OPENMX_TIME_VNA] = 0.25;
  level_stdout = 1;
  const int show = Output_CompTime(&times, &report, rank, comm);
  assert(show == (rank == 0 && MYID_MPI_COMM_WORLD == 0));
  if (rank == 0) {
    const int last = size - 1;
    assert(report.minimum[OPENMX_TIME_TOTAL].rank == 0);
    assert(report.minimum[OPENMX_TIME_TOTAL].seconds == 2.e10);
    assert(report.maximum[OPENMX_TIME_TOTAL].rank == last);
    assert(report.maximum[OPENMX_TIME_TOTAL].seconds == 2.e10 + last);
    assert(report.minimum[OPENMX_TIME_OLP_KIN].rank == last);
    assert(report.maximum[OPENMX_TIME_OLP_KIN].rank == 0);
    assert(report.minimum[OPENMX_TIME_VNA].rank == 0);
    assert(report.maximum[OPENMX_TIME_VNA].rank == 0);
    assert(report.maximum[OPENMX_TIME_OTHERS].rank == 0);
    assert(report.maximum[OPENMX_TIME_OTHERS].seconds == -150.25);
    assert(report.minimum[OPENMX_TIME_OTHERS].rank == last);
    assert(report.minimum[OPENMX_TIME_OTHERS].seconds == -150.25 - last);
  }

  level_stdout = 0;
  OpenMXTimings next = {{0}};
  assert(!Output_CompTime(&next, &report, rank, comm));
  if (rank == 0) {
    for (int i = 0; i < OPENMX_TIME_COUNT; ++i) {
      assert(report.minimum[i].seconds == 0 && report.minimum[i].rank == 0);
      assert(report.maximum[i].seconds == 0 && report.maximum[i].rank == 0);
    }
  }
}

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &MYID_MPI_COMM_WORLD);
  check(MPI_COMM_WORLD);
  MPI_Comm images;
  MPI_Comm_split(MPI_COMM_WORLD, MYID_MPI_COMM_WORLD % 2, -MYID_MPI_COMM_WORLD, &images);
  check(images);
  MPI_Comm_free(&images);
  MPI_Finalize();
  return 0;
}
