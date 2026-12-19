/* Exercise Get_OneD_HS_Col with the production packing and MPI code. */
#include "openmx_common.h"
#include "openmx_hamiltonian_pack.h"
#include <assert.h>
#include <limits.h>
#include <string.h>

MPI_Comm mpi_comm_level1;
int atomnum, Matomnum, *WhatSpecies, *Spe_Total_CNO, *FNAN, *M2G, **natn;

enum { sites = 5, max_elements = sites*3*3*3 };

static int owner(int a, int ranks, int uneven)
{
  /* Leave both an interior and a trailing rank empty on four ranks. */
  return uneven ? (a == 1 && ranks > 2 ? 2 : 0) : (a+1)%ranks;
}

static double value(int step, int a, int h, int i, int j)
{
  if (a == 1 && h == 0 && i == 0 && j == 0) return -0.0;
  return step*10000 + a*1000 + h*100 + i*10 + j;
}

static void check(MPI_Comm comm, int uneven)
{
  int rank, ranks;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &ranks);
  mpi_comm_level1 = comm;

  int local[sites+1] = {0}, neighbors[sites+1][3], *lists[sites+1] = {0};
  int species[sites+1] = {0,1,2,0,1,2}, widths[3] = {1,3,2};
  int last[sites+1] = {0,2,1,0,2,1};
  atomnum = sites;
  Matomnum = 0;
  for (int a = sites; a > 0; --a) {
    if (owner(a,ranks,uneven) == rank) local[++Matomnum] = a;
    lists[a] = neighbors[a];
    for (int h = 0; h <= last[a]; ++h) neighbors[a][h] = (a-1+h)%sites+1;
  }
  WhatSpecies = species;
  Spe_Total_CNO = widths;
  FNAN = last;
  M2G = Matomnum ? local : NULL;
  natn = lists;

  double data[sites+1][3][3][3], *rows[sites+1][3][3], **blocks[sites+1][3], ***matrix[sites+1];
  int mp[sites+2], order[sites+2], counts[ranks], displacements[ranks], first[ranks];
  double result[max_elements+1], expected[max_elements];
  for (int step = 0; step <= 2; ++step) {
    for (int m = 1; m <= Matomnum; ++m) {
      const int a = local[m];
      matrix[m] = blocks[m];
      for (int h = 0; h <= last[a]; ++h) {
        blocks[m][h] = rows[m][h];
        for (int i = 0; i < widths[species[a]]; ++i) {
          rows[m][h][i] = data[m][h][i];
          for (int j = 0; j < widths[species[neighbors[a][h]]]; ++j)
            data[m][h][i][j] = value(step,a,h,i,j);
        }
      }
    }
    for (int i = 0; i <= max_elements; ++i) result[i] = -11;
    for (int i = 0; i < sites+2; ++i) mp[i] = order[i] = -17;
    const int size = Get_OneD_HS_Col(step != 0, step && Matomnum ? matrix : NULL,
                                      step ? result : NULL, mp, order, counts, displacements, first);
    int position = 1;
    for (int a = 1; a <= sites; ++a) {
      assert(mp[a] == position);
      position += widths[species[a]];
    }
    assert(mp[0] == -17 && mp[sites+1] == -17 && order[0] == -17 && order[sites+1] == -17);
    int next = 1, offset = 0;
    for (int r = 0; r < ranks; ++r) {
      assert(first[r] == next && displacements[r] == offset);
      for (int a = sites; a > 0; --a) {
        if (owner(a,ranks,uneven) != r) continue;
        assert(order[next++] == a);
        for (int h = 0; h <= last[a]; ++h)
          for (int i = 0; i < widths[species[a]]; ++i)
            for (int j = 0; j < widths[species[(a-1+h)%sites+1]]; ++j)
              expected[offset++] = value(step,a,h,i,j);
      }
      assert(counts[r] == offset-displacements[r]);
    }
    assert(size == offset && next == sites+1 && result[size] == -11);
    if (step) assert(memcmp(expected,result,(size_t)size*sizeof(double)) == 0);
  }
  atomnum = Matomnum = 0;
  M2G = NULL;
  assert(Get_OneD_HS_Col(1,NULL,NULL,mp,order,counts,displacements,first) == 0);
  for (int r = 0; r < ranks; ++r)
    assert(first[r] == 1 && displacements[r] == 0 && counts[r] == 0);
}

static void check_limits(void)
{
  int map[] = {0,1}, species[] = {0,0}, width[] = {50000}, last[] = {0,0};
  int neighbor = 1, *neighbors[] = {NULL,&neighbor};
  OpenMXHamiltonianPacking in = {1,1,0,map,species,width,last,neighbors,0,0,0,0};
  assert(OpenMX_HS_LocalSize(&in) == -1);
  width[0] = 1;
  assert(OpenMX_HS_LocalSize(&in) == 1);
  neighbor = 2;
  assert(OpenMX_HS_LocalSize(&in) == -1);
  neighbor = 1;
  last[1] = INT_MAX;
  assert(OpenMX_HS_LocalSize(&in) == -1);
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  check_limits();
  check(MPI_COMM_WORLD, 0);
  MPI_Comm reversed;
  MPI_Comm_split(MPI_COMM_WORLD, 0, -rank, &reversed);
  check(reversed, 1);
  MPI_Comm_free(&reversed);
  MPI_Finalize();
  return 0;
}
