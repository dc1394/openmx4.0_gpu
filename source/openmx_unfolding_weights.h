#ifndef OPENMX_UNFOLDING_WEIGHTS_H
#define OPENMX_UNFOLDING_WEIGHTS_H

#include <math.h>
#include "openmx_complex.h"

/* Eigenvalues and eigenvectors in Unfolding_Bands.c are one-based.
   Keep the original contiguous MPI split of the selected rows, counting
   spin up before spin down. Empty intervals have last < first. */
typedef struct {
  int first, last;
} OpenMXUnfoldRows;

static inline OpenMXUnfoldRows openmx_unfold_window(const double *e, int n,
    double mu, double lower, double upper)
{
  OpenMXUnfoldRows rows = {1, n};
  while (rows.first <= n && e[rows.first] - mu < lower) ++rows.first;
  while (rows.last >= rows.first && e[rows.last] - mu > upper) --rows.last;
  return rows;
}

static inline void openmx_unfold_distribute(OpenMXUnfoldRows *rows, int spins,
    int ranks, int rank)
{
  int total = 0;
  for (int s = 0; s < spins; ++s)
    total += rows[s].last - rows[s].first + 1;
  const int base = total / ranks, extra = total % ranks;
  int skip = rank * base + (rank < extra ? rank : extra);
  int take = base + (rank < extra);
  for (int s = 0; s < spins; ++s) {
    const int count = rows[s].last - rows[s].first + 1;
    const int left = skip < count ? skip : count;
    const int local = take < count - left ? take : count - left;
    rows[s].first += left;
    rows[s].last = rows[s].first + local - 1;
    skip -= left;
    take -= local;
  }
}

/* A rank has all the eigenvectors after the broadcast. Include the whole
   eigenspace even when the rank or energy window owns only some of its rows.
   Group separately at each k point and spin. Bound the full span relative to
   the first eigenvalue so adjacent small gaps cannot chain into a wide band.
   Use the degeneracy scale of Initial_CntCoes.c (1e-7 Ha, about 2.72
   micro-eV). Do not compare the printed energies: a single multiplet can
   straddle a rounding boundary. The individual energies are retained. */
static inline int openmx_unfold_next_group(const double *e, int n,
    OpenMXUnfoldRows rows, OpenMXUnfoldRows *group)
{
  const double degeneracy_span_ha = 1.0e-7;
  if (rows.first > rows.last) return 0;
  while (group->last < rows.last) {
    ++group->last;
    group->first = group->last;
    while (group->last < n && e[group->last+1] - e[group->first] < degeneracy_span_ha)
      ++group->last;
    if (group->last >= rows.first) return 1;
  }
  return 0;
}

/* A unitary rotation in a degenerate space changes the individual diagonal
   elements of a projector but preserves their trace. The thread buffers sum
   signed orbital contributions from all members. Report the trace divided
   by multiplicity on each original row. Apply the plotting convention only
   after summation, including for the absolute value of the total weight.
   Reuse the first thread's buffer for the final orbital weights. */
static inline double openmx_unfold_reduce(dcomplex ***weights, int threads,
    int atoms, const int *orbitals, int multiplicity, double cells)
{
  const double scale = cells * multiplicity;
  double total = 0.0;
  for (int j = 0; j < atoms; ++j) {
    for (int k = 0; k < orbitals[j]; ++k) {
      double w = 0.0;
      for (int t = 0; t < threads; ++t) w += weights[t][j][k].r;
      total += w;
      weights[0][j][k].r = (w < 0.0 ? 0.0 : w) / scale;
    }
  }
  return fabs(total) / scale;
}

#endif
