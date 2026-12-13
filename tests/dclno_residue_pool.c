/* Test the DC-LNO layout at the native C / C++ ownership boundary. */
#include "openmx_core_solver_workspace.h"
#include <stdint.h>
#include <stdio.h>

#define CHECK(condition) do { \
  if (!(condition)) { \
    fprintf(stderr, "DC-LNO residue check failed on line %d: %s\n", __LINE__, #condition); \
    return 0; \
  } \
} while (0)

static double value(size_t row, size_t k)
{
  return (row + 3.0) * (k + 7.0) / 31.0;
}

static int check_layout(OpenMXSolverInvocation *owner, int n, int pairs)
{
  int map[] = {0, 1}, species[9], orbitals[8], first[] = {0, pairs - 1};
  int neighbors[8], *lists[] = {NULL, neighbors};
  char error[256];
  OpenMXSolverResidueView view;
  const OpenMXSolverResidueInput input = {
    pairs, 1, pairs, 1, 0, 0, map, species, orbitals, first, lists
  };
  size_t rows = 0;
  for (int h = 0; h < pairs; ++h) {
    neighbors[h] = h + 1;
    species[h + 1] = h;
    orbitals[h] = h ? 1 + (n + 3 * h) % 23 : n;
    rows += (size_t)n * orbitals[h];
  }
  CHECK(openmx_core_solver_residue_create(owner, &input, &view, error, sizeof(error)));
  CHECK(view.atoms == 1 && view.atom_offsets[1] == (size_t)pairs);
  CHECK(view.pair_offsets[pairs] == rows);

  const size_t windows[] = {2, 3, 17, 127};
  for (size_t w = 0; w < sizeof(windows) / sizeof(*windows); ++w) {
    const size_t states = windows[w];
    CHECK(openmx_core_solver_residue_resize(view.owner, 0, 0, states, error, sizeof(error)));
    double *base = view.blocks[0].values;
    CHECK(base && view.blocks[0].states == states);
    size_t row = 0;
    for (int h = 0; h < pairs; ++h)
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < orbitals[h]; ++j, ++row) {
          double *p = openmx_solver_residue_row(&view, 0, 0, h, i, j);
          CHECK(p == base + row * states);
          for (size_t k = 0; k < states; ++k) p[k] = value(row, k);
        }
    CHECK(row == rows);
    /* All writes precede the readback, so overlapping rows cannot hide. */
    for (row = 0; row < rows; ++row) {
      const double *p = base + row * states;
      double sum = p[0], expected = value(row, 0);
      CHECK(p[0] == expected && p[1] == value(row, 1));
      for (size_t k = 2; k < states; ++k) {
        CHECK(p[k] == value(row, k));
        sum += p[k] / (k + 1.0);
        expected += value(row, k) / (k + 1.0);
      }
      CHECK(sum == expected);
    }
    /* A failed request must leave the previous tensor usable. */
    CHECK(!openmx_core_solver_residue_resize(view.owner, 0, 0, SIZE_MAX, error, sizeof(error)));
    CHECK(view.blocks[0].values == base && view.blocks[0].states == states);
    CHECK(base[rows * states - 1] == value(rows - 1, states - 1));
  }
  return 1;
}

static int check_residues(OpenMXSolverInvocation *owner, void *arg, double *result)
{
  const int sizes[] = {1, 2, 4, 9, 17}, pairs[] = {1, 3, 8};
  (void)arg;
  for (size_t i = 0; i < sizeof(sizes) / sizeof(*sizes); ++i)
    for (size_t j = 0; j < sizeof(pairs) / sizeof(*pairs); ++j)
      CHECK(check_layout(owner, sizes[i], pairs[j]));
  *result = 1.0;
  return 1;
}

int main(void)
{
  char error[256] = {0};
  double result = 0;
  if (!openmx_core_solver_run(1, check_residues, NULL, &result, error, sizeof(error)) || result != 1.0) {
    fprintf(stderr, "%s\n", error);
    return 1;
  }
  puts("PASS: 60 DC-LNO residue layouts, contiguous rows, contractions and overflow rollback");
  return 0;
}
