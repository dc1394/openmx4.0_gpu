#include <stdio.h>
#include "openmx_unfolding_weights.h"

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

/* Rotate two states with different signed orbital contributions. Clipping
   the individual rows before the trace would give a basis-dependent sum. */
static int check_rotation(double angle)
{
  const double c = cos(angle), s = sin(angle);
  const double vectors[2][2] = {{c, s}, {-s, c}};
  const int orbitals[2] = {1, 2};
  dcomplex work[2][3] = {0};
  dcomplex *a[] = {work[0], work[0]+1}, *b[] = {work[1], work[1]+1};
  dcomplex **threads[] = {a, b};
  for (int i = 0; i < 2; ++i) {
    const double x = vectors[i][0], y = vectors[i][1];
    work[0][0].r += 2*x*x + x*y;
    work[1][0].r -= 0.5*y*y;
    work[1][1].r += 0.5*y*y;
    work[0][2].r -= x*x;
  }
  const double total = openmx_unfold_reduce(threads, 2, 2, orbitals, 2, 2.0);
  CHECK(fabs(total - 0.25) < 1e-14);
  CHECK(fabs(work[0][0].r - 0.375) < 1e-14);
  CHECK(fabs(work[0][1].r - 0.125) < 1e-14);
  CHECK(work[0][2].r == 0.0);
  return 0;
}

int main(void)
{
  CHECK(check_rotation(0.0) == 0);
  CHECK(check_rotation(0.73) == 0);

  /* A small gap to the preceding member cannot extend the full span. */
  const double energies[] = {0, -1, 0, 0.8e-7, 1.6e-7, 1};
  OpenMXUnfoldRows all = openmx_unfold_window(energies, 5, 0.25, -1.25, 0.75);
  CHECK(all.first == 1 && all.last == 5);
  OpenMXUnfoldRows group = {0, 0};
  CHECK(openmx_unfold_next_group(energies, 5, all, &group) && group.last == 1);
  CHECK(openmx_unfold_next_group(energies, 5, all, &group) && group.first == 2 && group.last == 3);
  CHECK(openmx_unfold_next_group(energies, 5, all, &group) && group.first == 4 && group.last == 4);
  CHECK(openmx_unfold_next_group(energies, 5, all, &group) && group.first == 5);
  CHECK(!openmx_unfold_next_group(energies, 5, all, &group));

  /* Each rank needs the complete pair even at a window or MPI boundary. */
  OpenMXUnfoldRows narrow = openmx_unfold_window(energies, 5, 0, 0.5e-7, 1e-7);
  CHECK(narrow.first == 3 && narrow.last == 3);
  group = (OpenMXUnfoldRows){0, 0};
  CHECK(openmx_unfold_next_group(energies, 5, narrow, &group) && group.first == 2 && group.last == 3);

  /* A spinor quartet split by numerical noise, then a resolved SOC gap.
     A rank owning just the middle rows still projects the whole quartet. */
  const double spinors[] = {0, 0, 2e-11, 4.93e-9, 4.96e-9, 1.7e-7};
  const OpenMXUnfoldRows middle = {2, 3};
  group = (OpenMXUnfoldRows){0, 0};
  CHECK(openmx_unfold_next_group(spinors, 5, middle, &group));
  CHECK(group.first == 1 && group.last == 4);
  CHECK(!openmx_unfold_next_group(spinors, 5, middle, &group));

  /* The sixfold multiplet at P in bcc Fe can span more than one unit
     of the printed energy precision. Keep a level at the cutoff separate. */
  const double iron[] = {0, 0, 3.9e-8, 4.2e-8, 4.3e-8, 4.5e-8, 8.2e-8, 1.0e-7};
  const OpenMXUnfoldRows seven = {1, 7};
  group = (OpenMXUnfoldRows){0, 0};
  CHECK(openmx_unfold_next_group(iron, 7, seven, &group) && group.first == 1 && group.last == 6);
  CHECK(openmx_unfold_next_group(iron, 7, seven, &group) && group.first == 7 && group.last == 7);

  for (int ranks = 1; ranks <= 9; ++ranks) {
    int visited[2][6] = {{0}};
    for (int rank = 0; rank < ranks; ++rank) {
      OpenMXUnfoldRows rows[] = {all, {2, 3}};
      openmx_unfold_distribute(rows, 2, ranks, rank);
      for (int spin = 0; spin < 2; ++spin) {
        group = (OpenMXUnfoldRows){0, 0};
        while (openmx_unfold_next_group(energies, 5, rows[spin], &group)) {
          for (int i = group.first; i <= group.last; ++i) {
            if (i < rows[spin].first || i > rows[spin].last) continue;
            if (i == 2 || i == 3) CHECK(group.first == 2 && group.last == 3);
            ++visited[spin][i];
          }
        }
      }
    }
    for (int i = 1; i <= 5; ++i) {
      CHECK(visited[0][i] == 1);
      CHECK(visited[1][i] == (i == 2 || i == 3));
    }
  }
  return 0;
}
