#ifndef OPENMX_CORE_OPTICAL_H
#define OPENMX_CORE_OPTICAL_H
#include "openmx_complex.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* energies points to the first physical eigenvalue, in Hartree. Return the
   length of the smallest prefix containing every transition with different
   occupations and a separation <= window. Zero means no such transition.
   Invalid input returns -1. */
int openmx_optical_active_states(const double *energies, int states, double chemical_potential,
                                 double beta, double window);

/* Distribute the square of the active prefix in row-major order. The first
   ranks receive any remainder. The returned interval is half-open. */
typedef struct { uint64_t first, end; int states; } OpenMXOpticalPairs;
int openmx_optical_pairs(int states, int rank, int ranks, OpenMXOpticalPairs *range);

/* A single invocation owns both response tensors. Values are laid out as
   [conductivity/dielectric][spin][xx..zz][frequency], including slot zero
   and at least two positive frequencies for the dc extrapolation. Only the
   two spin-diagonal channels are exported in non-collinear calculations.
   points counts requested positive frequencies, stride includes padding.
   step and width are in Hartree. */
struct OpenMXSolverInvocation;
typedef struct {
  dcomplex *values;
  size_t size, stride;
  int channels, points;
  double step, width;
} OpenMXOpticalResponse;

/* Set up one zeroed response per invocation. Reinitializing replaces the
   previous view. All functions return 1 on success and 0 on invalid input. */
int openmx_optical_response_init(struct OpenMXSolverInvocation *owner, int spin_mode,
    int points, double range, double width, OpenMXOpticalResponse *response,
    char *error, size_t capacity);

/* Momentum contains x,y,z real, then x,y,z imaginary. gap is E_m - E_n.
   occupation_difference is f_n - f_m including any k-point weight. As in
   the legacy sum the derivative at m replaces it for degenerate levels.
   Calls on distinct spin channels are independent. */
int openmx_optical_add(const OpenMXOpticalResponse *response, int channel,
    const double momentum[6], double gap, double occupation_difference,
    double energy_minus_mu, double beta, int same_state);

/* Neighbors follow atom order. Offsets are zero-based and count orbital
   pairs, independent of their order in the MPI gather. The first three
   fields are [row][axis][column]. For position operators append S, each
   spin-diagonal real H, then (spinors only) each imaginary H, row-major. */
typedef struct {
  int left, right, rows, columns;
  int cell[3];
  double translation[3];
  size_t pair_offset;
} OpenMXOpticalNeighbor;

typedef struct {
  int orbitals, spin_mode, approach;
  const OpenMXOpticalNeighbor *neighbors;
  size_t blocks;
  const double *data;
  size_t elements;
} OpenMXOpticalOperators;

/* Point at the first physical entry, excluding any leading padding.
   One of the two strides must be one. All lengths count elements. */
typedef struct {
  const dcomplex *values;
  size_t size, orbital_stride, state_stride;
} OpenMXOpticalCoefficients;

typedef struct {
  OpenMXOpticalPairs pairs;
  int spin;
  double k[3], beta, mu;
  const double *energy, *occupation;
  size_t levels;
  OpenMXOpticalCoefficients coeff;
} OpenMXOpticalTransitions;

/* Synchronously process each task in [0,tasks) once, in any order. NULL
   selects serial execution. The caller owns the threading runtime. */
typedef void (*OpenMXOpticalDispatch)(int tasks, void (*work)(void *,int), void *context);

/* Accumulate one rank's pair interval at one k point. For spinors pass
   spin=0 and both diagonal channels are evaluated. Scratch belongs to
   owner and is reused across points. No concurrent calls on one owner. */
int openmx_optical_accumulate(struct OpenMXSolverInvocation *owner, const OpenMXOpticalOperators *ops,
    const OpenMXOpticalTransitions *transitions, const OpenMXOpticalResponse *response,
    OpenMXOpticalDispatch dispatch, char *error, size_t capacity);

/* Scale each rank's contribution before reduction. Extrapolate only on
   the rank holding the summed spectrum, before adding the dielectric I. */
int openmx_optical_scale(const OpenMXOpticalResponse *response, double volume,
                         double sum_weights);
int openmx_optical_extrapolate(const OpenMXOpticalResponse *response);

/* Call on the writer rank after reduction and dc extrapolation. The
   borrowed spectrum is unchanged. Return 0 with a diagnostic on failure. */
int openmx_optical_write(const OpenMXOpticalResponse *response, double hartree_ev,
    const char *directory, const char *name, char *error, size_t capacity);

/* Atom and block indices here are zero-based. Each atom's blocks form
   [block_start[a],block_start[a+1]). Convert the number of orbital pairs
   per block in place to offsets, sorted by rank then atom. Return the
   total or -1 on invalid topology/overflow. first/last are one-based
   inclusive pair ranges for MPI, both scratch on failure. */
int openmx_optical_block_offsets(int ranks, int atoms, int blocks,
    const int *atom_rank, const int *block_start, int *pairs, int *first, int *last);

/* Integrate a single neighbor block. Gradient and orbital grids use the
   same float rounding as Orbs_Grid. The sum and output are double.
   gradient[point][axis][row], orbitals[point][stride], result[row][axis][column].
   right_index is NULL for halo values already in overlap order. */
typedef struct {
  int rows, columns, samples, left_points, right_points, stride;
  const int *left_index, *right_index;
  const float *gradient, *orbitals;
  double *result;
  size_t result_size;
  double volume;
} OpenMXOpticalGridBlock;
typedef OpenMXOpticalGridBlock OpenMXOpticalGradientBlock;

/* Independent blocks may run concurrently. Return 0 before modifying the
   result on invalid input, 1 on success (including an empty overlap). */
int openmx_optical_gradient_block(const OpenMXOpticalGradientBlock *block);

/* For a position integral, leave block.gradient null. Displacements
   relative to the central atom are [left_point][x,y,z] in Bohr. The
   product of each displacement and the left orbital is formed in double,
   without materializing a three-component grid for every orbital. */
typedef struct {
  const double *displacements;
  size_t displacement_size;
  const float *orbitals;
  int stride;
} OpenMXOpticalPositionGrid;
int openmx_optical_position_block(const OpenMXOpticalGridBlock *block,
                                  const OpenMXOpticalPositionGrid *position);

/* Contiguous row-major views with one unused leading row and column.
   The real transform X is (n+1)^2. The two disjoint complex arrays are
   (2n+1)^2 each. Lengths include padding and count elements, not bytes.
   All calls return 1 on success, 0 before writing on invalid input. */
typedef struct {
  int orbitals;
  const double *transform;
  size_t transform_size;
  dcomplex *matrix;
  size_t matrix_size;
  dcomplex *work;
  size_t work_size;
} OpenMXOpticalSpinor;

/* The caller supplies X^T for the first two steps. For orbital j, first
   form columns (2j-1,2j) of H X in transposed work. After every worker
   finishes reading H, overwrite the corresponding rows of matrix with
   (X^T H X)^T. H has blocked spin indices. X maps interleaved spins to
   blocked spins. Calls for different j in the same step are independent. */
int openmx_optical_spinor_right(const OpenMXOpticalSpinor *buffers, int j);
int openmx_optical_spinor_left(const OpenMXOpticalSpinor *buffers, int j);

/* With X in its original orientation, transform one interleaved eigenvector
   (row of matrix) to a spin-blocked vector in the same row of work. */
int openmx_optical_spinor_back(const OpenMXOpticalSpinor *buffers, int state);

#ifdef __cplusplus
}
#endif
#endif
