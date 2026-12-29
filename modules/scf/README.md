# OpenMX SCF calculations

`OpenMX::scf` constructs continued-fraction poles for the Fermi function,
evaluates contour points and predicts the next trial chemical potential.
It also sizes mixing histories, computes charge extrapolation weights and partitions EGAC atom,
spin and pole jobs. Callers own the SCF loop,
Hamiltonian, convergence criterion and parallel execution.

The C++20 library builds independently with CMake 3.25.2 or later. It needs
no OpenMX initialization, MPI, Kokkos or device SDK. The caller supplies a
synchronous symmetric eigensolver for charge extrapolation and a generalized
symmetric eigensolver for pole expansions. LAPACK is optional for the tests.

## Build and use an installed copy

Run these commands from `modules/scf`.

```sh
cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build
cmake -S examples/poles -B build/example -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/example
./build/example/poles_example
```

Use `find_package(OpenMXScf 0.1 CONFIG REQUIRED)` and link
`OpenMX::scf`. A C consumer should enable CXX in CMake and use the C++
linker, as in [the example](examples/poles/CMakeLists.txt).

## Numerical contract

- [adaptive.h](include/openmx/scf/adaptive.h) provides a caller-owned,
  zero-initialized `OpenMXAdaptiveScf` per calculation. Set the request
  and eligibility before `openmx_scf_adaptive_begin`. Start a step before
  any mixer or solver call. Supply the normalized Fermi derivative, count
  mismatch, thermal tail and chemical potential after the occupation search.
  Sum the local response statistics across ranks before calling
  `openmx_scf_predict` once per Pulay step. Its plan targets the next solve
  for density mixing and the current solve for potential mixing.
- [orbital_response.h](include/openmx/scf/orbital_response.h) projects
  Hamiltonian secants into small Gram matrices. Reduce these before calling
  `openmx_scf_orbital_predict`. This path only controls the update width.
- [accuracy.h](include/openmx/scf/accuracy.h) shares the finite-temperature
  divided differences and first-order density error with CUDA and HIP.
  Record local trials while the original matrix can still be solved again.
  After all owners finish, sum the moments and call `openmx_scf_inspect`.
  The caller must finish any collective retry before publishing the density
  to the mixer. None of these APIs owns or retains grid or device buffers.
  See [the application notes](../../docs/ADAPTIVE_SCF.md).
- [mixing.h](include/openmx/scf/mixing.h) defines the C and C++ method identifiers
  and the rules for selecting density matrix, reciprocal density and
  Hamiltonian storage. Input, allocation and the SCF loop use the same rules.
  [mixing.hpp](include/openmx/scf/mixing.hpp) calculates density, reciprocal
  and Hamiltonian history sizes for the eight native mixing methods.
  `mixing_layout` rejects invalid dimensions before forming native integer
  counts. `restart_pulay_start` advances the Pulay start only for a small
  squared residual and an unchanged initial start. Call it after verifying
  a restart from a later MD step. Apply any live keyword changes afterwards.
- [gram.hpp](include/openmx/scf/gram.hpp) computes the DIIS matrix of
  weighted complex residuals. Use one `ResidualGram` per grid and history.
  Its product callback adds either the full local matrix or the dot products
  with the newest column. The sum callback reduces that buffer exactly once,
  including when the local point count is zero. Neither callback is retained.
  A consecutive step can reuse the reduced block when the layout is unchanged
  and the active subspace stays the same size or grows by one. Replacing the
  grid also resets the cache, even when the new dimensions match.
- [difference_history.hpp](include/openmx/scf/difference_history.hpp) stores
  a window of one real component of a Pulay history for precision studies.
  `DifferenceHistory<double>` keeps adjacent differences in double precision.
  `DifferenceHistory<float>` scales each difference by its own peak magnitude
  before storage. Both keep the newest row and reconstruct older rows in
  double precision. Give each MPI partition and component its own instance.
  A callback may read the scratch row only during the call. Clear the window
  before a change of Hamiltonian, even if the new grid has the same shape.
  The ordinary mixer keeps its original double precision storage.
- [poles.hpp](include/openmx/scf/poles.hpp) provides the owning
  `openmx::scf::PoleExpansion`. Its zero-based read-only spans expire on
  destruction, move or assignment. Construction rejects invalid arguments
  and reports eigensolver errors with exceptions.
- [poles.h](include/openmx/scf/poles.h) provides the same implementation to C.
  Pair `openmx_scf_poles_create` with `openmx_scf_poles_destroy` and borrow
  the tables with `openmx_scf_poles_view`. Failed creation returns a null
  pointer and optionally fills a diagnostic buffer.
- For `p` original poles the callback solves a problem of order `2*p` with
  column-major storage. Return ascending eigenvalues and B-normalized
  eigenvectors in columns, equivalent to LAPACK DSYGV with ITYPE 1, JOBZ V
  and UPLO U. Return zero for success. The callback owns no input buffers.
  [The LAPACK test](tests/test_lapack.cpp) shows the interface.
- `OPENMX_SCF_FERMI` gives the unscaled thermal poles. Cluster2 adds a
  zeroth moment to the density table and two moments to a separate energy
  table. EGAC adds a zeroth moment. Its analytic-continuation variant replaces
  the nearest thermal pole with six terms. Always use the returned counts.
  Use `openmx_scf_point` with chemical potential in Hartree and inverse
  temperature in inverse Hartree. Use the same positive inverse temperature
  when constructing and evaluating Cluster2. Thermal values are dimensionless
  before evaluation. Moment positions and weights already carry their units.
- [chemical.h](include/openmx/scf/chemical.h) takes one zero-initialized
  `OpenMXScfMuHistory` per search, retained across SCF iterations. The
  residual is the computed electron count minus its target. SCF iterations
  and trials start at one. Use `openmx_scf_mu_seed` for an externally chosen
  first step. Histories are mutable and must be private to each search.
- [charge.hpp](include/openmx/scf/charge.hpp) exposes
  `openmx::scf::ChargeExtrapolator`. Pass the previous coordinate vectors
  newest first, each with the same length, units and component order as
  the current vector. The solver overwrites the symmetric Gram matrix
  with orthonormal eigenvectors in columns. The optional perturbation
  callback runs once per upper triangle element, including the diagonal.
  Eigenvalues smaller than 1e-15 in absolute value contribute zero to
  the pseudoinverse. A nonfinite result, any weight above 10 in magnitude,
  or a sum differing from one by more than 0.001 selects the latest
  density alone. A solver error throws. Use `latest(depth)` during warmup.
  The returned weights borrow the workspace until its next use.
- EGAC jobs use one-based atoms and zero-based spins, poles and MPI ranks.
  The pole varies fastest. Empty ranks own no work. Independent expansions
  can be built concurrently if the eigensolver supports concurrent calls.
  Reading tables and advancing the history allocate no memory.

## Verification

Enable `-DOPENMX_SCF_TEST_LAPACK=ON` for real LAPACK comparisons and
`-DOPENMX_SCF_SANITIZERS=ON` for ASan and UBSan with Clang or GCC.
The LAPACK tests include a 64-site finite-temperature metal. Thirty external
potentials are tested with both density and potential mixing. The test uses
the production controller, a small all-column OA solver and a separate FP64
diagonalization to compare projected errors and converged densities.
The `scf-adaptive-methods` test holds the nominal width schedule or OA
correction count fixed in turn to separate their effects at 0.060 Ha.
The tests include analytic occupation values, reference poles, search
history, singular charge fits, invalid input, callback failures, job coverage, the C ABI, and a
consumer built from a relocated install. Native OpenMX regression tests
live in `tests/run_scf_poles.py` at the repository root.
