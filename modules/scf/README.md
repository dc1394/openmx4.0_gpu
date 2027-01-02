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

- [screening.h](include/openmx/scf/screening.h) provides a C interface to
  the thermal charge filter. The application sets `requested` to
  `OPENMX_SCREEN_DEFAULT` when no switch is given, `OPENMX_SCREEN_EXPLICIT`
  for an explicit request or `OPENMX_SCREEN_OFF` to disable screening.
  The two enabled modes use the same eligibility and numerical checks.
  Each owner starts a cycle and marks the absolute SCF step before solving.
  Supply the weighted sums of $f$ and $f(1-f)$
  from the adopted Band occupations, together with spin degeneracy divided
  by the total k-point weight. Pass zero for the endpoint occupation when
  the spectrum is complete. The update consumes the response once per step.
  Rejected responses give zero screening and a reason counter. A zero
  filter preserves the original correction. The caller applies the native
  component limiter afterwards. The library performs no communication.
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
The tests include analytic occupation values, reference poles, search
history, singular charge fits, invalid input, callback failures, job coverage, the C ABI, and a
consumer built from a relocated install. Native OpenMX regression tests
live in `tests/run_scf_poles.py` at the repository root.
