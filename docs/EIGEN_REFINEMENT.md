# Partial Ogita–Aishima refinement on GPUs

**Experimental branch.** The correction became faster on the RTX 5080,
but all four paired runs to convergence at `scf.criterion 1e-13` took
longer overall. The five-product implementation remains off `main`.

The CUDA and HIP dense cluster and band solvers can start from FP32
eigenvectors or the previous SCF step's basis. Both use the same correction
formula in [openmx_eigen_refine_math.h](../source/openmx_eigen_refine_math.h).
The device policy for enabling refinement, the number of correction steps
and the final FP64 confirmation are unchanged.

## Reusing two projections

Write the basis as $X = [X_r\ X_c]$ with $m$ requested columns in $X_r$
and $q=n-m$ remaining columns in $X_c$. Let $Y=AX_r$, $S=X^H Y$ and
$G=X^H X_r$. Taking the adjoint of the bottom $q$ rows gives both
projections for the complementary rotation

$$
Y^H X_c = (X_c^H Y)^H = S_{cr}^H, \qquad
X_r^H X_c = (X_c^H X_r)^H = G_{cr}^H.
$$

The identities hold even for a nonorthogonal starting basis. With
$R=I_{:,1:m}-G$, each thread processing a complementary row $i$ and
requested column $j$ computes both coefficients

$$
E_{ij} = \frac{S_{ij}+\lambda_j R_{ij}}{\lambda_j-\lambda_i}, \qquad
E_{ji} = \frac{\overline{S_{ij}}+\lambda_i\overline{R_{ij}}}{\lambda_i-\lambda_j}.
$$

Rotation requires a gap strictly greater than the refinement threshold
and an occupation difference of at least $10^{-12}$. Other pairs use
$R_{ij}/2$ and its conjugate. The thread writes the reverse coefficient
into the former $Y$ workspace before replacing its own entry of $G$.
No temporary transpose or additional device allocation is needed.
The solver updates $X_c$ first, then uses the updated basis to correct $X_r$.

With complement rotation enabled this leaves three projections and two
updates per correction. A warm prepare can perform the first three products
in advance. Rayleigh–Ritz work is counted separately. Full-column refinement
and disabled complement rotation already used four main products.

For complex data the main work changes from $8(4n^2m+3nmq)$ to
$8(4n^2m+nmq)$ FLOP per correction. At $n=5616$, $m=1987$ that saves
about $6.48\times10^{11}$ FLOP (21.76%). This percentage applies only to
the listed products.

## A cluster crossing the cutoff

Rayleigh–Ritz groups consecutive eigenvalue estimates separated by at most
30 times the first correction threshold. If a group with significant
occupation extends beyond the last requested column, diagonalizing only
its retained part can change the density. The host now reads one additional
eigenvalue in the existing transfer to detect this case. It invalidates the
warm basis and lets the caller solve the preserved Hamiltonian in FP64.
At `level.of.stdout 2` the diagnostic contains
`refinement cutoff at column ... splits an occupied cluster`. A group of
empty states can still cross the cutoff.

For a narrow complement the INT8 BLAS kernel can read padded rows of the
packed GEMMul8 operands. The bridge clears a fresh scratch allocation once
on the owning BLAS stream, including when the cache grows. Subsequent cache
hits reuse it without another fill. Failed initialization leaves the cache
empty.

## Regression checks

Run `python3 tests/run_eigen_refine_faults.py --sanitize` for the host
reference and fallback tests. The reference forms both reverse products
directly and compares all columns after two corrections. It covers real and
complex data, warm and cold starts, one requested or one remaining column,
and disabled complement rotation. It also checks the GEMM count, buffer
boundaries and preservation of the FP64 input on failure.

On NVIDIA hardware, `GPU_ARCH=120 python3 tests/run_eigen_refine_guards_gpu.py`
checks the OpenACC correction at the occupation and gap thresholds as well
as the validity reductions. Set `GPU_ARCH` to the target compute capability.

For a configured CUDA or HIP build the optional GPU diagnostic links the
same solver objects as OpenMX. It uses a Householder reflector $Q=I-2vv^H$
to construct $Q\,\mathrm{diag}(\lambda)Q^H$ and its exact density directly.
It checks real and complex matrices, a partially occupied pair, a perturbed
warm start, a single remaining column and preservation of the input when
the pair crosses the cutoff. Run the diagnostic on a single GPU with
the default partial refinement settings.

```sh
build=build/cuda  # or the configured HIP build directory
cmake --build "$build" --target check_eigen_refine
"$build/diagnostics/check_eigen_refine"
OPENMX_EIGEN_REFINE_UNBLOCKED=0 "$build/diagnostics/check_eigen_refine"
OPENMX_GEMMUL8_DISABLE_D=1 OPENMX_GEMMUL8_DISABLE_Z=1 "$build/diagnostics/check_eigen_refine"
```

## RTX 5080 validation, 2026-12-20

The reference was `e7e853b4`. Its CUDA and HIP refinement sources match
those in `8b2110c1`, the revision in the proposal. Both builds used
NVIDIA HPC SDK 26.11, CUDA 13.5.1, GEMMul8 3.5.7 and `sm_120`. These are
CUDA measurements. The HIP application and diagnostic were compiled for
`gfx1200` without access to an AMD GPU.

### Fixed-input comparisons

The comparison used the production refinement routines and identical
inputs. The density in the orthonormal basis is $P=X_r\,\mathrm{diag}(f)X_r^H$.
Individual eigenvectors can change phase or rotate within a degenerate
subspace even when its density agrees.

- For 30 real symmetric and 30 complex Hermitian random problems
  ($n=192$, $m=128$, two corrections), the largest elementwise difference
  in $P$ with default GEMMul8 was $1.12\times10^{-16}$ or less. Each
  implementation agreed with a separate FP64 diagonalization to within
  $1.23\times10^{-15}$.
- The extended set had 112 regular cases, including uneven sizes, warm
  starts and near-degenerate pairs. Maximum density differences from the
  reference were below $4.5\times10^{-16}$ across unblocked GEMMul8,
  blocked GEMMul8 and native FP64 products. Full-column and disabled
  complement controls returned identical eigenvalues and basis entries.
- Six additional stress cases deliberately cut through a partially occupied
  pair separated by $2\times10^{-6}$ Ha. Both seven and five products alone
  gave a maximum density error of about 0.003 against an independent FP64
  solve. All six cases triggered the new guard. The Hamiltonian was intact
  and the native FP64 retry reduced the maximum difference to
  $1.8\times10^{-12}$.
- NVIDIA Compute Sanitizer reproduced uninitialized reads in the original
  INT8 products for $n=67$, $m=66$. The new scratch initialization passed
  `initcheck` on this case and `memcheck` on partial, full and fallback
  cases.
- In the analytic GPU diagnostic above, the largest elementwise density
  error with default products was $8.41\times10^{-15}$ or less. Both the
  real and the complex cutoff tests preserved the FP64 input.

### Silicon cluster

The input was [sidia333_nc_cluster.dat](../benchmarks/inputs/sidia333_nc_cluster.dat).
Replaying the same Hamiltonians from steps 2–24, each build carried its
own basis through 17 warm starts. There were 46 corrections and 322 versus
230 main GEMMs. The comparison included all 1,987 returned columns and
recomputed occupations for 864 electrons at every step. Across the 23
steps the maximum absolute differences were $2.50\times10^{-16}$ Ha for
eigenvalues, $1.67\times10^{-15}$ for density matrix elements and
$2.26\times10^{-16}$ Ha for energy-weighted density matrix elements
(rounded up).

For timing, three saved inputs (steps 2, 8 and 21) were run in two batches
per build in reversed order, discarding the first of eight calls per input
and batch. The timer covered the two corrections, including all projections
and Rayleigh–Ritz, with device synchronization at the boundaries. The
FP32 solve and restoration of the input were outside the timed interval.

| Median of 14 calls per input | Seven products (ms) | Five products (ms) |
| --- | ---: | ---: |
| Step 2, fresh FP32 basis | 246.69 | 198.29 |
| Step 8, warm basis | 240.97 | 191.21 |
| Step 21, warm basis | 241.56 | 191.85 |
| All 42 calls | 242.99 | 192.52 |

The median time fell by 20.77%. On these three inputs the largest
elementwise difference in $P$ between builds was $2.23\times10^{-16}$
or less. Both builds agreed with native FP64 diagonalization to within
$1.22\times10^{-13}$ in $P$. Individual intermediate eigenvalues differed
from that FP64 reference by up to $2.16\times10^{-6}$ Ha in both builds.
Equal-occupation groups can remain mixtures of FP32 eigenvectors until
the final FP64 solve.

### End-to-end comparisons

The Si runs used a Core i9-10980XE with 18 MPI ranks and two OpenMP
threads per rank, one physical core and its SMT sibling per rank, one
BLAS thread and a single RTX 5080 shared through MPS. Each calculation
started in a separate directory without a restart. The time is the
maximum rank time from `Total Computational Time`. The paired runs used
both execution orders.

The unmodified Si input stops after 25 steps before satisfying
`scf.criterion 1e-13`. This fixes the work for timing. Both builds entered
FP64 confirmation at step 25. Across six pairs the median total fell from
98.587 to 97.807 s (0.79%) and the median diagonalization time fell from
23.695 to 22.773 s (3.89%). All six pairs finished faster, saving
0.366–1.857 s each.

For these capped runs the maximum paired differences in total energy
and force components were $10^{-12}$ Ha and $10^{-12}$ Ha/bohr. Of
12,703,392 density entries in each final restart, the maximum absolute
difference was $2.51\times10^{-11}$ or less. Repeats of the same build
also differed by up to $2.69\times10^{-11}$. Intermediate SCF trajectories
are sensitive to rounding. For example, the maximum paired difference in
band energy during iteration was $5.54\times10^{-6}$ Ha, compared with
$1.30\times10^{-5}$ Ha between runs of the original build.

### Convergence and adoption decision

For the convergence checks, the limit was raised to 100 steps and
`level.of.stdout` to 3. Each completed run reported convergence in both
stdout and the `.md` trajectory. The [paired measurements](../benchmarks/results/rtx5080_eigen_refinement_20261220.csv)
record the FP64 start step, final energy change, total energy, maximum
force and restart density differences, and times. The table summarizes
only completed pairs from the final builds.

| Si216 condition | Pairs | Seven products (s) | Five products (s) | Change in median time |
| --- | ---: | ---: | ---: | ---: |
| 25-step cap, `1e-13`, unconverged | 6 | 98.587 | 97.807 | −0.79% |
| Converged, `1e-13` | 4 | 122.437 | 139.439 | +13.89% |
| Converged, `1e-10` | 1 | 104.256 | 103.022 | −1.18% |

At `1e-13`, the original solver took 31–34 steps including 2–3 in FP64
confirmation. The experimental solver took 30–33 steps including 3–6
in FP64 confirmation. No occupied-cutoff fallback occurred. The maximum
paired differences were $2\times10^{-12}$ Ha in total energy,
$10^{-12}$ Ha/bohr in force components and $2.02\times10^{-11}$ in
restart density entries. The cost of extra FP64 steps can outweigh the
savings in the partial corrections. The single converged pair at
`1e-10` is insufficient to establish a general speedup.
