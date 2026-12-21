# Radeon validation of OpenMX 4.0 GPU (2026-12-15)

All 14 `-runtest` cases converged on both CPU and HIP at `fafae5d6`.
The two routes agreed within the test tolerances in every case. Against
the bundled outputs, both routes passed 7 of 14 cases. The same seven
cases exceeded tolerance on the previous build (`631484d6`).

## Test environment

The Release build used one Radeon RX 9060 XT (gfx1200), ROCm 10.1,
AMD Clang 24, Kokkos 5.2.2, Open MPI 5.0.9 and AOCL 5.2.0.
The installed `work/openmx` matched the build executable byte for byte
and loaded the core and host SIMD libraries from `work/lib`.
This run covered a single Radeon and the small suite. It did not cover
the larger suites, CUDA, MI300A or multiple GPUs.

## Numerical comparisons

Each route used four MPI ranks and four OpenMP threads per rank.
The CPU–HIP comparison covers 17 total energies across all converged
MD steps and 339 final force components. The bundled references cover
the last step of each case. Each Δ is the maximum absolute difference
in Ha for energy and Ha/bohr for force. The absolute tolerance is
`1e-7` for each quantity. The last column applies to both routes
compared separately with the bundled reference.

| Case | MD steps | CPU–HIP ΔE | CPU–HIP ΔF | CPU–ref ΔE | CPU–ref ΔF | HIP–ref ΔE | HIP–ref ΔF | Reference |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Benzene | 1 | 1.997e-12 | 1.200e-11 | 4.352e-7 | 6.627e-9 | 4.352e-7 | 6.634e-9 | Fail |
| C60 | 1 | 7.395e-11 | 1.300e-11 | 2.070e-5 | 1.269e-7 | 2.069e-5 | 1.269e-7 | Fail |
| CO | 3 | 2.800e-11 | 2.180e-10 | 6.442e-8 | 3.790e-8 | 6.439e-8 | 3.794e-8 | Pass |
| Cr2 | 1 | 1.199e-11 | 4.000e-12 | 3.231e-7 | 7.825e-8 | 3.231e-7 | 7.825e-8 | Fail |
| Crys-MnO | 1 | 1.700e-11 | 1.700e-11 | 8.871e-6 | 6.450e-10 | 8.871e-6 | 6.370e-10 | Fail |
| GaAs | 1 | 1.401e-11 | 7.000e-12 | 1.051e-5 | 5.000e-12 | 1.051e-5 | 2.000e-12 | Fail |
| Glycine | 1 | 2.004e-12 | 1.000e-12 | 5.505e-8 | 3.205e-8 | 5.505e-8 | 3.205e-8 | Pass |
| Graphite4 | 1 | 3.002e-12 | 1.000e-12 | 1.342e-6 | 1.000e-12 | 1.342e-6 | 1.000e-12 | Fail |
| H2O | 2 | 1.002e-12 | 1.000e-12 | 3.307e-8 | 8.218e-9 | 3.307e-8 | 8.218e-9 | Pass |
| H2O-EF | 1 | 9.983e-13 | 0.000e+0 | 4.264e-8 | 7.360e-9 | 4.264e-8 | 7.360e-9 | Pass |
| HMn | 1 | 2.998e-12 | 0.000e+0 | 3.930e-10 | 1.600e-11 | 3.900e-10 | 1.600e-11 | Pass |
| Methane | 1 | 4.000e-12 | 1.000e-12 | 1.050e-9 | 1.440e-10 | 1.046e-9 | 1.440e-10 | Pass |
| Mol_MnO | 1 | 5.100e-11 | 1.200e-11 | 2.632e-9 | 1.235e-9 | 2.683e-9 | 1.247e-9 | Pass |
| Ndia2 | 1 | 4.000e-12 | 0.000e+0 | 2.012e-6 | 1.214e-8 | 2.012e-6 | 1.214e-8 | Fail |

C60 had the largest difference from the bundled reference on both
routes. In the seven cases over tolerance, subtracting the change in
the atomic Hartree term `UH0` from the total energy change left at most
`4.7e-10` Ha. The force difference for C60 also exceeded tolerance.
These energy and force differences came from
[the change to the atomic Hartree integral](CODE_REVIEW_20261213_RESPONSE.md#原子hartreeポテンシャルの積分範囲)
in `06781607`. The upstream integration limits have since been restored.
Compared with the previous build on the same route, the maximum changes
were `2.80e-11` Ha and `2.20e-11` Ha/bohr on CPU, and `1.99e-12` Ha and
`2.90e-11` Ha/bohr on HIP.

### Repeating the small suite

Run from the source tree with the installed HIP binary, Open MPI on
`PATH` and a fresh output directory. The seven reference failures above
describe the historical builds. Compare current builds directly with
the references without subtracting `UH0`.

```bash
out=$(mktemp -d)
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for gpu in 0 1
do
    python3 tools/run_gpu_suites.py --binary "$PWD/work/openmx" \
        --output "$out/run-$gpu" --suite S --ranks 4 --threads 4 \
        --mpirun "$(command -v mpirun)" --map-by slot:PE=4 --together \
        --timeout 600 --env "OPENMX_GPU=$gpu" --env OPENMX_GPU_VERBOSE=1
done
python3 tools/compare_gpu_suites.py "$out/run-0" "$out/run-1" --require-converged
python3 tools/compare_gpu_suites.py "$out/run-0" --reference --require-converged
python3 tools/compare_gpu_suites.py "$out/run-1" --reference --require-converged
```

The table also includes intermediate energies. For each case, pair the
`Utot.` records in the two output files in step order and take the
largest absolute difference.

## GPU execution and regression tests

The default small suite used GPU matrix operations but logged no GPU
dense eigensolves. A second run of Cr2, GaAs and Methane set
`OPENMX_CLUSTER_GPU_SWITCH_NUM`, `OPENMX_CLUSTER_NONCOL_GPU_SWITCH_NUM`,
`OPENMX_BAND_GPU_SWITCH_NUM` and `OPENMX_BAND_NONCOL_GPU_SWITCH_NUM` to 1.
All 5,530 `magma_ozaki2` records reported `info=0`. The maximum differences
from CPU were `1.41e-11` Ha and `1.84e-10` Ha/bohr.

- All 716 CTest tests and 16 additional HIP checks passed. The GPU
  diagnostics passed 12 DC-LNO and 32 Krylov configurations. ELPA used
  two worker threads on each of eight MPI ranks.
- Spin-spiral tests included three ranks with no atoms. Noncollinear
  optical spectra on one, two and four ranks agreed to within `4.59e-10`
  of the reference peak. DFT-D2 and DFT-D3 energies on benzene differed
  by less than `8.70e-10` Ha between CPU and HIP.
- HSE06 passed the 24-point DOS comparison. The Si Wannier calculation
  converged after increasing the initial short optimization limits.
  All 100 interpolated band points agreed at output precision.
- In the SiC unfolding test, the 287 rows agreed in k-path distance and
  energy. Total weights agreed at output precision after summing over
  the 223 distinct distance–energy pairs. Orbital-resolved weights
  still differed by up to 0.0182 after grouping. The previous and
  current CPU runs differed by up to 0.0223 on the same comparison.

## SCF mixing on water

The separate H2O tests used two MPI ranks, one thread per rank, a fixed
geometry, no restart, `scf.criterion 1e-10` and a limit of 250 iterations.
All eight mixing methods converged on CPU and HIP with the adjustments
below. Maximum differences were `3.25e-10` Ha and `1.83e-9` Ha/bohr.

- Simple and Kerker reached the minimum mixing weight of 0.001 and
  failed to converge in 250 iterations on both CPU builds. Their
  printed residual histories matched between builds. With a minimum
  weight of 0.10, both methods converged on both routes.
- With a history of seven, RMM-ADIIS was unconverged at 150 iterations
  on both routes of both builds and on upstream OpenMX. With a history
  of two, HIP narrowly missed the first 150-iteration limit. On a repeat
  run with the 250-iteration limit, CPU converged in 142 iterations and
  HIP in 124. HIP iteration counts varied between runs.

These adjustments applied only to temporary inputs. The standard H2O
case used its original RMM-DIIS settings.
