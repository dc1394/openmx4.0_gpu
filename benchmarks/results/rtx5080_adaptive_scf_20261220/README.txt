Adaptive SCF single-point measurements, 20 December 2026 (JST)

Read docs/ADAPTIVE_SCF.md for the method and interpretation. Inputs are in
benchmarks/inputs/adaptive. These tests include the cost of post-checks,
fallbacks, forces and writing the usual single-point output.

Host and device
  Intel Core i9-10980XE, 18 cores, SMT enabled
  NVIDIA GeForce RTX 5080 (16303 MiB), driver 595.112.07, private MPS server
  NVIDIA HPC SDK 26.11, CUDA Toolkit 13.5.1, HPC-X Open MPI 5.0.10rc2
  CMake Release, CUDA sm_120, SERIAL core, cuSOLVER, GEMMul8 3.5.7
  Baseline e7e853b4d4c23a6bc6d9d6216c980cec82075911
  Candidate on experiment/adaptive-scf with adaptive SCF disabled by default
  Separate runtime libraries for both builds. See settings.json for SHA-256.

Launch
  One job at a time. All ranks on one host, two OpenMP threads per rank.
  mpirun --bind-to none, OMP_PLACES=threads, OMP_PROC_BIND=true
  MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, UCX_NET_DEVICES=lo
  Stack limit 16384 KiB. Bind local MPI rank r to CPUs 2r and 2r+1.
  Each condition had one warmup and five timed runs, in rotating order.
  Every run started in a fresh directory. No preload or restart input.
  The main comparison covered 12 input/layout combinations and 51
  conditions. Al108k2-8-auto-repeat is a separate series on a fresh
  MPS server using just fp64, baseline and sequential. All 1,656 MPI
  processes in the main comparison and 144 in the repeat connected to
  their MPS server. There were 54 warmups and 270 timed calculations.
  Case suffixes give ranks and routing. "auto" retains the original rules.
  "yes" lowers the band solver offload thresholds for all methods in that
  case, including the unmodified controls. "staged" also limits concurrent
  owners to two. settings.json gives the precise OPENMX_* variables.

  To reproduce a case, start MPS on the GPU, set the above environment
  and the per-case variables, then use tools/benchmark_adaptive_scf.py
  with the matching ranks, threads and modes (fp64 and baseline are
  automatic). For --rank-prefix, the launcher used the equivalent of
  "bash /absolute/path/to/bind.sh" with the following file contents.

    set -eu
    r=$OMPI_COMM_WORLD_LOCAL_RANK
    export OMP_PLACES=threads OMP_PROC_BIND=true
    exec taskset --cpu-list "$((2*r)),$((2*r+1))" "$@"

Files and units
  settings.json records the inputs, executables, core libraries, arithmetic
  limits, launcher layout and overrides. The local path of the binding
  wrapper has been replaced by its CPU placement policy.
  measurements.csv includes warmups (round -1) and timed runs (0 through 4).
  summary.csv reports medians and median absolute deviations. Worst errors
  are maxima across all comparable timed runs. A blank means unavailable
  or inapplicable. Only use speedup when it is present. It equals the
  baseline median wall time divided by that condition's median wall time.
  A normal exit is insufficient for a pass. Refer to accepted and converged.
  The control fp64 uses the original binary with optional FP32, GEMMul8 and
  cuSOLVER emulation disabled. The control off uses the candidate binary.
  residual and delta_Uele are the final printed residual and the absolute
  change in band energy (Ha). OpenMX tests its internal squared residual
  against ten times scf.criterion and prints the square root. The change
  in band energy is tested directly against scf.criterion. A blank in
  fp64_confirmation means there was no mixed-step confirmation. spin_x,
  spin_y and spin_z are the final total moment in Bohr magnetons.
  diff_* are absolute deviations from the first converged measured fp64
  result of the same case. Total energy and chemical potential are in Ha,
  energy_per_atom in Ha/atom, maximum force in Ha/bohr and maximum stress
  in Ha/bohr^3. Local and total spin are vector differences in Bohr magnetons.
  Electronic populations are counts at the precision printed by OpenMX.

  wall_s measures elapsed launcher time. rank_max_s and rank_min_s are the
  slowest and fastest ranks reported by OpenMX. Device memory includes
  other GPU users and the driver. Group RSS sums the launcher's process
  tree, including shared mappings. Both peaks are sampled every 250 ms.
  changed counts Pulay steps that used a different width. Prediction error
  is the median absolute log2 ratio of observed to previous predicted norm.
  OA counts refer to inspected k-point/spin solves, excluding k-dense pass 1.
  once and twice count locally successful checks. Added corrections, local
  FP64 replacements and whole-step retries have separate columns. The sum
  of local check times (check_rank_s) is rank-seconds, not elapsed time.
  controller_collectives and controller_payload_B count extra calls and
  logical bytes per rank in the SCF loop from step counts and diagnostics.
  They exclude setup, the underlying solver, and the cost of repeating it.
  They do not estimate traffic on the wire.

Numerical screening
  screening.csv reports independent single runs with no warmup. All use
  four ranks and two threads per rank. CPU runs use elpa2 and the same
  precision switches as fp64 on the CUDA build. The CPU baseline thus
  repeats the CPU reference. GPU runs use the "yes" settings above.
  Most pairs ran concurrently on CPU cores 8-15 and 0-7 respectively.
  No timing comparisons use these runs. Differences are relative to the
  converged fp64 control for the same input and device. A row with
  converged=1 but no converged control cannot be accepted. residual and
  delta_Uele are the SCF termination record and absolute change in band
  energy (Ha). The spin columns give the final total moment vector.
  cpu_gpu.csv directly compares GPU and CPU, with the same mode and
  initial state on each. A zero in compared means one or both runs
  did not converge. Blank errors are never a claim of zero difference.

  additional.csv contains 13 single GPU runs following the 90-step
  Fe64h2 failures. The same executables and automatic GPU policy as for
  Fe64h2-8-auto were used, with eight ranks, two threads per rank and
  no warmup. These change the mixer, the iteration limit, or both.
  None converged. No timings or physical comparisons are reported.

Grid checks
  grid.csv contains paired tests from tests/run_scf_adaptive_grid.py.
  Both calculations use sequential. The second requests an FP64 retry
  for the specified band solve. Each pair uses two threads per rank.
  Route names follow the launch section. With --replay-input (replay=1)
  the retry job receives the first job's input Fourier coefficients
  before the inverse FFT. exact_input checks bitwise equality on all
  ranks. The initial independent pairs recorded only input_rms.
  input_rms and output_rms give differences of the scalar potential
  (Ha, excluding G=0). K uses the Hartree potential from the spin sum.
  V uses the local KS potential. uniform measures the omitted component
  in electrons (K) or Ha (V). spin_rms measures the spin density difference
  for Fe in electrons/bohr^3. The estimate and tolerance are in Ha.
  Require both input_matched and within_budget. The first checks the
  input against min(1e-10 Ha, tolerance/100). The second checks the
  output against tolerance/2. The independent Al108k2 solve 8 failed
  the input check. All nine replay pairs passed both checks.

Finite-temperature model
  model.csv comes from the scf-adaptive-metal and scf-adaptive-methods
  tests with five ASan/UBSan configurations. Each row groups ten seeds.
  This standalone 64-site Hartree model uses the host LAPACK service.
  t is the hopping integral (Ha). corrections includes all OA steps.
  fp64 counts algorithmic solves, excluding the independent oracle.
  density is the largest final RMS density error (electrons/site).
  actual and projection_error are the largest RMS Hartree error and
  the discrepancy of its first-order estimate (Ha) during the run.
