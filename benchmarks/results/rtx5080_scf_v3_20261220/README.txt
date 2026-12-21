Adaptive SCF and five-product correction experiments, started 20 December 2026 (JST)

The timings cover complete single-point jobs, including force evaluation,
launcher overhead and output. Diagnostics, calibration, checkpoint replays
and fixed-operator microbenchmarks have separate tables. No restart was
read for the timing comparisons. See docs/ADAPTIVE_SCF_V3.md.

Environment
  One GeForce RTX 5080 (sm_120, driver 595.112.07), one job at a time
  Intel Core i9-10980XE, NVHPC 26.11, CUDA 13.5.1, HPC-X Open MPI 5
  Release CUDA application, cuSOLVER, GEMMul8 3.5.7
  e7e853b4 baseline, experimental application based on c6fb7da0
  Baseline SHA256   9b279f004d6b7dc8ae4858ec4d48bd23c0221312a8fe4ad3817921a862a972a8
  Candidate SHA256 a3d09c271a0695e9afdb4f0f64135b060423417c269175333bcf4589d623ddca

MPI and device placement
  Start nvidia-cuda-mps-control -d under a fresh CUDA_MPS_PIPE_DIRECTORY
  and CUDA_MPS_LOG_DIRECTORY for each session. Stop that server after the
  session. Use mpirun --bind-to none and --rank-prefix "bash bind N".
  Set UCX_NET_DEVICES=lo, OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1,
  MKL_NUM_THREADS=1, ulimit -s 16384. The contents of bind are

    set -eu
    n=$1
    shift
    r=$OMPI_COMM_WORLD_LOCAL_RANK
    if (( n > 9 )); then cpus=$r,$((r+18)); else cpus=$((2*r)),$((2*r+1)); fi
    export OMP_PLACES=threads OMP_PROC_BIND=true
    exec taskset --cpu-list "$cpus" "$@"

  Al32k2 and other four-rank probes use --force-small, which sets
  OPENMX_BAND_GPU_SWITCH_NUM and OPENMX_BAND_NONCOL_GPU_SWITCH_NUM to 1 in
  every arm including the references. Al108k2 and Si64k2 use eight ranks
  and automatic placement. Si216 uses eighteen ranks and two threads.
  The fp64 arm disables optional FP32, GEMMul8, cuSOLVER emulation and OA
  from the start. Ordinary final confirmation only switches precision as
  requested by OpenMX. Never force OPENMX_EIGEN_REFINE for an adaptive arm.

Timing files
  *-sessions.csv lists the input digest, MPS session index, seed, ordered
  case list before randomization, and options for tools/benchmark_scf_v3.py.
  Run that command once per session using a fresh output directory. Use
  benchmarks/inputs/adaptive/<system>.dat with --baseline, --candidate,
  --rank-prefix, --seed, --ranks, --threads 2, --scheme raw, --warmup,
  --repeats, --cases and --single-reference / --force-small as recorded.
  Supply calibration/<system>.json as --calibration if its digest is listed.
  Al32k2 uses --path 2. Other calibrated systems use --path 0.

  *-runs.csv includes every warmup (round -1). Index gives the actual order
  within each round. Time in seconds. Peak device memory is device-wide
  memory.used sampled by nvidia-smi at 250 ms. Group RSS sums processes
  and may count shared mappings repeatedly. Neither value is an exact
  maximum. Stage work counters exclude final FP64 confirmation. "first"
  is the first step of that confirmation when one occurred.

  *-summary.csv excludes warmups. A numerical violation is a converged
  calculation outside the tolerances. Missing results, uncompleted SCFs
  and errors are retained. Measurements of failed arms are descriptive
  only. No failed pair is silently removed to obtain a speedup.
  *-contrasts.csv uses candidate minus control. Units are seconds except
  for change_pct. The delay count uses trial/control >= 1.3. The 95%
  percentile interval resamples whole MPS sessions with replacement,
  20,000 draws, seed 91982. A single session cannot establish an interval.
  Use tools/summarize_scf_v3.py on all session directories for one input
  and an optional --control. "eligible" only concerns that comparison.

  Numerical thresholds are the absolute limits in benchmark_adaptive_scf.py.
  The comparison is to a converged native FP64 result within the session.
  Energy per atom and chemical potential 1e-6 Ha, force components 1e-5
  Ha/bohr, stress components 1e-6 Ha/bohr^3, electron count 1e-5, total
  and per-atom moment differences 1e-4, on-site populations 1e-4 and
  occupation eigenvalues 2e-4. Optional observables can be absent.

Calibration
  calibration/training.csv records all 2,128 cloned 1-/2-correction pairs.
  For each product count the sample command used scf.Adaptive oa,
  scf.Adaptive.OASelection sample, scf.Adaptive.Trace on and the placement
  above. One Al32k2, three Al108k2 and four Si64k2 runs per product count.
  The one-step clone has private arrays and returns its post-RR estimate
  even when a real one-step attempt would have been rejected. "post" is
  after two corrections. The unmodified trial supplies the SCF update.
  warm, path and beta separate the models. pre1 is before RR. sr and rr
  count RR groups of the clone and the two-step solve respectively.
  training-summary.csv compares the local tau/4 decisions before and after
  RR. The illustrative floor is 2^-52 * a * anorm * sqrt(l2) at the first
  projection per solve. It is neither a global bound nor a tolerance floor.
  The three JSON files are frozen outputs of tools/calibrate_scf_oa.py.
  No measurement or held-out input contributed to these fits. Independent
  timing runs of the same geometry still test in-distribution performance.

Diagnostic files
  spin.csv and spin-steps.csv cover Fe2k5, Ni4k4, Fe2h5, Al4v3slab and
  Al4v3wide. Ni4k4 replaces rmm-diish by rmm-diisk in Ni4h4.dat. All use
  four ranks, the same forced placement and trace output. shared/split/
  extended select K0/K1/K2. low1/2 use prior 0.25. fixed1/2 use that prior
  with the original response bounds. constant is K1 with a constant metric.
  interval enables the common feasible interval for orbital mixing.
  "swings" counts increases in the low-frequency magnetic residual above
  1e-12 coincident with a sign flip of its uniform component. This is a
  diagnostic and does not itself identify a change in magnetic state.

  si216-replay.csv uses the input H, X, occupations, energies and refinement
  state at four calls to openmx_eigen_refine_finish in one Si216 1e-10
  calculation. Each of 7a, 5a, 5b, 7b reloads the exact same saved data.
  The first repetition per case/label warms up the kernels. The reported
  interval covers the finish call and a device synchronization, excluding
  disk access and reloading the inputs. primary includes preparation of
  projections when needed. native counts fallback calls. These timings
  do not measure a complete SCF. si216-match.csv compares all columns of
  the thermally weighted projector. Direct subtraction and the expanded
  difference are both shown. Eigenvectors can differ by phases or rotations.

Timing arms
  screen contains the five complete randomized blocks at each of the
  three materials. The table in docs/ADAPTIVE_SCF_V3.md defines A through F.
  screen-stages.csv includes individual rank maxima and the number of
  DIISK plans requesting FP64 before the normal confirmation interval.
  al108-confirmation-tail.csv retains the printed (rounded) values around
  the transition for each Al108 run, including the three failed runs.
  Use the diagnostic files for full-precision decision data.
  cost.csv compares the observed one-correction proportion to the
  operation-count break-even estimate. h_upper conservatively counts all
  resident warm starts, even those that could not actually be reused.

  horizons is another five complete blocks for Al108. H1/H2/H3 forecast
  one/two/three steps ahead. BH2 also enables adaptive mixing. S37K-1
  and S39K-1 force a particular start while retaining all previous rows.
  L9 uses nine Pulay rows in the candidate. baseline9 uses the same
  experimental input change with the original e7e853b4 application.
  -5 and -7 specify products per partial correction, not corrections.
  verify108 is a separate study with a new MPS startup per measured
  block. There are 30 full blocks. A7, H2-7 and H2-5 all retain seven
  Pulay rows. baseline9 changes an input setting only. Its improvement
  was excluded from the attribution to the algorithm.

Input variants
  Except for Si216, start from benchmarks/inputs/adaptive/<name>.dat.
  Use the original SCF criterion 1.0e-10 unless otherwise stated.
  Al32k2T300 and Al108k2T900 set scf.ElectronicTemperature to 300 or 900 K.
  Al32k2shift changes the first Al atom’s
  Cartesian x coordinate to 0.050000000000 Angstrom from 0.025000000000.
  This input uses the Al32k2 calibration and path 2, with no refit.
  Cu4k5 sets scf.Kgrid to 5 5 5 in Cu4k4.
  Ni4k4low replaces rmm-diish by rmm-diisk in Ni4h4low.
  Al108h5 and Al108h9 change only scf.Mixing.History in Al108k2.
  A max360 suffix increases scf.maxIter from 90 to 360.

  Si216 uses benchmarks/inputs/sidia333_nc_cluster.dat with DATA.PATH
  pointing to DFT_DATA19, level.of.stdout 3, scf.maxIter 100,
  scf.criterion 1.0e-10 or 1.0e-13, scf.eigen.lib gpusolver,
  scf.Adaptive off and scf.Adaptive.Trace on. Do not use the 25-step
  limit for convergence comparisons.

Replay of fixed Si216 operators on CUDA
  Build the two excluded diagnostic targets in a native CUDA CMake build.
  Use a private empty directory on the same host with 15 GiB free.
  With the 1e-10 input above and the usual 18-rank placement, run
  diagnostics/capture_scf_si216 in place of openmx with seven products.
  The wrapper checkpoints calls 2, 8, 10 and 21 to the finish routine.
  Data include both complex input matrices, the spectra, occupations,
  temperature, chemical potential and refinement state. The snapshots
  are native, unversioned doubles for this diagnostic alone.

  With DIAG pointing to the build's diagnostics directory and SRC to
  the checkout, keep the same private MPS server and run

    export OPENMX_GEMMUL8_LOCAL_RANKS=18
    for label in 7a 5a 5b 7b
    do
      OPENMX_EIGEN_REFINE_PRODUCTS=${label%?} "$DIAG/check_eigen_refine" \
        --replay-si216 "$label" step-*.raw
    done
    python3 "$SRC/tests/compare_scf_si216.py" step-*.raw

  Replay uses one MPI rank, the full matrix and the original basis.
  Each solve recomputes the initial projections for both product counts.
  Exclude rep=0 for every operator and label. Timing starts after loading
  all data and ends after the device synchronization. The numerical check
  includes both an expanded difference and direct subtraction of the
  two Fermi-weighted projectors, in blocks of 512 rows.

Fe64 convergence diagnostics
  fe64.csv gives one row per trace run. "accepted" requires SCF
  convergence and agreement with Fe64k2max360-shared_range_fp64.
  This reference uses the experimental mixer K0R64. It is not the stock
  fp64 calculation. The latter may itself fail to converge.
  fe64-steps.csv records signed delta Uele, the internal squared norm
  at decision time, magnetization, the low-wave-number residuals and the
  mixing widths. "stable_from" is the first step from which all local
  moments stay within 1e-4 of the reference for the remainder of that run.
  fe64-local.csv retains the site values at selected steps and on exit.
  Reference moments are parsed from the rounded final populations.

  Use 8 ranks, no forced placement, the same 2 threads per rank, the
  experimental binary, scf.eigen.lib gpusolver, scf.Adaptive.Trace on.
  A plain fp64 suffix uses scf.Adaptive off. Otherwise use mixing.
  All fp64 suffixes switch off scf.fp32.enable, scf.gemmul8.enable,
  OPENMX_CUSOLVER_EMULATION and OPENMX_EIGEN_REFINE. Other traces use
  defaults. interval enables scf.Adaptive.OrbitalInterval. _range sets
  scf.Adaptive.ReleaseRatio to zero. _h2 sets ConfirmHorizon to 2.
  split and extended use scf.Adaptive.SpinMix split or extended.
  low1 and low2 additionally use scf.Adaptive.MagneticPrior 0.25.
  fixed1/2 use the low prior and MagneticFixedRange on. constant1/2
  use the fixed settings with MagneticConstantMetric on. metric1/2
  enable that metric alone with the original prior, split or extended.

  Fe64kev2 and Fe64kev3 change EveryPulay to 2 and 3 in Fe64k2max360.
  Fe64v360 changes the mixing type to rmm-diisv in Fe64k2max360.
  Fe64kerkerX, Fe64pulayX and Fe64initX start from Fe64k2 (90 steps).
  They set only scf.Kerker.factor, scf.Mixing.StartPulay or
  scf.Init.Mixing.Weight respectively to X.
  In timed tables, baselineP2 and fp64P2 mean EveryPulay 2 on the
  original e7e853b4 executable. K0, K1 and K2 use shared, split and
  extended widths. R disables release at small residuals. RH2 adds
  ConfirmHorizon 2. "low" sets MagneticPrior 0.25. The 64 suffix
  disables both mixed precision and emulated FP64.

  fe64-previous.csv records the frozen c6fb7da0 experiment's executable
  and core library from the original Fe64 study. Only the release ratio
  changed from 0.005 to 0 in the mixer. The near-zero residual threshold
  is independent of scf.criterion. K0R64 and K0R use the old executable
  in this table only, with the same precision controls as above.

  S means scf.Adaptive.ChargeScreening on. In fe64.csv the _th suffix
  denotes S, _5g denotes five products and screen2 is the squared screening
  wave number in the actual update. Only the second batch, labeled
  screened, contains this option. The remaining traces use trialB.

Binary revisions
  trialB (a3d09c27...) is the original integrated experiment.
  Its libopenmx_core.so SHA256 is
  35dbb7ad930d14f90f8d0312b91f56403cdafd35e4ae4e8b17d95abd608e0e7f.
  The split-spin screening pilot (screened) has SHA256
  b34830c8bbe6b7be1b1777a842a664f5e723f2af02ebe343e8f0285089b815d2.
  The screening extension to shared widths and nonmagnetic DIISK (screenC)
  has SHA256
  a231ab68e26710ad0fcd0a72f9c36bb9b92c14fc7d74b9316eda620b5730125c.
  Its libopenmx_core.so SHA256 is
  90e4832c3f730a1f7be321fb099e006cc237a766fe06b9fab8cc15e0099767cf.
  None of these extensions is on by default. Each timing comparison uses
  one revision throughout, as recorded in the session files.

Fe64 timing series paused on 21 December 2026
  controlsFe is a separate single-run survey. The timing series uses
  Fe64k2max360.dat, screenC, 8 ranks, 2 threads, --scheme raw,
  --reference K0R64 --single-reference --warmup 1 --repeats 2 and
  --cases baselineP2 K2R K2RS K0S K2S K2S-5. Seeds start at 965213.
  K2S-5 changes only OPENMX_EIGEN_REFINE_PRODUCTS to 5 relative to K2S.

  verifyFe-01 through verifyFe-03 completed six of 30 planned rounds.
  verifyFe-runs.csv contains 3 references, 18 warmups and 36 timed runs.
  The summary and contrasts cover only those 36 timed runs. With only
  three independent MPS startups, the estimates are preliminary.
  All eligibility flags for this series are false.

  verifyFe-partial-runs.csv holds the fourth startup separately (group 3,
  seed 965216). One reference, six warmups and five timed jobs finished.
  The operator stopped the series during round 0, index 5, K0S. Its last
  56 recorded SCF steps are in fe64-sessions/verifyFe-04/interrupted-K0S.csv.
  There is no completion time or convergence result for this job.

  fe64-sessions/ preserves the numerical JSON records and metadata with
  local paths replaced by relative paths. To reproduce the paired means
  from the repository root, set DIR to this results directory and run

    python3 tools/summarize_scf_v3.py --control baselineP2 \
      "$DIR"/fe64-sessions/verifyFe-0[1-3]

  The validator rejects incomplete sessions. Keep verifyFe-04 separate.
