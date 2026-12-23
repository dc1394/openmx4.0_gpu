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
  Start from benchmarks/inputs/adaptive/<name>.dat.
  Use the original SCF criterion 1.0e-10 unless otherwise stated.
  Al32k2T300 and Al108k2T900 set scf.ElectronicTemperature to 300 or 900 K.
  Al32k2shift changes the first Al atom’s
  Cartesian x coordinate to 0.050000000000 Angstrom from 0.025000000000.
  This input uses the Al32k2 calibration and path 2, with no refit.
  Cu4k5 sets scf.Kgrid to 5 5 5 in Cu4k4.
  Ni4k4low replaces rmm-diish by rmm-diisk in Ni4h4low.
  Al108h5 and Al108h9 change only scf.Mixing.History in Al108k2.
  A max360 suffix increases scf.maxIter from 90 to 360.

  Si216nc10 and Si216nc13 adapt benchmarks/inputs/sidia333_nc_cluster.dat with DATA.PATH
  pointing to DFT_DATA19, level.of.stdout 3, scf.maxIter 100,
  scf.criterion 1.0e-10 or 1.0e-13, scf.eigen.lib gpusolver,
  and scf.Adaptive off. Only the diagnostics use scf.Adaptive.Trace on.
  Do not use the 25-step limit for convergence comparisons.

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

Fe64 timing series, 21–22 December 2026 (JST)
  controlsFe is a separate single-run survey. The timing series uses
  Fe64k2max360.dat, screenC, 8 ranks, 2 threads, --scheme raw,
  --reference K0R64 --single-reference --warmup 1 --repeats 2 and
  --cases baselineP2 K2R K2RS K0S K2S K2S-5. Seeds start at 965213.
  K2S-5 changes only OPENMX_EIGEN_REFINE_PRODUCTS to 5 relative to K2S.

  verifyFe-01 through verifyFe-03 and verifyFeR-04 through verifyFeR-15
  completed 30 rounds in 15 independent MPS sessions. The rerun used the
  original binaries, shared libraries, input and randomization schedule.
  verifyFe-runs.csv contains 15 references, 90 warmups and 180 timed runs.
  All 285 completed and passed the numerical checks. The summary and
  contrasts cover only the 180 timed runs. Each bootstrap sample keeps
  the two rounds from a given session together.

  verifyFe-partial-runs.csv holds the fourth startup separately (group 3,
  seed 965216). One reference, six warmups and five timed jobs finished.
  The operator stopped the series during round 0, index 5, K0S. Its last
  56 recorded SCF steps are in fe64-sessions/verifyFe-04/interrupted-K0S.csv.
  There is no completion time or convergence result for this job. All
  records from the interrupted session are excluded from the estimates.
  verifyFeR-04 repeated the full session with a new MPS server and the
  same seed, including the FP64 reference and all six warmups. Its group
  number 3 is local to the complete series. Do not join the two files
  by group number or seed.

  fe64-sessions/ preserves the numerical JSON records and metadata with
  local paths replaced by relative paths. To reproduce the paired means
  from the repository root, set DIR to this results directory and run

    python3 tools/summarize_scf_v3.py --control baselineP2 \
      "$DIR"/fe64-sessions/verifyFe-0[1-3] "$DIR"/fe64-sessions/verifyFeR-*

  The validator rejects incomplete sessions. Keep verifyFe-04 separate.

Al32 timing series, 22 December 2026 (JST)
  verify32 uses screenC and Al32k2.dat. Each of 15 MPS startups includes
  a native FP64 reference, one warmup per arm and two randomized rounds
  of baseline, A7, A5, B7, B5 and F5. The six arms use the same four
  MPI ranks, two OpenMP threads and forced GPU placement. Seeds run
  from 933901 through 933915. F5 uses the frozen Al32k2 calibration with
  --scheme raw --path 2. No screening run enters these 30 paired rounds.
  The timing samples are independent of calibration and screening. The
  geometry is unchanged. All 285 jobs passed the numerical checks.

  Recompute the comparisons from the portable records with

    python3 tools/summarize_scf_v3.py --control baseline "$DIR"/al32-sessions/*
    python3 tools/summarize_scf_v3.py --control B5 "$DIR"/al32-sessions/*

Additional inputs, 22 December 2026 (JST)
  hold-sessions/<system> contains the full records of 14 input checks
  with screenC. These include variations of temperature, k-point mesh,
  initial moments, geometry and vacuum thickness, plus previously studied
  controls. Each input has one MPS session, a native FP64 reference, one
  warmup per arm and two randomized rounds (five for Ni4h4). Report these
  as screening measurements only. There is no bootstrap interval here.

  hold-sessions.csv, hold-runs.csv, hold-summary.csv and hold-contrasts.csv
  cover the 13 inputs with a converged reference. Of the 193 timed runs,
  168 passed. Nine did not converge. The other 16 converged to a different
  magnetic state in Ni4k4low. These count as numerical violations in the
  tables. A run can fail several physical checks at once. Do not count
  the same run twice. Failed comparisons have no speedup estimate.

  For FePt4k3 the reference and all six arms reached the iteration limit.
  hold-unconverged-reference.csv records all 19 jobs, including the 12
  timed jobs, with the final printed residual and absolute change in band
  energy. The run validator rejects this session for paired comparisons.
  Its raw data are in hold-sessions/FePt4k3.

  To reproduce the Ni4k4low comparisons, for example, run

    python3 tools/summarize_scf_v3.py "$DIR"/hold-sessions/Ni4k4low

Initial magnetization and precision in Ni4
  ni-states.csv covers 36 independent starts with screenC, four ranks,
  --force-small and scf.Adaptive.Trace on. Each configuration has one
  mixed seven-product run and one native run. Native sets scf.fp32.enable
  and scf.gemmul8.enable off, OPENMX_CUSOLVER_EMULATION=0 and
  OPENMX_EIGEN_REFINE=0. Both use the corresponding fp64 control in
  hold-sessions for their input. The label identifies the mixing options
  in tools/benchmark_scf_v3.py. A7 uses the original mixer in both modes.
  ni-moments.csv gives the total and four local spin moments from the
  1,600 SCF iterations. The final reference checks use the output file.

  At 8.1/7.9 initial occupations, A7, K0S, K2S and K2RS passed in both
  modes. K0, K1, K1S, K1RS, K1constant, K2, K2low and K2fixed converged
  to a different magnetic state in both modes. At 8.4/7.6 the six arms
  A7, K0, K0S, K1constant, K1S and K2S passed in both modes.

Si216 stopping diagnostics
  Use screenC, 18 ranks, two threads, gpusolver, scf.Adaptive off and
  scf.Adaptive.Trace on. The input parameters match Si216nc10/13.dat
  apart from the system name. Each criterion has a native reference and
  four pairs with automatic confirmation, in order 7a 5a 5b 7b 5c 7c 7d 5d.
  Two more pairs per criterion ran in a separate MPS session with
  scf.Adaptive.ConfirmStart 28 at 1e-13 (7a 5a 5b 7b), then 22 at 1e-10
  (5a 7a 7b 5b). The initial 1e-13 launch at stdout level 1 lacked the
  printed convergence record. We repeated that series from the reference
  at level 3 and included only level 3 jobs.

  The case suffix is the exponent magnitude, requested confirmation step
  (0 means automatic), then the product count and pair letter or ref.
  si216.csv includes elapsed time, rank times, first confirmation, last
  iteration and the number of steps from first confirmation through exit
  (F). dE is for the entire system, dF is the largest component difference,
  dDM is the largest absolute difference over all saved density entries
  from the 216 restart files, and relDM uses the Frobenius norm. Headers,
  atom ordering and grid must match. si216-checks.csv gives per-atom
  energy differences and the other physical checks against the native
  reference for that criterion. No stress was requested.

  si216-trace.csv is the iteration log. si216-pairs.csv identifies the
  first different value or decision on the common prefix, including
  repeats with the same product count. An empty step indicates no change
  in that prefix. Final differences are reported for matched letters with
  different product counts only. These trace runs have no timing warmup
  and are separate from timing trials.

Follow-up timings
  These runs use screenC and a new MPS server per session. Each numbered
  session contains one reference, one warmup per arm and two timed rounds
  in separately randomized order. The summary and contrasts use the timed
  rounds. The runs table preserves the reference and warmups as round -1.
  Each row in the sessions table gives the input, program hashes, seed and
  placement. The corresponding metadata.json and runs.json are stored in
  extra-sessions with portable paths. To repeat the comparisons use

    python3 tools/summarize_scf_v3.py "$DIR"/extra-sessions/verifyHot-??

  For direct comparisons such as K0S and K0S-5, add --control K0S.
  Resample complete MPS sessions for the 95% intervals. No measurements
  from hold were pooled with these runs.

  verifyHot-01 through verifyHot-15 use Al108k2T900.dat at 900 K, eight
  ranks, seeds 973501 through 973515 and a native fp64 reference. Use
  --scheme raw --single-reference --warmup 1 --repeats 2 and
  --cases baseline K0 K0S K0S-5. K0 changes the mixing width, K0S adds
  charge screening and K0S-5 also selects five products.
  All 195 runs including references and warmups passed.

  verifySi10-01 through verifySi10-15 use Si216nc10.dat at 1e-10 Ha,
  18 ranks, seeds 975001 through 975015, a native fp64 reference and
  --cases baseline A7 A5. Use the same randomized timing protocol as
  verifyHot. scf.Adaptive.Trace is off, the confirmation start remains
  automatic and no adaptive mixing is enabled. All 150 runs passed,
  including the 15 references and 45 warmups. Each of the 90 timed
  jobs used 25 SCF steps, including two final confirmation steps.

  verifySi13-01 through verifySi13-15 use the same procedure at 1e-13 Ha
  (Si216nc13.dat, seeds 976001 through 976015). All 150 jobs passed.
  The longest A5 run, 201.87 s in the second session, is retained.
  The 95% interval for A5 minus A7 includes zero at this criterion.

  si216-timing-pairs.csv groups the 60 timed triples by criterion, session
  number (1 through 15) and round (0 or 1). before counts iterations
  preceding final confirmation. confirmation counts iterations from the
  first confirmation through the last SCF step. Differences are A5 minus
  A7. For the descriptive fit in docs/ADAPTIVE_SCF_V3.md, filter to 1e-13
  and regress diff_wall_s on an intercept, diff_before and diff_confirmation
  by ordinary least squares. No adjustment is made to the measured timings
  or to the bootstrap comparisons.

  verifyCold-01 through verifyCold-15 use Al32k2T300.dat at 300 K, four
  ranks, --force-small, seeds 973301 through 973315 and the options and
  arms of verifyHot. All 195 runs passed. Compare K0 to K0S to isolate
  charge screening, then K0S to K0S-5 to isolate the product count.

  verifyAF-01 through verifyAF-15 use Fe2h5af.dat, four ranks,
  --force-small, seeds 970801 through 970815, the native fp64 reference
  and --cases baseline A7 K0 H2-7 H2-5. The two sites start with opposite
  spins. The numerical checks include both moments. All 240 runs passed.
  Both H2 arms entered final confirmation at step 18 and stopped at
  either 23 or 46. Report all 30 timed runs per arm, including both
  stopping steps, in the paired comparison.

  verifyNi-01 through verifyNi-15 use Ni4h4.dat with RMM-DIISH, 600 K,
  four ranks, --force-small, seeds 971601 through 971615 and the native
  fp64 reference. The arms are baseline A7 K0 interval. All references
  passed. In the 120 timed runs, baseline reached the limit 15 times
  and A7 reached it 11 times. All other timed runs passed. An additional
  19 warmups did not converge. verifyNi-unconverged.csv records the
  printed final residual and band energy change for these 45 runs.
  Round -1 denotes warmups. The summary includes time to the limit.
  Only K0 and interval have a complete valid paired time comparison.

  verifyShift-01 through verifyShift-15 use Al32k2shift.dat, four ranks,
  --force-small, --path 2, the original calibration/Al32k2.json, seeds
  971801 through 971815 and --cases baseline A5 B5 F5. All 195 jobs
  passed. F5 used only one correction in 5,516 out of 5,520 inspected
  solves, but the interval for F5 minus B5 crosses zero.

  The 10 verification series used 165 MPS startups, 165 references, 735
  warmups and 1,320 timed jobs. The 26 timed and 19 warmup failures all
  reached the SCF limit in verifyNi. The pooled count excludes the early
  screening runs, the interrupted Fe64 startup and the changed-spin pilot.
  The saved executables use the same atomic Hartree integration limits
  as each other. They predate the change in main commit 4bcc6dbf.
  Use the matched references when comparing physical quantities.

Changed initial magnetic moment in Fe64
  fecheck is one MPS session, seed 972701, 8 ranks, Fe64k2low.dat,
  --reference K0R64 --single-reference --warmup 1 --repeats 2
  --cases baseline baselineP2 K0S K2S K2S-5 K2S64. K2S64 uses native
  precision with the same mixing options as K2S. Only the initial spin
  populations differ from Fe64k2max360.dat. Keep this pilot separate
  from verifyFe. The native K0R64 reference agreed within the physical
  tolerances with all 15 references from verifyFe.

  baseline converged at 327 steps during warmup and failed at 360 in
  both timed rounds. fecheck-unconverged.csv records the final residual
  and energy change for both runs. The other 17 jobs all passed. No
  bootstrap intervals are computed for a single MPS session. For example

    python3 tools/summarize_scf_v3.py --control baselineP2 "$DIR"/extra-sessions/Fe64k2low
