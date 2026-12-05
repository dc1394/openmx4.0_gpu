# Windows desktop status

Base revision: d9712bdccf66630cb658eeaf96d9a9ec2d4e8aad.
Branch: feature/windows-qt-desktop. Target: native Windows 11 x64.

## Completion criteria

The requested deliverable is **not complete** until all rows below pass.

| Area | Current state | Required evidence |
|---|---|---|
| Independent input/geometry/result code | 50 native C++ cases pass; native DOS analytic regression passes | Upstream examples and analytic geometry/normalization checks |
| Qt desktop executable | Windows build, all 13 CTest entries and deployed viewer smoke test pass, including the CIF, basis and band-path regressions | [Windows build](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/job/145546926677) |
| Native CPU numerical core | Actual scalar core and host DLL build; C ABI, context lifetime and analytic Bessel checks pass | Windows UCRT64 CI run 46253672620; not the full application |
| CPU SCF and forces | Methane energy and forces match the reference with ELPA2 on one, two and four ranks and with explicitly selected ScaLAPACK on two ranks. | [Native Windows calculations](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/job/145546926744) |
| CUDA SCF and forces | FP64 cuBLAS radial quadratures for overlap/kinetic, nonlocal and VNA projector matrices, plus cuSOLVER diagonalization. Each positive-level progress line reflects a completed product on a device. The preceding package ran on the user’s NVIDIA hardware. | Automated energy and force comparisons on a physical NVIDIA GPU remain pending. |
| MPI and multiple GPUs | Native MS-MPI and CPU eigenpairs verified; cuSOLVERDn/Mg build on Windows; physical CUDA results pending | Two-rank CPU/CUDA checks and real two-GPU checks; no inference from one GPU |
| Optimization and NVE/NVT/NPT | Water relaxation, four-frame NVE and NVT, and variable-cell Si NPT pass on native Windows and Linux | Final structures, per-step cells, energies, temperatures, stress and constraints checked |
| Noncollinear/SOC/+U/hybrids | HMn collinear and Cr2 noncollinear LSDA-CA with SOC and DFT+U reproduce reference energies, forces and spin populations; hybrids unverified | Native numerical regressions for each supported physical mode |
| Bands/DOS/PDOS/Fermi surfaces | fcc Ca on Γ–X–L and primitive fcc Al on the 10-segment Viewer route. The input axis is checked against the plotted eigenvalues, including relabeling and resampling. Ca also produces total and projected DOS and a Fermi crossing. | [Deployed Qt calculation](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/job/145548480850) |
| Molecular orbitals and Fermi surface | MO is off in new inputs. The deployed GUI renders methane HOMO and LUMO+1 on the MO tab, loads binary Cube, and retains the Ca orbital when it opens the independent Fermi surface. | [Windows GUI calculation](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/job/145548480850) |
| Saved calculation and restart | A new GUI process restores input, final trajectory frame, results, log and parallel settings. The Windows engine reads the checkpoint for SCF, geometry optimization, NVE, NVT and NPT. For water, all trajectory coordinates and energies agree at the printed precision with uninterrupted runs for 4+2 NVE steps and 2+2 NVT steps using the earlier checkpoint format. User files survive reruns. | [Calculation evidence](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/artifacts/15915966713) |
| CIF to native SCF | Fm-3m Al expands to four atoms in the conventional cell and one in the primitive cell. Both generated Standard-basis inputs run with ELPA2 on two MPI ranks. The tests close and reopen the calculation console while SCF output is arriving. | [Windows integration test](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/job/145548480850) |
| Portable complete ZIP | [CPU](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/artifacts/15916435591) and [CPU + NVIDIA](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/artifacts/15915762648), including the MPI runtime and PAO/VPS data | Physical single-GPU operation was reported by a user of the preceding release. Automated numerical comparison on two physical GPUs remains outstanding. |

## Native engine work

The complete CPU executable compiles and links under UCRT64, including the
legacy C/Fortran application, the C++ core, FFTW and two block-cyclic CPU
eigensolvers. The Windows CPU default is ELPA2 (two-stage, FP64), built as
a separate DLL from the ELPA 2018.05.001 sources distributed with OpenMX.
ScaLAPACK remains available for inputs that request it. The private Microsoft
MPI runtime supports running both solvers without a system OpenMX installation.

[Windows run 46261053240](https://github.com/dc1394/openmx4.0_gpu/actions/runs/46261053240)
reproduced the methane reference on one and two ranks (−8.033540953118 and
−8.033540953075 Ha), including all forces. Water relaxation reproduced both
steps and the final force; four-step NVE and NVT regressions passed. The same
run completed four Si NPT steps; their separate `.npt.ene` file requires its
own parser. The dense eigenvector regressions now include matrices with a
known Householder rotation, both real and complex, at three block sizes on
one and two MPI ranks. End-to-end distribution tests also run the extracted
Qt application without developer tools on PATH.

[Windows and Linux numerical verification](https://github.com/dc1394/openmx4.0_gpu/actions/runs/46261600219)
also passes the NPT check using the correct ensemble file. In the four-step
water NVE run the total energy span is 3.34e-5 Ha, with frames at 0, 0.25, 0.50,
and 0.75 fs. The Si cell changes from 171.54226 to 171.42240 Å³.
The final water relaxation force is 0.01550311 Ha/bohr (test threshold 0.02).
Native MPI SCF also matches HMn (−105.382856447558 Ha) and Cr2 with
noncollinear spin, SOC and U (−174.535258909147 Ha).
These short trajectories test the implementation, not thermal equilibration.

The [portable CPU ZIP](https://github.com/dc1394/openmx4.0_gpu/actions/runs/46261600219/artifacts/15310742078)
passed the [deployed Qt test](https://github.com/dc1394/openmx4.0_gpu/actions/runs/46261600219/job/141343561884)
with a Windows system-only PATH and a Japanese input/output path. The actual
Qt job runner produced SCF, optimized and MD structures; the checks include
two MPI ranks with two OpenMP threads, selecting the displayed final frame and
returning to frame 1, plus the expected `scf-not-converged` and
`force-not-converged` outcomes when the process itself exits successfully.
The bundled **Standard-basis** methane example gives −8.2154511 Ha. The
original minimum-basis reference above is a different input.

The [Windows CUDA implementation](windows/cuda/README.md) uses cuBLAS for overlap/kinetic, nonlocal and VNA projector radial integrals and cuSOLVERDn/cuSOLVERMg for dense diagonalization. The remaining requirement is to
qualify native calculations and the portable Qt package on physical NVIDIA
devices. At least two are required to publish support for multiple GPUs.
The [CPU + NVIDIA ZIP](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/artifacts/15915762648) supports direct CUDA
launches and optional offline qualification. The [GPU-less package check](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47479534268/job/145550099226)
loads the packaged CUDA libraries, starts OpenMX from the Qt launcher and
checks its missing-device diagnosis. See the [Japanese instructions](GPU-CHECK-ja.md)
for physical testing.

## Species defaults

The 2019 manual's Quick, Standard and Precise columns are encoded for each
listed element and potential variant. New inputs and bundled examples start
with Standard. Opening an existing file preserves its explicit basis. The
geometry tab can apply any of the three presets. Changing XC switches CA/PBE families while preserving
the release and valence/core partition. The same conversion follows raw-editor
XC changes. Unknown custom potentials are preserved; a missing named CA/PBE
counterpart is reported. No recommendation is invented for unsupported entries.
Chemical elements are inferred from the basis/potential rather than arbitrary
species labels such as TM1.

## Tests

- On 2026-12-05 the deployed Qt application ran methane at every supported
  `level.of.stdout` setting. With four MPI ranks, an omitted keyword and an
  explicit 1 each produced 479 saved lines, 13 SCF residuals and no force
  breakdown. At level 2 the same input produced 1,462 lines and all five
  total-force rows in both the console and the log. All three calculations
  gave −8.2154511 Ha. Level 0 printed compact SCF residuals and a separate
  quiet restart read its checkpoint. Level −1 omitted the SCF residuals.
  The Qt stream test replays the three native matrix progress lines across fragmented writes
  and compares the visible text with the saved log. Private completion files distinguish
  single- and multi-device solves even in quiet mode. The CUDA package test checks that an
  absent device leaves the three matrix lines unmarked and the driver error visible.

- 2026-12-05. The previous Windows engine produced 14,708 one-character lines
  in the four-rank methane SCF log at stdout level 2. The same test with the
  repaired engine produced zero. The five atoms each have one row for each
  force term checked (6, 7, 8 and t). Terms 6 and 7 cover all four owner
  ranks. The host prints the summed force(8) after the MPI reduction.
  The methane energy and all force components agree with the reference.
  With the deployed Qt application, the console reopened during the four-rank
  SCF calculation and displayed all five total-force rows exactly as saved
  in the log. Neither the visible text nor the saved log contained a
  one-character line. On the GPU-less Windows runner, ordinary one- and
  four-rank CUDA launches also preserved the full device diagnostic from stderr.

- 2026-12-05. The deployed GUI reopened the console while the Al conventional
  and primitive cell SCF calculations were still running on two MPI ranks.
  The shared log received output while the window was closed. Both jobs
  converged and recorded ELPA2 in the saved execution input and `run.json`.
  The Windows engine reproduced the methane reference at −8.033540953078 Ha
  on one rank and −8.033540953067 Ha on two ranks. For the 73 × 73 real and
  complex dense tests, eigenvalue, eigenpair residual and orthogonality errors
  were below 1 × 10⁻¹³ on both rank counts.

- 2026-12-02. OpenMX Viewer 1.78 and the native generator were run independently on
  160 input cells. The Bravais variants, 1,402 labelled segments and their fractional
  endpoints agreed within 1e-7. The C++ suite contains numerical reference paths for
  25 lattice variants and a nonstandard basis for which Viewer gives no path. Automatic
  sampling uses at least two points per segment so both endpoints are present.
  The official CIF parser and the Qt converter also gave the same conventional/primitive
  atom counts for COD 1011031 (8/2), 2013551 (3/3) and 2242624 (5/5).
  The Windows solver produced 13 bands at 266 path samples for primitive Al and
  14 bands at 60 samples for Ca. The input labels matched the plotted axes in
  both cases. Al's disjoint K and U share a tick without a connecting line.
  Each band or spin has one legend switch across all path segments. The input
  and result use the same OpenMX Bohr-to-ångström conversion.

Record actual results here after running them. Exit code 0 of a process by
itself is not proof of SCF or geometry convergence. GUI smoke tests and analytic
file fixtures are not proof that native OpenMX runs or that GPU acceleration
works. Multi-GPU support needs a machine with at least two GPUs.

- 2026-11-30: The [released portable build](https://github.com/dc1394/openmx4.0_gpu/actions/runs/46330731809/job/141562053053) passed CIF source-file protection, Al CIF to two-rank SCF, Ca spectra and molecular/bulk orbital export. Maximum observed Qt event gaps in this run were 48 ms (methane SCF), 49 ms (water relaxation), 67 ms (water NVE) and 955 ms (Si NPT).
- 2026-11-30: Converted three published COD structures to OpenMX input using the native C++ core. The conventional cells retain Si₄C₄ (1011031), MgI₂ (2013551), and FeN₄ (2242624), matching the formula and Z in each CIF. In MgI₂ the rounded special position (0.3333, 0.6667, z) expands to two iodine atoms. The importer averages periodic copies of the same asymmetric site and checks reported site multiplicities. [CIF fixtures](https://github.com/project-gemmi/gemmi/tree/6b9910a51c3f41bda204012bed9329aa01ba2442/tests)
- 2026-11-30: In the [Windows deployment test](https://github.com/dc1394/openmx4.0_gpu/actions/runs/46328883089/job/141555074591), the longest observed GUI timer intervals were 52 ms in methane SCF, 53 ms in water relaxation, 61 ms in water NVE and 1130 ms in the 72 s Si NPT run. These are offscreen event-loop measurements on a hosted runner. The fcc Al CIF passed a two-rank SCF with a 2³ test mesh. The fcc Ca test checked 60 path samples, total DOS, atomic and orbital PDOS, and a Fermi-level crossing.
- 2026-11-29: MSVC 19.44 x64 Release builds the independent core and
  `OpenMXDos.exe`. Both local CTest entries pass: 28 structure/format/geometry
  cases, and Gaussian TDOS/PDOS normalization and peak checks against an
  analytic one-state fixture. The binary fixture deliberately contains CR/LF
  bytes inside a float projection, checking Windows binary-mode handling.
- 2026-11-29: Seven more native C++ cases pass for functional conversion,
  Standard initialization, valence populations, hard/soft/open-core variants,
  explicit-basis retention and custom species labels (35 cases in total).
- 2026-11-29: Windows GUI run 46253672748 passes all 12 CTest entries,
  including Standard defaults, CA/PBE changes from the selector and raw editor,
  and the deployed viewer and DOS checks. Artifact: 15307740009.
- 2026-11-29: Windows numerical-core run 46253672620 builds the real shared
  core and isolated scalar host library. The C ABI/analytic probe passes and
  objdump identifies its executable as pei-x86-64. Small-argument derivative
  roundoff is evaluated as documented in windows/core_probe/README.md; the
  production Bessel kernel and its arithmetic order are unchanged.
- 2026-11-29: GitHub Windows 2022 / Qt 6.8.3 builds the GUI. All 12 CTest
  entries pass, including the offscreen Methane window/screenshot test, the
  eight direct IO tests and the relocated package-consumer test.
- 2026-11-29: Windows CI run 46248869122 deploys the viewer, Qt platform
  plugins and app-local MSVC DLLs. With PATH restricted to Windows system
  directories, the deployed viewer opens Methane and saves its screenshot;
  the deployed DOS helper passes the same analytic TDOS/PDOS regression.
  This is an offscreen startup check, not a manual visual inspection or a
  native SCF test. The artifact is a viewer preview without calculation engines.
