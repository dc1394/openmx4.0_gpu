# OpenMX Desktop for Windows — development branch

This directory contains a C++20 / Qt 6 desktop application and independent
scientific-file/geometry tests. It builds independently of the Linux application.

[Windows CPU ZIP](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47473282860/artifacts/15913540206) · [Windows CPU + NVIDIA ZIP](https://github.com/dc1394/openmx4.0_gpu/actions/runs/47473282860/artifacts/15912474438) · [Japanese quick start](QUICKSTART-ja.md) · [GPU setup in the GUI](GPU-CHECK-ja.md)

The Qt viewer and the complete native CPU application now build on Windows.
The calculation workflow tests the engine against OpenMX example results before
creating a CPU ZIP. The standalone viewer archive deliberately omits the engine.
Check [STATUS.md](STATUS.md) for the numerical validation state. The optional Windows CUDA package includes the native solver and an offline hardware check. The CPU-NVIDIA ZIP can run either backend immediately. Optional hardware qualification records numerical checks for the selected devices.

The requested target is Windows 11 x64, CPU and NVIDIA CUDA, MPI and multiple
GPUs, with a self-contained ZIP. The development machine specified by the user
is an i9-13900K, RTX 4070 Ti 12 GB, and 128 GB RAM.

## Build the independent core

In an x64 Native Tools Command Prompt for Visual Studio 2022:

```powershell
cmake -S desktop -B build/desktop-core -DOPENMX_DESKTOP_BUILD_GUI=OFF
cmake --build build/desktop-core --config Release --parallel 4
ctest --test-dir build/desktop-core -C Release --output-on-failure
```

The existing `modules/io` parser is reused. `KeywordFile::from_text` adds an
owning temporary-stream input for GUI buffers without converting Unicode paths
to a C runtime filename. It preserves the path-based reader's rules.

## Build the Qt application

Install a Qt 6.5+ MSVC 2022 x64 development kit for the **build machine**. This is
not an end-user dependency after deploying its DLLs and plugins.

```powershell
cmake -S desktop -B build/desktop -DCMAKE_PREFIX_PATH=C:/Qt/6.8.3/msvc2022_64
cmake --build build/desktop --config Release --parallel 4
ctest --test-dir build/desktop -C Release --output-on-failure
cmake --install build/desktop --config Release --prefix build/viewer-preview
windeployqt --release --compiler-runtime --no-translations build/viewer-preview/OpenMXDesktop.exe
```

`OpenMXDesktop.exe --smoke-test` loads the bundled upstream Methane example,
creates the window and saves `desktop-smoke.png`. This checks the GUI only;
it does not validate a calculation engine.

## Implemented in this branch

- Changing the functional selects matching CA pseudopotentials for LDA/LSDA,
  and PBE pseudopotentials for GGA-PBE/PBE0/HSE06. Release numbers, H/S valence
  partitions and open-core/core-hole suffixes are retained. A missing
  counterpart is reported instead of substituting a different partition.
- Bundled examples and newly imported species start with the official 2019
  Standard basis. Explicit bases in an existing input remain editable and are
  preserved on opening. The geometry tab offers Quick, Standard and Precise,
  using both the tabulated cutoff and orbital counts for each potential.
  New atoms without spin populations start with half the recommended valence
  charge in each spin channel. Elements/variants without a published Standard
  entry remain unassigned. Reference:
  https://www.openmx-square.org/openmx_man3.9jp/node27.html.
- OpenMX input reading through `OpenMX::io`; surgical scalar edits retain
  unedited keywords, comments and CRLF line endings; the original editor remains
  available. Geometry edits preserve fractional, Cartesian ångström or Cartesian
  bohr units for the atom coordinates.
- Atom/species/lattice tables, fixed Cartesian axes, atom insertion/removal,
  supercells; mouse rotation, zoom, pan, picking and atom movement.
- SCF, spin, SOC, Hubbard-U and collinear HSE06/PBE0 setting controls. Unsupported
  hybrid/noncollinear and hybrid/+U combinations are rejected before launch,
  following the current engine rather than suggesting that every combination
  of individually available controls is implemented.
- Fixed/variable-cell optimization and NVE/NVT/NPT keyword controls, temperature
  and pressure schedule blocks; pressure uses GPa, matching Input_std.c.
- XYZ and OpenMX `.md` random-access frame indexing, variable cells and SCF
  flags; playback; adopting a displayed final geometry as a new input.
- Create a periodic input from a CIF structure block. Choose the supplied cell or its
  primitive cell and fractional or Cartesian coordinates. The converter expands
  sites with Gemmi, assigns neutral spin populations and Standard bases, and sets
  SCF/DOS meshes for the selected reciprocal cell. Partial occupancies require an
  ordered model. CIF export uses P1.
- The native OpenMX Viewer path generator supplies high-symmetry segments in the
  selected basis. The band tab previews the input axis before SCF and loads the
  calculated eigenvalues on demand. Labels can be edited without losing a matching
  dispersion. A changed route or mesh can be compared with the original result.
- The Band/DOS settings tab edits band paths by segment, labels, DOS ranges,
  Gaussian widths, projected atoms and the shared DOS/Fermi-surface mesh.
  Band plots use cumulative reciprocal distance, labelled path breaks, separate
  collinear channels and an editable energy range in eV. Each band or spin has
  one visibility switch across all segments. CSV and PNG export
  are available.
- Numerical DOS/PDOS table plots; the upstream DOS postprocessor is built as
  `OpenMXDos.exe`. The GUI generates total and atomic/orbital-resolved tables
  in a separate results directory, and starts this stage after a successful
  engine process if DOS data exist. The portable integration test runs fcc Ca through SCF, band, total/projected DOS and Fermi-surface output.
- The MO and Fermi surface settings and viewers have dedicated tabs. They retain
  their own datasets, surfaces and cameras when using the structure trajectory.
- The GUI restores the previous input, run settings, final trajectory frame and results
  at launch. Continue reads native checkpoint files and joins the trajectory across runs.
- After convergence with MO enabled, the MO viewer opens the first HOMO and offers the actual
  HOMO−n and LUMO+n files by k point, spin and component. New inputs default to MO output off, with three occupied and three unoccupied orbitals at Gamma when enabled.
- Cube scalar fields, multiple dataset selection by orbital ID, positive/negative
  wavefunction surfaces; FermiSurfer grid input and periodic isosurfaces, with
  atomic projection weights and first-Brillouin-zone clipping.
- The calculation console opens on each run or continuation. Close it to keep working,
  and reopen it from the View menu, toolbar or Ctrl+Shift+L. The console and the
  log tab share their live history. During MPI calculations, the worker reads
  each rank’s stdout and stderr separately and writes complete lines to both
  the console and the saved log. CPU defaults to ELPA2 (ScaLAPACK is selectable),
  and NVIDIA CUDA defaults to gpusolver, including when generating a new CIF input.
- A Qt worker thread for process launch, log streaming, trajectory indexing
  and scientific completion checks. The GUI receives bounded log batches and
  complete geometry frames while remaining available for 3D interaction.
- A bundled-runtime-only launcher, a persistent output folder, input/data snapshots,
  checksums, logs, MPI/OpenMP/CUDA resource settings, and Windows Job Object
  cancellation of the owned MPI process tree. The launcher reads SCF flags, maximum
  force, time steps and physical outputs independently of the process exit code.

FermiSurfer format references: upstream `mitsuaki1987/fermisurfer`,
`docs/en/input.rst` and `src/read_file.cpp`. The surface code here is an original
marching-tetrahedra and half-space clipping implementation. No FermiSurfer
source has been copied. OpenMX `.frmsf` energies and reciprocal vectors are
interpreted in OpenMX atomic units; arbitrary third-party units must be
converted before use. Upstream mesh flag 2 and OpenMX's documented flag 3 both
denote a half-grid shift.

## Run a native calculation

The CPU runtime is built in [windows/engine](windows/engine). It uses the full
OpenMX application, MS-MPI, OpenMP, OpenBLAS, ScaLAPACK and FFTW. The GUI
stages the input and the referenced PAO/VPS tables in a private work directory.
At completion it replaces the previously generated files in the selected folder.
Input snapshots live under `OpenMX-inputs/`; other user files are preserved. It runs `openmx_cpu.exe input.dat -nt T` directly or through the
included `mpiexec -n P`. The current result includes its original input and exact run
parameters. The optimization viewer selects the last geometry; MD playback
uses the structures and cells recorded by OpenMX.

The [Windows calculation workflow](../.github/workflows/windows-calculations.yml)
builds Qt and the CPU runtime, compares energies, forces and trajectories, then
tests the combined package using a system-only PATH. A passing run publishes
`OpenMX-Desktop-Windows-x64-CPU`; see [the Japanese quick start](QUICKSTART-ja.md).
The runtime's version-2 manifest contains per-backend capabilities, executable
paths and SHA-256 digests; CPU-only packages do not advertise CUDA.
Each job checks only the capabilities it requests. No external engine is needed.

License: GPL-3.0-or-later. Bundled Qt libraries retain their own license notices.
