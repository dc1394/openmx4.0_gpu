# OpenMX Desktop for Windows — development branch

This directory contains a C++20 / Qt 6 desktop application and independent
scientific-file/geometry tests. It builds independently of the Linux application.

[Windows CPU ZIP](https://github.com/dc1394/openmx4.0_gpu/actions/runs/46263640984/artifacts/15311198863) · [Windows CPU + CUDA hardware-check ZIP](https://github.com/dc1394/openmx4.0_gpu/actions/runs/46263640984/artifacts/15311630746) · [Japanese quick start](QUICKSTART-ja.md) · [GPU setup in the GUI](GPU-CHECK-ja.md)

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
  preserved on opening; the geometry tab has a button to apply Standard.
  New atoms without spin populations start with half the recommended valence
  charge in each spin channel. Elements/variants without a published Standard
  entry remain unassigned. Reference:
  https://www.openmx-square.org/openmx_man3.9jp/node27.html.
- OpenMX input reading through `OpenMX::io`; surgical scalar edits retain
  unedited keywords, comments and CRLF line endings; the original editor remains
  available. Geometry edits explicitly write Cartesian Angstrom coordinates.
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
- CIF P1 import/export and expansion of explicit symmetry operations; ambiguous
  asymmetric units and partial occupancies are rejected rather than silently
  producing a different ordered structure. Imported structures require explicit
  basis/potential/initial population selection if neither an existing choice
  nor a published Standard recommendation is available.
- OpenMX `.Band` parser with native Hartree-to-eV conversion and separate
  collinear channels; path segment breaks; zoomable plots and CSV/PNG exports.
- Numerical DOS/PDOS table plots; the upstream DOS postprocessor is built as
  `OpenMXDos.exe`. The GUI generates total and atomic/orbital-resolved tables
  in a separate results directory, and starts this stage after a successful
  engine process if DOS data exist. The portable integration test runs fcc Ca through SCF, band, total/projected DOS and Fermi-surface output.
- Cube scalar fields, multiple dataset selection by orbital ID, positive/negative
  wavefunction surfaces; FermiSurfer grid input and periodic isosurfaces, with
  atomic projection weights and first-Brillouin-zone clipping.
- A bundled-runtime-only launcher, isolated per-run input/data snapshots,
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
creates one job directory and stages the input and the PAO/VPS tables referenced
by that input. It runs `openmx_cpu.exe input.dat -nt T` directly or through the
included `mpiexec -n P`. Each run preserves its original input and exact run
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
