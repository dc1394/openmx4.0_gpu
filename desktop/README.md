# OpenMX Desktop for Windows — development branch

This directory contains a C++20 / Qt 6 desktop application and independent
scientific-file/geometry tests. It builds independently of the Linux application.

**This is not a complete Windows OpenMX distribution. Native CPU/CUDA/MPI
calculation engines have not been ported or bundled. The Run control stays
disabled until a verified native runtime is present. No calculations or results
are simulated.**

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
  engine process if DOS data exist. The full SCF-to-DOS workflow remains
  unverified until native engines are available.
- Cube scalar fields, multiple dataset selection by orbital ID, positive/negative
  wavefunction surfaces; FermiSurfer grid input and periodic isosurfaces, with
  atomic projection weights and first-Brillouin-zone clipping.
- A bundled-runtime-only launcher, isolated per-run input/data snapshots,
  checksums, logs, MPI/OpenMP/CUDA resource settings, and Windows Job Object
  cancellation of the owned MPI process tree. This launcher has not yet been
  validated against native OpenMX engines.

FermiSurfer format references: upstream `mitsuaki1987/fermisurfer`,
`docs/en/input.rst` and `src/read_file.cpp`. The surface code here is an original
marching-tetrahedra and half-space clipping implementation. No FermiSurfer
source has been copied. OpenMX `.frmsf` energies and reciprocal vectors are
interpreted in OpenMX atomic units; arbitrary third-party units must be
converted before use. Upstream mesh flag 2 and OpenMX's documented flag 3 both
denote a half-grid shift.

## Required native runtime

`runtime/manifest.json` is deliberately absent from viewer builds. A completed
runtime has `format: 1`, `validation: "passed"`, `cpu`, `cuda`, and `mpi` objects
containing package-relative `path` and `sha256` fields. Each engine's `features`
must list the independently validated features required by the application.
Selected PAO/VPS files are staged from `runtime/DFT_DATA19` for each job.
The GUI offers no external executable picker or WSL execution mode.

See [STATUS.md](STATUS.md) for completed checks and remaining work. A ZIP named
`viewer-preview` is a development GUI artifact, not the requested finished ZIP.

The actual scalar C++ numerical core now also builds as Windows DLLs with
UCRT64/GCC, with a passing C ABI/analytic test. Build instructions and the
numerical error bounds are in [windows/core_probe/README.md](windows/core_probe/README.md).
This is a step toward the native CPU application; it does not enable SCF in
the viewer ZIP.

License: GPL-3.0-or-later. Bundled Qt libraries retain their own license notices.
