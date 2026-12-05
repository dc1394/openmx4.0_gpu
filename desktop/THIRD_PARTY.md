# Third-party components

OpenMX Desktop is distributed under GPL version 3. The bundled OpenMX DOS postprocessor is GPL-3.0-or-later. The source is on the `feature/windows-qt-desktop` branch of
https://github.com/dc1394/openmx4.0_gpu. `desktop/windows/prepare_dos.py` records
the portability transformations applied to the original DOS source at build
time. The artifact's `SOURCE.txt` identifies its exact commit.

The shared Qt 6.8.3 Core, Gui, Widgets, Network and Concurrent components are from the
official open-source MSVC 2022 x64 kit. Their license texts and third-party
attributions are included in `sources/qtbase-v6.8.3.zip` (the `LICENSES`,
`REUSE.toml` and `src/3rdparty` entries). Qt is dynamically linked; the DLLs are
not modified by this application. The complete matching Qt Base source is
included in that archive. See https://www.qt.io/licensing/open-source-lgpl-obligations
and https://code.qt.io/cgit/qt/qtbase.git/tag/?h=v6.8.3.

Microsoft runtime components copied by the Qt deployment utility retain their
Microsoft license terms. The source archive does not contain Qt or Visual
Studio development tools, which are required only to rebuild the application.

FermiSurfer input documentation was consulted for format compatibility. No
FermiSurfer code is redistributed in this application.

The separate native CPU distribution contains the repository's OpenMX engine,
Kokkos 5.2.2, the unmodified DFT_DATA19 PAO and VPS files, and the UCRT64
OpenBLAS, ScaLAPACK, FFTW and compiler runtime DLLs. Their versions and
notices are in `runtime/build-packages.txt` and `runtime/licenses`. The
matching FFTW source, MSYS2 recipe and patches are under `sources`.
The Windows CPU engine links a separate ELPA2 DLL for real symmetric and complex
Hermitian problems. It builds ELPA 2018.05.001 from the OpenMX distribution at
[revision 004edcfc](https://github.com/dc1394/openmx4.0_gpu/tree/004edcfc6717d1669b4b280b02c2332e9bc8a7f4/source/elpa-2018.05.001).
The ZIP includes these sources and its Windows alignment module in
`runtime/sources`, with the LGPL v3 text in `runtime/licenses/ELPA-LGPL-3.txt`.

Microsoft MPI comes from the MIT-licensed conda-forge build of Microsoft's
source; `runtime/mpi/SOURCE.txt` records its exact package and SHA-256.

### Optional CUDA hardware-check distribution

The Windows hardware-check ZIP adds official NVIDIA CUDA 12.8 Update 1
Windows redistributables from the [release manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json).
The package records each component's versioned URL and SHA-256 in
`runtime/cuda-components.json` and carries the component notices under
`runtime/licenses/cuda`. NVIDIA components remain under their own
[CUDA SDK terms](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html);
the graphics driver is not included.

The private verifier uses the official [CPython 3.12.10 Windows embeddable
distribution](https://www.python.org/downloads/release/python-31210/). Its
license and bundled-library notices are shipped with `validation/python`.
Neither CUDA nor CPython is required by or shipped in the CPU-only runtime.

Gemmi 0.7.3 provides the CIF space-group tables and symmetry operations. The unmodified subset from https://github.com/project-gemmi/gemmi/tree/6b9910a51c3f41bda204012bed9329aa01ba2442 is included in `third_party/gemmi` (and in `sources/gemmi` in the ZIP), with its MPL-2.0 license.

The native band-path tables and Bravais-lattice selection in src/viewer_kpath.cpp
adapt OpenMX Viewer 1.78, copyright Taisuke Ozaki and Yung-Ting Lee, under GPL
version 3. The CIF cell choices, coordinate export and reciprocal mesh defaults
follow the same version. The upstream files are [cif.js](https://www.openmx-square.org/viewer/js/cif.js),
[save_files.js](https://www.openmx-square.org/viewer/js/save_files.js) and
[brillouin.js](https://www.openmx-square.org/viewer/js/brillouin.js).
The Viewer paper is [Lee and Ozaki (2019)](https://doi.org/10.1016/j.jmgm.2019.03.013).
The paths follow [Setyawan and Curtarolo (2010)](https://doi.org/10.1016/j.commatsci.2010.05.010).
