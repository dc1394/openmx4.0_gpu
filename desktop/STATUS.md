# Windows desktop status

Base revision: d9712bdccf66630cb658eeaf96d9a9ec2d4e8aad.
Branch: feature/windows-qt-desktop. Target: native Windows 11 x64.

## Completion criteria

The requested deliverable is **not complete** until all rows below pass.

| Area | Current state | Required evidence |
|---|---|---|
| Independent input/geometry/result code | Implemented; validation in progress | Native C++ tests including upstream examples and analytic geometry |
| Qt desktop executable | Implemented; build verification in progress | Windows Qt build and visible UI smoke check |
| CPU SCF and forces | Not ported | Native executable, matching upstream energy and every force component |
| CUDA SCF and forces | Not ported | Same comparisons on RTX 4070 Ti; actual CUDA execution verified |
| MPI and multiple GPUs | Launcher implemented; engines absent | Two-rank CPU/CUDA checks and real two-GPU checks; no inference from one GPU |
| Optimization and NVE/NVT/NPT | Forms and trajectory viewer implemented; native calculations unavailable | Final structures, per-step cells, energies, temperatures, stress and constraints checked |
| Noncollinear/SOC/+U/hybrids | Dedicated input fields; current incompatible combinations rejected | Native numerical regressions for each supported physical mode |
| Bands/DOS/PDOS/Fermi surfaces | Readers and views implemented; automatic DOS pipeline pending | Native SCF-to-output workflow, spin and projection checks |
| MO output | Output settings and Cube viewer implemented | Native export at requested k points; arbitrary band selection, complex/spinor components and dataset GUI selection |
| Portable complete ZIP | Blocked by missing native engines | Clean Windows machine, no WSL or preinstalled OpenMX, all bundled dependencies and license notices |

## Native engine work

The repository's current CUDA application is compiled with NVHPC/OpenACC.
NVIDIA HPC SDK supports Linux platforms; its CUDA kernels cannot be made
Windows-native by packaging the Linux executable or ignoring OpenACC pragmas.
The Windows port needs a CUDA/Windows compiler path with equivalent device
kernels, host/device lifetime and MPI behavior, plus native C++ core, FFTW,
BLAS/LAPACK/ScaLAPACK and eigensolver dependencies. The current CPU build also
uses Unix dependency build tooling, MPI and Fortran libraries.

The development host has MSVC and CMake. Qt 6 development libraries, a Windows
CUDA toolkit, and a verified native MPI/numerical-library toolchain were not
found during this task. Direct Git and package downloads are unavailable in
the execution environment; repository text was retrieved through the connected
GitHub API. A GitHub Actions Windows build is provided for independent checks.

No fake solver, unverified runtime manifest, WSL fallback, or pre-existing engine
picker is used to satisfy the missing native runtime.

## Tests

Record actual results here after running them. Exit code 0 of a process by
itself is not proof of SCF or geometry convergence. GUI smoke tests and analytic
file fixtures are not proof that native OpenMX runs or that GPU acceleration
works. Multi-GPU support needs a machine with at least two GPUs.
