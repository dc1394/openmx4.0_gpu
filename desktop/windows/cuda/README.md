# Native Windows CUDA eigenvalue solver

This optional build uses OpenMX's existing CPU/MPI application for the real-space operations, forces and MD. The standard symmetric/Hermitian eigensystems in the SCF loop are executed in FP64 on NVIDIA devices. It does **not** execute the Linux OpenACC real-space kernels on Windows.

The ScaLAPACK descriptor determines the matrix distribution. Each participating BLACS grid redistributes the input to its grid root with `P?GEMR2D`, and redistributes the computed eigenvectors back. One selected device uses cuSOLVERDn DSYEVD/ZHEEVD. Multiple selected devices use cuSOLVERMg SYEVD on one host, distributing column tiles across the GPUs for each matrix. The latter uses the conjugate lower triangle reconstructed from the authoritative upper triangle. This initial design needs room for one full matrix in host RAM on the group root; it is not a distributed-memory GPU eigensolver across nodes.

The bridge has a versioned C ABI between the UCRT64 MPI executable and an MSVC DLL built with NVIDIA headers and import libraries. Missing devices, failed allocations, library load errors, and nonzero solver `info` fail the calculation. It does not fall back silently to CPU. The private CUDA DLLs are staged relative to the application; users of a validated ZIP need a compatible NVIDIA driver but no SDK or preinstalled OpenMX.

## Building and qualifying a package

The ordinary Windows workflow builds the CUDA-specific OpenMX executable and links the bridge against the official [CUDA 12.8.1 Windows redistributables](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json). Its GPU-less runners validate DLL loading and the rejection of a missing device. They publish the **CPU-NVIDIA** ZIP with both executable entries, all private libraries, an embedded CPython standard library, and a Qt menu for offline physical qualification. They do not mark CUDA as verified. See [the Japanese GPU check instructions](../../GPU-CHECK-ja.md).

The same workflow has an optional `cuda_devices` input. Dispatch it on this feature branch, e.g. with `0` or `0,1`, with a Windows x64 self-hosted runner labelled `openmx-cuda`. The runner needs Python 3.11+ and the actual listed NVIDIA devices/driver. All build artifacts and CUDA DLLs come from the same workflow and NVIDIA release. Each GPU alone, then the selected devices together, must pass distributed dense real/complex eigenvector checks and the same absolute SCF/force, optimization and trajectory comparisons as the CPU. Every calculation must report successful cuSOLVER execution on the requested device count. The deployed GUI must also run under a system-only PATH. `verify_package.py` produces the final portable directory only after those checks pass.

The end user opens `OpenMXDesktop.exe` from the resulting `OpenMX-Desktop-Windows-x64-CPU-CUDA` ZIP. The manifest records the largest hardware-tested device count; the selected devices are checked by the actual solver on each job. No CUDA backend is enabled in the separate validated CPU ZIP.

NVIDIA API references: [cuSOLVER 12.8](https://docs.nvidia.com/cuda/archive/12.8.1/cusolver/index.html) and [MgSyevd sample](https://github.com/NVIDIA/CUDALibrarySamples/tree/main/cuSOLVER/MgSyevd). All matrices, staging and error handling in this bridge are implemented in this repository.
