# Native Windows core probe

This target builds the actual shared `OpenMX::core` and its isolated scalar
host library with the UCRT64 GCC toolchain. It is a numerical-library check,
not an OpenMX SCF executable or a replacement solver.

From a UCRT64 development shell with GCC, CMake and Ninja:

```sh
cmake -S desktop/windows/core_probe -B build/windows-core -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/windows-core --parallel 4
ctest --test-dir build/windows-core --output-on-failure
```

The probe calls the public C ABI through the real Windows DLL, creates and
finishes a calculation context, checks the CPU backend and an FFT grid, and
compares spherical Bessel values and derivatives with analytic references.
The arguments are 0, 0.0001, 0.8, 2 and 10. The absolute tolerance is 5e-13,
except for the first derivative at small positive arguments: the existing
legacy formula subtracts two terms of size O(1/x), so the check uses
`max(5e-13, 8 * epsilon / x)` there. The independent reference uses a Taylor
series near zero. This accounts for roundoff without modifying the numerical
kernel or its operation order. The test prints the measured error and bound.

Portability changes so far cover Windows DLL/import-library locations and
explicit standard-header dependencies. The full CPU application's MPI,
Fortran, FFTW and ELPA integration, native SCF/force comparisons, CUDA and
multi-GPU execution remain separate work. The GUI calculation control stays
disabled until a validated complete runtime is bundled.
