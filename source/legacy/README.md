# Historical C implementations

This directory preserves the six numbered abc_col experiments, the original
exx*.c implementation, the retired TRAN_Band.c driver and the individual
lapack_dste*.c wrappers. The former Eigen_lapack2.c and Eigen_lapack3.c
drivers have also been retired. The active [real solver](../Eigen_lapack.c)
shares the [Hermitian](../../core/src/hermitian.cpp) and
[tridiagonal](../../core/src/tridiagonal.cpp) implementations in the C++ core.
The HIP manifest keeps the original checksums. CMake excludes the legacy
sources from all three builds.
The NEGF driver calls [TRAN_DFT.c](../TRAN_DFT.c) and
[TRAN_DFT_NC.c](../TRAN_DFT_NC.c).

The current exchange implementation starts in [Exact_Exchange.c](../Exact_Exchange.c)
and uses [modules/exx](../../modules/exx). Legacy headers still referenced by
the native application remain in the parent directory.
