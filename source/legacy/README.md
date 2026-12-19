# Historical C implementations

This directory preserves the six numbered abc_col experiments, the original
exx*.c implementation, the retired TRAN_Band.c driver and the individual
lapack_dste*.c wrappers. The active tridiagonal solver is in
[the C++ core](../../core/src/tridiagonal.cpp). The HIP manifest
keeps their original checksums. CMake excludes them from all three builds.
The NEGF driver calls [TRAN_DFT.c](../TRAN_DFT.c) and
[TRAN_DFT_NC.c](../TRAN_DFT_NC.c).

The current exchange implementation starts in [Exact_Exchange.c](../Exact_Exchange.c)
and uses [modules/exx](../../modules/exx). Legacy headers still referenced by
the native application remain in the parent directory.
