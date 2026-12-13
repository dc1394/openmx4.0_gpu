# Historical C implementations

The six numbered abc_col experiments and the original exx*.c implementation
are retained here for comparison. Neither native Makefile builds them.
CMake's CPU application uses the same object inventory. The HIP import
manifest keeps the original checksums of the unmodified files separately
from the files projected into an active build.

The current exchange implementation starts in [Exact_Exchange.c](../Exact_Exchange.c)
and uses [modules/exx](../../modules/exx). Legacy headers still referenced by
the native application remain in the parent directory.
