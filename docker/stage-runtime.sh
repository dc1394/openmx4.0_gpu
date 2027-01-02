#!/bin/sh
# Called from the checked-out repository in the image's build stage.
set -eu
dest=$1
test -x work/openmx
mkdir -p "$dest"
cp -a work DFT_DATA19 tools README.md "$dest/"
# Preserve SONAME symlinks and absolute RPATHs for core, SIMD, MAGMA,
# ELPA and other bundled libraries, plus their license and copyright files.
# openmx loads libmagma.so from MAGMA's install prefix. Its build directory
# holds the same 1.8 GB file again.
find . -type d \( -name .git -o -path '*/build/magma/build' \) -prune -o \
  \( -type f -o -type l \) \
  \( -name '*.so' -o -name '*.so.*' -o -iname 'LICENSE*' -o -iname 'COPYING*' -o -iname 'COPYRIGHT*' \
     -o -iname 'NOTICE*' -o -path '*/LICENSES/*' -o -path '*/COPYING/*' \) \
  -exec cp -a --parents -t "$dest" -- {} +
find "$dest" -type d \( -name .git -o -name __pycache__ \) -prune -exec rm -rf -- {} +
find "$dest" -type f \( -name '*.o' -o -name '*.pyc' \) -delete
