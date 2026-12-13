#!/bin/sh
# Called from the checked-out repository in the image's build stage.
set -eu
dest=$1
test -x work/openmx
mkdir -p "$dest"
cp -a work DFT_DATA19 tools README.md "$dest/"
# Preserve SONAME symlinks and absolute RPATHs for core, SIMD, MAGMA,
# ELPA and other bundled libraries, plus their license files.
find . -type d -name .git -prune -o \
  \( -type f -o -type l \) \
  \( -name '*.so' -o -name '*.so.*' -o -iname 'LICENSE*' -o -iname 'COPYING*' -o -iname 'NOTICE*' \) \
  -exec cp -a --parents -t "$dest" -- {} +
find "$dest" -type d \( -name .git -o -name __pycache__ \) -prune -exec rm -rf -- {} +
find "$dest" -type f \( -name '*.o' -o -name '*.pyc' \) -delete
