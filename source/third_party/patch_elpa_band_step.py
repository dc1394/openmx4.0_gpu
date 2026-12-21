#!/usr/bin/env python3
"""Fix the OpenMP Householder transfer in the bundled ELPA 2026.02.002."""
from pathlib import Path
import sys


LOOP = b"""#ifdef WITH_OPENMP_TRADITIONAL
    do iblk = 1, nblocks

"""
DESTINATION = b"""      if (hh_dst(iblk) >= np_rows) exit
"""
GUARD = b"""      ! A last block of length one has only the zero Householder vector. It is not
      ! counted in num_hh_vecs and no receive is posted for it (nx>1 above). The path
      ! without OpenMP skips it with the ns+n_off>na exit; do the same here.
      if (na-(iblk+block_limits(my_pe)-1)*nb <= 1) exit

"""


def patch(root):
    directory = root / "src" / "elpa2"
    template = directory / "elpa2_tridiag_band_template.F90"
    unit = directory / "elpa2_compute.F90"
    source = template.read_bytes()
    original = LOOP + DESTINATION
    fixed = LOOP + GUARD + DESTINATION
    counts = source.count(original), source.count(fixed)
    if counts == (0, 1):
        return
    if counts != (1, 0):
        raise SystemExit(f"Unexpected ELPA OpenMP loop in {template} (original, patched) = {counts}")
    if not unit.is_file():
        raise SystemExit(f"Missing ELPA compilation unit {unit}")
    template.write_bytes(source.replace(original, fixed, 1))
    # The upstream Makefile does not track the nested Fortran includes.
    unit.touch()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: patch_elpa_band_step.py <ELPA source directory>")
    patch(Path(sys.argv[1]))
