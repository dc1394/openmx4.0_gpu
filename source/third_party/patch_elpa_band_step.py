#!/usr/bin/env python3
"""Fix two defects of the bundled ELPA 2026.02.002.

Two-stage solver with OpenMP: the band step sends a Householder vector for a
last block of length one, which has no matching receive.

One-stage solver on the CPU: a zero Householder vector (tau = 0) is skipped
when the vectors are collected for the back-transformation, on the assumption
that its column is zero. From the second group of vectors on the column still
holds a vector of the group before, and the eigenvectors come out wrong. Every
matrix with decoupled leading blocks has such a vector, for example the
noncollinear Hamiltonian without spin-orbit coupling. ELPA's own GPU kernels
clear the column.
"""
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

COPY = b"""        if (tau(ic) /= ZERO) then
          hvm(1:l_rows, nstor+1) = hvb(nb+1:nb+l_rows)
"""
CLEAR = b"""        else
          ! the column still holds a vector of the previous group
          hvm(1:l_rows, nstor+1) = ZERO
"""
END = b"""        endif
"""

# template, code as released, code as fixed, the unit that includes the template
PATCHES = (
    ("elpa2/elpa2_tridiag_band_template.F90", LOOP + DESTINATION, LOOP + GUARD + DESTINATION,
     "elpa2/elpa2_compute.F90"),
    ("elpa1/trans_ev_template.F90", COPY + END, COPY + CLEAR + END, "elpa1/elpa1_compute_private.F90"),
)


def patch(root):
    for name, original, fixed, unit_name in PATCHES:
        template = root / "src" / name
        unit = root / "src" / unit_name
        source = template.read_bytes()
        counts = source.count(original), source.count(fixed)
        if counts == (0, 1):
            continue
        if counts != (1, 0):
            raise SystemExit(f"Unexpected ELPA source in {template} (original, patched) = {counts}")
        if not unit.is_file():
            raise SystemExit(f"Missing ELPA compilation unit {unit}")
        template.write_bytes(source.replace(original, fixed, 1))
        # The upstream Makefile does not track the nested Fortran includes.
        unit.touch()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: patch_elpa_band_step.py <ELPA source directory>")
    patch(Path(sys.argv[1]))
