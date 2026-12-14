#!/usr/bin/env python3
"""Compare the two MPI decompositions of the noncollinear optical solver."""
import argparse
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ("df_re", "df_im", "cd_re", "cd_im")


def input_text():
    # Leave scf.Generation.Kpoint unspecified to exercise the GCenter default.
    source = (ROOT / "work/cddf_example/Si2_k10x10x10.dat").read_text()
    source = source.replace("Si7.0-s2p2d1", "Si7.0-s1p1")
    source, count = re.subn(r"(?m)^([ \t]*[12][ \t]+Si[ \t]+[^#\n]+)$",
                            r"\1 0.0 0.0 0.0 0.0 1", source)
    if count != 2:
        raise ValueError("expected two Si atoms")
    settings = {"System.Name": "Si2", "DATA.PATH": ROOT / "DFT_DATA19",
                "scf.SpinPolarization": "NC", "scf.eigen.lib": "elpa2",
                "scf.energycutoff": 100, "scf.maxIter": 3, "scf.Kgrid": "2 1 1",
                "CDDF.Kgrid": "2 1 1", "CDDF.frequency.grid.total_number": 40}
    keys = {key.lower() for key in settings}
    lines = [line for line in source.splitlines() if not line.split() or line.split()[0].lower() not in keys]
    lines.extend(f"{key} {value}" for key, value in settings.items())
    return "\n".join(lines) + "\n"


def spectrum(path):
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    if len(rows) != 41 or any(len(row) != 29 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError(f"invalid noncollinear spectrum in {path}")
    if any(abs(row[0] - index * 0.25) > 1.e-6 for index, row in enumerate(rows)):
        raise ValueError(f"incorrect frequency grid in {path}")
    # Total tensor and trace are independent of the choice of degenerate spinors.
    return [value for row in rows for value in row[1:11]]


def run(binary, launcher, ranks, mode=None):
    with tempfile.TemporaryDirectory(prefix="openmx-cddf-") as folder:
        path = Path(folder)
        text = input_text()
        grid = r"0\.00000\s+0\.50000"
        if mode:
            text += f"scf.Generation.Kpoint {mode}\n"
            grid = r"-0\.25000\s+0\.25000"
        (path / "Si2.dat").write_text(text)
        cmd = [*shlex.split(launcher), "-np", str(ranks), str(binary), "Si2.dat", "-nt", "1"]
        proc = subprocess.run(cmd, cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", timeout=180,
                              env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                       MKL_NUM_THREADS="1", OPENMX_GPU="0"))
        charges = re.findall(r"\btotal=\s*(\S+)\s+ideal\(neutral\)", proc.stdout)
        if (proc.returncode or "The calculation was normally finished." not in proc.stdout or
                "<Optical calculations end" not in proc.stdout or
                not re.search(r"CDDF\.KGrids1:\s+" + grid, proc.stdout) or
                len(charges) != 3 or not all(math.isclose(float(x), 8.0, abs_tol=1.e-5) for x in charges)):
            raise RuntimeError(f"{ranks} ranks failed {mode or 'GCenter'} optics, "
                               f"electron counts {charges}\n{proc.stdout[-2400:]}")
        return {key: spectrum(path / f"Si2.{key}") for key in FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--launcher", default="mpirun --bind-to none")
    args = parser.parse_args()
    # Three SCF iterations exercise the optical path without testing convergence.
    binary = args.binary.resolve(strict=True)
    serial, shared = (run(binary, args.launcher, n) for n in (1, 4))
    # A scalar symmetry multiplicity must not rescale the spinor density.
    run(binary, args.launcher, 2, "none")
    for key in FILES:
        scale = max(map(abs, serial[key]))
        delta = max(abs(a - b) for a, b in zip(serial[key], shared[key]))
        if not scale or delta > scale * 1.e-5:
            raise ValueError(f"{key} peak {scale}, maximum difference {delta}")
        print(f"{key} max difference / peak {delta / scale:.3g}")


if __name__ == "__main__":
    main()
