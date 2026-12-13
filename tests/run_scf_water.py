#!/usr/bin/env python3
"""Run the distributed H2O example to convergence against its bundled reference."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "work/input_example"


def read_result(path):
    output = path.read_text(errors="replace")
    energies = []
    residual = None
    for line in output.splitlines():
        if match := re.match(r"\s*SCF=\s*(\d+)\s+NormRD=\s*(\S+)", line):
            residual = float(match[2])
        if match := re.match(r"\s*Utot\.\s+(\S+)", line):
            if residual is None or not 0 <= residual <= 1.0e-10:
                raise ValueError(f"{path}: unconverged SCF, NormRD={residual}")
            energies.append(float(match[1]))
            residual = None
    lines = output.rsplit("<coordinates.forces", 1)[-1].strip().splitlines()
    if len(energies) != 2 or len(lines) < 5 or lines[0] != "3" or lines[4].strip() != "coordinates.forces>":
        raise ValueError(f"{path}: missing MD step or incomplete force block")
    forces = []
    for i, atom in enumerate(("O", "H", "H"), 1):
        fields = lines[i].split()
        if fields[:2] != [str(i), atom] or len(fields) != 8:
            raise ValueError(f"{path}: invalid force record {lines[i]}")
        forces.extend(map(float, fields[5:]))
    if not all(map(math.isfinite, energies + forces)):
        raise ValueError(f"{path}: non-finite energy or force")
    return energies, forces


def check_rejections(binary, source):
    for key, value in (("scf.maxIter", "1OO"), ("scf.ElectronicTemperature", "3OO.0"),
                       ("scf.Kgrid", "4 4x 4"), ("MD.maxIter", "99999999999")):
        bad, count = re.subn(r"(?im)^" + re.escape(key) + r"\s+.*$", f"{key} {value}", source)
        if count != 1:
            raise ValueError(f"expected exactly one {key} in the water example")
        with tempfile.TemporaryDirectory(prefix="openmx-bad-input-") as folder:
            (Path(folder) / "bad.dat").write_text(bad)
            run = subprocess.run([binary, "bad.dat", "-nt", "1"], cwd=folder, timeout=60,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors="replace", env=dict(os.environ, OMP_NUM_THREADS="1",
                                                                     OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            if (run.returncode <= 0 or f"key={key}" not in run.stdout or
                    "errors in the inputfile" not in run.stdout or (Path(folder) / "H2O.out").exists()):
                raise RuntimeError(f"{key} {value}: expected input rejection, got {run.returncode}\n{run.stdout[-1200:]}")
            print(f"Rejected {key} {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--solver", choices=("elpa2", "gpusolver"), default="elpa2")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--check-invalid", action="store_true", help="also check malformed numeric keywords")
    args = parser.parse_args()
    reference = read_result(EXAMPLE / "H2O.out")
    with tempfile.TemporaryDirectory(prefix="openmx-water-") as folder:
        path = Path(folder)
        source = (EXAMPLE / "H2O.dat").read_text()
        source = re.sub(r"(?im)^scf\.eigen\.lib\s+\S+", f"scf.eigen.lib {args.solver}", source)
        source += f"\nDATA.PATH {ROOT / 'DFT_DATA19'}\n"
        (path / "H2O.dat").write_text(source)
        command = [str(args.binary.resolve()), "H2O.dat", "-nt", "1"]
        if args.ranks > 1:
            command = ["mpiexec", "-n", str(args.ranks), *command]
        run = subprocess.run(command, cwd=path, timeout=180, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace",
                             env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                      MKL_NUM_THREADS="1"))
        try:
            run.check_returncode()
            result = read_result(path / "H2O.out")
            for label, values, expected, tolerance in zip(("Utot", "forces"), result, reference,
                                                           (1.0e-7, 1.0e-6)):
                delta = max(abs(a - b) for a, b in zip(values, expected))
                print(f"H2O {label} max absolute difference {delta:.3e} (limit {tolerance:.1e})")
                if delta > tolerance:
                    raise ValueError(f"{label}: {values} vs {expected}")
        except (OSError, ValueError, subprocess.CalledProcessError):
            print(run.stdout[-4000:])
            raise
    if args.check_invalid:
        check_rejections(args.binary.resolve(), source)


if __name__ == "__main__":
    main()
