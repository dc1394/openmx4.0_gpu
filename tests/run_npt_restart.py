#!/usr/bin/env python3
"""Exercise the NPT writer and reader across independent MPI launches.

Two short, fixed-SCF steps test restart state and file layout, not convergence.
"""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def initial_input():
    data = (ROOT / "work/Si_NPT_VS_PR.dat").read_text()
    settings = {"System.Name": "cell", "level.of.fileout": 1, "MD.Type": "NPT_NH_WV",
                "MD.maxIter": 1, "MD.TimeStep": 0.25, "scf.energycutoff": 70,
                "scf.Kgrid": "1 1 1", "scf.maxIter": 4}
    for key, value in settings.items():
        data, count = re.subn(rf"(?im)^{re.escape(key)}[ \t]+.*$", f"{key} {value}", data)
        if count != 1:
            raise ValueError(f"expected one {key} in the silicon example")
    data = re.sub(r"(?is)<MD.TempControl\b.*?MD.TempControl>",
                  "<MD.TempControl\n 1\n 500 300.0\nMD.TempControl>", data)
    return data + f"\nDATA.PATH {ROOT / 'DFT_DATA19'}\nscf.stress.tensor on\n"


def check_input(data, iteration):
    def scalar(name):
        values = re.findall(rf"(?im)^\s*{re.escape(name)}[ \t]+(\S+)", data)
        if len(values) != 1 or not math.isfinite(float(values[0])):
            raise ValueError(f"missing, repeated or invalid {name}")
        return float(values[0])

    def matrix(name):
        start, end = f"<{name}", f"{name}>"
        if data.count(start) != 1 or data.count(end) != 1:
            raise ValueError(f"missing or repeated {name} block")
        values = list(map(float, data.split(start)[1].split(end)[0].split()))
        if len(values) != 9 or not all(map(math.isfinite, values)):
            raise ValueError(f"invalid {name} matrix")
        return values

    mass = scalar("NPT.Mass.Barostat")
    if mass <= 0 or scalar("MD.Current.Iter") != iteration:
        raise ValueError("invalid barostat mass or restart step")
    if not any(matrix("Atoms.Unitvectors.Velocity")):
        raise ValueError("lost lattice velocities")
    metric = matrix("NPT.WV.F0")
    # Initial cubic cell in the example. F0 is the Gram matrix of its face vectors.
    if metric != [10.5**4 if i % 4 == 0 else 0.0 for i in range(9)]:
        raise ValueError(f"initial WV metric lost or recomputed from the current cell: {metric}")
    return mass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    command = ["mpiexec", "-n", "2", str(args.binary.resolve()), "job.dat", "-nt", "1"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="openmx-npt-") as tmp:
        path = Path(tmp)
        data = initial_input()
        mass = None
        for iteration in (1, 2):
            (path / "job.dat").write_text(data)
            result = subprocess.run(command, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace", timeout=180, env=env)
            if result.returncode or "normally finished" not in result.stdout:
                raise RuntimeError(result.stdout[-2500:])
            data = (path / "job.dat#").read_text()
            next_mass = check_input(data, iteration)
            if mass is not None and not math.isclose(mass, next_mass, rel_tol=1e-14):
                raise ValueError("default barostat mass changed on restart")
            mass = next_mass
        log = (path / "cell.npt.ene").read_text().splitlines()
        rows = [list(map(float, line.split())) for line in log if not line.startswith("#")]
        if [row[0] for row in rows] != [1, 2] or any(len(r) != 9 or not all(map(math.isfinite, r)) for r in rows):
            raise ValueError(f"invalid NPT output after restart: {rows}")
        if sum(line.startswith("# NPT_NH_WV ") for line in log) != 2:
            raise ValueError("expected one NPT header per launch")
        print("NPT_NH_WV restart preserved the mass, initial metric and energy log")


if __name__ == "__main__":
    main()
