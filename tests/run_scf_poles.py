#!/usr/bin/env python3
"""Check the native Cluster2 and EGAC pole contours at a common SCF tolerance."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# 147c253a H2O at 1000 K, 100 Ry, two ranks. EGAC used to leave Uele
# undefined, so test its converged energy, not the old iteration count.
REFERENCE = {
    "Cluster2": (-17.470236217944, -4.081813278694),
    "EGAC": (-17.470236210210, -4.081813278693),
    "EGAC-AC": (-17.472585578930, -4.080618299817),
}
FORCES = (0.0, -0.022609173412, 0.0, 0.009962909380, 0.008121287354, 0.0,
          -0.009962908903, 0.008121287359, 0.0)


def run(binary, ranks, name, settings, reject=None):
    source = (ROOT / "work/H2O.dat").read_text()
    for key, value in settings.items():
        source, count = re.subn(rf"(?im)^{re.escape(key)}\s+.*$", f"{key} {value}", source)
        if count == 0:
            source += f"\n{key} {value}\n"
    source += f"\nDATA.PATH {ROOT / 'DFT_DATA19'}\n"
    with tempfile.TemporaryDirectory(prefix="scf-poles-") as tmp:
        path = Path(tmp)
        (path / "input.dat").write_text(source)
        command = ["mpiexec", "-n", str(ranks), str(binary), "input.dat", "-nt", "1"]
        result = subprocess.run(command, cwd=tmp, text=True, errors="replace", timeout=180,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                                         MKL_NUM_THREADS="1"))
        out = path / "h2o.out"
        if reject:
            if result.returncode <= 0 or reject not in result.stdout or out.exists():
                raise RuntimeError(f"Expected rejection of {reject}\n{result.stdout[-1200:]}")
            return
        if result.returncode or not out.exists() or "normally finished" not in result.stdout:
            raise RuntimeError(f"{name} failed\n{result.stdout[-2000:]}")
        text = out.read_text(errors="replace")
        steps = re.findall(r"SCF=\s*(\d+)\s+NormRD=\s*(\S+)\s+Uele=\s*(\S+)", text)
        total = float(re.findall(r"Utot\.\s+(\S+)", text)[-1])
        expected, band = REFERENCE[name]
        if not steps or not 0 <= float(steps[-1][1]) < 1e-8 or not abs(total-expected) < 1e-7:
            raise ValueError(f"{name} energy {total}, last SCF {steps[-1:]}")
        if not all(math.isfinite(float(s[2])) for s in steps) or not abs(float(steps[-1][2])-band) < 1e-6:
            raise ValueError(f"{name} missing band trace, last SCF {steps[-1]}")
        if name == "Cluster2":
            rows = text.rsplit("<coordinates.forces", 1)[1].splitlines()[2:5]
            forces = [float(x) for row in rows for x in row.split()[-3:]]
            if len(forces) != 9 or not all(abs(x-y) < 1e-6 for x, y in zip(forces, FORCES)):
                raise ValueError(f"{name} forces {forces}")
        print(f"{name} SCF {steps[-1][0]} NormRD {steps[-1][1]} Utot {total} Uele {steps[-1][2]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--ranks", type=int, default=2)
    args = parser.parse_args()
    binary = args.binary.resolve()
    settings = {"MD.Type": "Nomd", "MD.maxIter": 1, "scf.maxIter": 40,
                "scf.ElectronicTemperature": 1000, "scf.energycutoff": 100, "scf.criterion": "1e-8"}
    for name in REFERENCE:
        settings["scf.EigenvalueSolver"] = name.split("-")[0]
        settings["scf.AC.flag.EGAC"] = "on" if name == "EGAC-AC" else "off"
        run(binary, args.ranks, name, settings)
    for key, value in [("scf.Npoles.EGAC", 0), ("scf.DIIS.History.EGAC", 1), ("scf.Npoles.ON2", 0)]:
        settings["scf.EigenvalueSolver"] = "Cluster2" if key.endswith("ON2") else "EGAC"
        run(binary, args.ranks, key, {**settings, key: value}, reject=key)


if __name__ == "__main__":
    main()
