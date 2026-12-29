#!/usr/bin/env python3
"""Check the manual thermal filter with an actual distributed Band SCF."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from compare_gpu_suites import read_output

MANUAL = """scf.Adaptive mixing
scf.Adaptive.Width none
scf.Adaptive.SpinMix shared
scf.Adaptive.ChargeScreening on
scf.Adaptive.AutoPath off
"""
# Disable the highest level in the 4 x (2s + 6p + 5d) basis. Compare
# with an unscreened calculation under the identical occupation constraint.
NON_FERMI = """empty.occupation.flag on
empty.occupation.num 1
<empty.occupation.orbitals
0 52
empty.occupation.orbitals>
"""


def check_trace(log, lines, applied):
    volume = float(re.search(r"Cell_Volume\s*=\s*(\S+)", log)[1])
    previous = count = 0
    for line in lines:
        row = dict(field.split("=", 1) for field in line.split()[1:])
        step = int(row["step"])
        if step <= previous:
            raise ValueError(f"repeated or out-of-order spectrum: {line}")
        previous = step
        k2 = float(row["kappa2"])
        if row["reason"] == "applied":
            expected = 4 * math.pi * float(row["dN_dmu"]) / volume
            if not (0 < k2 < math.inf and math.isclose(k2, expected, rel_tol=1e-10)
                    and abs(float(row["electron_error"])) <= 1e-8
                    and 0 <= float(row["tail"]) <= 1e-9):
                raise ValueError(f"invalid thermal response: {line}")
            count += 1
        elif k2 != 0:
            raise ValueError(f"skipped update still has a filter: {line}")
    if count != applied:
        raise ValueError("trace and summary disagree on applied updates")


def run(args, root, tag, extra, reject=None):
    path = root / tag
    path.mkdir()
    data = (ROOT / "tests/data/Al4_screening.dat").read_text()
    (path / "input.dat").write_text("DATA.PATH ../DFT_DATA19\n" + data + extra)
    command = ["mpiexec", "-n", str(args.ranks), str(args.binary.resolve()), "input.dat", "-nt", "1"]
    job = subprocess.run(command, cwd=path, env=dict(os.environ, OMP_NUM_THREADS="1",
                         OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"), timeout=120,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    log = job.stdout
    if reject:
        if job.returncode <= 0 or reject not in log or (path / "Al4.out").exists():
            raise RuntimeError(f"{tag}: invalid combination accepted or crashed\n{log[-1600:]}")
        return
    stop = re.search(r"SCF converged after (\d+) steps", log)
    if job.returncode or not stop or "normally finished" not in log:
        raise RuntimeError(f"{tag}: SCF failed\n{log[-1600:]}")
    summary = re.search(r"<SCF_screening> thermal updates=(\d+) applied=(\d+)(.*)", log)
    trace = re.findall(r"<SCF_screening> step=.*", log)
    if tag in ("baseline", "off", "fixed"):
        if "<SCF_screening>" in log:
            raise ValueError(f"{tag}: disabled filter ran")
    else:
        if not summary or int(summary[1]) == 0:
            raise ValueError(f"{tag}: missing filter counters")
        if tag == "non-fermi":
            if int(summary[2]) or f"non_fermi={summary[1]}" not in summary[3]:
                raise ValueError(f"non-Fermi occupation used a thermal response: {summary[0]}")
        elif not 0 < int(summary[2]) <= int(summary[1]):
            raise ValueError(f"{tag}: filter never applied")
        if len(trace) != (int(summary[1]) if tag == "trace" else 0):
            raise ValueError(f"{tag}: missing or unsolicited trace")
        if trace:
            check_trace(log, trace, int(summary[2]))
    energy, atoms, forces, _ = read_output(path / "Al4.out", require_converged=True)
    uh0 = float(re.search(r"^\s*UH0\s*=\s*(\S+)", log, re.M)[1])
    norms = list(map(float, re.findall(r"NormRD\s*=\s*(\S+)", log)))
    if len(atoms) != 4 or len(norms) != int(stop[1]) or not all(map(math.isfinite, [uh0, *norms])):
        raise ValueError(f"{tag}: incomplete physical output")
    print(tag, stop[0], summary[0] if summary else "", flush=True)
    return energy, forces, uh0, norms


def compare(a, b, same_path):
    energy = abs(a[0] - b[0]) / 4
    force = max(abs(x - y) for x, y in zip(a[1], b[1]))
    if energy > 1e-6 or force > 1e-5 or abs(a[2] - b[2]) > 1e-9:
        raise ValueError(f"physical mismatch: E/atom={energy}, F={force}, UH0={a[2]-b[2]}")
    if same_path and (len(a[3]) != len(b[3]) or
                      any(not math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-10) for x, y in zip(a[3], b[3]))):
        raise ValueError("off or trace changed the SCF trajectory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--ranks", type=int, default=2)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="openmx-screening-") as directory:
        root = Path(directory)
        (root / "DFT_DATA19").symlink_to(ROOT / "DFT_DATA19", target_is_directory=True)
        baseline = run(args, root, "baseline", "")
        off = run(args, root, "off", MANUAL.replace("Adaptive mixing", "Adaptive off"))
        compare(baseline, off, True)
        manual = run(args, root, "manual", MANUAL)
        minimal = run(args, root, "minimal", "scf.Adaptive.ChargeScreening on\n")
        trace = run(args, root, "trace", MANUAL + "scf.Adaptive.Trace on\n")
        compare(baseline, manual, False)
        compare(manual, minimal, True)
        compare(manual, trace, True)
        fixed = run(args, root, "fixed", NON_FERMI)
        compare(fixed, run(args, root, "non-fermi", MANUAL + NON_FERMI), True)
        for spin in ("split", "extended"):
            for trace_flag in ("off", "on"):
                run(args, root, f"{spin}-{trace_flag}",
                    MANUAL.replace("shared", spin) + f"scf.Adaptive.Trace {trace_flag}\n",
                    reject="Width none, SpinMix shared")
        run(args, root, "auto", MANUAL.replace("AutoPath off", "AutoPath on"), reject="AutoPath off")
        run(args, root, "model", MANUAL + "scf.Adaptive.Screening.FreeElectron on\n",
            reject="unsupported with manual thermal screening")


if __name__ == "__main__":
    main()
