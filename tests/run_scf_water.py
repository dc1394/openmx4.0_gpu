#!/usr/bin/env python3
"""Run the distributed H2O example to convergence against its bundled reference."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from time import perf_counter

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


def water_source(solver):
    source = (EXAMPLE / "H2O.dat").read_text()
    source = re.sub(r"(?im)^scf\.eigen\.lib\s+\S+", f"scf.eigen.lib {solver}", source)
    source += f"\nDATA.PATH {ROOT / 'DFT_DATA19'}\n"
    return source


def compare(result, reference):
    if len(result) != 2 or len(reference) != 2:
        raise ValueError("missing energies or forces")
    deltas = {}
    for label, values, expected, tolerance in zip(("Utot", "forces"), result, reference, (1.0e-7, 1.0e-6)):
        if len(values) != len(expected) or not all(map(math.isfinite, values + expected)):
            raise ValueError(f"invalid {label} in comparison")
        delta = max(abs(a - b) for a, b in zip(values, expected))
        if delta > tolerance:
            raise ValueError(f"{label} maximum difference {delta:.3e} exceeds {tolerance:.1e}")
        deltas[label] = delta
    return deltas


def check_initial_hartree(stdout, reference):
    # The initial geometry is fixed. Clipping the atomic Hartree integration
    # limits shifts UH0 by 4.26e-8 Ha here, below the total-energy tolerance.
    actual = re.search(r"^\s*UH0\s*=\s*(\S+)", stdout, re.M)
    expected = re.search(r"^\s*UH0\.\s+(\S+)", reference, re.M)
    if not actual or not expected:
        raise ValueError("missing initial UH0 in water calculation or reference")
    delta = abs(float(actual[1]) - float(expected[1]))
    if not math.isfinite(delta) or delta > 1.0e-9:
        raise ValueError(f"initial UH0 differs from the OpenMX reference by {delta:.3e} Ha")
    return delta


def execute_water(binary, source, ranks, path):
    if ranks < 1:
        raise ValueError("MPI rank count must be positive")
    (path / "H2O.dat").write_text(source)
    command = [str(binary.resolve()), "H2O.dat", "-nt", "1"]
    if ranks > 1:
        command = ["mpiexec", "-n", str(ranks), *command]
    started = perf_counter()
    run = subprocess.run(command, cwd=path, timeout=180, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace",
                         env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                  MKL_NUM_THREADS="1"))
    return run, perf_counter() - started


def run_water(binary, source, ranks):
    with tempfile.TemporaryDirectory(prefix="openmx-water-") as folder:
        path = Path(folder)
        run, wall = execute_water(binary, source, ranks, path)
        try:
            run.check_returncode()
            if ("The calculation was normally finished." not in run.stdout or
                    "The SCF was not fully achieved" in run.stdout or
                    run.stdout.count("The SCF was achieved at MD=") != 2):
                raise ValueError("expected two converged MD steps and a normal exit")
            result = read_result(path / "H2O.out")
            return result, run.stdout, wall
        except (OSError, ValueError, subprocess.CalledProcessError):
            print(run.stdout[-4000:])
            raise


def check_stop_diagnostic(binary, ranks):
    source = re.sub(r"(?im)^scf\.maxIter\s+.*$", "scf.maxIter 2", water_source("elpa2"))
    with tempfile.TemporaryDirectory(prefix="openmx-water-limit-") as folder:
        run, _ = execute_water(binary, source + "\nscf.fp32.enable off\n", ranks, Path(folder))
        run.check_returncode()
        messages = re.findall(r"SCF unconverged after 2 steps \(limit 2\), residual (\S+), "
                              r"scf\.criterion (\S+), .*scf\.fp32\.enable=off", run.stdout)
        if len(messages) != 2 or not all(float(residual) > float(target) == 1.e-10
                                          for residual, target in messages):
            raise ValueError(f"missing nonconvergence diagnostic\n{run.stdout[-2400:]}")
        print("Detected both unconverged steps at scf.maxIter=2")


def check_temperature_control(binary, source, ranks):
    """A Pulay restart must leave the orbital count intact for the noncollinear EDM."""
    for key, value in (("scf.SpinPolarization", "NC"), ("scf.XcType", "LSDA-CA"),
                       ("scf.Mixing.Type", "rmm-diisk")):
        source, count = re.subn(r"(?im)^" + re.escape(key) + r"[ \t]+\S+", f"{key} {value}", source)
        if count != 1:
            raise ValueError(f"expected exactly one {key} in the water example")
    source, count = re.subn(r"(?m)^([ \t]*[123][ \t]+[OH][ \t]+[^#\n]+)$",
                            r"\1 0.0 0.0 0.0 0.0 1", source)
    if count != 3:
        raise ValueError("expected three noncollinear atom records")
    # For this closed-shell molecule the SCF reaches the low-residual branch
    # without heating. The mixing history can differ, but the forces must agree.
    fixed, _, _ = run_water(binary, source + "scf.Mixing.Control.Temp off\n", ranks)
    controlled, _, _ = run_water(binary, source + "scf.Mixing.Control.Temp on\n", ranks)
    for label, delta in compare(controlled, fixed).items():
        print(f"Noncollinear H2O temperature control {label} max absolute difference {delta:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--solver", choices=("elpa2", "gpusolver"), default="elpa2")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--check-invalid", action="store_true", help="also check malformed numeric keywords")
    parser.add_argument("--check-temperature", action="store_true",
                        help="compare noncollinear forces with and without temperature control")
    args = parser.parse_args()
    source = water_source(args.solver)
    result, stdout, _ = run_water(args.binary, source, args.ranks)
    reference = EXAMPLE / "H2O.out"
    for label, delta in compare(result, read_result(reference)).items():
        print(f"H2O {label} max absolute difference {delta:.3e}")
    hartree_delta = check_initial_hartree(stdout, reference.read_text())
    print(f"H2O initial UH0 absolute difference {hartree_delta:.3e} Ha")
    if args.check_invalid:
        check_rejections(args.binary.resolve(), source)
        check_stop_diagnostic(args.binary, args.ranks)
    if args.check_temperature:
        check_temperature_control(args.binary, source, args.ranks)


if __name__ == "__main__":
    main()
