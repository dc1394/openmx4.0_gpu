#!/usr/bin/env python3
"""Compare three noncollinear DC or DC-LNO iterations across ranks or devices.

The CPU-only test uses displaced Si2 to exercise unequal atom groups.
The CPU/GPU comparison uses Si8 to check the complex back-transformation.
Both need PAO and VPS data and use a fixed iteration count.
"""
import argparse
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from run_scf_output_regression import input_text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from exx_force_checks import forces_of
from run_gpu_suites import stop_job


def prepare_input(solver, atoms=8, method="DC-LNO"):
    template = (ROOT / "work/Si8-LNO.dat").read_text()
    if template.count("Si7.0-s2p2d1") != 1:
        raise ValueError("expected the Si8-LNO basis")
    template = template.replace("Si7.0-s2p2d1", "Si7.0-s1p1")
    if atoms == 2:
        # Shift one site away from equilibrium to give a nonzero force.
        start = template.index("Atoms.Number")
        end = template.index("Atoms.UnitVectors>") + len("Atoms.UnitVectors>")
        template = template[:start] + """Atoms.Number 2
Atoms.SpeciesAndCoordinates.Unit Ang
<Atoms.SpeciesAndCoordinates
  1 Si 0.0000 0.0000 0.0000 2.0 2.0
  2 Si 1.4175 1.3575 1.3575 2.0 2.0
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit Ang
<Atoms.UnitVectors
  0.000 2.715 2.715
  2.715 0.000 2.715
  2.715 2.715 0.000
Atoms.UnitVectors>""" + template[end:]
    # Tilt each spin away from the z axis and vary its azimuth. Collinear
    # or purely real test data could mask a missing complex conjugation.
    template, count = re.subn(
        r"(?m)^([ \t]*([1-8])\s+Si\s+[^\n]+?)\s+2\.0\s+2\.0[ \t]*$",
        lambda m: f"{m[1]} 2.1 1.9 50.0 {40 * int(m[2])}.0 0.0 0.0 0 off", template)
    if count != atoms:
        raise ValueError(f"expected {atoms} Si sites")
    settings = {
        "System.Name": "lno", "DATA.PATH": ROOT / "DFT_DATA19",
        "level.of.stdout": 2, "level.of.fileout": 1, "MD.maxIter": 1,
        "scf.SpinPolarization": "NC", "scf.eigen.lib": solver, "scf.maxIter": 3,
        "scf.energycutoff": 100.0, "orderN.HoppingRanges": 3.0,
        "scf.fp32.enable": "off", "scf.restart": "off",
    }
    if method == "DC":
        if atoms == 8:
            # Make the force comparison sensitive to a change in spin density.
            template, changed = re.subn(r"(?m)^([ \t]*5[ \t]+Si[ \t]+)1\.35750+", r"\g<1>1.4175", template)
            if changed != 1:
                raise ValueError("expected site 5 in Si8")
        settings.update({"scf.EigenvalueSolver": "DC", "scf.SpinOrbit.Coupling": "on"})
    return input_text(template, settings)


def run(binary, folder, gpu, launcher, ranks=2, atoms=8, method="DC-LNO"):
    folder.mkdir(parents=True)
    (folder / "input.dat").write_text(prepare_input("gpusolver" if gpu else "elpa2", atoms, method))
    env = {key: val for key, val in os.environ.items() if not key.startswith("OPENMX_")}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               OPENMX_GPU=str(int(gpu)), OPENMX_DCLNO_NONCOL_GPU_THRESHOLD="1",
               OPENMX_DC_NONCOL_GPU_THRESHOLD="1")
    path = folder / "run.log"
    with path.open("w") as log:
        job = subprocess.Popen(launcher + ["-n", str(ranks), str(binary), "input.dat", "-nt", "1"],
                               env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
        try:
            job.wait(timeout=240)
        except BaseException:
            stop_job(job)
            raise
    text = path.read_text(errors="replace")
    if job.returncode or "The calculation was normally finished." not in text:
        raise RuntimeError(f"calculation failed, see {path}")
    if method == "DC":
        if "Retrying with ZHEEVX." in text:
            raise RuntimeError(f"DC fell back from the full-spectrum host solver, see {path}")
        counts = re.findall(r"<DC>\s+Noncollinear GPU clusters on rank (\d+): (\d+) of (\d+)", text)
        if gpu:
            if (len(counts) != 3*ranks or sum(int(n) for _, n, _ in counts) != 3*atoms or
                    any(done != total for _, done, total in counts)):
                raise RuntimeError(f"missing or incomplete noncollinear DC GPU solve, see {path}")
        elif counts:
            raise RuntimeError(f"unexpected DC GPU dispatch, see {path}")
    else:
        if ("GPUSOLVER direct per-rank dispatch (noncollinear)" in text) != gpu:
            raise RuntimeError(f"unexpected DC-LNO dispatch, see {path}")
        if gpu and ("retrying on CPU" in text or "DCLNO_NC_GUARD" in text):
            raise RuntimeError(f"DC-LNO fell back to the host, see {path}")
    norms = re.findall(r"^<DFT>\s+NormRD\s*=\s*(\S+)", text, re.MULTILINE)
    report = (folder / "lno.out").read_text(errors="replace")
    energies = re.findall(r"^\s*Utot\.\s+(\S+)", report, re.MULTILINE)
    forces = forces_of(folder, "lno")
    if (len(norms) != 3 or len(energies) != 1 or not forces or len(forces) != atoms or
            any(len(row) != 3 for row in forces)):
        raise ValueError(f"incomplete result, see {path}")
    values = list(map(float, energies + norms)) + [v for row in forces for v in row]
    if not all(map(math.isfinite, values)):
        raise ValueError(f"non-finite result, see {path}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=["DC", "DC-LNO"], default="DC-LNO")
    parser.add_argument("--gpu", type=Path, help="compare Si8 against the CPU route")
    parser.add_argument("--cpu", type=Path, help="without --gpu, compare Si2 with 1, 2 and 3 ranks")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--launcher", default="mpiexec")
    args = parser.parse_args()
    launcher = shlex.split(args.launcher)
    if not args.gpu:
        if not args.cpu:
            parser.error("specify --cpu or --gpu")
        binary = args.cpu.resolve(strict=True)
        reference = run(binary, args.output / "rank1", False, launcher, 1, 2, args.solver)
        if max(map(abs, reference[4:])) < 1.e-5:
            raise ValueError("displaced Si2 produced no measurable force")
        for ranks in (2, 3):
            other = run(binary, args.output / f"rank{ranks}", False, launcher, ranks, 2, args.solver)
            diff = [abs(a - b) for a, b in zip(reference, other)]
            print(f"Si2 {args.solver} 1 vs {ranks} ranks |dE|={diff[0]:.3e} Ha, "
                  f"max |dF|={max(diff[4:]):.3e} Ha/bohr, max |dNormRD|={max(diff[1:4]):.3e}")
            if max(diff) > 1.e-7:
                raise SystemExit(f"{args.solver} rank disagreement")
        return
    cpu = run((args.cpu or args.gpu).resolve(strict=True), args.output / "cpu", False, launcher, method=args.solver)
    if args.solver == "DC" and max(map(abs, cpu[4:])) < 1.e-5:
        raise ValueError("displaced Si8 produced no measurable force")
    gpu = run(args.gpu.resolve(strict=True), args.output / "gpu", True, launcher, method=args.solver)
    diff = [abs(a - b) for a, b in zip(cpu, gpu)]
    print(f"Si8 {args.solver} (3 steps) |dE|={diff[0]:.3e} Ha, max |dF|={max(diff[4:]):.3e} Ha/bohr, "
          f"max |dNormRD|={max(diff[1:4]):.3e}")
    if max(diff) > 1e-7:
        raise SystemExit(f"{args.solver} route disagreement")


if __name__ == "__main__":
    main()
