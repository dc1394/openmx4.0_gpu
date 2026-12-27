#!/usr/bin/env python3
"""Keep the complex core-hole penalty of a spin-orbit SCF through restarts and +U.

The penalty that empties one |J,M> state is complex, and its real part alone
empties two orbitals. SiH4 with a Si 2p hole has a closed valence shell, so the
restarts from the files of the ground state and of the hole have to reach the
energy of the calculation from scratch. So do the DFT+U branches with U = 0.
"""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
# NormRD of the hole state levels off near 1e-5. dUele then wanders around 1e-7,
# and a tighter criterion can take more than 100 steps at an unchanged Utot.
INPUT = """System.CurrrentDirectory ./
System.Name {name}
DATA.PATH {data}
level.of.stdout 1
level.of.fileout 0
Species.Number 2
<Definition.of.Atomic.Species
  Si Si8.0_2p_CH-s2p2d1 Si_PBE19_2p
  H H6.0-s2p1 H_PBE19
Definition.of.Atomic.Species>
Atoms.Number 5
Atoms.SpeciesAndCoordinates.Unit Ang
<Atoms.SpeciesAndCoordinates
  1 Si 0.0000 0.0000 0.0000 5.0 5.0 0.0 0.0 0.0 0.0 0 off
  2 H 0.8545 0.8545 0.8545 0.5 0.5 0.0 0.0 0.0 0.0 0 off
  3 H -0.8545 -0.8545 0.8545 0.5 0.5 0.0 0.0 0.0 0.0 0 off
  4 H -0.8545 0.8545 -0.8545 0.5 0.5 0.0 0.0 0.0 0.0 0 off
  5 H 0.8545 -0.8545 -0.8545 0.5 0.5 0.0 0.0 0.0 0.0 0 off
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit Ang
<Atoms.UnitVectors
  9.0 0.0 0.0
  0.0 9.0 0.0
  0.0 0.0 9.0
Atoms.UnitVectors>
scf.XcType GGA-PBE
scf.SpinPolarization NC
scf.SpinOrbit.Coupling on
scf.ElectronicTemperature 300.0
scf.energycutoff 120.0
scf.maxIter 100
scf.EigenvalueSolver Cluster
scf.Mixing.Type rmm-diish
scf.Init.Mixing.Weight 0.20
scf.Min.Mixing.Weight 0.01
scf.Max.Mixing.Weight 0.40
scf.Mixing.History 15
scf.Mixing.StartPulay 6
scf.criterion 1.0e-7
scf.restart {restart}
scf.restart.filename {files}
MD.Type nomd
MD.maxIter 1
"""
HOLE = """scf.core.hole on
<core.hole.state
  1 p 1
core.hole.state>
scf.system.charge 1.0
"""
HUBBARD = """scf.Hubbard.U on
scf.Hubbard.Occupation {occupation}
<Hubbard.U.values
  Si 1s 0.0 2s 0.0 1p 0.0 2p 0.0 1d 0.0
  H 1s 0.0 2s 0.0 1p 0.0
Hubbard.U.values>
"""


def run(binary, folder, name, files, restart, hole, occupation=None):
    text = INPUT.format(name=name, data=ROOT / "DFT_DATA19", restart=restart, files=files)
    text += (HOLE if hole else "") + (HUBBARD.format(occupation=occupation) if occupation else "")
    (folder / f"{name}.dat").write_text(text)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run(["mpiexec", "-n", "2", str(binary), f"{name}.dat", "-nt", "1"], cwd=folder,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                            timeout=600, env=env)
    if result.returncode or "The SCF was achieved" not in result.stdout:
        raise RuntimeError(f"{name}: {result.stdout[-2500:]}")
    if restart == "on" and "Found restart files" not in result.stdout:
        raise RuntimeError(f"{name}: the restart files were not read")
    residuals = [float(value) for value in re.findall(r"NormRD\s*=\s*(\S+)", result.stdout)]
    energies = re.findall(r"^\s*Utot\.\s+(\S+)", (folder / f"{name}.out").read_text(errors="replace"), re.M)
    if len(energies) != 1 or len(residuals) < 2 or not all(map(math.isfinite, residuals + [float(energies[0])])):
        raise ValueError(f"{name}: missing total energy or SCF residuals")
    print(f"{name}: {len(residuals)} SCF steps, second NormRD {residuals[1]:.3e}, Utot {energies[0]} Ha")
    return float(energies[0]), residuals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory(prefix="openmx-core-hole-") as tmp:
        folder = Path(tmp)
        run(binary, folder, "ground", "ground", "off", False)
        energy, scratch = run(binary, folder, "hole", "hole", "off", True)
        # The files of the ground state do not contain the penalty.
        started, _ = run(binary, folder, "excited", "ground", "on", True)
        resumed, residuals = run(binary, folder, "resumed", "hole", "on", True)
        for label, value in (("ground-state", started), ("core-hole", resumed)):
            if abs(value - energy) > 1.0e-6:
                raise ValueError(f"restart from the {label} files changed Utot by {value - energy:.3e} Ha")
        if residuals[1] > 1.0e-2 or len(residuals) >= len(scratch):
            raise ValueError(f"the converged core-hole SCF did not resume: {residuals[:6]}")
        print("Spin-orbit core-hole restarts kept the complete penalty")
        for occupation in ("onsite", "full", "dual"):
            value, _ = run(binary, folder, occupation, occupation, "off", True, occupation)
            if abs(value - energy) > 1.0e-6:
                raise ValueError(f"scf.Hubbard.Occupation={occupation} with U = 0 changed Utot by {value - energy:.3e} Ha")
        print("The DFT+U branches kept the complete penalty")


if __name__ == "__main__":
    main()
