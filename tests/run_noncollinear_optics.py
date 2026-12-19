#!/usr/bin/env python3
"""Compare collinear and spinor band and cluster optical spectra across MPI layouts."""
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


def input_text(cluster=False, spin="NC", points=40, optical_grid=None):
    # Leave scf.Generation.Kpoint unspecified to exercise the GCenter default.
    if cluster:
        source = (ROOT / "work/H2O.dat").read_text()
        source = source.replace("O7.0-s2p2d1", "O7.0-s1p1").replace("H7.0-s2p1", "H7.0-s1")
    else:
        source = (ROOT / "work/cddf_example/Si2_k10x10x10.dat").read_text()
        source = source.replace("Si7.0-s2p2d1", "Si7.0-s1p1")
    if spin == "NC":
        source, count = re.subn(r"(?m)^([ \t]*[123][ \t]+(?:Si|H|O)[ \t]+[^#\n]+)$",
                                r"\1 0.0 0.0 0.0 0.0 1", source)
        if count != (3 if cluster else 2):
            raise ValueError("unexpected atom count")
    grid = "1 1 1" if cluster else "2 1 1"
    settings = {"System.Name": "H2O" if cluster else "Si2", "DATA.PATH": ROOT / "DFT_DATA19",
                "scf.SpinPolarization": spin, "scf.eigen.lib": "elpa2",
                "scf.energycutoff": 100, "scf.maxIter": 3, "scf.Kgrid": grid,
                "CDDF.Kgrid": optical_grid or grid, "CDDF.frequency.grid.total_number": points}
    if cluster:
        settings.update({"MD.Type": "Nomd", "CDDF.start": "on", "CDDF.maximum_energy": 10})
    keys = {key.lower() for key in settings}
    lines = [line for line in source.splitlines() if not line.split() or line.split()[0].lower() not in keys]
    lines.extend(f"{key} {value}" for key, value in settings.items())
    return "\n".join(lines) + "\n"


def read_rows(path, width, points):
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    if len(rows) != points+1 or any(len(row) != width or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError(f"invalid optical spectrum in {path}")
    if any(abs(row[0] - index * 10.0/points) > 5.1e-6 for index, row in enumerate(rows)):
        raise ValueError(f"incorrect frequency grid in {path}")
    return rows


def spectrum(path, cluster, spin, points):
    rows = read_rows(path, 11 if spin == "off" else 29, points)
    for row in rows:
        if not math.isclose((row[1]+row[5]+row[9])/3, row[10], rel_tol=1.e-13, abs_tol=1.1e-7):
            raise ValueError(f"incorrect diagonal average at {row[0]} eV in {path}")
        if spin == "off":
            continue
        for i in range(9):
            # Spin columns contain response contributions. The identity
            # enters the total dielectric tensor once, also at zero energy.
            identity = int(path.suffix == ".df_re" and i in (0, 4, 8))
            a, b = row[11+i], row[20+i]
            if abs(row[1+i]-a-b-identity) > 1.6e-7 + 1.e-14*(abs(a)+abs(b)):
                raise ValueError(f"incorrect spin sum at {row[0]} eV, component {i} in {path}")
    if cluster and spin == "NC":
        # Dropping the last state splits the degenerate spin pair in H2O.
        peak = max(abs(x) for row in rows for x in row[1:10])
        imbalance = max(abs(row[i+11]-row[i+20]) for row in rows for i in range(9))
        if imbalance > max(1.e-6,peak*1.e-5):
            raise ValueError(f"spin imbalance {imbalance} at peak {peak} in {path}")
    # Total tensor and trace are independent of the choice of degenerate spinors.
    return [value for row in rows for value in row[1:11]]


def check_properties(path, name, points, spectra):
    keys = ("refractive_index", "extinction", "absorption", "reflection", "transmission")
    props = [read_rows(path / f"{name}.{key}", 10, points) for key in keys]
    for k in range(points+1):
        energy = 10.0*k/points
        for i in range(9):
            n, extinction, absorption, reflection, transmission = (p[k][i+1] for p in props)
            real, imag = (spectra[key][10*k+i] for key in ("df_re", "df_im"))
            # Allow for seven digits after the decimal point in every column.
            tolerance = 1.1e-7*(1 + n + extinction)
            expected = 100*((n-1)**2 + extinction**2)/((n+1)**2 + extinction**2)
            if (n < 0 or extinction < 0 or abs(n*n-extinction**2-real) > tolerance or
                    abs(2*n*extinction-abs(imag)) > tolerance or
                    abs(2*energy*extinction*1.e9/(0.65821195144*299792458)-absorption) > 6.e-6 or
                    abs(reflection-expected) > 3.e-5 or abs(reflection+transmission-100) > 1.1e-7):
                raise ValueError(f"invalid optical properties for {name} at {energy} eV, component {i}")


def check_dos(path, name, log):
    # The CDDF mesh determines its own potential and applies a shift in eV.
    # Neither value should escape to subsequent DOS or SCF output.
    shift = re.search(r"Shifted Chemical Potential\s*=\s*\S+\s*\+\s*(\S+)", log)
    if not shift or abs(float(shift[1])-1.25) > 1.e-5:
        raise ValueError("missing optical shift")
    scf = re.search(r"Chemical Potential \(Hartree\)\s*=\s*(\S+)",
                    (path / f"{name}.out").read_text())
    dos = re.search(r"^ChemP\s+(\S+)", (path / f"{name}.Dos.val").read_text(), re.M)
    if not scf or not dos or not math.isclose(float(scf[1]), float(dos[1]), abs_tol=5.1e-7):
        raise ValueError(f"optical chemical potential leaked into DOS for {name}: {scf}, {dos}")


def run(binary, launcher, ranks, mode=None, cluster=False, spin="NC", points=40, dos=False,
        threads=1, position=False, optical_grid=None, expected_error=None):
    with tempfile.TemporaryDirectory(prefix="openmx-cddf-") as folder:
        path = Path(folder)
        name = "H2O" if cluster else "Si2"
        text = input_text(cluster, spin, points, optical_grid)
        if position:
            text += "CDDF.approach 1\n"
        if dos:
            text += ("CDDF.shift_ChemP 1.25\nDos.fileout on\n"
                     "Dos.Erange -20 20\nDos.Kgrid 2 2 2\n")
        grid = r"0\.00000\s+0\.50000"
        if mode:
            text += f"scf.Generation.Kpoint {mode}\n"
        if mode or spin != "NC":
            grid = r"-0\.25000\s+0\.25000"
        (path / f"{name}.dat").write_text(text)
        cmd = [*shlex.split(launcher), "-np", str(ranks), str(binary), f"{name}.dat", "-nt", str(threads)]
        proc = subprocess.run(cmd, cwd=path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", timeout=180,
                              env=dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1",
                                       MKL_NUM_THREADS="1", OPENMX_GPU="0"))
        if expected_error:
            if (proc.returncode <= 0 or expected_error not in proc.stdout or
                    "<DFT>" in proc.stdout or "<Optical calculations start>" in proc.stdout or
                    "The calculation was normally finished." in proc.stdout):
                raise RuntimeError(f"expected early rejection of {expected_error}\n{proc.stdout[-1600:]}")
            return
        charges = re.findall(r"\btotal=\s*(\S+)\s+ideal\(neutral\)", proc.stdout)
        if (proc.returncode or "The calculation was normally finished." not in proc.stdout or
                "on entry to descinit" in proc.stdout.lower() or
                "<Optical calculations end" not in proc.stdout or
                (not cluster and not re.search(r"CDDF\.KGrids1:\s+" + grid, proc.stdout)) or
                (optical_grid and not re.search(r"CDDF\.KGrids2:\s+" + grid, proc.stdout)) or
                len(charges) != 3 or not all(math.isclose(float(x), 8.0, abs_tol=1.e-5) for x in charges)):
            raise RuntimeError(f"{ranks} ranks x {threads} threads failed {name} {mode or ''} optics, "
                               f"electron counts {charges}\n{proc.stdout[-2400:]}")
        if dos:
            check_dos(path, name, proc.stdout)
        spectra = {key: spectrum(path / f"{name}.{key}", cluster, spin, points) for key in FILES}
        check_properties(path, name, points, spectra)
        return spectra


def compare(serial, shared, name, spin):
    for key in FILES:
        scale = max(map(abs, serial[key]))
        delta = max(abs(a - b) for a, b in zip(serial[key], shared[key]))
        if not scale or delta > scale * 1.e-5:
            raise ValueError(f"{name} {spin} {key} peak {scale}, maximum difference {delta}")
        print(f"{name} {spin} {key} max difference / peak {delta / scale:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--launcher", default="mpirun --bind-to none")
    args = parser.parse_args()
    # Three SCF iterations exercise the optical path without testing convergence.
    binary = args.binary.resolve(strict=True)
    # A malformed mesh must fail on all ranks before SCF or optical allocations.
    run(binary, args.launcher, 2, spin="on", optical_grid="65536 256 128",
        expected_error="CDDF.Kgrid requires positive dimensions")
    run(binary, args.launcher, 2, cluster=True, points=0,
        expected_error="CDDF.frequency.grid.total_number must be positive")
    # For H2O, 1 rank reads local orbitals while 4 ranks exercise halos,
    # an empty rank and per-thread scratch. Spinors always use position.
    # The collinear band uses an independent optical mesh. One rank must
    # visit both spins serially, four ranks split the spin and k groups.
    for cluster, name, spin in ((False, "Si2", "NC"), (False, "Si2", "on"),
                                (True, "H2O", "NC"),
                                (True, "H2O", "off"), (True, "H2O", "on")):
        options = dict(cluster=cluster, spin=spin, position=cluster and spin == "on",
                       optical_grid="2 2 1" if not cluster and spin == "on" else None)
        serial = run(binary, args.launcher, 1, **options)
        shared = run(binary, args.launcher, 4, threads=1 if spin == "NC" and not cluster else 2,
                     **options)
        compare(serial, shared, name, spin)
    # On the shifted optical mesh this becomes one k point. The 11 x 1
    # process grid for eight orbitals leaves three empty ScaLAPACK rows.
    reference = run(binary, args.launcher, 1, spin="off")
    sparse = run(binary, args.launcher, 11, spin="off")
    compare(reference, sparse, "Si2", "off")
    # The only allowed empty orbital in this window is the final one.
    # A zero-based index used as a count produces no absorption at all.
    water = run(binary, args.launcher, 2, cluster=True, spin="off")
    if not max(map(abs, water["cd_re"])) or not max(map(abs, water["df_im"])):
        raise ValueError("missing transition to the last H2O state")
    run(binary, args.launcher, 2, cluster=True, spin="on")
    # A scalar symmetry multiplicity must not rescale the spinor density.
    run(binary, args.launcher, 2, "none")
    # The dc row still needs two samples when only one frequency is requested.
    # Exercise both band paths with DOS output after the optical calculation.
    run(binary, args.launcher, 2, "none", spin="off", points=1, dos=True, position=True)
    run(binary, args.launcher, 2, points=1, dos=True)


if __name__ == "__main__":
    main()
