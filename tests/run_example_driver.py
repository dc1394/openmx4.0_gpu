#!/usr/bin/env python3
"""Exercise the OpenMX example driver, including collective I/O failures."""
import argparse
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from run_noncollinear_optics import input_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--launcher", default="mpirun --oversubscribe --bind-to none")
    args = parser.parse_args()
    command = [*shlex.split(args.launcher), "-np", "2", str(args.binary.resolve(strict=True))]
    with tempfile.TemporaryDirectory(prefix="openmx-examples-") as scratch:
        folder = Path(scratch)

        def invoke(mode, error=None, count=1):
            run = subprocess.run([*command, mode, "-nt", "1"], cwd=folder,
                                 text=True, errors="replace", timeout=90,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                          MKL_NUM_THREADS="1", OPENMX_GPU="0"))
            if error:
                ok = (run.returncode > 0 and error in run.stdout and
                      "The comparison can be found" not in run.stdout)
            else:
                ok = run.returncode == 0 and run.stdout.count("The calculation was normally finished.") == count
            if not ok:
                raise RuntimeError(f"{mode} status {run.returncode}, expected {error or 'success'}\n"
                                   + run.stdout[-1900:])
            print(f"{mode} {error or 'success'}")

        spectra = folder / "cddf_example"
        invoke("-runtestCDDF", error="cddf_example")
        spectra.mkdir()
        source = spectra / "water.dat"
        source.write_text(input_text(True, "off", 10))
        invoke("-maketestCDDF")
        reference = spectra / "H2O.df_re"
        if not (spectra / "H2O.df_im").is_file() or not reference.is_file():
            raise ValueError("missing reference spectra")
        text = reference.read_text()
        word = text.split()[-1]
        # Changing just the final datum used to double the reported difference.
        reference.write_text(text[:text.rindex(word)] + str(float(word)+1) + "\n")
        invoke("-runtestCDDF")
        report = folder / "runtestCDDF.result"
        old = report.read_text()
        match = re.search(r"diff Real=\s*(\S+)\s+diff Imag=\s*(\S+)", old)
        if not match or not math.isclose(float(match[1]), 0.01, abs_tol=1.e-6) or abs(float(match[2])) > 1.e-6:
            raise ValueError(f"incorrect CDDF comparison {old}")
        reference.write_text("\n".join(text.splitlines()[:-1]) + "\n")
        invoke("-runtestCDDF", error="H2O.df_re")
        reference.unlink()
        invoke("-runtestCDDF", error="H2O.df_re")
        if report.read_text() != old:
            raise ValueError("a failed comparison replaced the previous result")
        source.write_text(input_text(True, "off", 0))
        invoke("-maketestCDDF", error="CDDF.frequency.grid.total_number")
        if reference.exists():
            raise ValueError("failed input installed a stale reference")
        ordinary = folder / "input_example"
        ordinary.mkdir()
        for name in ("zinc", "alpha"):
            sample = input_text(True, "off", 10).replace("System.Name H2O", f"System.Name {name}")
            (ordinary / f"{name}.dat").write_text(sample.replace("CDDF.start on", "CDDF.start off"))
        invoke("-maketest", count=2)
        previous = folder / "alpha.out"
        saved = previous.read_bytes()
        blocked = folder / "alpha.out.tmp"
        blocked.mkdir()
        invoke("-runtest", error="OpenMX calculation log:")
        if previous.read_bytes() != saved or not (folder / "alpha.DFTSCF").is_file():
            raise ValueError("failed log merge consumed calculation data")
        blocked.rmdir()
        # The next calculation must not append to the failed run's log.
        for fragment in folder.glob("alpha.*"):
            if fragment.is_file():
                fragment.unlink()
        invoke("-runtest", count=2)
        for name in ("alpha", "zinc"):
            output = (folder / f"{name}.out").read_text()
            if (output.count("Elapsed.Time.") != 1 or output.count("*** In DFT ***") != 1 or
                    (folder / f"{name}.CompTime").exists()):
                raise ValueError(f"invalid timing table for {name}")
        rows = (folder / "runtest.result").read_text().splitlines()
        for row, name in zip(rows, ("alpha", "zinc")):
            if (f"{name}.dat" not in row or "diff Utot=" not in row or "diff Force=" not in row or
                    not (ordinary / f"{name}.out").is_file()):
                raise ValueError(f"unexpected test report {rows}")
        if len(rows) < 2 or "Total elapsed time" not in "\n".join(rows):
            raise ValueError(f"incomplete report {rows}")


if __name__ == "__main__":
    main()
