#!/usr/bin/env python3
"""Check numerical invariants of the native two-centre, GGA and MD helpers."""
from pathlib import Path
import subprocess
import tempfile

from native_state_test_support import compiler_command
from run_cluster_col_state_cpu import function

SOURCE = Path(__file__).resolve().parents[1] / "source"


def main():
    grid = (SOURCE / "Set_XC_Grid.c").read_text()
    md = (SOURCE / "MD_pac.c").read_text()
    with tempfile.TemporaryDirectory(prefix="openmx-numerics-") as directory:
        folder = Path(directory)
        (folder / "native_helpers.inc").write_text("\n".join([
            function(grid, "SXG_inverse_grid"), function(grid, "SXG_gradient_weights"),
            function(md, "langevin_uniform"), function(md, "geometry_block")]))
        test = Path(__file__).with_name("numerical_regressions.cpp")
        exe = folder / "check"
        subprocess.run(compiler_command("c++") + ["-I" + str(SOURCE), "-I" + str(folder),
                                                  str(test), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
