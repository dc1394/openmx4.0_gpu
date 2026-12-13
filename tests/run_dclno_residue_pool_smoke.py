#!/usr/bin/env python3
"""Verify DC-LNO residue storage and resize with the production C++ owner."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# In a native build the core directory links back to the source checkout.
ROOT = (Path(__file__).resolve().parents[1] / "core").resolve().parent
sys.path.insert(0, str(ROOT / "tests"))
from native_state_test_support import bounded_stack, compiler_command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc")
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--core-library", type=Path, default=os.environ.get("OPENMX_CORE_LIBRARY"))
    args = parser.parse_args()
    if args.sanitize:
        os.environ["OPENMX_TEST_SANITIZERS"] = "ON"
    library = args.core_library
    if library is None:
        suffix = "dylib" if sys.platform == "darwin" else "so"
        for folder in ("build/core/core", "build/core", "build/cpu/core", "build/core-host"):
            path = ROOT / folder / ("libopenmx_core." + suffix)
            if path.is_file():
                library = path
                break
    if library is None:
        parser.error("Pass --core-library pointing at the built OpenMX core library.")
    library = library.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="openmx-dclno-residues-") as directory:
        executable = Path(directory) / "residues"
        subprocess.run(compiler_command("c", args.cc) + [
            "-I" + str(ROOT / "core/include"), "-x", "c", str(ROOT / "tests/dclno_residue_pool.c"),
            "-x", "none", str(library), "-Wl,-rpath," + str(library.parent), "-o", str(executable)
        ], check=True)
        subprocess.run([str(executable)], check=True, preexec_fn=bounded_stack)


if __name__ == "__main__":
    main()
