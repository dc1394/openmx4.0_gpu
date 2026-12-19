#!/usr/bin/env python3
"""Exercise production Fourier restart agreement/distribution with real MPI.

Link the native MPI adapter and the C++ core. Cover uneven and empty ranks,
asymmetric species, partial restarts, failures and split archive rows.
"""
import os
from pathlib import Path
import resource
import shlex
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CORE = Path(os.environ["OPENMX_CORE_LIBRARY"]).resolve(strict=True)
compiler = shlex.split(os.environ.get("MPICC", shutil.which("mpicc") or "mpicc"))
launcher = os.environ.get("MPIEXEC") or str(Path(shutil.which(compiler[0]) or compiler[0]).parent / "mpirun")


with tempfile.TemporaryDirectory(prefix="openmx-reciprocal-mpi-") as directory:
    folder = Path(directory)
    binary = folder / "test"
    flags = shlex.split(os.environ.get("CFLAGS", "-O2"))
    command = compiler + flags + ["-std=gnu11", "-I" + str(ROOT / "source"), str(ROOT / "source/openmx_reciprocal_mpi.c"),
                                  str(ROOT / "tests/reciprocal_archive_mpi.c"), str(CORE),
                                 "-Wl,-rpath," + str(CORE.parent), "-lm", "-o", str(binary)]
    subprocess.run(command, check=True)
    environment = {k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "LD_LIBRARY_PATH")}
    environment.update(OMP_NUM_THREADS="1", OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (min(8*1024*1024, hard) if hard > 0 else 8*1024*1024, hard))
    for ranks in (1, 2, 4):
        # Exceed the legacy 300-byte directory buffer without long components.
        output = folder / str(ranks) / ("a" * 160) / ("b" * 160)
        output.mkdir(parents=True)
        subprocess.run([launcher, "--oversubscribe", "--bind-to", "none", "-np", str(ranks),
                        str(binary), str(output) + "/"], check=True, env=environment, timeout=90)
