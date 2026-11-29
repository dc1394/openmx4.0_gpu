"""Stage conda-forge's native MIT-licensed x64 build of Microsoft MPI.
The end user needs neither a Conda environment nor an installed MPI service.
Run at build time under MSYS2 with bsdtar; no installer or registry changes.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

def main(dest):
    meta = json.load(urlopen("https://api.anaconda.org/package/conda-forge/msmpi", timeout=45))
    packages = [p for p in meta["files"] if p["version"] == "10.1.1"
                and p["basename"].startswith("win-64/") and p["basename"].endswith(".conda")
                and p["attrs"]["build_number"] in (8, 9)]
    item = max(packages, key=lambda p: p["attrs"]["build_number"])
    name = item["basename"]
    payload = urlopen("https://conda.anaconda.org/conda-forge/" + name, timeout=90).read()
    sha = hashlib.sha256(payload).hexdigest()
    if not item.get("sha256") or sha != item["sha256"]:
        raise ValueError("MS-MPI archive checksum mismatch")
    dest.mkdir(parents=True, exist_ok=True)
    print(name, sha, flush=True)
    with tempfile.TemporaryDirectory() as td:
        archive = Path(td) / "runtime.conda"
        archive.write_bytes(payload)
        with ZipFile(archive) as outer:
            for prefix, members in [("pkg-", ["Library/bin/" + n for n in
                                      ("msmpi.dll", "mpiexec.exe", "smpd.exe")]),
                                    ("info-", ["info/licenses/LICENSE.txt"])]:
                entry, = [n for n in outer.namelist() if n.startswith(prefix) and n.endswith(".tar.zst")]
                # Use a relative archive filename for MSYS tar on Windows.
                (Path(td) / "payload.tar.zst").write_bytes(outer.read(entry))
                for member in members:
                    data = subprocess.check_output(["bsdtar", "-xOf", "payload.tar.zst", member], cwd=td)
                    if not data: raise ValueError("Missing " + member)
                    (dest / Path(member).name).write_bytes(data)
    (dest / "SOURCE.txt").write_text(name + "\nsha256 " + sha + "\n"
        "https://github.com/conda-forge/msmpi-feedstock\nhttps://github.com/microsoft/Microsoft-MPI\n",
        encoding="utf-8")
if __name__ == "__main__":
    main(Path(sys.argv[1]))
