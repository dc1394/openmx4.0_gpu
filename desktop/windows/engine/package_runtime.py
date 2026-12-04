"""Assemble the native CPU runtime only after its scientific regressions pass."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
def digest(path):
    with path.open("rb") as fp: return hashlib.file_digest(fp,"sha256").hexdigest()
def main():
    build,mpi,prefix,redist,report,dest=(Path(x).resolve() for x in sys.argv[1:])
    evidence=json.loads(report.read_text(encoding="utf-8"))
    tested={"scf-1","scf-2","opt","nve","nvt","npt"}
    if not tested.issubset(evidence): raise ValueError("Incomplete numerical validation")
    engine,launch=dest/"cpu",dest/"mpi"
    engine.mkdir(parents=True); shutil.copytree(mpi,launch)
    # Resolve each private PE dependency recursively. Place msmpi.dll beside
    # *both* executables: an installed System32 version must not take priority.
    def closure(folder, starts):
        queue=list(starts)
        seen=set()
        while queue:
            src=queue.pop()
            if src.name.lower() in seen: continue
            seen.add(src.name.lower())
            target=folder/src.name
            if src!=target: shutil.copy2(src,target)
            info=subprocess.check_output(["objdump","-p",str(target)],text=True,errors="replace")
            for name in re.findall(r"(?im)^\s*DLL Name:\s*(\S+)",info):
                low=name.lower()
                if low in seen: continue
                if low.startswith(("api-ms-","ext-ms-")): continue
                if low.startswith(("msys-","cygwin")): raise ValueError("POSIX runtime dependency: "+name)
                source=next((parent/name for parent in (folder,build,mpi,prefix/"bin",redist)
                             if (parent/name).is_file()),None)
                if source is not None:
                    queue.append(source)
                elif low.startswith(("msvcp1","vcruntime","concrt","lib","msmpi")) or not (Path(os.environ["SystemRoot"])/"System32"/name).is_file():
                    raise FileNotFoundError(f"{target.name}: {name}")
    closure(engine,[build/"openmx_cpu.exe"])
    closure(launch,[launch/"mpiexec.exe",launch/"smpd.exe",launch/"msmpi.dll"])
    shutil.copytree(ROOT/"DFT_DATA19",dest/"DFT_DATA19")
    shutil.copytree(prefix/"share"/"licenses",dest/"licenses"/"ucrt64")
    shutil.copy2(mpi/"LICENSE.txt",dest/"licenses"/"Microsoft-MPI.txt")
    kokkos=build/"_deps"/"kokkos-src"/"LICENSE"
    if not kokkos.is_file(): raise FileNotFoundError(kokkos)
    shutil.copy2(kokkos,dest/"licenses"/"Kokkos.txt")
    elpa_source = ROOT/"desktop"/"third_party"/"elpa-2018.05.001"
    shutil.copytree(elpa_source,dest/"sources"/"elpa-2018.05.001")
    shutil.copytree(Path(__file__).parent/"elpa2",dest/"sources"/"elpa-windows")
    shutil.copy2(Path(__file__).parent/"elpa2"/"COPYING.LESSER",dest/"licenses"/"ELPA-LGPL-3.txt")
    shutil.copy2(report,dest/"validation.json")
    (dest/"build-packages.txt").write_bytes(subprocess.check_output(["pacman","-Q"]))
    def item(path):
        return {"path":"runtime/"+path.relative_to(dest).as_posix(),"sha256":digest(path)}
    data={"format":2,"validation":"passed","sourceCommit":os.environ["GITHUB_SHA"],
          "cpu":{**item(engine/"openmx_cpu.exe"),"eigensolver":"elpa2", "eigensolvers":["elpa2","scalapack"],
                 "features":["mpi","bands","dos","fermi","mo","md:nomd","md:opt","md:nve","md:nvt_vs","md:npt_vs_wv",
                             "solver:cluster","solver:band","spin:off","xc:lda","xc:gga-pbe"] + evidence.get("additionalFeatures",[])},
          "mpi":item(launch/"mpiexec.exe")}
    (dest/"manifest.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(data,indent=2))
if __name__=="__main__": main()
