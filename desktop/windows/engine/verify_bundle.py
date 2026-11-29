"""Run the deployed Qt controls and actual MPI workers with a system-only PATH."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from validate import ROOT, keyword

def main():
    package, dest = (Path(x).resolve() for x in sys.argv[1:])
    dest.mkdir(parents=True,exist_ok=True)
    env={k:v for k,v in os.environ.items() if not (k.upper().startswith(("MSMPI","OPENMX","QT_","CONDA","OMP_","OPENBLAS")))}
    env.update(PATH=os.environ["SystemRoot"]+"/System32;"+os.environ["SystemRoot"],QT_QPA_PLATFORM="offscreen")
    for name,deck,mode,ranks,maxsteps in [
        ("scf","Methane.dat","nomd",1,1), ("opt","H2O.dat","opt",2,8),
        ("md","H2O_NVE.dat","nve",2,4)]:
        case=dest/name
        case.mkdir()
        if mode=="opt":
            # This original deck has a paired, two-step reference result.
            source=ROOT/"work"/"input_example"/deck
        else: source=package/"examples"/deck
        inp=keyword(source.read_text(encoding="utf-8"),"MD.maxIter",maxsteps)
        if mode=="opt": inp=keyword(inp,"MD.Opt.criterion","0.02")
        dat=case/"入力.dat"; dat.write_text(inp,encoding="utf-8")
        result=subprocess.run([str(package/"OpenMXDesktop.exe"),"--verify-calculation",str(dat),
                               str(case),str(ranks)],env=env,cwd=dest,timeout=510)
        outcomes=list(case.glob("*/result.json"))
        logs=list(case.glob("*/console.log"))
        if result.returncode or len(outcomes)!=1:
            tail=logs[0].read_text(errors="replace")[-1800:] if logs else "(no worker log)"
            raise RuntimeError(f"{name}: GUI exit {result.returncode}; "+tail)
        job=outcomes[0].parent
        status=json.loads(outcomes[0].read_text(encoding="utf-8"))
        if status["status"]!="complete" or status["frames"]!={"scf":1,"opt":2,"md":4}[name]:
            raise ValueError(f"{name}: {status}")
        snapshot=json.loads((job/"run.json").read_text(encoding="utf-8"))
        output=(job/(snapshot["system"]+".out")).read_text(encoding="utf-8",errors="replace")
        if f"using {ranks} MPI processes and 2 OpenMP threads" not in output:
            raise ValueError("GUI resource counts differ from the actual MPI/OpenMP run")
        print(name,status,flush=True)
if __name__=="__main__": main()
