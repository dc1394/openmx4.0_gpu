"""Exercise native OpenMX, using original input_example reference outputs.
A zero exit code is not sufficient: OpenMX can return 0 for invalid input.
All jobs run in fresh directories with ASCII relative PAO/VPS paths.
"""
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"

def keyword(text, key, value):
    pattern = r"(?im)^[ \t]*" + re.escape(key) + r"[ \t]+[^\r\n]*"
    if re.search(pattern, text):
        return re.sub(pattern, lambda m: key + " " + str(value), text)
    return text.rstrip() + "\n" + key + " " + str(value) + "\n"

def require(condition, message):
    if not condition: raise ValueError(message)

def energies(out):
    return [float(x) for x in re.findall(r"(?m)^\s*Utot\.\s+(" + FLOAT + r")", out)]

def geometry(out):
    body = re.findall(r"(?m)^\s*<coordinates\.forces\s*\n(.*?)^\s*coordinates\.forces>", out, re.S|re.M)
    require(bool(body), "No final coordinates/forces block")
    rows = body[-1].strip().splitlines()
    data = [(r[1], [float(v) for v in r[2:8]]) for r in (l.split() for l in rows[1:])]
    require(len(data) == int(rows[0]) and all(len(v)==6 and all(map(math.isfinite,v)) for _,v in data),
            "Incomplete or nonfinite final coordinates/forces")
    return data

def trajectory(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    i, frames = 0, []
    while i < len(lines):
        count = int(lines[i]); title = lines[i+1]
        require(bool(re.search(r"\bscf_conv=1\b",title)), "SCF did not converge at every step: " + title)
        time = float(re.search(r"\btime=\s*("+FLOAT+r")",title)[1])
        rows = [line.split() for line in lines[i+2:i+2+count]]
        require(len(rows)==count and all(len(x)>=7 for x in rows), "Incomplete trajectory")
        atoms = [(r[0], [float(x) for x in r[1:7]]) for r in rows]
        require(all(all(map(math.isfinite,v)) for _,v in atoms), "Nonfinite trajectory")
        frames.append((time,atoms)); i += 2+count
    return frames

def compare_geom(actual, expected, pos_tol=3e-5, force_tol=3e-5):
    require(len(actual)==len(expected), "Atom count mismatch")
    for (a,x),(b,y) in zip(actual,expected):
        require(a==b and all(abs(u-v) <= (pos_tol if k<3 else force_tol)
                              for k,(u,v) in enumerate(zip(x,y))), f"{a} {x} differs from {b} {y}")

def execute(engine, launcher, dest, case, sample, ranks, settings, extra=""):
    directory = dest/case
    directory.mkdir()
    source = ROOT/"work"/"input_example"/(sample+".dat")
    text = source.read_text(encoding="utf-8")
    for k,v in {"System.Name":"result", "System.CurrrentDirectory":"./", "DATA.PATH":"data",
                "scf.eigen.lib":"scalapack", **settings}.items(): text=keyword(text,k,v)
    text += extra
    (directory/"input.dat").write_text(text,encoding="utf-8")
    species = re.search(r"<Definition\.of\.Atomic\.Species\s*\n(.*?)Definition\.of\.Atomic\.Species>",text,re.S)[1]
    for line in species.strip().splitlines():
        _,basis,vps = line.split("#")[0].split()
        for kind,name in [("PAO",basis.split("-")[0]+".pao"),("VPS",vps+".vps")]:
            target=directory/"data"/kind/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/"DFT_DATA19"/kind/name,target)
    args = ([str(launcher),"-n",str(ranks)] if ranks>1 else []) + [str(engine),"input.dat","-nt","1"]
    env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",OPENMX_GPU="0")
    print("Running",case,"with",ranks,"MPI rank(s)",flush=True)
    with (directory/"console.log").open("wb") as log:
        completed=subprocess.run(args,cwd=directory,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=480)
    log=(directory/"console.log").read_text(encoding="utf-8",errors="replace")
    if completed.returncode != 0 or not (directory/"result.out").is_file():
        raise RuntimeError(f"{case} exit={completed.returncode}\n"+log[-3500:])
    out=(directory/"result.out").read_text(encoding="utf-8",errors="replace")
    require(re.search(r"using\s+"+str(ranks)+r"\s+MPI processes",out), "Wrong MPI world size")
    require("Windows CPU distributed eigensolver: ScaLAPACK" in log, "Expected native CPU backend")
    es=energies(out); frames=trajectory(directory/"result.md")
    require(es and len(es)==len(frames) and all(map(math.isfinite,es)), "Missing energies/frames")
    geom=geometry(out)
    compare_geom(frames[-1][1],geom)
    ref=(source.with_suffix(".out")).read_text(encoding="utf-8")
    return es,frames,geom,ref

def main():
    engine, launcher, dest = (Path(x).resolve() for x in sys.argv[1:])
    dest.mkdir(parents=True,exist_ok=True)
    report = {}
    for ranks in (1,2):
        es,frames,geom,ref=execute(engine,launcher,dest,f"scf-{ranks}","Methane",ranks,{})
        require(len(es)==1 and abs(es[0]-energies(ref)[0])<3e-6,"Methane SCF energy mismatch: "+str(es))
        compare_geom(geom,geometry(ref))
        report[f"scf-{ranks}"]={"Utot_Ha":es,"frames":len(frames)}
    # Repo H2O.opt has two reference iterations. A 0.02 Ha/bohr threshold
    # lies between their forces; allow eight steps so stopping on convergence
    # is distinguishable from exhausting MD.maxIter.
    es,frames,geom,ref=execute(engine,launcher,dest,"opt","H2O",2,{"MD.maxIter":8,"MD.Opt.criterion":0.02})
    reference=energies(ref)
    require(len(es)==len(reference)==2 and all(abs(x-y)<3e-6 for x,y in zip(es,reference)),
            "H2O relaxation energies mismatch: "+str(es))
    compare_geom(geom,geometry(ref))
    max_force=max(math.sqrt(sum(t*t for t in v[3:])) for _,v in geom)
    require(max_force<0.02 and es[-1]<es[0],"H2O force/energy criterion failed")
    report["opt"]={"Utot_Ha":es,"frames":len(frames),"max_force_Ha_per_bohr":max_force}
    velocity="\n<MD.Init.Velocity\n1 0 0 0\n2 200 0 0\n3 -200 0 0\nMD.Init.Velocity>\n"
    es,frames,geom,ref=execute(engine,launcher,dest,"nve","H2O",2,
                              {"MD.Type":"NVE","MD.maxIter":4,"MD.TimeStep":0.25},velocity)
    require(len(es)==4 and abs(es[0]-energies(ref)[0])<3e-6,"NVE initial energy or frame count mismatch")
    times=[t for t,_ in frames]
    require(all(abs((b-a)-0.25)<1e-6 for a,b in zip(times,times[1:])),"NVE time grid mismatch")
    shift=max(abs(a-b) for (_,x),(_,y) in zip(frames[0][1],geom) for a,b in zip(x[:3],y[:3]))
    require(shift>1e-4,"NVE atoms did not move")
    report["nve"]={"Utot_Ha":es,"times_fs":times,"max_displacement_A":shift}
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
