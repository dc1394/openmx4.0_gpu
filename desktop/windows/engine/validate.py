"""Exercise native OpenMX, using original input_example reference outputs.
A zero exit code is not sufficient: OpenMX can return 0 for invalid input.
All jobs run in fresh directories with ASCII relative PAO/VPS paths.
"""
import argparse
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

def check_matrix_progress(stream, level, gpu, step=1):
    lines = stream.splitlines()
    suffix = " (GPU-accelerated)" if gpu else ""
    for matrix in ("overlap", "nonlocal", "VNA projector"):
        prefix = f"<MD={step:2d}>  Calculation of the {matrix} matrix"
        actual = [line for line in lines if line.startswith(prefix)]
        require(actual == ([prefix + suffix] if level > 0 else []), f"Unexpected {matrix} progress: {actual}")
    require("GPU対角化 有効" not in stream and "OPENMX_CUDA_SOLVE" not in stream,
            "A desktop solver badge or a private solve record escaped into the console")

def check_force_progress(stream, level, gpu):
    header = "<MD= 1>  Force calculation"
    lines = stream.splitlines()
    require([row for row in lines if row.startswith(header)] == ([header] if level > 0 else []),
            "Unexpected OpenMX force heading")
    for number in range(1, 8):
        suffix = (" (GPU reduction)" if number in (1,2,5) else " (GPU-accelerated)") if gpu else ""
        rows = [row for row in lines if row.startswith(f"  Force calculation #{number}")]
        require(rows == ([f"  Force calculation #{number}"+suffix] if level > 0 else []),
                f"Unexpected force stage {number}: {rows}")

def check_console_forces(log, atom_count, ranks):
    # A rank switch between tiny writes makes MS-MPI insert a newline.
    # Test the actual merged stream, including output from atom owners.
    fragments = re.search(r"(?m)^(?:\S\r?\n){8,}", log)
    if fragments:
        raise ValueError(f"Fragmented MPI console output: {fragments[0][:36]!r}")
    require(re.search(r"(?m)^<DFT> +NormRD\s*=", log), "Missing SCF convergence progress")
    row = re.compile(r"<Total_Ene> +force\(([678t])\) +myid= *([0-9]+) +"
                     r"(?:Mc_AN= *[0-9]+ +)?Gc_AN= *([0-9]+)" + (r" +(" + FLOAT + r")")*3 + r" *")
    expected = list(range(1, atom_count+1))
    records = {kind: [] for kind in ("6","7","8","t")}
    for line in log.splitlines():
        match = row.fullmatch(line)
        if match:
            kind, rank, atom, *xyz = match.groups()
            require(all(math.isfinite(float(x)) for x in xyz), "Non-finite console force")
            records[kind].append((int(rank), int(atom)))
    for kind, rows in records.items():
        require(sorted(atom for _,atom in rows) == expected, f"Missing or duplicate force({kind}) rows: {rows}")
        owners = {rank for rank,_ in rows}
        require(owners == ({0} if kind in ("8","t") else set(range(ranks))),
                f"Wrong reporting ranks for force({kind}): {owners}")
    print(f"MPI console: {atom_count} complete rows per force term, {ranks} ranks, SCF progress intact", flush=True)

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

def compare_force_history(actual, reference):
    """Compare every atom and axis at the same MD step; .md forces are in Ha/bohr."""
    a, b = trajectory(actual/"result.md"), trajectory(reference/"result.md")
    require(len(a) == len(b) and len(a) > 0, f"{actual.name}: different trajectory lengths")
    max_force = 0.0
    compared = 0
    for step, ((t, atoms), (u, target)) in enumerate(zip(a, b), 1):
        require(abs(t-u) < 1e-6, f"{actual.name}: different time at step {step}")
        compare_geom(atoms, target)
        for (_, x), (_, y) in zip(atoms, target):
            max_force = max(max_force, *(abs(x[i]-y[i]) for i in (3, 4, 5)))
            compared += 3
    print(f"{actual.name}: compared {compared} atom-force components across {len(a)} frame(s); "
          f"max |delta F|={max_force:.3e} Ha/bohr", flush=True)
    return {"frames": len(a), "components": compared, "max_abs_delta_Ha_per_bohr": max_force}

def ene_rows(directory):
    rows = [[float(v) for v in l.split()] for l in (directory/"result.ene").read_text().splitlines() if l.strip()]
    require(all(len(r)>=30 and all(math.isfinite(r[k]) for k in (1,13,14,15,18,29))
                for r in rows), "Missing/nonfinite .ene fields")
    return rows

def execute(engine, launcher, dest, case, sample, ranks, settings, extra="", force_gpu=None):
    directory = dest/case
    directory.mkdir()
    source = ROOT/"work"/("input_example/"+sample+".dat" if sample!="Si_NPT_VS_WV" else sample+".dat")
    text = source.read_text(encoding="utf-8")
    for k,v in {"System.Name":"result", "System.CurrrentDirectory":"./", "DATA.PATH":"data",
                "scf.eigen.lib":"gpusolver" if os.environ.get("OPENMX_TEST_CUDA_DEVICES") else "elpa2", **settings}.items(): text=keyword(text,k,v)
    text += extra
    (directory/"input.dat").write_text(text,encoding="utf-8")
    species = re.search(r"<Definition\.of\.Atomic\.Species\s*\n(.*?)Definition\.of\.Atomic\.Species>",text,re.S)[1]
    for line in species.strip().splitlines():
        _,basis,vps = line.split("#")[0].split()
        for kind,name in [("PAO",basis.split("-")[0]+".pao"),("VPS",vps+".vps")]:
            target=directory/"data"/kind/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(Path(os.environ.get("OPENMX_TEST_DATA_ROOT",ROOT/"DFT_DATA19"))/kind/name,target)
    args = ([str(launcher),"-n",str(ranks)] if ranks>1 else []) + [str(engine),"input.dat","-nt","1"]
    env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",OPENMX_GPU="0",OPENMX_VALIDATE_MATRIX="1")
    if force_gpu is not None:
        env["OPENMX_FORCE_GPU"] = "1" if force_gpu else "0"
    devices=os.environ.get("OPENMX_TEST_CUDA_DEVICES")
    if devices:
        (directory/".openmx-console").mkdir()
        env.update(CUDA_VISIBLE_DEVICES=devices,OPENMX_GPU="1",OMX_DESKTOP_SOLVE_RECEIPT="1",
                   OMX_DESKTOP_GPU_COUNT=str(len(devices.split(","))))
    print("Running",case,"with",ranks,"MPI rank(s)",flush=True)
    with (directory/"console.log").open("wb") as log:
        completed=subprocess.run(args,cwd=directory,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=480)
    log=(directory/"console.log").read_text(encoding="utf-8",errors="replace")
    if completed.returncode != 0 or not (directory/"result.out").is_file():
        raise RuntimeError(f"{case} exit={completed.returncode}\n"+log[-3500:])
    out=(directory/"result.out").read_text(encoding="utf-8",errors="replace")
    require(re.search(r"using\s+"+str(ranks)+r"\s+MPI processes",out), "Wrong MPI world size")
    if devices:
        count=len(devices.split(","))
        receipt=directory/".openmx-console"/f"cuda-solve-{count}.ok"
        require(receipt.is_file() and receipt.stat().st_size == 0, "Missing completed CUDA solve on the requested devices")
    elif settings.get("scf.eigen.lib")=="scalapack":
        require("Windows CPU distributed eigensolver: ScaLAPACK" in log, "Expected ScaLAPACK")
    else:
        require("OPENMX_ELPA2_SOLVE two-stage FP64 completed" in log, "Missing completed ELPA2 solve")
    if sample == "Methane":
        match = re.search(r"(?im)^level\.of\.stdout\s+(-?\d+)", text)
        level = int(match[1]) if match else 1
        check_matrix_progress(log, level, bool(devices))
        check_force_progress(log, level, bool(devices) and force_gpu is not False)
        if os.environ.get("OPENMX_TEST_FORCE_REFERENCE"):
            active=(directory/"force-reference.txt").read_text().splitlines()
            require(active == [f"{k} {int(force_gpu is not False)}" for k in ("1","2","3","4","5","HNL","6","7")],
                    f"Numerical force path bypassed: {active}")
        if level > 0:
            label = "<Cluster>  Solving the eigenvalue problem" + (" (GPU-accelerated)" if devices else "") + "..."
            require(label in log.splitlines(), "Unexpected eigensolver progress")
    for line in log.splitlines():
        if line.startswith("MATRIX "): print(line,flush=True)
    es=energies(out)
    print(case, "energy components / last SCF history:", flush=True)
    for line in out.splitlines():
        if re.match(r"^\s*(?:U[a-zA-Z0-9]+\.|SCF=\s+[123]  |Total Spin Moment|Sum of MulP)",line): print(line)
    frames=trajectory(directory/"result.md")
    require(es and len(es)==len(frames) and all(map(math.isfinite,es)), "Missing energies/frames")
    # MD writes per-step coordinates/forces to .md; optimization/SCF
    # additionally writes the final coordinates.forces block to .out.
    geom=frames[-1][1]
    if settings.get("MD.Type", "").upper() not in ("NVE","NVT_VS","NPT_VS_WV"):
        geom=geometry(out)
        compare_geom(frames[-1][1],geom)
    if settings.get("MD.Type","").upper().startswith("NPT_"):
        # MD_pac.c writes a separate 10-column NPT ensemble log, not iterout_md's .ene.
        rows=[[float(v) for v in line.split()] for line in (directory/"result.npt.ene").read_text().splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
        require(len(rows)==len(es) and all(len(r)==10 and all(map(math.isfinite,r)) and
                r[0]==k and r[2]>0 and abs(r[5]-e)<2e-6 for k,(r,e) in enumerate(zip(rows,es),1)),
                "NPT step, cell, or electronic energy disagreement between .npt.ene and .out")
    else:
        rows = ene_rows(directory)
        require(len(rows)==len(es) and all(abs(row[14]-e)<2e-6 for row,e in zip(rows,es)),
                "Electronic total energy disagreement between .ene and .out")
    ref=source.with_suffix(".out").read_text(encoding="utf-8") if sample!="Si_NPT_VS_WV" else ""
    return es,frames,geom,ref

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("engine",type=Path); parser.add_argument("launcher",type=Path); parser.add_argument("dest",type=Path)
    parser.add_argument("--cuda-devices",metavar="0,1")
    parser.add_argument("--compare-forces", type=Path, metavar="CPU_RESULTS")
    args=parser.parse_args()
    if args.cuda_devices:
        parts=args.cuda_devices.split(",")
        require(all(p.isascii() and p.isdigit() for p in parts) and len(set(map(int,parts)))==len(parts),"Invalid GPU list")
        os.environ["OPENMX_TEST_CUDA_DEVICES"]=args.cuda_devices
    else: os.environ.pop("OPENMX_TEST_CUDA_DEVICES",None)
    engine, launcher, dest = args.engine.resolve(),args.launcher.resolve(),args.dest.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    report = {"backend":"cuda" if args.cuda_devices else "cpu","cudaDevices":args.cuda_devices}
    for ranks in (1,2):
        es,frames,geom,ref=execute(engine,launcher,dest,f"scf-{ranks}","Methane",ranks,{})
        if ranks==1 and abs(es[0]-energies(ref)[0])>=3e-6:
            # Help identify a host kernel regression without letting an alternate path pass the primary test.
            os.environ["OPENMX_HOST_SIMD"]="legacy"
            execute(engine,launcher,dest,"scf-legacy","Methane",1,{})
        require(len(es)==1 and abs(es[0]-energies(ref)[0])<3e-6,"Methane SCF energy mismatch: "+str(es))
        compare_geom(geom,geometry(ref))
        report[f"scf-{ranks}"]={"Utot_Ha":es,"frames":len(frames)}
    if args.cuda_devices or os.environ.get("OPENMX_TEST_FORCE_REFERENCE"):
        es, _, geom, ref = execute(engine, launcher, dest, "force-host", "Methane", 2, {}, force_gpu=False)
        require(len(es)==1 and abs(es[0]-energies(ref)[0])<3e-6, "Force fallback changed the SCF energy")
        compare_geom(geom,geometry(ref))
    if os.name == "nt" and not args.cuda_devices:
        es, _, geom, ref = execute(engine, launcher, dest, "scf-console-4", "Methane", 4, {"level.of.stdout":2})
        require(len(es)==1 and abs(es[0]-energies(ref)[0])<3e-6, "Four-rank methane energy mismatch")
        compare_geom(geom,geometry(ref))
        check_console_forces((dest/"scf-console-4"/"console.log").read_text(encoding="utf-8"), len(geom), 4)
        report["scf-console-4"] = {"Utot_Ha":es, "atoms":len(geom)}
    if not args.cuda_devices:
        es,_,geom,ref=execute(engine,launcher,dest,"scf-scalapack","Methane",2,{"scf.eigen.lib":"scalapack"})
        require(abs(es[0]-energies(ref)[0])<3e-6,"ScaLAPACK methane SCF energy mismatch")
        compare_geom(geom,geometry(ref))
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
    total=[row[15] for row in ene_rows(dest/"nve")]
    drift=max(total)-min(total)
    require(drift<1e-4, "Short NVE total-energy drift: "+str(drift))
    report["nve"]={"Utot_Ha":es,"times_fs":times,"max_displacement_A":shift,"energy_span_Ha":drift}
    thermostat="\n<MD.TempControl\n1\n4 1 300.0 0.5\nMD.TempControl>\n"
    es,frames,geom,_=execute(engine,launcher,dest,"nvt","H2O",2,
                            {"MD.Type":"NVT_VS","MD.maxIter":4,"MD.TimeStep":0.25},
                            velocity+thermostat)
    rows=ene_rows(dest/"nvt")
    require(len(frames)==4 and all(abs(r[17]-300)<1e-5 and r[18]>0 for r in rows)
            and abs(rows[-1][13]-ene_rows(dest/"nve")[-1][13])>1e-5, "Inactive thermostat")
    report["nvt"]={"frames":len(frames),"target_K":rows[-1][17],"temperature_K":[r[18] for r in rows]}
    # Fixed velocities keep this barostat regression reproducible across hosts.
    si_velocity="\n<MD.Init.Velocity\n" + "\n".join(
        f"{i+1} {x} {y} {z}" for i,(x,y,z) in enumerate([
        (250,100,0),(-250,-100,0),(0,200,100),(0,-200,-100),
        (100,0,220),(-100,0,-220),(150,180,-100),(-150,-180,100)])) + "\nMD.Init.Velocity>\n"
    es,frames,_,_=execute(engine,launcher,dest,"npt","Si_NPT_VS_WV",2,
                          {"MD.Type":"NPT_VS_WV","MD.maxIter":4,"MD.TimeStep":1.0,
                           "level.of.fileout":1,"scf.Kgrid":"2 2 2"},si_velocity)
    titles=(dest/"npt"/"result.md").read_text().splitlines()
    volumes=[]
    for title in titles:
        if "Cell_Vectors=" not in title: continue
        a,b,c,d,e,f,g,h,i=map(float,title.split("Cell_Vectors=")[1].split()[:9])
        volumes.append(a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g))
    require(len(volumes)==len(es)==4 and min(volumes)>0 and max(volumes)-min(volumes)>1e-5,
            "NPT lattice did not evolve")
    report["npt"]={"frames":len(frames),"volume_A3":volumes}
    # Additional SCF capabilities are advertised only when their own absolute
    # reference energy, forces and spin populations all pass.
    verified, unverified = [], {}
    for name, sample, capabilities in [
        ("collinear","HMn",["spin:on"]),
        ("spinor-u","Cr2",["spin:nc","xc:lsda-ca","soc","dft-u"])]:
        try:
            es,_,geom,ref=execute(engine,launcher,dest,name,sample,2,{})
            require(len(es)==1 and abs(es[0]-energies(ref)[0])<3e-6, name+" energy mismatch: "+str(es))
            compare_geom(geom,geometry(ref))
            pop=r"Sum of MulP:\s+up\s*=\s*("+FLOAT+r")\s+down\s*=\s*("+FLOAT+r")"
            actual=re.search(pop,(dest/name/"result.out").read_text(encoding="utf-8"))
            target=re.search(pop,ref)
            require(actual and target and all(abs(float(x)-float(y))<2e-4
                    for x,y in zip(actual.groups(),target.groups())),name+" spin population mismatch")
            report[name]={"Utot_Ha":es[0],"mulliken_up_down":list(map(float,actual.groups()))}
            verified.extend(capabilities)
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
            unverified[name]=str(exc)
            print("Additional mode withheld:",name,str(exc),flush=True)
    if args.compare_forces:
        baseline = args.compare_forces.resolve()
        cpu_report = json.loads((baseline/"report.json").read_text(encoding="utf-8"))
        require(cpu_report["backend"] == "cpu", "A CPU reference calculation is required")
        cases = ["scf-1","scf-2","opt","nve","nvt","npt"]
        cases.extend(name for name in ("collinear","spinor-u") if name in report and name in cpu_report)
        report["forceComparison"] = {name: compare_force_history(dest/name, baseline/name) for name in cases}
    report["additionalFeatures"]=verified
    report["unverifiedAdditionalModes"]=unverified
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
