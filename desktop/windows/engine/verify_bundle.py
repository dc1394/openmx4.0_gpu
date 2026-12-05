"""Run the deployed Qt controls and actual MPI workers with a system-only PATH."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate import ROOT, check_console_forces, check_matrix_progress, check_force_progress, keyword

def check_spectra(job):
    band=next(job.glob("*.Band")).read_text().split()
    n, spin=int(band[0]),int(band[1])
    assert n>1 and spin==0 and int(band[12])==2
    assert band[20:22]==["G","X"] and band[29:31]==["X","L"]
    assert len(band)==31+60*(4+n)
    for name in ("*.DOS.Gaussian","*.PDOS.Gaussian.atom1","*.PDOS.Gaussian.atom1.s1"):
        data=next((job/"dos").glob(name)).read_text().splitlines()
        rows=[list(map(float,line.split())) for line in data if line.strip() and not line.startswith("#")]
        assert len(rows)>10 and all(math.isfinite(x) for row in rows for x in row)
        assert max(row[1] for row in rows)>0
    grid=next(job.glob("*.frmsf")).read_text().split()
    nx,ny,nz,_,nb=map(int,grid[:5])
    stride=nx*ny*nz
    assert (nx,ny,nz)==(6,6,6) and nb>0
    assert len(grid)==14+2*nb*stride
    bands=[list(map(float,grid[14+b*stride:14+(b+1)*stride])) for b in range(nb)]
    assert any(min(b)<0<max(b) for b in bands), "No band crosses the Fermi energy"
    print(f"Spectra: {n} bands along G-X-L, TDOS/PDOS, {nb} Fermi grid bands",flush=True)

def check_orbitals(job, periodic):
    # The Cluster solver has one real file per orbital. Band emits one complex
    # pair for each selected k point, spin channel and orbital.
    for kind in ("homo", "lumo"):
        stem = kind + ("0_0_0" if periodic else "0_0")
        for part in (("r", "i") if periodic else ("r",)):
            path = next(job.glob(f"*.{stem}_{part}.cube"))
            with path.open(encoding="ascii") as grid:
                assert "eigenvalue" in grid.readline().lower()
                assert "chemical potential" in grid.readline().lower()
                atoms = int(grid.readline().split()[0])
                assert atoms == (1 if periodic else 5)
                shape = [int(grid.readline().split()[0]) for _ in range(3)]
                for _ in range(atoms):
                    next(grid)
                values = [float(v) for line in grid for v in line.split()]
            assert len(values) == math.prod(shape) and all(math.isfinite(v) for v in values)
            if part == "r":
                assert max(map(abs, values)) > 1e-6
    print("HOMO/LUMO Cube grids passed for", "fcc Ca at k=(0.25,0,0)" if periodic else "methane", flush=True)

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    package, dest = (Path(x).resolve() for x in sys.argv[1:3])
    devices=sys.argv[3] if len(sys.argv)==4 else None
    dest.mkdir(parents=True,exist_ok=True)
    env={k:v for k,v in os.environ.items() if not (k.upper().startswith(("MSMPI","OPENMX","QT_","CONDA","OMP_","OPENBLAS")))}
    env.update(PATH=os.environ["SystemRoot"]+"/System32;"+os.environ["SystemRoot"],QT_QPA_PLATFORM="offscreen")
    if devices and "OPENMX_TEST_RUNTIME_MANIFEST" in os.environ:
        env["OPENMX_TEST_RUNTIME_MANIFEST"]=os.environ["OPENMX_TEST_RUNTIME_MANIFEST"]
    # Conventional fcc Al reference setting: a single inequivalent origin generates four atoms.
    cif = dest/"結晶構造.cif"
    converted = dest/"結晶入力.dat"
    cif.write_text("data_Al\n_space_group_name_H-M_alt 'F m -3 m'\n"
                   "_cell_length_a 4.05\n_cell_length_b 4.05\n_cell_length_c 4.05\n"
                   "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
                   "loop_\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nAl 0 0 0\n", encoding="utf-8")
    source_bytes = cif.read_bytes()
    overwrite = subprocess.run([str(package/"OpenMXDesktop.exe"), "--convert-cif", str(cif), str(cif)],
                               env=env, timeout=60)
    assert overwrite.returncode != 0 and cif.read_bytes() == source_bytes
    subprocess.run([str(package/"OpenMXDesktop.exe"),"--convert-cif",str(cif),str(converted)],
                   env=env,timeout=60,check=True)
    deck_text = converted.read_text(encoding="utf-8")
    assert re.search(r"Atoms.Number\s+4\b",deck_text) and "Al7.0-s2p2d1" in deck_text and "Al_PBE19" in deck_text
    assert re.search(r"(?im)^scf\.eigen\.lib\s+elpa2\s*$",deck_text)
    assert re.search(r"MO\.fileout\s+off",deck_text) and re.search(r"num\.HOMOs\s+3",deck_text)
    assert re.search(r"num\.LUMOs\s+3",deck_text) and re.search(r"MO\.Nkpoint\s+1",deck_text)
    assert re.search(r"<MO\.kpoint\s+0\.0\s+0\.0\s+0\.0\s+MO\.kpoint>",deck_text)
    assert re.search(r"Atoms.SpeciesAndCoordinates.Unit\s+Frac",deck_text) and re.search(r"Band.Nkpath\s+6\b",deck_text)
    primitive = dest/"primitive.dat"
    subprocess.run([str(package/"OpenMXDesktop.exe"),"--convert-cif",str(cif),str(primitive),"--primitive","--cartesian"],
                   env=env, timeout=60, check=True)
    prim = primitive.read_text(encoding="utf-8")
    assert re.search(r"Atoms.Number\s+1\b",prim) and re.search(r"Atoms.SpeciesAndCoordinates.Unit\s+Ang",prim)
    assert re.search(r"Band.Nkpath\s+10\b",prim) and re.search(r"scf.Kgrid\s+8 8 8",prim)
    env["OPENMX_VERIFY_SETTINGS"]=str(dest/"settings")
    stdout_cases = {"console-default": None, "console-1": 1, "console-0": 0,
                    "console-min": -1, "console-4": 2, "console-3": 3}
    for name,deck,mode,ranks,maxsteps,expected,frames in [
        ("cif","cif","nomd",2,1,"complete",1),
        ("cif-primitive","cif-primitive","nomd",2,1,"complete",1),
        *((name, "Methane.dat", "nomd", 4 if name in ("console-default", "console-1", "console-4") else 1,
           1, "complete", 1) for name in stdout_cases),
        ("spectra","Ca_spectra.dat","nomd",2,1,"complete",1),
        ("scf","Methane.dat","nomd",1,1,"complete",1), ("opt","H2O.dat","opt",2,8,"complete",2),
        ("md","H2O_NVE.dat","nve",2,4,"complete",4),
        ("nvt","H2O_NVT.dat","nvt_vs",2,2,"complete",2),
        ("npt","Si_NPT.dat","npt_vs_wv",2,3,"complete",3),
        ("scf-limit","Methane.dat","nomd",1,1,"scf-not-converged",1),
        ("opt-limit","H2O.dat","opt",1,1,"force-not-converged",1)]:
        case=dest/name
        case.mkdir()
        if mode=="opt":
            # This original deck has a paired, two-step reference result.
            source=ROOT/"work"/"input_example"/deck
        elif name=="cif": source=converted
        elif name=="cif-primitive": source=primitive
        else: source=package/"examples"/deck
        inp=keyword(source.read_text(encoding="utf-8"),"MD.maxIter",maxsteps)
        if name in ("cif","cif-primitive"): inp=keyword(inp,"scf.Kgrid","2 2 2")
        if name=="cif-primitive": inp=keyword(inp,"Band.dispersion","on")
        if name in stdout_cases:
            level = stdout_cases[name]
            if level is None:
                inp = re.sub(r"(?im)^[ \t]*level\.of\.stdout\b[^\n]*\n?", "", inp)
            else:
                inp = keyword(inp, "level.of.stdout", level)
            if name == "console-min":
                inp = keyword(inp, "scf.SpinPolarization", "on")
        if name == "scf-limit": inp = keyword(inp, "level.of.stdout", 0)
        if name in ("scf", "spectra", "md"):
            inp = keyword(inp, "MO.fileout", "on")
        # Other cases also exercise the default with no orbital export.
        if name in ("opt", "npt", "scf-limit", "opt-limit"):
            inp = keyword(inp, "MO.fileout", "off")
        if name=="spectra":
            inp=keyword(keyword(inp,"scf.Kgrid","4 4 4"),"Dos.Kgrid","6 6 6")
            inp += "\n<MO.kpoint\n 0.25 0 0\nMO.kpoint>\n"
        if mode=="opt": inp=keyword(inp,"MD.Opt.criterion","0.02")
        if name=="scf-limit":
            inp=keyword(inp,"scf.maxIter",1)
            if not devices: inp=keyword(inp,"scf.eigen.lib","scalapack")
        (case/"keep.txt").write_text("personal note", encoding="utf-8")
        dat=case/"input.dat"; dat.write_text(inp,encoding="utf-8")
        run_env = dict(env)
        if name in ("cif","cif-primitive","console-4"): run_env["OPENMX_VERIFY_REOPEN_CONSOLE"]="1"
        if name in stdout_cases: run_env["OPENMX_VERIFY_CONSOLE_TEXT"]="1"
        result=subprocess.run([str(package/"OpenMXDesktop.exe"),"--verify-calculation",str(dat),
                               str(case),str(ranks)]+([devices] if devices else []),env=run_env,cwd=dest,timeout=510)
        outcomes=list(case.glob("result.json"))
        logs=list(case.glob("console.log"))
        if (result.returncode == 0) != (expected=="complete") or len(outcomes)!=1:
            tail=logs[0].read_text(errors="replace")[-1800:] if logs else "(no worker log)"
            report = case/"ui-timing.json"
            ui = report.read_text(encoding="utf-8") if report.is_file() else "(no GUI report)"
            raise RuntimeError(f"{name}: GUI exit {result.returncode}; {ui}\\n{tail}")
        job=outcomes[0].parent
        status=json.loads(outcomes[0].read_text(encoding="utf-8"))
        if status["status"]!=expected or status["frames"]!=frames or status["processExitCode"]!=0:
            raise ValueError(f"{name}: {status}")
        snapshot=json.loads((job/"run.json").read_text(encoding="utf-8"))
        output=(job/(snapshot["system"]+".out")).read_text(encoding="utf-8",errors="replace")
        if f"using {ranks} MPI processes and 2 OpenMP threads" not in output:
            raise ValueError("GUI resource counts differ from the actual MPI/OpenMP run")
        if devices and not status.get("cudaSolve"):
            raise ValueError("Qt launched without a completed GPU solve")
        timing=json.loads((job/"ui-timing.json").read_text(encoding="utf-8"))
        requested = re.search(r"(?im)^\s*scf\.eigen\.lib[ \t]+(\S+)",inp)
        solver = "gpusolver" if devices else ("scalapack" if requested and requested[1].lower()=="scalapack" else "elpa2")
        actual = (job/"OpenMX-inputs"/"input.dat").read_text(encoding="utf-8")
        assert snapshot["eigensolver"] == solver and re.search(r"(?im)^\s*scf\.eigen\.lib[ \t]+"+solver+r"\b",actual)
        if solver=="elpa2": assert "OPENMX_ELPA2_SOLVE two-stage FP64 completed" in logs[0].read_text(encoding="utf-8",errors="replace")
        if name in stdout_cases:
            level = 1 if stdout_cases[name] is None else stdout_cases[name]
            assert snapshot["stdoutLevel"] == level
            assert re.search(r"(?im)^level\.of\.stdout[ \t]+" + str(level) + r"\s*(?:#.*)?$", actual)
            transcript = logs[0].read_text(encoding="utf-8")
            visible = timing.pop("consoleText")
            for stream in (transcript, visible):
                assert ("<Total_Ene>  force(t)" in stream) == (level >= 2), (name, "force detail")
                assert ("<DFT>  NormRD" in stream) == (level >= 1), (name, "SCF detail")
                assert bool(re.search(r"<DFT> MD=\s*1 SCF=", stream)) == (level == 0), (name, "compact SCF")
                assert "The calculation was normally finished." in stream
                if level < 1: assert not re.search(r"(?m)^\s*\d+\s+\w+\s+MulP", stream)
                assert "OMX_DESKTOP_RESTART" not in stream and "no setting of this build" not in stream
            check_matrix_progress(transcript, level, bool(devices))
            check_force_progress(transcript, level, bool(devices))
            # At high verbosity the bounded live preview may discard early force/SCF output.
            if level <= 1:
                check_matrix_progress(visible, level, bool(devices))
                check_force_progress(visible, level, bool(devices))
            if devices: assert "OPENMX_GPU=0" not in transcript
            print(f"{name}: level {level}, {len(transcript.splitlines())} log lines, "
                  f"{len(visible.splitlines())} console lines", flush=True)
        if name=="console-4":
            check_console_forces(transcript, 5, ranks)
            assert not re.search(r"(?m)^(?:\S\n){8,}", visible), "Fragmented live console"
            totals = [line for line in transcript.splitlines() if "<Total_Ene>  force(t)" in line]
            assert len(totals)==5 and all(line in visible.splitlines() for line in totals), "Missing on-screen force rows"
            assert "The calculation was normally finished." in visible
            assert not (job/".openmx-console").exists(), "Private MPI streams in published results"
        if name in ("cif","cif-primitive","console-4"): assert timing["consoleReopenedDuringRun"], timing
        if timing["elapsedMs"] > 2500 and (timing["timerEvents"] < 5 or timing["maxEventGapMs"] > 2500):
            raise ValueError(f"GUI event loop stalled: {timing}")
        assert dat.read_text(encoding="utf-8")==inp and (case/"keep.txt").read_text()=="personal note"
        if name in ("scf", "spectra"):
            labels={label.split()[0] for label in timing["choices"]}
            assert labels=={"HOMO","HOMO-1","HOMO-2","LUMO","LUMO+1","LUMO+2"}, labels
            assert ".homo" in timing["autoOrbital"] and timing["autoTriangles"]>0, timing
            assert ".lumo" in timing["switchedOrbital"] and "_1_r." in timing["switchedOrbital"] and timing["switchedTriangles"]>0, timing
            check_orbitals(job, periodic=name == "spectra")
        if name=="spectra":
            assert timing["fermiTriangles"] > 0, timing
            check_spectra(job)
            assert timing["previewTicks"] == timing["plottedTicks"] == ["Γ","X","L"] and timing["bandCurves"] > 0
        if name=="cif-primitive":
            expected_path = ["Γ","X","W","K","Γ","L","U","W","L","K | U","X"]
            assert timing["previewTicks"] == timing["plottedTicks"] == expected_path and timing["bandCurves"] > 0, timing
            print(f"Primitive Al CIF: {timing['bandCurves']} segment curves, input and result axis {expected_path}", flush=True)
        if name=="cif":
            assert not timing["choices"] and not list(job.glob("*.homo*.cube*"))
        if name in ("scf","scf-limit","opt-limit","md","nvt","npt"):
            if name == "scf":
                # The preceding GUI release persisted the destination only.
                for settings_file in (dest/"settings").rglob("*.ini"):
                    lines = settings_file.read_bytes().splitlines(keepends=True)
                    settings_file.write_bytes(b"".join(l for l in lines if b"lastResults" not in l))
            more = {"scf":None,"scf-limit":None,"opt-limit":8,"md":6,"nvt":4,"npt":4}[name]
            restart_env = dict(env)
            if name=="scf-limit": restart_env["OPENMX_VERIFY_SCF_ITERATIONS"]="100"
            if more: restart_env["OPENMX_VERIFY_TARGET_STEP"] = str(more)
            before = next(job.glob("*.md")).read_text().splitlines()
            if name=="nvt":
                # Exercise the final-coordinate deck and ionic velocities produced by
                # previously distributed executables, which did not save a boundary copy.
                state = job/"OpenMX-boundary"/"state.dat"
                assert state.is_file()
                state.unlink()
            cmd = [str(package/"OpenMXDesktop.exe"), "--verify-calculation", "--resume", "--saved", str(ranks)]
            restarted = subprocess.run(cmd+([devices] if devices else []),env=restart_env,cwd=dest,timeout=240)
            report = json.loads((job/"result.json").read_text(encoding="utf-8"))
            if restarted.returncode or not report.get("readRestart"):
                logs = sorted(case.rglob("console.log"), key=lambda f:f.stat().st_mtime)
                details = logs[-1].read_text(errors="replace") if logs else ""
                raise AssertionError(f"Resume {name}, {report}, return {restarted.returncode}, "
                                     f"restart messages {[l for l in details.splitlines() if 'restart' in l.lower()][-12:]}, {details[-1100:]}")
            if name == "scf-limit":
                assert json.loads((job/"run.json").read_text(encoding="utf-8"))["stdoutLevel"] == 0
                restart_log = (job/"console.log").read_text(encoding="utf-8")
                assert "OMX_DESKTOP_RESTART" not in restart_log and "<DFT>  NormRD" not in restart_log
            assert report["status"]=="complete" and json.loads((job/"ui-timing.json").read_text(encoding="utf-8"))["restored"]
            assert report["frames"]==({"scf":1,"scf-limit":1,"opt-limit":2,"md":6,"nvt":4,"npt":4}[name]), report
            if name in ("nvt","npt"):
                trajectory = next(job.glob("*.md")).read_text().splitlines()
                times = [float(l.split("time=")[1].split()[0]) for l in trajectory if "time=" in l]
                assert len(times)==4 and all(y>x for x,y in zip(times,times[1:])), times
                if name=="npt":
                    records = [l.split() for l in next(job.glob("*.npt.ene")).read_text().splitlines() if l.strip() and not l.startswith("#")]
                    assert [int(r[0]) for r in records]==[1,2,3,4] and all(float(r[2])>0 for r in records)
            if name in ("md","nvt"):
                after = next(job.glob("*.md")).read_text().splitlines()
                prefix_lines = (frames-1)*(int(before[0])+2)
                assert before[:prefix_lines]==after[:prefix_lines]
                times=[float(line.split("time=")[1].split()[0]) for line in after if "time=" in line]
                step_fs = float(re.search(r"^\s*MD\.TimeStep\s+(\S+)",inp,re.I|re.M)[1])
                assert times == [round(i*step_fs,6) for i in range(more)], times
                # Compare a continuous trajectory including the first steps after the restart.
                ref=dest/(name+"-reference")
                ref.mkdir()
                deck=ref/"input.dat"
                deck.write_text(keyword(keyword(inp,"MD.maxIter",more),"MO.fileout","off"),encoding="utf-8")
                refenv=dict(env,OPENMX_VERIFY_SETTINGS=str(ref/"settings"))
                subprocess.run([str(package/"OpenMXDesktop.exe"),"--verify-calculation",str(deck),str(ref),str(ranks)]
                               +([devices] if devices else []),env=refenv,cwd=dest,timeout=210,check=True)
                comparison=next(ref.glob("*.md")).read_text().splitlines()
                for i in range(more):
                    for j in range(3):
                        row=2+5*i+j
                        a,b=after[row].split(),comparison[row].split()
                        assert a[0]==b[0] and max(abs(float(x)-float(y)) for x,y in zip(a[1:4],b[1:4]))<3e-5, (row,a,b)
            print(f"Restored {name} in a new GUI process; the engine read the checkpoint, {report['frames']} saved frames.",flush=True)
        print(name,status,timing,flush=True)
        if name == "scf":
            # A new GUI instance uses the persisted destination despite a different
            # input location, system name and MO settings. Keep unrelated files.
            stale = list(case.glob(snapshot["system"]+".*.cube"))
            prior = case/(snapshot["system"]+".out")
            rerun = dest/"rerun.dat"
            rerun.write_text(keyword(keyword(inp, "MO.fileout", "off"), "System.Name", "Second"), encoding="utf-8")
            args = [str(package/"OpenMXDesktop.exe"), "--verify-calculation", str(rerun), "--saved", str(ranks)]
            subprocess.run(args + ([devices] if devices else []), env=env, cwd=dest, check=True, timeout=180)
            assert (case/"Second.out").is_file() and not prior.exists() and all(not p.exists() for p in stale)
            assert dat.read_text(encoding="utf-8")==inp and (case/"keep.txt").read_text()=="personal note"
            assert not json.loads((case/"ui-timing.json").read_text(encoding="utf-8"))["choices"]
            assert not list(case.glob(".openmx-run-*"))
            # Enable an output in the restored GUI after a plain SCF.
            resume_args = [str(package/"OpenMXDesktop.exe"),"--verify-calculation","--resume","--saved",str(ranks)]
            subprocess.run(resume_args+([devices] if devices else []), env=dict(env,OPENMX_VERIFY_ENABLE_MO="1"),
                           cwd=dest,check=True,timeout=180)
            enabled=json.loads((case/"ui-timing.json").read_text(encoding="utf-8"))
            assert enabled["restored"] and len(enabled["choices"])==6 and enabled["autoTriangles"]>0
            smaller = keyword(keyword(keyword(rerun.read_text(encoding="utf-8"),"MO.fileout","on"),
                                      "num.HOMOs",1),"num.LUMOs",0)
            rerun.write_text(keyword(smaller,"OutData.bin.flag","on"),encoding="utf-8")
            subprocess.run(args + ([devices] if devices else []), env=env, cwd=dest, check=True, timeout=180)
            small = json.loads((case/"ui-timing.json").read_text(encoding="utf-8"))
            assert len(small["choices"]) == 1 and small["autoOrbital"].endswith(".cube.bin") and small["autoTriangles"] > 0
            assert (case/"Second.out").is_file() and not list(case.glob("Second.lumo*.cube*"))
            assert dat.read_text(encoding="utf-8")==inp and (case/"keep.txt").read_text()=="personal note"
            print("Rerun used the saved directory, replaced the prior outputs and kept the user's files.", flush=True)
if __name__=="__main__": main()
