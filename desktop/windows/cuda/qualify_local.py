"""Offline GPU qualification. Called by the deployed Qt dialog and by release CI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def invoke(cmd,env,cwd):
    print("Running:",*[str(a) for a in cmd],flush=True)
    subprocess.run(list(map(str,cmd)),cwd=cwd,env=env,check=True,timeout=1400)

def verify(root, ids):
    import msvcrt
    ids=ids.split(",")
    if not ids or not all(i.isascii() and i.isdigit() for i in ids) or len(set(map(int,ids)))!=len(ids):
        raise ValueError("Invalid or repeated GPU ordinal")
    rt=root/"runtime"; area=rt/"gpu-checks"; area.mkdir(exist_ok=True)
    with (area/"lock").open("a+b") as lock:
        if lock.tell()==0: lock.write(b"L"); lock.flush()
        lock.seek(0)
        try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise RuntimeError("Another GPU verification is running")
        run=area/uuid.uuid4().hex;run.mkdir()
        print("Verification directory:",run,flush=True)
        manifest_path=rt/"manifest.json"
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        candidate=json.loads((rt/"cuda-candidate.json").read_text(encoding="utf-8"))
        if manifest.get("validation")!="passed" or manifest.get("sourceCommit")!=candidate["sourceCommit"]:
            raise ValueError("CPU and GPU source revisions differ")
        gp=rt/"cuda"; exe=gp/"openmx_cuda.exe"; mpi=rt/"mpi"/"mpiexec.exe"
        for name,expected in candidate["files"].items():
            if Path(name).name!=name or sha(gp/name)!=expected: raise ValueError("Changed candidate file: "+name)
        system=Path(os.environ["SystemRoot"])
        e={k:v for k,v in os.environ.items() if not k.upper().startswith(("OPENMX","CUDA_","CUBLAS","QT_","OMP_","MSMPI","OPENBLAS"))}
        e.update(PATH=os.pathsep.join(map(str,(gp,rt/"mpi",system/"System32",system))),
                 MSMPI_BIN=str(rt/"mpi"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
                 OPENMX_TEST_DATA_ROOT=str(rt/"DFT_DATA19"),PYTHONUTF8="1")
        scripts=root/"validation"/"desktop"/"windows"/"engine"
        configs=ids[:] + ([",".join(ids)] if len(ids)>1 else [])
        extra=None
        baseline=run/"cpu-forces"
        for config in configs:
            env=dict(e,CUDA_VISIBLE_DEVICES=config,OPENMX_GPU="1",OMX_DESKTOP_GPU_COUNT=str(len(config.split(","))))
            for ranks in (1,2):
                invoke(([mpi,"-n",ranks] if ranks>1 else [])+[gp/"windows_dense_eigen_test.exe"],env,run)
            if not baseline.exists():
                cpu=rt/"cpu"
                cpu_env=dict(e,PATH=os.pathsep.join(map(str,(cpu,rt/"mpi",system/"System32",system))))
                invoke([sys.executable,"-X","utf8","-u",scripts/"validate.py",cpu/"openmx_cpu.exe",mpi,baseline],cpu_env,run)
            case=run/("native-"+config)
            invoke([sys.executable,"-X","utf8","-u",scripts/"validate.py",exe,mpi,case,
                    "--cuda-devices",config,"--compare-forces",baseline],env,run)
            report=json.loads((case/"report.json").read_text(encoding="utf-8"))
            if report["backend"]!="cuda" or report["cudaDevices"]!=config: raise ValueError("Missing hardware evidence")
            features=set(report["additionalFeatures"]);extra=features if extra is None else extra & features
        supported = manifest["cuda"]
        if supported["sha256"] != sha(exe): raise ValueError("CUDA engine checksum mismatch")
        supported.update(hardwareValidation="passed", testedDeviceCount=len(ids),
                         testedDevices=ids, testedAdditionalFeatures=sorted(extra or []),
                         validationDirectory="runtime/gpu-checks/"+run.name)
        draft=run/"manifest.json"
        draft.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
        for config in configs:
            env=dict(e,OPENMX_TEST_RUNTIME_MANIFEST=str(draft))
            invoke([sys.executable,"-X","utf8","-u",scripts/"verify_bundle.py",root,run/("Qt 計算 "+config),config],env,run)
        # Replace only after *all* standalone Qt runs, including the cases
        # that must report nonconvergence. Cancellation leaves the old receipt.
        os.replace(draft,manifest_path)
        print("PASS: native CUDA enabled for",",".join(ids),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--devices",required=True)
    args=ap.parse_args()
    try: verify(Path(__file__).resolve().parents[1],args.devices)
    except Exception as exc:
        print("GPU verification failed:",exc,file=sys.stderr,flush=True);sys.exit(1)
