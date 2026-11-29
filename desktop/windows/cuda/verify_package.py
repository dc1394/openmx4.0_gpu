"""Maintainer's hardware gate: qualify the same candidate end users can test in Qt."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare_candidate import stage

def main():
    ap=argparse.ArgumentParser()
    for key in ("cpu_package","gpu_build","bridge","sdk","destination"): ap.add_argument(key,type=Path)
    ap.add_argument("--devices",required=True);ap.add_argument("--zip",action="store_true")
    args=ap.parse_args();base=args.cpu_package.resolve();dst=args.destination.resolve()
    stagepath=dst.with_name(dst.name+".pending")
    if dst.exists() or stagepath.parent!=dst.parent: raise ValueError("A new destination is required")
    receipt=json.loads((base/"runtime"/"manifest.json").read_text(encoding="utf-8"))
    if os.getenv("GITHUB_SHA") and receipt["sourceCommit"]!=os.environ["GITHUB_SHA"]: raise ValueError("Source mismatch")
    stage(base,args.gpu_build.resolve(),args.bridge.resolve(),args.sdk.resolve(),stagepath,embed=True)
    subprocess.run([str(stagepath/"OpenMXDesktop.exe"),"--check-cuda",args.devices],check=True,timeout=7200,env=dict(os.environ,QT_QPA_PLATFORM="offscreen"))
    final=json.loads((stagepath/"runtime"/"manifest.json").read_text(encoding="utf-8"))
    if final["cuda"]["testedDeviceCount"]!=len(args.devices.split(",")): raise ValueError("No physical CUDA receipt")
    stagepath.rename(dst)
    if args.zip: shutil.make_archive(str(dst),"zip",root_dir=dst)
if __name__=="__main__": main()
