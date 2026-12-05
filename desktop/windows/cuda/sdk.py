"""Stage the NVIDIA 12.8.1 Win64 headers/import libraries, optionally the redistributables.
No installer, system PATH update or full nvcc installation is necessary.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

BASE="https://developer.download.nvidia.com/compute/cuda/redist/"
RELEASE="redistrib_12.8.1.json"
def stage(dest, runtime):
    with urlopen(BASE+RELEASE,timeout=90) as response: manifest=json.load(response)
    packages=["cuda_cccl","cuda_cudart","cuda_nvcc","libcublas","libcusparse","libcusolver"]
    packages.append("cuda_nvrtc")
    if runtime: packages.append("libnvjitlink")
    needed={"cudart.lib","cublas.lib","cusolver.lib","cusolvermg.lib"}
    records={}
    with tempfile.TemporaryDirectory() as tmp:
        archive=Path(tmp)/"component.zip"
        for package in packages:
            rec=manifest[package]["windows-x86_64"]
            url=BASE+rec["relative_path"]; records[package]={"url":url,"sha256":rec["sha256"]}
            print("Checking NVIDIA",package,flush=True)
            with archive.open("wb") as out,urlopen(url,timeout=180) as response: shutil.copyfileobj(response,out)
            with archive.open("rb") as data:
                if hashlib.file_digest(data,"sha256").hexdigest()!=rec["sha256"]: raise ValueError("Checksum: "+package)
            with ZipFile(archive) as z:
                for ent in z.infolist():
                    path=PurePosixPath(ent.filename); parts=path.parts; name=path.name; low=name.lower()
                    if ent.is_dir() or path.is_absolute() or ".." in parts or len(parts)<2: continue
                    if "include" in parts:
                        target=dest.joinpath("include",*parts[parts.index("include")+1:])
                    elif low in needed: target=dest/"lib"/name
                    elif low.endswith(".dll") and (package=="cuda_nvrtc" or (runtime and "bin" in parts and package not in {"cuda_nvcc","cuda_cccl"})):
                        target=dest/"bin"/name
                    elif low.startswith(("license","eula","copyright")) and len(parts)==2:
                        target=dest/"licenses"/package/name
                    else: continue
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with target.open("wb") as out,z.open(ent) as src: shutil.copyfileobj(src,out)
            archive.unlink()
    (dest/"source.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("dest",type=Path); ap.add_argument("--runtime",action="store_true")
    args=ap.parse_args(); stage(args.dest.resolve(),args.runtime)
