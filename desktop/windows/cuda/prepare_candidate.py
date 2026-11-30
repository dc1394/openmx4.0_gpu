"""Stage a CPU-capable portable ZIP containing an explicitly unverified CUDA candidate."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[3]
def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def stage(base,build,bridge,sdk,dst,embed):
    if dst.exists() or base==dst or base in dst.parents: raise ValueError("Use a new package directory")
    manifest=json.loads((base/"runtime"/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format")!=2 or manifest.get("validation")!="passed" or "cuda" in manifest: raise ValueError("Invalid CPU base")
    if os.getenv("GITHUB_SHA") and manifest["sourceCommit"]!=os.environ["GITHUB_SHA"]: raise ValueError("Mixed source builds")
    shutil.copytree(base,dst);rt=dst/"runtime";gp=rt/"cuda";gp.mkdir()
    for p in (rt/"cpu").glob("*.dll"): shutil.copy2(p,gp/p.name)
    for pattern in ("msvcp140*.dll","vcruntime140*.dll","concrt140.dll"):
        for p in base.glob(pattern): shutil.copy2(p,gp/p.name)
    dlls=list((sdk/"bin").glob("*.dll"))
    if not dlls: raise ValueError("Missing NVIDIA redist: use sdk.py --runtime")
    for p in dlls: shutil.copy2(p,gp/p.name)
    for src in (build/"openmx_cuda.exe",build/"windows_dense_eigen_test.exe",bridge): shutil.copy2(src,gp/src.name)
    shutil.copytree(sdk/"licenses",rt/"licenses"/"cuda")
    shutil.copy2(sdk/"source.json",rt/"cuda-components.json")
    v=dst/"validation";v.mkdir();shutil.copy2(Path(__file__).with_name("qualify_local.py"),v)
    shutil.copy2(ROOT/"desktop"/"GPU-CHECK-ja.md",dst)
    for p in ("desktop/windows/engine/validate.py","desktop/windows/engine/verify_bundle.py","work/Si_NPT_VS_WV.dat"):
        target=v/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,target)
    work=v/"work"/"input_example";work.mkdir()
    for name in ["Methane","H2O","HMn","Cr2"]:
        for suffix in (".dat",".out"): shutil.copy2(ROOT/"work"/"input_example"/(name+suffix),work)
    if embed:
        # The published Python release page supplies the independent MD5;
        # the Sigstore bundle supplies the SHA-256 of the exact release asset.
        url="https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip"
        with urlopen(url,timeout=120) as reply: data=reply.read()
        with urlopen(url+".sigstore",timeout=120) as reply: sig=json.load(reply)
        target=sig["messageSignature"]["messageDigest"]
        if target["algorithm"]!="SHA2_256" or hashlib.sha256(data).digest()!=base64.b64decode(target["digest"]) or hashlib.md5(data).hexdigest()!="fe8ef205f2e9c3ba44d0cf9954e1abd3":
            raise ValueError("Python embeddable release checksum mismatch")
        with ZipFile(io.BytesIO(data)) as archive: archive.extractall(v/"python")
        if not (v/"python"/"LICENSE.txt").is_file(): raise ValueError("CPython license missing")
        print("Private CPython SHA256",hashlib.sha256(data).hexdigest(),flush=True)
    # Installed capabilities and optional numerical qualification are separate.
    # A real run reports device/driver errors without silently falling back to CPU.
    manifest["cuda"] = {"path":"runtime/cuda/openmx_cuda.exe", "sha256":digest(gp/"openmx_cuda.exe"),
                        "eigensolver":"gpusolver", "hardwareValidation":"not-run",
                        "features":list(manifest["cpu"]["features"]) + ["multi-gpu"]}
    (rt/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    (rt/"cuda-candidate.json").write_text(json.dumps({"sourceCommit":manifest["sourceCommit"],
        "files":{p.name:digest(p) for p in sorted(gp.iterdir()) if p.is_file()}},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":
    args=[Path(p).resolve() for p in sys.argv[1:]]
    stage(*args,embed=True)
