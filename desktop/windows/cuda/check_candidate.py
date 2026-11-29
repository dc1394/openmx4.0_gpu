"""Run on the GPU-less Windows builder: verify DLL closure and the fail-closed GUI path."""
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
import sys

base=Path(sys.argv[1]).resolve()
rt=base/"runtime";folder=rt/"cuda";manifest=rt/"manifest.json"; before=manifest.read_bytes()
assert "cuda" not in json.loads(before)
system=Path(os.environ["SystemRoot"])
os.environ["PATH"]=str(system/"System32")+os.pathsep+str(system)
os.environ["CUDA_VISIBLE_DEVICES"]="2147483647"
with os.add_dll_directory(str(folder)):
    bridge=c.WinDLL(str(folder/"openmx_cuda_dense.dll"))
    fn=bridge.openmx_cuda_eigen_v1
    fn.argtypes=[c.c_int,c.c_int,c.c_int,c.POINTER(c.c_double),c.POINTER(c.c_double),c.c_char_p,c.c_size_t]
    fn.restype=c.c_int
    a=c.c_double(1);w=c.c_double();msg=c.create_string_buffer(384)
    rc=fn(0,1,1,c.byref(a),c.byref(w),msg,len(msg))
    reason=msg.value.decode(errors="replace")
    if not rc or not any(s in reason.lower() for s in ("enumerate visible nvidia devices","requested devices unavailable")):
        raise ValueError("Unexpected device check: "+reason)
    print("Private DLL loads; no usable NVIDIA device:",reason,flush=True)
run=subprocess.run([str(base/"OpenMXDesktop.exe"),"--check-cuda","2147483647"],timeout=240,
                   env=dict(os.environ,QT_QPA_PLATFORM="offscreen"))
logs=list((rt/"gpu-checks").glob("console-*.log"))
contents="\n".join(p.read_text(encoding="utf-8",errors="replace") for p in logs)
if run.returncode==0 or manifest.read_bytes()!=before or "OpenMX native CUDA:" not in contents or "cannot load bundled" in contents:
    raise RuntimeError(f"GUI device verification failed its rejection check ({run.returncode})\n"+contents[-3500:])
print("Qt rejected an absent GPU and preserved the CPU-only manifest.",flush=True)
