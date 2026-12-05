"""Run on the GPU-less Windows builder: verify DLL closure and the fail-closed GUI path."""
import ctypes as c
import json
import re
import os
from pathlib import Path
import subprocess
import sys

base=Path(sys.argv[1]).resolve()
rt=base/"runtime";folder=rt/"cuda";manifest=rt/"manifest.json"; before=manifest.read_bytes()
assert json.loads(before)["cuda"]["hardwareValidation"] == "not-run"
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
print("Qt rejected an absent GPU and preserved the dual-backend manifest.",flush=True)

# Launch an ordinary calculation before any optional hardware qualification.
# On the hosted VM it must reach the CUDA engine and report the real driver/device error.
import tempfile
for ranks in (1, 4):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        app = subprocess.run([str(base/"OpenMXDesktop.exe"), "--verify-calculation",
                              str(base/"examples"/"Methane.dat"), str(root), str(ranks), "2147483647"],
                             env=dict(os.environ, QT_QPA_PLATFORM="offscreen", OPENMX_VERIFY_CONSOLE_TEXT="1",
                                      OPENMX_GPU="0"), timeout=120)
        results = list(root.glob("result.json"))
        if app.returncode == 0 or len(results) != 1: raise RuntimeError("Ordinary CUDA launch was blocked before starting OpenMX")
        result = json.loads(results[0].read_text(encoding="utf-8"))
        run_info=json.loads((root/"run.json").read_text(encoding="utf-8"))
        deck=(root/"OpenMX-inputs"/"input.dat").read_text(encoding="utf-8")
        assert run_info["eigensolver"]=="gpusolver" and re.search(r"(?im)^scf\.eigen\.lib\s+gpusolver\s*$",deck)
        if result["status"] != "failed" or result.get("cudaSolve") or "OpenMX native CUDA:" not in result.get("cudaError",""):
            raise RuntimeError(f"Missing device failure from actual calculation: {result}")
        transcript = (root/"console.log").read_text(encoding="utf-8")
        assert run_info["ranks"] == ranks and result["cudaError"] in transcript.splitlines()
        assert not re.search(r"(?m)^(?:\S\n){8,}", transcript), "Fragmented CUDA console output"
        ui = json.loads((root/"ui-timing.json").read_text(encoding="utf-8"))
        assert "consoleGpu" not in ui
        for stream in (transcript, ui["consoleText"]):
            assert result["cudaError"] in stream
            for matrix in ("overlap", "nonlocal", "VNA projector"):
                assert f"<MD= 1>  Calculation of the {matrix} matrix" in stream.splitlines(), stream
            assert "(GPU-accelerated)" not in stream
            assert "GPU対角化 有効" not in stream and "OPENMX_CUDA_SOLVE" not in stream
            assert "OPENMX_GPU=0" not in stream and "OPENMX_ELPA2_SOLVE" not in stream
            assert "no setting of this build" not in stream
        print(f"CUDA stderr ({ranks} MPI ranks):", result["cudaError"], flush=True)
