"""Compile and embed force kernels with NVIDIA NVRTC during packaging; no device needed."""
import ctypes as c
import os
from pathlib import Path
import sys

def build(bindir, source, target):
    nvrtc = next(p for p in bindir.rglob("nvrtc64_*.dll") if ".alt." not in p.name.lower())
    builtins = next(p for p in bindir.rglob("nvrtc-builtins64_*.dll") if ".alt." not in p.name.lower())
    # NVRTC loads its own builtins by basename at first compilation. Register
    # the module before that legacy LoadLibrary call, including in MSBuild.
    with os.add_dll_directory(str(nvrtc.parent)), os.add_dll_directory(str(builtins.parent)):
        builtins_dll = c.WinDLL(str(builtins))
        lib = c.WinDLL(str(nvrtc))
        prog = c.c_void_p()
        headers = (c.c_char_p*1)((source.parent/"force_task.h").read_bytes())
        names = (c.c_char_p*1)(b"force_task.h")
        def check(rc):
            if rc: raise RuntimeError(f"NVRTC returned {rc}")
        check(lib.nvrtcCreateProgram(c.byref(prog), source.read_bytes(), b"openmx_forces.cu", 1, headers, names))
        try:
            def compile_image(arch, name):
                opts = (c.c_char_p*3)(b"--std=c++14", b"--fmad=false", b"--gpu-architecture="+arch)
                rc = lib.nvrtcCompileProgram(prog, len(opts), opts)
                n = c.c_size_t()
                lib.nvrtcGetProgramLogSize(prog,c.byref(n))
                log = c.create_string_buffer(n.value)
                lib.nvrtcGetProgramLog(prog,log)
                if log.value: print(log.value.decode(errors="replace"))
                check(rc)
                check(getattr(lib,"nvrtcGet"+name+"Size")(prog,c.byref(n)))
                data=c.create_string_buffer(n.value)
                check(getattr(lib,"nvrtcGet"+name)(prog,data))
                return data.raw
            # PTX covers future devices; the native Ada image also avoids a driver
            # PTX-JIT dependency on the target RTX 4070 Ti.
            ptx=compile_image(b"compute_75","PTX")
            ada=compile_image(b"sm_89","CUBIN")
            with target.open("w",encoding="ascii") as f:
                for name,payload in (("force_ptx",ptx),("force_sm89",ada)):
                    f.write("alignas(16) static const unsigned char "+name+"[]={\n")
                    for i in range(0,len(payload),32):
                        f.write(",".join(map(str,payload[i:i+32]))+",\n")
                    f.write("};\n")
        finally:
            lib.nvrtcDestroyProgram(c.byref(prog))
if __name__=="__main__": build(*(Path(s).resolve() for s in sys.argv[1:]))
