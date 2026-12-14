#!/usr/bin/env python3
"""Test the production two-stage CUDA link on a host-only CMake project.

An interrupted scan, compilation or final link must not publish a new binary.
The simulated dump includes a host object and an unrelated library kernel.
"""
from pathlib import Path
import os
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DUMP = r'''#!/usr/bin/env python3
from pathlib import Path
import os, sys
name = Path(sys.argv[-1]).name
phase = os.environ.get("FAIL_PHASE")
if (phase == "object-scan" and name == "kernel.c.o") or (phase == "binary-scan" and name == "openmx_stack_probe"):
    sys.exit("simulated cuobjdump error")
if name == "kernel.c.o":
    print("\tFunction own_kernel:\n  REG:16 STACK:0 SHARED:0")
elif name == "openmx_stack_probe":
    print("Function library_kernel:\n  REG:64 STACK:65536")
    print("arch = sm_80\n Function own_kernel:\n  REG:32 STACK:1536")
    print("arch = sm_120\n Function own_kernel:\n  REG:32 STACK:4096")
else:
    print("cuobjdump info: File does not contain device code", file=sys.stderr)
    sys.exit(255)
'''
PROJECT = r'''cmake_minimum_required(VERSION 3.25.2)
project(stack C)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_native "${CMAKE_SOURCE_DIR}")
set(CUOBJDUMP "${_native}/dump")
add_library(openmx_gpu_runtime INTERFACE)
add_library(openmx_compilation INTERFACE)
add_library(openmx_main OBJECT main.c)
add_library(device OBJECT kernel.c)
set(_object_files "$<TARGET_OBJECTS:device>")
include("${PROJECT_ROOT}/cmake/gpu/Program.cmake")
include("${PROJECT_ROOT}/cmake/gpu/CudaStack.cmake")
add_executable(application $<TARGET_OBJECTS:openmx_main> ${_object_files})
set_property(TARGET openmx_cuda_init PROPERTY C_COMPILER_LAUNCHER "${_native}/launcher;compile")
set_property(TARGET application PROPERTY C_LINKER_LAUNCHER "${_native}/launcher;relink")
add_custom_target(publish ALL
  COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_FILE:application>" openmx
  DEPENDS application)
'''


def run_case(phase):
    with tempfile.TemporaryDirectory(prefix="openmx-stack-") as name:
        work = Path(name)
        build = work / "build"
        (work / "CMakeLists.txt").write_text(PROJECT)
        (work / "tools").mkdir()
        (work / "tools/cuda_kernel_stack.py").symlink_to(ROOT / "tools/cuda_kernel_stack.py")
        (work / "dump").write_text(DUMP)
        (work / "dump").chmod(0o755)
        (work / "launcher").write_text(
            '#!/bin/sh\nif [ "$1" = "$FAIL_PHASE" ]; then echo "simulated $1 error" >&2; exit 11; fi\n'
            'shift\nexec "$@"\n')
        (work / "launcher").chmod(0o755)
        (work / "main.c").write_text(
            '#include <stdio.h>\nint limit(void);\nint main(void) { printf("%d", limit()); return 0; }\n')
        (work / "kernel.c").write_text("void kernel(void) {}\n")
        (work / "set_cuda_default_device_from_local_rank.c").write_text(
            "#ifndef OPENMX_GPU_KERNEL_STACK_BYTES\n#define OPENMX_GPU_KERNEL_STACK_BYTES 0\n#endif\n"
            "int limit(void) {return OPENMX_GPU_KERNEL_STACK_BYTES;}\n")
        subprocess.run(["cmake", "-S", str(work), "-B", str(build), "-DPROJECT_ROOT=" + str(ROOT)],
                       check=True, stdout=subprocess.DEVNULL)
        command = ["cmake", "--build", str(build)]
        failed = subprocess.run(command, env=dict(os.environ, FAIL_PHASE=phase), text=True, capture_output=True)
        assert failed.returncode and "simulated" in failed.stdout + failed.stderr, (phase, failed.stdout, failed.stderr)
        assert not (build / "openmx").exists()
        assert not (build / "openmx_gpu_stack.tmp").exists()
        if phase.endswith("-scan"):
            assert not (build / "openmx_gpu_stack.h").exists()
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        assert subprocess.check_output([str(build / "openmx")]) == b"4096", phase
        # A changed object can have the same stack requirement. Scan it
        # once and ensure a subsequent build has nothing left to measure.
        (work / "kernel.c").write_text("void kernel(void) { /* changed */ }\n")
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        linked = (build / "application").stat().st_mtime_ns
        subprocess.run(command, env=dict(os.environ, FAIL_PHASE="binary-scan"),
                       check=True, stdout=subprocess.DEVNULL)
        assert (build / "application").stat().st_mtime_ns == linked, phase


if __name__ == "__main__":
    for failure in ("compile", "relink", "object-scan", "binary-scan"):
        run_case(failure)
    print("PASS: failed CUDA builds recover and only publish a measured stack limit")
