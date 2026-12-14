#!/usr/bin/env python3
"""Check HIP CMake runtime selection without running GPU code or MPI."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "cmake/OpenMXHIPRuntime.cmake"
if not MODULE.is_file():
    MODULE = ROOT.parents[2] / "cmake/OpenMXHIPRuntime.cmake"
ROCM = Path(os.environ.get('ROCM', '/opt/rocm'))
LLVM = Path(os.environ.get('ROCM_LLVM', str(ROCM / 'llvm')))
CLANG = Path(os.environ.get('CLANG', str(LLVM / 'bin' / 'clang')))
LLVM_LIB = Path(os.environ.get('ROCM_LLVM_LIB', str(LLVM / 'lib')))
CMAKE = shutil.which('cmake')
GCC = shutil.which('gcc')
AVAILABLE = (CMAKE and GCC and CLANG.is_file() and (LLVM_LIB / 'libomptarget.so').is_file())


def link_probe(directory, compiler, rocm, host, link, env=None):
    (directory / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.25.2)
project(probe C)
set(OPENMX_HIP_ROCM_ROOT "{rocm}")
set(OPENMX_HIP_LINALG AOCL)
set(OPENMX_HIP_AOCC_LIB "{host}")
include("{MODULE}")
set(CMAKE_C_LINKER_LAUNCHER "${{_hip_env}}")
add_executable(probe probe.c)
target_link_directories(probe PRIVATE ${{_hip_runtime_dirs}})
set_target_properties(probe PROPERTIES BUILD_RPATH "${{_hip_runtime_dirs}}")
target_link_options(probe PRIVATE -Wl,--disable-new-dtags -Wl,--trace)
target_link_libraries(probe PRIVATE {link})
""")
    subprocess.run([CMAKE, "-S", ".", "-B", "build", f"-DCMAKE_C_COMPILER={compiler}"],
                   cwd=directory, check=True)
    return subprocess.run([CMAKE, "--build", "build"], cwd=directory, env=env,
                          capture_output=True, text=True)


@unittest.skipUnless(CMAKE and GCC, 'CMake and GCC are required')
class RocmRuntimePaths(unittest.TestCase):
    def test_compute_node_runtime_layout(self):
        # The legacy llvm/lib path exists on the login node but can be
        # absent on a compute node. Its lib/llvm/lib runtime must still win
        # over a host-library directory containing the same SONAME.
        with tempfile.TemporaryDirectory(prefix='openmx-rocm-layout-') as name:
            directory = Path(name)
            rocm = directory / 'rocm'
            runtime = rocm / 'lib/llvm/lib'
            host = directory / 'host'
            for folder, value in ((runtime, 0), (host, 9)):
                folder.mkdir(parents=True)
                source = folder / 'runtime.c'
                source.write_text(f'int runtime_version(void) {{ return {value}; }}\n')
                subprocess.run([GCC, '-shared', '-fPIC', str(source),
                                '-Wl,-soname,libopenmx_runtime_probe.so',
                                '-o', str(folder / 'libopenmx_runtime_probe.so')], check=True)
            (directory / 'probe.c').write_text(
                'extern int runtime_version(void);\n'
                'int main(void) { return runtime_version(); }\n')
            linked = link_probe(directory, GCC, rocm, host, "openmx_runtime_probe")
            self.assertEqual(linked.returncode, 0, linked.stdout + linked.stderr)
            executed = subprocess.run([str(directory / 'build/probe')],
                                      capture_output=True, text=True, check=False)
            self.assertEqual(executed.returncode, 0, executed.stderr)

    @unittest.skipUnless(AVAILABLE, 'ROCm clang/OpenMP runtime required')
    def test_ambient_runtime_does_not_shadow_rocm(self):
        with tempfile.TemporaryDirectory(prefix='openmx-rocm-runtime-') as name:
            directory = Path(name)
            old_runtime = directory / 'old-runtime'
            old_runtime.mkdir()
            stub = old_runtime / 'stub.c'
            stub.write_text('int old_runtime_without_ompx_api(void) { return 0; }\n')
            built = subprocess.run(
                [GCC, '-shared', '-fPIC', str(stub), '-o', str(old_runtime / 'libomptarget.so')],
                capture_output=True, text=True, check=False)
            self.assertEqual(built.returncode, 0, built.stderr)
            # The link must resolve this ROCm-specific extension. The probe is
            # never executed, so even its conditional call cannot start a GPU.
            (directory / 'probe.c').write_text(
                'extern int ompx_get_team_procs(int);\n'
                'int main(int argc, char **argv) {\n'
                '  return argc > 100 ? ompx_get_team_procs(0) : 0;\n'
                '}\n')
            linked = link_probe(directory, CLANG, ROCM, old_runtime, "-fopenmp omptarget",
                                {**os.environ, 'LIBRARY_PATH': str(old_runtime)})
            self.assertEqual(linked.returncode, 0, linked.stdout + linked.stderr)
            self.assertTrue((directory / 'build/probe').is_file())
            self.assertIn(str(LLVM_LIB / 'libomptarget.so'), linked.stdout)
            self.assertNotIn(str(old_runtime / 'libomptarget.so'), linked.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
