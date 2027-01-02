#!/usr/bin/env python3
"""Verify CUDA/HIP source selection and build isolation without GPU toolchains.

Real repository inputs are projected into temporary directories. CMake generates
the host and device policies without an accelerator SDK. Independent C
adapters are syntax checked; no dependency downloads or builds are made.
"""

import hashlib
import re
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

from native_source import native_source, select_backend


ROOT = Path(__file__).resolve().parents[1]
PREPARE = ROOT / "tools" / "prepare_build.py"
HIP = ROOT / "source" / "backends" / "hip"
COMPILE_SUFFIXES = {".c", ".h", ".hpp", ".cu", ".cuh", ".cpp", ".f", ".f90", ".F90"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class UnifiedBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="openmx-unified-build-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.workspace = Path(cls.temporary.name)
        cls.manifest = json.loads((HIP / "sources.json").read_text())
        cls.builds = {}
        cls.stages = {}
        for backend in ("CUDA", "HIP"):
            build = cls.workspace / backend.lower()
            completed = cls.prepare(build, backend)
            if completed.returncode:
                raise RuntimeError(completed.stderr)
            cls.builds[backend] = build
            cls.stages[backend] = build / "native" / "source"

    @staticmethod
    def prepare(build, backend):
        return subprocess.run(
            [sys.executable, str(PREPARE), "--source-root", str(ROOT),
             "--build-root", str(build), "--backend", backend],
            capture_output=True, text=True, check=False,
        )

    def test_driver_cache_teardown_is_shared(self):
        # Count definitions in the shared, unpreprocessed source. A passing
        # build alone cannot detect two backend-specific teardown functions.
        for solver in ("Band", "Cluster"):
            for spin in ("Col", "NonCol"):
                filename = f"{solver}_DFT_{spin}.c"
                text = (ROOT / "source" / filename).read_text()
                name = f"{solver}{spin}_ReleaseCaches"
                with self.subTest(source=filename):
                    self.assertEqual(len(re.findall(rf"\bvoid\s+{name}\s*\([^;{{]*\)\s*{{", text)), 1)

    def test_import_manifest_preserves_all_amd_sources(self):
        self.assertEqual(self.manifest["backend"], "HIP")
        shared = set(self.manifest["shared"])
        overrides = self.manifest["overrides"]
        self.assertFalse(shared.intersection(overrides), "ambiguous HIP source selection")

        self.assertEqual(shared | set(overrides), set(self.manifest["import_sha256"]))
        for relative, expected in self.manifest["import_sha256"].items():
            with self.subTest(source=relative):
                source = HIP / overrides[relative] if relative in overrides else ROOT / "source" / relative
                self.assertTrue(source.is_file(), f"missing imported AMD source: {source}")
                self.assertEqual(digest(source), expected)
        for name, expected in self.manifest["archived_sha256"].items():
            with self.subTest(archived=name):
                self.assertEqual(digest(ROOT / "source/legacy" / name), expected)
                for stage in self.stages.values():
                    self.assertFalse((stage / name).exists())
        for relative, imported in self.manifest["auxiliary"].items():
            with self.subTest(auxiliary=relative):
                original = HIP / imported
                projected = self.builds["HIP"] / "native" / relative
                self.assertTrue(original.is_file())
                self.assertEqual(digest(projected), digest(original))

    def test_elpa_patches_on_fresh_and_retained_sources(self):
        third = ROOT / 'source/third_party'
        root = self.workspace / 'elpa'
        # the patched template and the compilation unit that includes it
        pairs = [(root / 'src' / template, root / 'src' / unit) for template, unit in (
            ('elpa2/elpa2_tridiag_band_template.F90', 'elpa2/elpa2_compute.F90'),
            ('elpa1/trans_ev_template.F90', 'elpa1/elpa1_compute_private.F90'))]
        with zipfile.ZipFile(third / 'dist/elpa-new_release_2026_02_002.zip') as archive:
            for path in (path for pair in pairs for path in pair):
                path.parent.mkdir(parents=True, exist_ok=True)
                suffix = '/' + path.relative_to(root).as_posix()
                name, = (n for n in archive.namelist() if n.endswith(suffix))
                path.write_bytes(archive.read(name))

        command = [sys.executable, str(third / 'patch_elpa_band_step.py'), str(root)]
        original = [template.read_bytes() for template, _ in pairs]
        for _, unit in pairs:
            os.utime(unit, (1, 1))
        subprocess.run(command, check=True)
        patched = [template.read_bytes() for template, _ in pairs]
        for (_, unit), before, after in zip(pairs, original, patched):
            self.assertNotEqual(after, before)
            self.assertGreater(unit.stat().st_mtime, 1)

        # An unchanged rebuild must leave all timestamps alone.
        for path in (path for pair in pairs for path in pair):
            os.utime(path, (1, 1))
        subprocess.run(command, check=True)
        self.assertEqual([template.read_bytes() for template, _ in pairs], patched)
        for path in (path for pair in pairs for path in pair):
            self.assertEqual(path.stat().st_mtime, 1)

        # A tree with only one of the patches receives the other.
        for (template, _), before, after in zip(pairs, original, patched):
            template.write_bytes(before)
            subprocess.run(command, check=True)
            self.assertEqual(template.read_bytes(), after)

        for (template, _), before, after in zip(pairs, original, patched):
            for unexpected in (b'unknown loop', before + after):
                with self.subTest(template=template.name, size=len(unexpected)):
                    template.write_bytes(unexpected)
                    result = subprocess.run(command, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('Unexpected ELPA source', result.stderr)
                    self.assertEqual(template.read_bytes(), unexpected)
            template.write_bytes(after)

    def test_cpu_projection_has_no_vendor_dependency_builds(self):
        build = self.workspace / 'cpu-only'
        result = self.prepare(build, 'CPU')
        self.assertEqual(result.returncode, 0, result.stderr)
        stage = build / 'native/source'
        self.assertEqual((stage / 'Set_Hamiltonian.c').resolve(), ROOT / 'source/Set_Hamiltonian.c')
        self.assertTrue((stage / 'cpu/include/openmx_cpu_runtime.h').is_file())
        self.assertFalse((stage / 'Makefile').exists())
        for name in ('GEMMul8', 'fftw3', 'magma', 'gpusolver2-install'):
            self.assertFalse((stage / 'third_party' / name).exists())
        rejected = self.prepare(build, 'CUDA')
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn('another backend', rejected.stderr)

    @unittest.skipUnless(shutil.which("cc"), "C compiler is required")
    def test_basis_adapters_compile_in_all_projections(self):
        stages = dict(self.stages)
        build = self.workspace / 'density-cpu'
        result = self.prepare(build, 'CPU')
        self.assertEqual(result.returncode, 0, result.stderr)
        stages['CPU'] = build / 'native/source'
        for backend, stage in stages.items():
            with self.subTest(backend=backend):
                result = subprocess.run(
                    ['cc', '-std=c11', '-Werror', '-fsyntax-only',
                     str(stage / 'KumoF.c'), str(stage / 'Dr_KumoF.c'), str(stage / 'Gauss_Legendre.c')],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

                result = subprocess.run(
                    ['cc', '-std=c11', '-Werror', '-fsyntax-only', '-x', 'c',
                     '-I' + str(stage), '-'],
                    input='#include "openmx_basis_harmonics.h"\n'
                          '#include "openmx_basis_gaunt.h"\n'
                          '#include "openmx_basis_orbital_radial.h"\n'
                          '#include "openmx_core_vna_preparation.h"\n'
                          '#include "openmx_core_vna_simd_workspace.h"\n'
                          '#include "openmx_core_radial_views.h"\n'
                          '#include "openmx_core_vna_host_tables.h"\n'
                          '#include "openmx_orbital_harmonics.h"\n'
                          '#include "openmx_basis_lebedev.h"\n'
                          '#include "openmx_core_real_harmonics.h"\n'
                          'void probe(void) { double v[2],dt[2],dp[2];\n'
                          'OpenMXLebedevRuleData rule={0,0}; (void)rule;\n'
                          'openmx_orbital_complex_sh(4,1,0,1,0,v,dt,dp);\n'
                          'openmx_basis_detail_integral_harmonic(4,1,0,0,v,dt,dp); }\n',
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_backend_selects_production_sources(self):
        cuda, hip = self.stages["CUDA"], self.stages["HIP"]
        integrated_overrides = self.manifest.get("integrated_overrides", {})
        self.assertFalse(set(integrated_overrides).intersection(self.manifest["overrides"]))
        self.assertFalse(set(integrated_overrides).intersection(self.manifest["shared"]))
        self.assertFalse(set(integrated_overrides).intersection(self.manifest["import_sha256"]))
        overrides = {**self.manifest["overrides"], **integrated_overrides}
        for name, imported in overrides.items():
            with self.subTest(override=name):
                self.assertEqual((hip / name).resolve(), (HIP / imported).resolve())
                if (ROOT / "source" / name).is_file() and Path(name).suffix in COMPILE_SUFFIXES:
                    self.assertEqual((cuda / name).resolve(), (ROOT / "source" / name).resolve())
                else:
                    self.assertFalse((cuda / name).exists(), f"HIP-only source leaked into CUDA: {name}")
        for name in self.manifest["shared"]:
            if Path(name).suffix in COMPILE_SUFFIXES:
                with self.subTest(shared=name):
                    self.assertEqual(digest(hip / name), self.manifest["import_sha256"][name])
        # Refactored implementations have one canonical copy, selected by both
        # backends; they are no longer immutable AMD import snapshots.
        integrated = self.manifest.get("integrated_shared", [])
        self.assertEqual(len(integrated), len(set(integrated)))
        self.assertFalse(set(integrated).intersection(self.manifest["shared"]))
        self.assertFalse(set(integrated).intersection(overrides))
        for name in integrated:
            with self.subTest(integrated=name):
                canonical = ROOT / "source" / name
                self.assertEqual((cuda / name).resolve(), canonical)
                self.assertEqual((hip / name).resolve(), canonical)
                self.assertFalse((HIP / "src" / name).exists())
                self.assertFalse((HIP / "include" / name).exists())
        amd_sources = (set(self.manifest["shared"]) | set(overrides) |
                       set(self.manifest.get("integrated_shared", [])))
        for source in (ROOT / "source").iterdir():
            if source.is_file() and source.suffix in COMPILE_SUFFIXES and source.name not in amd_sources:
                self.assertFalse((hip / source.name).exists(), f"CUDA-only source leaked into HIP: {source.name}")
        for stage in (cuda, hip):
            self.assertFalse((stage / "Makefile").exists())
            self.assertFalse((stage / "elpa-2018.05.001").exists())
            self.assertFalse((stage / "elpa1.f90").exists())
            self.assertTrue((stage / "openmx_elpa_cpu.c").is_file())

    def test_shared_drivers_in_both_projections(self):
        # Keep these in both builds even if an entry disappears from the manifest.
        drivers = (
            "Band_DFT_Col", "Band_DFT_NonCol", "Cluster_DFT_Col", "Cluster_DFT_NonCol",
            "DFT", "Divide_Conquer", "Divide_Conquer_LNO", "Force", "Krylov",
            "Set_Density_Grid", "Set_Density_Grid_GPU", "Set_Hamiltonian", "Set_Nonlocal",
            "Set_Orbitals_Grid", "Set_ProExpn_VNA", "Set_XC_Grid", "Total_Energy_GPU",
            "gpusolver_Syevd", "gpusolver_Syevdx",
        )
        for driver in drivers:
            name = driver + ".c"
            self.assertIn(name, self.manifest["integrated_shared"])
            original = ROOT / "source" / name
            for backend, stage in self.stages.items():
                with self.subTest(driver=name, backend=backend):
                    self.assertEqual((stage / name).resolve(), original)
                    self.assertEqual(native_source(stage / name, backend), native_source(original, backend))

    def test_source_checks_preserve_unrelated_conditionals(self):
        sample = """#if OPENMX_GPU_HIP
#ifdef TUNING
hip
#endif
#elif OPENMX_GPU_CUDA
cuda
#else
host
#endif
#if !OPENMX_GPU_HIP
#if OPENMX_GPU_CUDA
cuda2
#endif
#endif
"""
        self.assertEqual(select_backend(sample, "HIP"), "#ifdef TUNING\nhip\n#endif\n")
        self.assertEqual(select_backend(sample, "CUDA"), "cuda\ncuda2\n")
        self.assertEqual(select_backend(sample, "CPU"), "host\n")
        with self.assertRaises(ValueError):
            select_backend("#if OPENMX_GPU_HIP\n", "HIP")

    def test_hip_compatibility_headers_do_not_shadow_cuda(self):
        headers = [name for name, source in self.manifest["overrides"].items()
                   if source.startswith("include/") and not (ROOT / "source" / name).exists()]
        self.assertTrue(headers, "HIP compatibility headers were not declared")
        for name in headers:
            with self.subTest(header=name):
                self.assertTrue((self.stages["HIP"] / name).is_file())
                self.assertFalse((self.stages["CUDA"] / name).exists())

    def test_mutable_dependency_trees_and_artifacts_are_private(self):
        for backend, stage in self.stages.items():
            with self.subTest(backend=backend):
                dependencies = stage / "third_party"
                gemmul8 = dependencies / "GEMMul8"
                if (ROOT / "source" / "third_party" / "GEMMul8" / "include/gemmul8.hpp").exists():
                    self.assertTrue(gemmul8.is_dir())
                    self.assertFalse(gemmul8.is_symlink())
                    self.assertNotEqual(gemmul8.resolve(), ROOT / "source" / "third_party" / "GEMMul8")
                    self.assertFalse(list(gemmul8.rglob("*.o")))
                    self.assertFalse(list(gemmul8.rglob("*.a")))
                    self.assertFalse(list(gemmul8.rglob("*.mod")))
                    upstream = ROOT / "source" / "third_party" / "GEMMul8" / "lib" / "unified-test.a"
                    self.assertFalse(upstream.exists())
                    local = gemmul8 / "lib" / "unified-test.a"
                    local.parent.mkdir(exist_ok=True)
                    local.write_bytes(b"backend-private test library")
                    self.addCleanup(local.unlink, missing_ok=True)
                    self.assertFalse(upstream.exists())
                if backend == "HIP":
                    self.assertTrue((dependencies / "magma").is_dir())
                    self.assertFalse((dependencies / "magma").is_symlink())
                elif (dependencies / "fftw3").exists():
                    self.assertFalse((dependencies / "fftw3").is_symlink())
                # Pre-existing objects in source/ must never enter a fresh stage.
                self.assertFalse(list(stage.glob("*.o")))
                self.assertFalse(list(stage.glob("*.mod")))
                self.assertFalse((dependencies / "gpusolver2-install").exists())
                self.assertFalse((stage / "build").exists())
        cuda_gemm = self.stages["CUDA"] / "third_party" / "GEMMul8"
        hip_gemm = self.stages["HIP"] / "third_party" / "GEMMul8"
        self.assertNotEqual(cuda_gemm.resolve(), hip_gemm.resolve())

    def test_hip_regression_runners_find_default_input_templates(self):
        native = self.builds["HIP"] / "native"
        work = native / "work"
        self.assertTrue(work.is_dir(), "HIP regression runners need native/work inputs")
        self.assertFalse(work.is_symlink(), "regression outputs must remain build-private")
        for directory in ("input_example", "large_example", "large2_example", "large3_example"):
            with self.subTest(suite=directory):
                self.assertTrue((work / directory).is_symlink())
                self.assertEqual((work / directory).resolve(), ROOT / "work" / directory)
        # These are the default templates used by the copied band-spin,
        # multi-GPU Cluster and multi-GPU Band regression runners.
        templates = ("input_example/Crys-MnO.dat", "large_example/Pt63.dat",
                     "large_example/B2C62_Band.dat")
        original = {}
        for name in templates:
            with self.subTest(template=name):
                template = work / name
                self.assertTrue(template.is_file(), f"missing default regression template: {name}")
                self.assertEqual(template.resolve(), ROOT / "work" / name)
                original[name] = digest(template)
        # Exercise the real parsers and input preparation without MPI or GPUs.
        # Python is only copied as an executable placeholder, never launched.
        for runner in ("run_mgpu_cluster_regression.py", "run_mgpu_band_regression.py"):
            with self.subTest(runner=runner):
                output = self.workspace / Path(runner).stem
                completed = subprocess.run(
                    [sys.executable, str(native / "tests" / runner),
                     "--baseline", sys.executable, "--binary", sys.executable,
                     "--output", str(output), "--prepare-only",
                     "--cases", "col_off", "--backends", "off"],
                    capture_output=True, text=True, check=False,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                self.assertEqual(completed.returncode, 0, completed.stderr)
                manifest = json.loads((output / "command.json").read_text())
                self.assertTrue(manifest["prepared_only"])
                self.assertEqual(len(manifest["plans"]), 2)
                for plan in manifest["plans"]:
                    directory = Path(plan["directory"])
                    self.assertIn(output, directory.parents)
                    self.assertTrue((directory / "input.dat").is_file())
        for name, expected in original.items():
            self.assertEqual(digest(work / name), expected, f"modified shared input: {name}")

    def test_preparation_is_incremental_and_rejects_backend_switch(self):
        for backend, stage in self.stages.items():
            with self.subTest(backend=backend):
                output = stage / "unified-test.o"
                output.write_bytes(b"keep an existing native build result")
                self.addCleanup(output.unlink, missing_ok=True)
                before = output.stat().st_mtime_ns
                source_inode = (stage / "openmx.c").lstat().st_ino
                repeated = self.prepare(self.builds[backend], backend)
                self.assertEqual(repeated.returncode, 0, repeated.stderr)
                self.assertEqual(output.stat().st_mtime_ns, before)
                self.assertEqual((stage / "openmx.c").lstat().st_ino, source_inode)
                other = "HIP" if backend == "CUDA" else "CUDA"
                rejected = self.prepare(self.builds[backend], other)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn("another backend", rejected.stderr)
                identity = json.loads((self.builds[backend] / ".openmx-backend.json").read_text())
                self.assertEqual(identity["backend"], backend)
                self.assertEqual(output.stat().st_mtime_ns, before)

    def test_selected_sources_require_only_this_repository(self):
        for backend, build in self.builds.items():
            record = json.loads((build / "selected-sources.json").read_text())
            self.assertEqual(record["backend"], backend)
            for relative in record["sources"].values():
                with self.subTest(backend=backend, source=relative):
                    self.assertFalse(Path(relative).is_absolute())
                    self.assertIn(ROOT, (ROOT / relative).resolve().parents)
                    self.assertTrue((ROOT / relative).is_file())
            self.assertNotIn("openmx4.0_amdgpu", (build / "selected-sources.json").read_text())

    def test_preparation_migrates_removed_hip_overrides(self):
        build = self.workspace / "hip-migration"
        self.assertEqual(self.prepare(build, "HIP").returncode, 0)
        stage = build / "native" / "source"
        name = "openmx_gpu_task.c"
        old = "source/backends/hip/src/" + name
        self.assertFalse((ROOT / old).exists())
        (stage / name).unlink()
        (stage / name).symlink_to(ROOT / old)
        record = build / "selected-sources.json"
        previous = json.loads(record.read_text())
        previous["sources"][name] = old
        record.write_text(json.dumps(previous))
        artifact = stage / "keep-existing.o"
        artifact.write_bytes(b"native build output")
        completed = self.prepare(build, "HIP")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual((stage / name).resolve(), ROOT / "source" / name)
        self.assertEqual(artifact.read_bytes(), b"native build output")


    @unittest.skipUnless(sys.platform == "linux", "The images are built on Linux")
    def test_runtime_image_keeps_notices_and_one_magma_library(self):
        native = "build/cuda/native/source/"
        kept = {"README.md", "LICENSE", "LICENSES/Apache-2.0.txt", "modules/io/LICENSE",
                "work/openmx", "work/lib/libopenmx_core.so", "tools/check.py", "DFT_DATA19/PAO/H7.0.pao",
                "source/third_party/fftw3/COPYRIGHT",
                native + "build/gpusolver2/src/elpa/COPYING/COPYING",
                native + "build/gpusolver2/src/elpa/COPYING/lgpl.txt",
                native + "build/magma/magma-2.10.0/COPYRIGHT",
                native + "third_party/magma-install/lib/libmagma.so"}
        dropped = {"source/openmx.c", "tools/__pycache__/check.pyc", "modules/io/.git/LICENSE",
                   native + "build/magma/magma-2.10.0/README",
                   native + "build/magma/build/lib/libmagma.so"}
        tree = self.workspace / "checkout"
        for name in kept | dropped:
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            (tree / name).write_text(name)
        (tree / "work/openmx").chmod(0o755)
        runtime = self.workspace / "runtime"
        subprocess.run(["sh", str(ROOT / "docker/stage-runtime.sh"), str(runtime)], cwd=tree, check=True)
        self.assertEqual({path.relative_to(runtime).as_posix() for path in runtime.rglob("*")
                          if path.is_file()}, kept)

    def test_application_manifest_tracks_both_projections(self):
        manifest = json.loads((ROOT / "source/application_sources.json").read_text())
        self.assertFalse(set(manifest["cuda"]) & set(manifest["hip"]))
        for backend, stage in self.stages.items():
            files = manifest["shared"] + manifest[backend.lower()]
            self.assertEqual(len(files), len(set(files)))
            for name in files:
                self.assertTrue((stage / name).is_file(), (backend, name))
            for name in ("Force.c", "Set_Hamiltonian.c", "openmx.c", "openmx_md_gpu.cu"):
                self.assertIn(name, files)

    @unittest.skipUnless(shutil.which("cmake"), "CMake required")
    def test_site_cache_files_respect_compiler_overrides(self):
        for site, compiler, arch in (("Kugui", "/site/bin/g++", "sm_80"),
                                     ("Pegasus", "/usr/bin/g++-12", "sm_90"),
                                     ("Bunshiken", "", "")):
            for override in ("", "/alternate/bin/g++"):
                with self.subTest(site=site, override=override):
                    script = self.workspace / "site.cmake"
                    script.write_text(
                        f'include("{ROOT}/cmake/sites/{site}.cmake")\n'
                        'file(WRITE "result" "${CMAKE_CXX_COMPILER}|${OPENMX_GPU_ARCH}")\n')
                    command = ["cmake", "-DKUGUI_GCC_ROOT=/site"]
                    if override:
                        command.append("-DCMAKE_CXX_COMPILER=" + override)
                    subprocess.run([*command, "-P", str(script)], cwd=self.workspace, check=True)
                    self.assertEqual((self.workspace / "result").read_text(), (override or compiler) + "|" + arch)

    @unittest.skipUnless(shutil.which("cmake"), "CMake required")
    def test_external_cuda_keeps_the_sdk_mpi_selector(self):
        sdk = self.workspace / "sdk"
        cuda = self.workspace / "cuda-13.5"
        comm = sdk / "comm_libs/13.4"
        (comm / "hpcx").mkdir(parents=True)
        wrapper = sdk / "comm_libs/mpi/bin/mpicc"
        wrapper.parent.mkdir(parents=True)
        wrapper.write_text(
            "#!/bin/sh\n"
            'test "$NVCOMPILER_COMM_LIBS_HOME" = ' + shlex.quote(str(comm)) + ' || exit 1\n'
            'case "$1" in\n'
            '  --showme:libdirs) echo /selected/lib /other/lib ;;\n'
            '  --showme:compile) echo -I/selected/include -pthread ;;\n'
            'esac\n')
        wrapper.chmod(0o755)
        compiler = sdk / "compilers/bin/nvc"
        compiler.parent.mkdir(parents=True)
        compiler.write_text("#!/bin/sh\necho nvc 26.5-0\n")
        compiler.chmod(0o755)
        script = self.workspace / "toolchain.cmake"
        script.write_text('cmake_minimum_required(VERSION 3.25.2)\n'
                          'set(_backend CUDA)\n'
                          f'include("{ROOT}/cmake/OpenMXGPUOptions.cmake")\n'
                          f'include("{ROOT}/cmake/OpenMXCUDAOptions.cmake")\n'
                          f'include("{ROOT}/cmake/gpu/CudaToolkit.cmake")\n'
                          'file(WRITE "probe" "${NVHPC_MPI_LIBDIR}|${_mpi_c}|${_fma_workaround}")\n')
        subprocess.run(["cmake", "-DNVHPC_ROOT=" + str(sdk), "-DNVHPC_CUDA_HOME=" + str(cuda),
                        "-DNVHPC_CUDA_VERSION=13.5", "-DOPENMX_CUDA_ARCH=80", "-P", str(script)],
                       cwd=self.workspace, check=True, env={**os.environ, "NVCOMPILER_COMM_LIBS_HOME": "/stale"})
        self.assertEqual((self.workspace / "probe").read_text(), "/selected/lib|-I/selected/include;-pthread|-Mnobuiltin")

    @unittest.skipUnless(shutil.which("cmake") and shutil.which("c++"), "CMake and C++ required")
    def test_native_target_policies_and_transitive_dependencies(self):
        for backend in self.stages:
            with self.subTest(backend=backend):
                build = self.workspace / ("policies-" + backend)
                subprocess.run(["cmake", "-S", str(ROOT / "tests/cmake/gpu-compile"), "-B", str(build),
                                "-DROOT=" + str(ROOT), "-D_backend=" + backend, "-DCMAKE_BUILD_TYPE=Release",
                                "-DOPENMX_CPU_FLAGS=-mtune=generic"],
                               check=True, stdout=subprocess.DEVNULL)
                commands = {Path(entry["file"]).name: entry["command"]
                            for entry in json.loads((build / "compile_commands.json").read_text())}
                md = commands["openmx_md_gpu.cu"]
                force = commands["Force.c"]
                if backend == "CUDA":
                    self.assertIn("-gpu=cc80", force)
                    self.assertIn("--fmad=false", md)
                    self.assertNotIn("-O3", commands["DFTD3vdW_init.c"])
                    self.assertNotIn("-O3", commands["Total_Energy.c"])
                    self.assertIn("-gpu=nofma", commands["Set_Hamiltonian.c"])
                    # Without a CPU target nvc compiles for the build host.
                    for source in ("Force.c", "cif2omx.c", "Inputtools.c", "read_scfout.c"):
                        self.assertIn("-mtune=generic", commands[source])
                else:
                    self.assertIn("--offload-arch=gfx942", force)
                    self.assertIn("__HIP_PLATFORM_AMD__", md)
                    self.assertIn("-ffp-contract=off", md)
                    self.assertIn("-ffp-contract=off", commands["orbs_otf_hip.cu"])
                self.assertIn("-O0", commands["DFTD3vdW_init.c"])
                self.assertIn("-O1", commands["Total_Energy.c"])
                for code in (17, 42):
                    if code == 42:
                        (build / "src/registry.h").write_text("#define VALUE 42\n")
                    subprocess.run(["cmake", "--build", str(build), "--target", "probe"],
                                   check=True, stdout=subprocess.DEVNULL)
                    self.assertEqual(subprocess.run([str(build / "probe")]).returncode, code)

    @unittest.skipUnless(all(shutil.which(tool) for tool in ("cmake", "gfortran", "cc")),
                         "Fortran API test requires CMake, gfortran and cc")
    def test_hip_fortran_api_communicator(self):
        stage = self.stages["HIP"]
        for typed in (True, False):
            with self.subTest(typed=typed):
                trial = self.workspace / ("hip-api-" + str(typed))
                trial.mkdir()
                (trial / "stub.c").write_text(
                    '#include <string.h>\n'
                    'int openmx_api_f(int comm, const char *file, int nt) {\n'
                    '  return comm == 17 && !strcmp(file, "si.dat") && nt == 2 ? 42 : 1;\n}\n')
                definition = "type MPI_Comm\ninteger :: MPI_VAL\nend type\n" if typed else ""
                (trial / "mpi_stub.f90").write_text(f"module mpi_f08\n{definition}end module\n")
                subprocess.run(["gfortran", "-c", "mpi_stub.f90"], cwd=trial, check=True)
                comm = "MPI_Comm(17)" if typed else "17"
                (trial / "caller.f90").write_text(
                    "program caller\nuse mpi_f08\nuse openmx_api_f08\nimplicit none\n"
                    f"if (openmx_run({comm}, 'si.dat   ', 2) /= 42) error stop\nend program\n")
                (trial / "CMakeLists.txt").write_text(
                    'cmake_minimum_required(VERSION 3.25.2)\nproject(api C Fortran)\n'
                    'set(_backend HIP)\nadd_library(openmx_api STATIC stub.c)\n'
                    'add_library(MPI::MPI_Fortran INTERFACE IMPORTED)\n'
                    'set_property(TARGET MPI::MPI_Fortran PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}")\n'
                    'set(_hip_Fortran_flags "-I${CMAKE_SOURCE_DIR}")\n'
                    f'set(_native "{stage}")\ninclude("{ROOT}/cmake/gpu/FortranAPI.cmake")\n'
                    'add_executable(caller caller.f90)\n'
                    'target_link_libraries(caller PRIVATE MPI::MPI_Fortran openmx_api_f08)\n')
                for cmd in (["cmake", "-S", ".", "-B", "build", "-DCMAKE_Fortran_COMPILER=gfortran"],
                            ["cmake", "--build", "build"], ["build/caller"]):
                    run = subprocess.run(cmd, cwd=trial, capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
