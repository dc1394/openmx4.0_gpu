#!/usr/bin/env python3
"""Compile review-sensitive native units with a real SDK, without GPU hardware.

C files are compiled at -O0 so unreachable references cannot hide behind
optimization. The HIP XC grid's OpenMP fallback and CUDA/HIP .cu kernels
are compiled for the explicit architecture. The driver checks compilation
and native object-file symbols.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("CUDA", "HIP"), required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--cc", required=True)
    parser.add_argument("--cxx", required=True)
    parser.add_argument("--mpicc", default="mpicc")
    parser.add_argument("--arch", required=True, help="CUDA integer (e.g. 80) or HIP gfx942")
    parser.add_argument("--include", type=Path, action="append", default=[])
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    build = args.build.resolve()
    subprocess.run([sys.executable, str(root/"tools/prepare_build.py"),
        "--source-root", str(root), "--build-root", str(build), "--backend", args.backend], check=True)
    source = build/"native/source"
    output = build/"compile-check"
    output.mkdir(exist_ok=True)
    mpi = shlex.split(subprocess.check_output([args.mpicc, "--showme:compile"], text=True))
    include = ["-I"+str(p) for p in [source, args.sdk.resolve()/"include",
        root/"source/third_party/fftw3/api", *args.include]]
    cc = shlex.split(args.cc) + ["-std=gnu11", "-O0", *mpi, *include]
    cxx = shlex.split(args.cxx) + ["-std=c++17", "-O0", *include]
    if args.backend == "HIP":
        cc += ["-D__HIP_PLATFORM_AMD__", "-fopenmp", "-Werror=implicit-function-declaration"]
        cxx += ["-x", "hip", "-D__HIP_PLATFORM_AMD__", "--rocm-path="+str(args.sdk.resolve()),
                "--offload-arch="+args.arch]
    else:
        cc += ["-acc", "-gpu=cc"+args.arch, "--diag_error=implicit_func_decl"]
        cxx += ["-arch=sm_"+args.arch]
    jobs = [(cc, n) for n in (
        "gpusolver_Syevd.c", "gpusolver_Syevdx.c", "openmx_gpu_error.c", "openmx_gpu_workers.c", "openmx_globals.c", "Band_DFT_Col.c", "Band_DFT_kpath_parallel.c",
        "openmx_band_dos_output.c", "Eigen_PHH.c",
        "openmx_common.c", "Get_Orbitals.c", "Get_dOrbitals.c", "Get_Cnt_Orbitals.c", "Get_Cnt_dOrbitals.c",
        "Band_DFT_NonCol.c", "Band_DFT_NonCol_GB.c",
        "Divide_Conquer.c", "Divide_Conquer_LNO.c", "Mixing_H.c", "DIIS_Mixing_Rhok.c",
        "Kerker_Mixing_Rhok.c", "DIIS_Mixing_DM.c", "ADIIS_Mixing_DM.c",
        "GR_Pulay_DM.c", "Mixing_DM.c", "Simple_Mixing_DM.c", "Mixing_V.c", "Set_Vpot.c",
        "openmx_cluster_capacity.c", "openmx_hamiltonian_cache.c", "Set_Hamiltonian.c", "Set_Density_Grid.c", "Set_Density_Grid_GPU.c", "Set_Orbitals_Grid.c", "DFT.c", "Force.c", "Krylov.c", "Input_std.c", "Inputtools.c", "outputfile1.c",
        "Total_Energy.c", "Total_Energy_GPU.c", "Allocate_Arrays.c", "Free_Arrays.c", "MD_pac.c", "neb.c", "openmx_md_step.c", "openmx_geometry_opt.c", "iterout_md.c", "openmx.c", "Runtest.c", "openmx_restart_layout.c", "openmx_api.c",
        "readfile.c", "RestartFileDFT.c", "TRAN_Input_std_Atoms.c", "TRAN_Set_IntegPath.c", "zero_cfrac.c", "init.c", "iterout.c", "Stress.c",
        "Force_test.c", "Stress_test.c", "neb_run.c", "Make_InputFile_with_FinalCoord.c", "truncation.c", "SetPara_DFT.c", "KumoF.c", "Dr_KumoF.c", "Gauss_Legendre.c",
        "openmx_reciprocal_mpi.c", "Set_Allocate_Atom2CPU.c", "Set_ProExpn_VNA.c",
        "Set_OLP_Kin.c", "Set_Nonlocal.c", "openmx_nonlocal_entry.c", "openmx_nonlocal_radial.c", "Voronoi_Orbital_Moment.c", "Gaunt.c")]
    # Chemical-potential ownership reaches output, CWF and analysis units.
    for name in ('Band_DFT_Col.c', 'Band_DFT_Col_CWF.c', 'Band_DFT_Col_DMmu.c', 'Band_DFT_Col_Optical_ScaLAPACK.c', 'Band_DFT_Dosout.c', 'Band_DFT_MO.c', 'Band_DFT_NonCol.c', 'Band_DFT_NonCol_CWF.c', 'Band_DFT_NonCol_DMmu.c', 'Band_DFT_NonCol_GB.c', 'Band_DFT_NonCol_Optical.c', 'Band_DFT_kpath.c', 'Band_DFT_kpath_LNO.c', 'CWF2W90.c', 'Cluster_DFT_Col.c', 'Cluster_DFT_Col_CWF.c', 'Cluster_DFT_Col_DMmu.c', 'Cluster_DFT_Col_LNO.c', 'Cluster_DFT_Dosout.c', 'Cluster_DFT_NonCol.c', 'Cluster_DFT_NonCol_CWF.c', 'Cluster_DFT_NonCol_DMmu.c', 'Cluster_DFT_ON2.c', 'Cluster_DFT_Optical.c', 'Cluster_DFT_Optical_ScaLAPACK.c', 'DFT.c', 'Divide_Conquer.c', 'Divide_Conquer_Dosout.c', 'Divide_Conquer_LNO.c', 'EGAC_DFT.c', 'Generate_Wannier.c', 'Input_std.c', 'Krylov.c', 'MD_pac.c', 'Mixing_H.c', 'NBO_Krylov.c', 'OutData.c', 'OutData_Binary.c', 'Runtest.c', 'SCF2File.c', 'TRAN_Input_std.c', 'TRAN_Output_HKS.c', 'TRAN_RestartFile.c', 'Unfolding_Bands.c', 'iterout_md.c', 'openmx.c', 'openmx_api.c', 'openmx_globals.c', 'outputfile1.c'):
        if not any(job[1] == name for job in jobs):
            jobs.append((cc, name))
    jobs.append((cxx + (["-fopenmp"] if args.backend == "HIP" else ["-Xcompiler", "-fopenmp"]), "openmx_mgpu_gemm.cu"))
    jobs += [(cxx, n) for n in (
        "openmx_gpu_dm.cu", "openmx_gpu_transform.cu", "openmx_scf_accuracy_gpu.cu",
        "openmx_mgpu_runtime.cu", "openmx_band_kpath_gpu.cu", "openmx_mo_device.cu")]
    probe = root / "tests/test_scf_accuracy_gpu.cu"
    jobs.append((cxx, str(probe), probe.name))
    if args.backend == "HIP":
        host_cxx = shlex.split(args.cxx) + ["-ffp-contract=off", "-D__HIP_PLATFORM_AMD__"]
    else:
        host_cxx = [str(Path(shlex.split(args.cc)[0]).with_name("nvc++")), "-Mnofma"]
    jobs.append((host_cxx + ["-std=c++17", "-O3", "-fPIC", "-fopenmp", *include], "openmx_band_kpath_cpu.cpp"))
    # The CMake application uses these MPI-independent record types.
    # Deliberately omit the MPI and device SDK include flags.
    jobs += [(host_cxx + ["-std=c++17", "-O2", "-fPIC"], "openmx_gpu_" + name + ".cpp")
             for name in ("task_cpu", "task_packet", "vector_packet", "bilinear_pack")]
    jobs.append((host_cxx + ["-std=c++17", "-O3", "-fopenmp", *mpi, *include], "openmx_mo_grid.cpp"))
    md_flags = ["-ffp-contract=off"] if args.backend == "HIP" else ["--fmad=false"]
    jobs.append((cxx + md_flags, "openmx_md_gpu.cu"))
    if args.backend == "HIP":
        jobs += [(cxx, name) for name in ("orbs_otf_hip.cu", "exact_exchange_device_hip.cu", "set_xc_grid_hip.cu")]
        jobs += [(cc, name) for name in ("Exact_Exchange.c", "Exact_Exchange_Device.c", "Exact_Exchange_Host.c")]
        offload = ["--offload-arch="+args.arch, "--rocm-path="+str(args.sdk.resolve()), "-ffp-contract=off"]
        # Use the native HIP offload mode for the shared drivers. A host-only
        # compilation can miss invalid device calls in OpenMP target regions.
        target_sources = {
            "Band_DFT_Col.c", "Band_DFT_NonCol.c", "Cluster_DFT_Col.c", "Cluster_DFT_NonCol.c",
            "DFT.c", "Divide_Conquer.c", "Divide_Conquer_LNO.c", "Force.c",
            "Set_Density_Grid_GPU.c", "Set_Hamiltonian.c", "Set_Orbitals_Grid.c",
            "Set_ProExpn_VNA.c", "Total_Energy_GPU.c",
        }
        jobs = [(cc + offload, job[1]) if job[1] in target_sources else job for job in jobs]
        jobs.append((cc + offload, "Set_XC_Grid.c"))
        jobs.append((cc + offload, "openmx_nonlocal_radial.c", "openmx_nonlocal_radial.offload.c"))
        jobs.append((cxx + mpi, "eigen_refine_gpu.cu"))
    else:
        jobs.append((cc, "Exact_Exchange.c"))
        jobs.append((cc, "eigen_refine_gpu.c"))
        # The device loop of the exchange-correlation grid with the semilocal
        # part of the hybrids (the short-range exchange as OpenACC routines).
        jobs.append((cc, "Set_XC_Grid.c"))
        # without fused multiply-adds in the device code, as in cmake/gpu/Host.cmake
        jobs.append((cc+["-gpu=nofma"], "Exact_Exchange_Device.c"))
        jobs.append((cc, "Exact_Exchange_Host.c"))
        # The native build compiles with OpenMP (cmake/gpu/Host.cmake), and the
        # exchange build runs on its threads: compile the two units that use
        # them a second time with the options of that build. A third member
        # of a job names its output.
        jobs.append((cc+["-fopenmp"], "Exact_Exchange.c", "Exact_Exchange.openmp.c"))
        jobs.append((cc+["-fopenmp", "-fPIC"], "Exact_Exchange_Host.c", "Exact_Exchange_Host.openmp.c"))

    def compile_unit(job):
        command, name = job[:2]
        label = job[2] if len(job) > 2 else name
        flags = ["-fno-common"] if name == "openmx_globals.c" and args.backend=="HIP" else []
        obj = output / (label + ".o")
        dep = output / (label + ".d")
        probe = name in ("truncation.c", "Band_DFT_kpath_parallel.c")
        if probe:
            obj.unlink(missing_ok=True)
            dep.unlink(missing_ok=True)
            flags += ["-MMD", "-MP", "-MF", str(dep), "-MT", str(obj)]
        result = subprocess.run(command+flags+["-c", str(source/name), "-o", str(obj)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (output/(label+".log")).write_text(result.stdout)
        if result.returncode:
            print(result.stdout, file=sys.stderr)
        elif probe:
            rule = dep.read_text() if dep.exists() else ""
            if (not obj.is_file() or rule.partition(":")[0].strip() != str(obj)
                    or "openmx_exact_exchange.h" not in rule
                    or (name == "truncation.c" and "openmx_electronic.h" not in rule)):
                raise RuntimeError(f"missing object or header dependencies for {name}")
        return label, result.returncode

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(compile_unit, jobs))
    if any(code for _, code in results):
        print("FAILED:", ", ".join(name for name, code in results if code), file=sys.stderr)
        return 1
    for name in ("Force.c", "Divide_Conquer.c"):
        undefined = subprocess.check_output(["nm", "-u", str(output/(name+".o"))], text=True)
        for removed in ("Force_openacc_reduce_terms", "Eigen_lapack_openmp", "Eigen_lapack_openacc"):
            if removed in undefined:
                raise RuntimeError(name+": unexpected reference to "+removed)
    defined = subprocess.check_output(["nm", "-g", "--defined-only",
        str(output/"openmx_mgpu_runtime.cu.o")], text=True)
    for name in ("openmx_mgpu_solve_device_try", "openmx_mgpu_dispatch_dgemm",
                 "openmx_mgpu_dispatch_zgemm"):
        if " T "+name+"\n" not in defined:
            raise RuntimeError("runtime symbol must be strong: "+name)
    if args.backend == "CUDA":
        # The host products of the exact exchange: the references to the
        # thread functions of OpenBLAS must stay weak (a program linked with
        # another BLAS does not have them), and the second compile must have
        # seen the OpenMP code, which refers to names of the OpenMP runtime
        # that the first compile does not know.
        def undefined_symbols(name):
            listing = subprocess.check_output(["nm", "-u", str(output/(name+".o"))], text=True)
            return {tuple(line.split()[-2:]) for line in listing.splitlines() if line.strip()}
        plain = undefined_symbols("Exact_Exchange_Host.c")
        threaded = undefined_symbols("Exact_Exchange_Host.openmp.c")
        for name in ("openblas_get_parallel", "openblas_get_num_threads", "openblas_set_num_threads"):
            if ("w", name) not in plain or ("w", name) not in threaded:
                raise RuntimeError("Exact_Exchange_Host.c: the reference must be weak: "+name)
        if not {name for _, name in threaded}-{name for _, name in plain}-{"_GLOBAL_OFFSET_TABLE_"}:
            raise RuntimeError("Exact_Exchange_Host.c: the compile with OpenMP refers to no runtime of OpenMP")
    # Including the application header must no longer define COMMON/BSS data.
    probe = output/"declarations.c"
    probe.write_text('#include "openmx_common.h"\n')
    common_flag = ["-fno-common"] if args.backend=="HIP" else []
    subprocess.run(cc+common_flag+["-c", str(probe), "-o", str(output/"declarations.o")], check=True)
    declared = subprocess.check_output(["nm", "-g", "--defined-only",
        str(output/"declarations.o")], text=True)
    if any(len(parts:=line.split())==3 and parts[1] in "BCDGSR" for line in declared.splitlines()):
        raise RuntimeError("openmx_common.h still defines externally visible data")
    storage = subprocess.check_output(["nm", "-g", "--defined-only",
        str(output/"openmx_globals.c.o")], text=True)
    if " C " in storage or " B atomnum\n" not in storage:
        raise RuntimeError("application globals must have a single strong definition")
    print(f"PASS: {args.backend}, {len(jobs)} native units, O0 references and strong runtime symbols")
    return 0


if __name__ == "__main__":
    sys.exit(main())
