#!/usr/bin/env python3
"""Project the legacy device-only C entry points to an unavailable CPU adapter.

Signatures come from the same canonical .cu files as the GPU build. No numerical
operation reports success and no output buffer is published. The application
uses its existing CPU algorithms; no GPU source or vendor SDK is compiled.
"""
import argparse
import json
from pathlib import Path
import re


# An int can be a status (zero is success) or a handled flag / count.
# Require a decision when a new device entry point joins the CPU build.
UNAVAILABLE_STATUS = {
    'Set_Hamiltonian_Cuda_Density_Range', 'Set_Hamiltonian_Cuda_Density_FP64_Range',
    'Set_Hamiltonian_Cuda_Density', 'Set_Hamiltonian_Cuda_Density_FP64',
    'Set_Hamiltonian_Cuda_MatrixElements', 'Set_Hamiltonian_Cuda_StreamRun',
    'openmx_mgpuRefineProject', 'openmx_mgpuRefineUpdate',
}
UNAVAILABLE_ZERO = {
    'openmx_gemmul8ZgemmEnabled', 'openmx_gemmul8DgemmEnabled', 'openmx_gpu_physical_uuid',
    'openmx_mgpu_scope_enter', 'openmx_mgpu_scope_active', 'openmx_mgpu_pool_devices',
    'openmx_mgpu_scope_devices', 'openmx_mgpu_band_group', 'openmx_mgpu_band_used_gpus',
    'openmx_mgpu_solve_device_try', 'openmx_mgpu_solve_host_result_try',
    'openmx_mgpu_dispatch_dgemm', 'openmx_mgpu_dispatch_zgemm', 'openmx_mgpu_host_required',
    'openmx_mgpu_multi_node', 'openmx_mgpu_gpu_limit', 'openmx_mgpu_host_precheck',
    'openmx_mgpu_host_plan', 'openmx_mgpu_host_solve', 'openmx_mgpu_host_dgemm',
    'openmx_mgpu_host_zgemm', 'openmx_mgpuGemmInWorker', 'openmx_mgpuDgemmHostTry',
    'openmx_mgpuZgemmHostTry', 'openmx_mgpuDgemmTry', 'openmx_mgpuZgemmTry',
    'openmx_gpu_transform', 'openmx_gpu_spinor', 'openmx_gpu_scatter',
    'openmx_gpu_dm_entries', 'openmx_gpu_dm_try_entries',
}


# Tokenize the flat C export boundary, skipping directives, comments and
# literal contents. In particular a ')' in a comment, a function-try-block,
# or an export mentioned in sample code must not change the CPU ABI.
_TOKEN = re.compile(
    r'(?P<skip>\s+|//[^\n]*|/\*[\s\S]*?\*/|\#(?:\\\n|[^\n])*)'
    r'|(?P<string>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r'|\w+|::|\.\.\.|.', re.DOTALL)


def exports(source):
    tokens = [t.group() for t in _TOKEN.finditer(source) if t.lastgroup != 'skip']

    def after_group(i):
        depth = 0
        for j in range(i, len(tokens)):
            depth += (tokens[j] == '(') - (tokens[j] == ')')
            if not depth:
                return j + 1
        raise ValueError('unbalanced argument list in C export')

    for start, token in enumerate(tokens):
        if token != 'extern' or tokens[start+1:start+2] != ['"C"']:
            continue
        i = start + 2
        while tokens[i] == '__attribute__':
            i = after_group(i + 1)
        begin = i
        while i < len(tokens) and tokens[i] not in ('(', '{', ';'):
            i += 1
        if i >= len(tokens) or tokens[i] != '(' or i < begin + 2:
            continue
        name = tokens[i-1]
        kind = ' '.join(tokens[begin:i-1]).replace(' :: ', '::').replace(' *', '*')
        end = after_group(i)
        body = end
        if tokens[body:body+1] == ['noexcept']:
            body += 1
            if tokens[body:body+1] == ['(']:
                body = after_group(body)
        if tokens[body:body+1] == ['try']:
            body += 1
        if tokens[body:body+1] != ['{']:
            continue
        args = tokens[i+1:end-1]
        signature = 'extern "C" ' + ' '.join(tokens[begin:body-(tokens[body-1] == 'try')])
        yield kind, name, args, signature


def prepare(paths):
    result = ['// Generated from the canonical native GPU C interfaces.\n',
              '#include <cstddef>\n#include <cstdint>\n#include <cstring>\n',
              '#include "openmx_gpu_runtime.h"\n#include "openmx_gpu_blas.h"\n',
              '#include "openmx_gpu_solver.h"\n#include "openmx_mgpu_runtime.h"\n',
              '#include "openmx_mgpu_gemm.h"\n#include "openmx_gpu_transform.h"\n',
              '#include "openmx_gpu_dm.h"\n']
    seen = set()
    for path in paths:
        for kind, name, args, signature in exports(path.read_text()):
            if name in seen:
                continue
            seen.add(name)
            if kind == 'void':
                body = ''
            elif '*' in kind:
                body = 'return "CPU-only build";' if 'char' in kind else 'return nullptr;'
            elif kind in ('cublasStatus_t', 'OpenMXBlasStatus'):
                body = 'return CUBLAS_STATUS_NOT_SUPPORTED;'
            elif kind in ('cusolverStatus_t', 'OpenMXSolverStatus'):
                body = 'return CUSOLVER_STATUS_NOT_SUPPORTED;'
            elif kind in ('cudaError_t', 'OpenMXGpuError'):
                body = 'return cudaErrorNoDevice;'
            elif kind == 'openmx_mgpu_scope_state':
                body = 'return {};'
            elif kind == 'int':
                if name in UNAVAILABLE_STATUS:
                    body = 'return 1;'
                elif name in UNAVAILABLE_ZERO:
                    body = 'return 0;'
                elif name == 'openmx_mgpuRefineRelease':
                    if len(args) != 3 or args[:2] != ['void', '*'] or not args[2].isidentifier():
                        raise ValueError(f'unexpected release signature: {signature}')
                    body = f'return {args[2]} != nullptr;'
                else:
                    raise ValueError(f'unknown device status convention: {name}')
            elif kind in ('long long', 'size_t', 'std::size_t'):
                body = 'return 0;'
            else:
                raise ValueError(f'unsupported accelerator return type: {kind} {name}')
            result.append(signature + ' { ' + body + ' }\n')
    missing = (UNAVAILABLE_ZERO | UNAVAILABLE_STATUS | {
        'openmx_mgpuRefineRelease', 'openmx_gemmul8Dgemm', 'openmx_gemmul8Zgemm',
        'openmx_gemmul8DgemmFixedOwned'}) - seen
    if missing:
        raise ValueError(f'missing CPU accelerator exports: {sorted(missing)}')
    if len(seen) < 40:
        raise ValueError(f'incomplete CPU accelerator boundary: {len(seen)} functions')
    return ''.join(result)


def application_sources(root):
    sources, kernels, objects = [], [], []
    pending = ''
    for line in (root / 'Makefile').read_text().splitlines():
        if pending:
            pending += ' ' + line
        elif re.match(r'^OBJS\s*(?:\+?=)', line):
            pending = line
        else:
            continue
        if line.rstrip().endswith('\\'):
            continue
        objects.extend(re.findall(r'\b(\w+)\.o\b', pending))
        pending = ''
    for name in dict.fromkeys(objects):
        if name in ('set_cuda_default_device_from_local_rank',
                    'set_openacc_device_from_local_rank', 'elpa_cosma_memory',
                    'openmx_band_kpath_gpu', 'openmx_mo_device', 'openmx_md_gpu'):
            continue
        candidates = [root / (name + suffix) for suffix in ('.c', '.cpp', '.cu')]
        source = next((p for p in candidates if p.is_file()), None)
        if source is None:
            raise ValueError(f'missing application translation unit: {name}')
        (kernels if source.suffix == '.cu' else sources).append(str(source))
    if len(sources) < 200:
        raise ValueError(f'incomplete CPU application source list: {len(sources)} units')
    return dict(sources=sources, kernels=kernels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    manifest = application_sources(args.source_root)
    args.manifest.write_text(json.dumps(manifest, indent=2) + '\n')
    output = prepare([Path(p) for p in manifest['kernels']])
    if not args.output.exists() or args.output.read_text() != output:
        args.output.write_text(output)


if __name__ == '__main__':
    main()
