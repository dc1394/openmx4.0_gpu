"""Re-run one saved startup on a 1-GPU node with the recorded CPU topology."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
R = HERE.parent
ROOT = R.parents[2]
sys.path.insert(0, str(ROOT/'tools'))
from report_scf_v7 import dna_probe, unpack
from benchmark_adaptive_scf import bundled_libraries


def probe(name):
    if name == 'DNA.dat':
        return dna_probe((ROOT/'benchmarks/inputs/cghelgeo.dat').read_text())
    for folder in [R/'inputs', ROOT/'benchmarks/inputs/adaptive']:
        if (folder/name).is_file():
            return (folder/name).read_text()
    raise FileNotFoundError(name)


def arguments(meta, input_path, exe, output, baseline=None):
    # Use only the experimental switches from the archived command.
    # Paths, MPI binding and executables belong to this checkout.
    opts = meta['command']
    switches = [option for option in ('--trace','--force-small','--verify-update','--count-products',
                                      '--record-materials')
                if option in opts]
    for flag, count in [('--extra-bands',1),('--thresholds',2)]:
        if flag in opts:
            i = opts.index(flag)
            switches.extend(opts[i:i+count+1])
    n = str(meta['ranks'])
    if meta.get('compare_baseline'):
        if baseline is None:
            raise ValueError('provide the unmodified OpenMX GPU binary with --baseline')
        switches.append('--compare-baseline')
    elif baseline is not None:
        raise ValueError('only cross-build trials use a separate --baseline')
    if meta.get('first_round_extra'):
        switches.extend(['--first-round-extra',*meta['first_round_extra']])
    return ['bash',str(HERE/'mps'),str(output.parent/'mps'),sys.executable,
            'tools/benchmark_scf_v3.py',str(input_path),'--baseline',str(baseline or exe),'--candidate',str(exe),
            '--ranks',n,'--threads',str(meta['threads']),'--output',str(output),
            '--rank-prefix',shlex.join(['bash',str(HERE/'bind'),n]),
            '--timeout',opts[opts.index('--timeout')+1],'--seed',str(meta['seed']),
            '--warmup',str(meta['warmup']),'--repeats',str(meta['repeats']),'--single-reference',
            *switches,'--cases',*meta['cases']]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name',choices=sorted(d.name for d in (R/'sessions').iterdir() if d.is_dir()))
    cli.add_argument('openmx',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--baseline',type=Path)
    cli.add_argument('--run',action='store_true',help='start MPS and execute the experiment')
    args = cli.parse_args()
    session = R/'sessions'/args.name
    meta = json.loads((session/'metadata.json').read_text())
    folder = args.output.resolve()
    input_path = folder/'inputs'/meta['input']
    text = probe(meta['input'])
    if hashlib.sha256(text.encode()).hexdigest()!=meta['sha256']:
        raise ValueError('changed input')
    exe = args.openmx.resolve(strict=True)
    print('archived',meta['candidate'],'local',hashlib.sha256(exe.read_bytes()).hexdigest())
    print('archived libraries',meta.get('candidate_libraries','see binaries.sha256'),
          'local',bundled_libraries(exe))
    baseline=args.baseline.resolve() if args.baseline else None
    cmd = arguments(meta,input_path,exe,folder/args.name,baseline)
    print(shlex.join(cmd), flush=True)
    if not args.run:
        return
    subprocess.run(['sha256sum','--quiet','-c',R/'materials.sha256'],cwd=ROOT,check=True)
    input_path.parent.mkdir(parents=True,exist_ok=True)
    if not input_path.exists():
        input_path.write_text(text)
    if input_path.read_text()!=text or (folder/args.name).exists():
        raise ValueError('choose a fresh output folder')
    result = subprocess.run(cmd,cwd=ROOT)
    # Always recompute the native control on a new machine. Only the
    # original physics checks were shared, never the validation wall times.
    inputs=unpack(session/'inputs.json.gz')
    if 'shared_fp64' in meta:
        ref=R/'sessions'/meta['shared_fp64']['session']
        inputs['fp64']=unpack(ref/'inputs.json.gz')['fp64']
    for row in json.loads((folder/args.name/'runs.json').read_text()):
        saved = inputs[row['label']]
        job = folder/args.name/f"{row['round']:03d}-{row['label']}"
        if (job/'input.dat').read_text()!=saved:
            raise ValueError(f'input differs from {session.name}: {job}')
    result.check_returncode()


if __name__ == '__main__':
    main()
