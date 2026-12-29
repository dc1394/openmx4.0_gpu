#!/usr/bin/env python3
"""Replay live Pulay rows from the pre-mixing checkpoints of the v7 DNA run."""
import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import re
import struct

import numpy as np

from benchmark_adaptive_scf import digest
from report_scf_v7 import pack, unpack, write_csv

SPLITS=(23,24,25,26,27,29)


def load_replay(library):
    fn=ct.CDLL(str(library.resolve())).scf_test_history_replay
    fn.argtypes=[ct.c_int,ct.c_size_t,ct.c_size_t,ct.c_size_t,ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_size_t

    def replay(values,bits):
        if (values.ndim!=2 or values.dtype!=np.dtype('float64') or values.strides[1]!=8
                or values.strides[0]<8*values.shape[1] or values.strides[0]%8):
            raise ValueError('expected a row-strided double matrix')
        restored=np.empty(values.shape,dtype=np.float64)
        size=fn(bits,*values.shape,values.strides[0]//8,values.ctypes.data,restored.ctypes.data)
        if not size or not np.array_equal(values[0],restored[0]):
            raise ValueError('history reconstruction failed or changed its newest row')
        return restored,size
    return replay


def dna_planes(path,step,rank):
    """Read only the known little-endian width5 layout; reject other ABIs."""
    with path.open('rb') as f:
        fields=struct.unpack('<15Q',f.read(120))
        if (fields[:6]!=(step,18,rank,210,210,250) or fields[6]!=612500 or
                fields[7] not in (612360,612570) or fields[12:]!=(50,2,1616)):
            raise ValueError('unexpected width5 snapshot')
        ab,points=fields[6:8]
        # The v7 state, scalar history, band energy, shift/controller,
        # norms, T and beta are followed by one AB and two CB arrays.
        f.seek(fields[-1]+232+8*(ab+2*points),1)
        live=step-(23-3)
        for part in ('real','imag'):
            if struct.unpack('<4Q',f.read(32))!=(52,points,1,live):
                raise ValueError('different DIISK history dimensions')
            offset=f.tell()
            data=np.memmap(path,dtype='<f8',offset=offset,mode='r',shape=(live,2,points))
            # Slot 0 contains the new FFT output. The current weighted
            # residual (slot 1) has not been formed at this checkpoint.
            yield part,data[1:,0],data[2:,1]
            f.seek(offset+data.nbytes)


def measure(matrix,bits,replay,gram=False):
    rebuilt,size=replay(matrix,bits)
    diff=rebuilt-matrix
    result=dict(rows=len(matrix),points=matrix.shape[1],raw_bytes=matrix.nbytes,stored_bytes=size,
                max_abs=float(np.max(np.abs(diff))),error_sq=float(np.vdot(diff,diff)),
                norm_sq=float(np.einsum('ij,ij',matrix,matrix)))
    if gram:
        result.update(reference=(matrix@matrix.T).tolist(),reconstructed=(rebuilt@rebuilt.T).tolist())
    return result


def read_dna(folder,library,bits):
    capture=folder/'capture'
    report=json.loads((folder/'report.json').read_text())
    if digest(capture/'input.dat')!=report['executed_input'] or digest(capture/'log')!=report['capture_log']:
        raise ValueError('changed DNA input or log')
    norms=[float(v) for v in re.findall(r'<DFT>\s+NormRD\s*=\s*(\S+)',(capture/'log').read_text())]
    replay=load_replay(library)
    trials=[]
    for step in SPLITS:
        planes=[]
        for rank in range(18):
            path=capture/f'scf.width.{step}.{rank}'
            if digest(path)!=report['snapshot'][path.name]:
                raise ValueError('different checkpoint: '+path.name)
            for name,rho,res in dna_planes(path,step,rank):
                planes.append(dict(rank=rank,part=name,density=measure(rho,bits,replay),
                                   residual=measure(res,bits,replay,True)))
        trials.append(dict(step=step,previous=norms[step-2],parts=planes))
        print('verified',step,flush=True)
    return dict(bits=bits,source=report['snapshot'],executable=report['executable'],
                capture_log=report['capture_log'],input=report['executed_input'],bridge=digest(library),
                trials=trials)


def pulay(g):
    n=len(g)
    augmented=np.ones((n+1,n+1))
    augmented[:-1,:-1]=g
    augmented[-1,-1]=0.
    rhs=np.zeros(n+1)
    rhs[-1]=1.
    return np.linalg.solve(augmented,rhs)[:-1]


def summary(data):
    if [t['step'] for t in data['trials']]!=list(SPLITS):
        raise ValueError('incomplete split coverage')
    for trial in data['trials']:
        step,parts=trial['step'],trial['parts']
        if [(p['rank'],p['part']) for p in parts]!=[(r,k) for r in range(18) for k in ('real','imag')]:
            raise ValueError('incomplete history')
        row=dict(step=step,bits=data['bits'],raw_bytes=0,stored_bytes=0)
        for name in ('density','residual'):
            values=[p[name] for p in parts]
            n=step-(21 if name=='density' else 22)
            if (any(v['rows']!=n for v in values) or
                    any(sum(v['points'] for v in values[i::2])!=210*210*250 for i in (0,1))):
                raise ValueError('different live history or grid')
            row[name+'_rows']=n
            row[name+'_max']=max(v['max_abs'] for v in values)
            row[name+'_relative']=math.sqrt(math.fsum(v['error_sq'] for v in values)/
                                            math.fsum(v['norm_sq'] for v in values))
            for key in ('raw_bytes','stored_bytes'):
                row[key]+=sum(v[key] for v in values)
        g,b=(np.sum([p['residual'][k] for p in parts],axis=0) for k in ('reference','reconstructed'))
        if g.shape!=(n,n) or b.shape!=g.shape or not math.isclose(
                math.sqrt(g[0,0]/(210*210*250)),trial['previous'],abs_tol=5.2e-13,rel_tol=1.e-12):
            raise ValueError('wrong preceding residual')
        row['condition']=np.linalg.cond(g)
        row['reconstructed_condition']=np.linalg.cond(b)
        row['gram_relative']=np.linalg.norm(g-b)/np.linalg.norm(g)
        row['coefficient_max']=np.max(np.abs(pulay(g)-pulay(b)))
        if not all(math.isfinite(x) for x in row.values()):
            raise ValueError('nonfinite history summary')
        yield row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('bits',type=int,choices=(64,32))
    p.add_argument('--dna',type=Path)
    p.add_argument('--library',type=Path)
    args=p.parse_args()
    folder=args.output
    name=f'dna-v7-difference-{args.bits}'
    archive=folder/(name+'.json.gz')
    if bool(args.dna)!=bool(args.library):
        p.error('specify both --dna and --library, or neither to use archived diagnostics')
    if args.bits==32:
        control=unpack(folder/'dna-v7-difference-64.json.gz')
        if control['bits']!=64 or any(max(x['density_relative'],x['residual_relative'],
                                         x['gram_relative'])>1.e-12 for x in summary(control)):
            raise ValueError('check the double reconstruction before FP32')
    data=read_dna(args.dna,args.library,args.bits) if args.dna else unpack(archive)
    if data['bits']!=args.bits or (args.bits==32 and
            any(data[k]!=control[k] for k in ('bridge','source','input','executable','capture_log'))):
        raise ValueError('mismatched replay')
    rows=list(summary(data))
    if args.dna:
        if archive.exists() and unpack(archive)!=data:
            raise ValueError('changed replay')
        folder.mkdir(parents=True,exist_ok=True)
        pack(archive,data)
    write_csv(folder/(name+'.csv'),rows)


if __name__=='__main__':
    main()
