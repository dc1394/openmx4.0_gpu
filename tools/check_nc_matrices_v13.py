#!/usr/bin/env python3
"""Compare the first real +z split solve with the same projected 2n problem.

Input is the test driver's native-endian FP64 capture. No file is written
during ordinary P runs. Fe2 and Fe64 both have one equal-weight k per rank.
"""
from pathlib import Path
import argparse
import json
import math

import numpy as np
from scipy import linalg as la
from scipy.special import expit

from benchmark_adaptive_scf import digest
from report_scf_v7 import records


def hermitian(a):
    return (a+a.conj().T)*.5


def relative(a, b):
    denom=la.norm(b)
    if not denom>0.:
        raise ValueError('zero reference norm')
    return float(la.norm(a-b)/denom)


def chemical(spectra, electrons, kbt):
    """Find a single Fermi level for all spins and all k."""
    levels=np.asarray(spectra)
    if levels.ndim!=2 or not 0<electrons<levels.shape[1] or not kbt>0.:
        raise ValueError('invalid spectrum size or smearing')
    lo=levels.min()-64*kbt
    hi=levels.max()+64*kbt
    for _ in range(96):
        m=(lo+hi)*.5
        if expit((m-levels)/kbt).sum()/len(levels)<electrons:
            lo=m
        else:
            hi=m
    return float((lo+hi)*.5)


def occupied(e, c, mu, kbt):
    f=expit((mu-e)/kbt)
    return (c*f)@c.conj().T,(c*(e*f))@c.conj().T,float(f@e),float(f.sum())


def eigenpairs(directory,k,n,keep,files):
    """Read exactly the active rows of the padded, transposed coefficient output."""
    if not 0<keep<=2*n:
        raise ValueError('invalid number of eigenvectors')
    states=2*n
    paths=[directory/f'nc-project-{k}-{tag}.bin' for tag in ('e','ct')]
    for path,size in zip(paths,(8*keep,16*states**2),strict=True):
        if path.stat().st_size!=size:
            raise ValueError(f'incomplete matrix {path}')
        sha=digest(path)
        if files.get(path.name,sha)!=sha:
            raise ValueError('eigenpair capture changed')
        files[path.name]=sha
    e=np.fromfile(paths[0],dtype=np.float64)
    c=np.fromfile(paths[1],dtype=np.complex128).reshape((states,states),order='F')[:keep].T
    if not (np.isfinite(e).all() and np.all(np.diff(e)>=0.) and np.isfinite(c).all()):
        raise ValueError('invalid eigenvalues or eigenvectors')
    return e,c


def compare_occupied(left,right,a,b):
    """Reconstruct the two actual solutions at their own common Fermi levels.

    The same-H,S cutoff test in check() instead uses a single CPU eigensolve.
    """
    if a['temperature']!=b['temperature'] or a['electrons']!=b['electrons']:
        raise ValueError('different occupations in the capture pair')
    kbt=a['temperature']*.00008617251324/27.2113845
    order=lambda row:row['k']
    for x,y in zip(sorted(a['kpoints'],key=order),sorted(b['kpoints'],key=order),strict=True):
        k,n=x['k'],x['n']
        if (k,n)!=(y['k'],y['n']) or y['kept']!=2*n or x['kept']>=2*n:
            raise ValueError('inconsistent captured states')
        for point in (x,y):
            if any(f'nc-project-{k}-{t}.bin' not in point['files'] for t in ('ct','e')):
                raise ValueError('missing eigenpair hashes')
        e,c=eigenpairs(left,k,n,x['kept'],x['files'])
        full,all_columns=eigenpairs(right,k,n,y['kept'],y['files'])
        d0,ed0,u0,q0=occupied(e,c,a['common_mu'],kbt)
        d1,ed1,u1,q1=occupied(full,all_columns,b['common_mu'],kbt)
        yield dict(k=k,common=len(e),eigenvalue=float(np.max(np.abs(e-full[:len(e)]))),
                   density=relative(d1,d0),energy_density=relative(ed1,ed0),
                   delta_electrons=q1-q0,delta_band=u1-u0)


def check(directory, rows, *, electrons=28, temperature=1200):
    kbt=temperature*.00008617251324/27.2113845
    trials=[r for r in rows if int(r['step'])==2]
    if (not trials or len({r['k'] for r in trials})!=len(trials) or
            len({r['mu'] for r in trials})!=1 or any(r['valid']!='1' for r in trials)):
        raise ValueError('invalid capture group')
    mu=float(trials[0]['mu'])
    if not math.isfinite(mu):
        raise ValueError('nonfinite common mu')
    batch=[]
    for t in trials:
        n,keep,k=(int(t[j]) for j in ('n','kept','k'))
        files={}
        def read(tag, size):
            path=directory/f'nc-project-{k}-{tag}.bin'
            files[path.name]=digest(path)
            a=np.fromfile(path,dtype=np.complex128)
            if a.size!=size**2:
                raise ValueError(f'incomplete matrix {path}')
            if not np.isfinite(a).all():
                raise ValueError(f'invalid matrix {path}')
            return a.reshape((size,size),order='F')
        s=read('s',n)
        if relative(s,s.conj().T)>1e-11 or la.eigvalsh(s)[0]<1e-10:
            raise ValueError('invalid overlap')
        g=la.block_diag(s,s)
        h11,h22=(hermitian(read(tag,n)) for tag in ('h11','h22'))
        h12=read('h12',n)
        original=np.block([[h11,h12],[h12.conj().T,h22]])
        projected=la.block_diag(h11,h22)
        full,cfull=la.eigh(projected,g,driver='gvd')
        e,c=eigenpairs(directory,k,n,keep,files)
        sizes=np.stack([la.norm(block,axis=0) for block in (c[:n],c[n:])])
        spin=np.argmax(sizes,axis=0)
        counts=[int(np.sum(spin==j)) for j in range(2)]
        if (counts!=[int(t['up']),int(t['down'])] or min(counts)<1 or
                np.any(sizes.min(axis=0)>1.e-11*sizes.max(axis=0))):
            raise ValueError('captured spin allocation differs from solver')
        occupation=expit(np.clip((mu-e)/kbt,-60,60))
        tails=[float(occupation[spin==j][-2:].max()) for j in range(2)]
        gap=float(full[keep]-full[keep-1]) if keep<len(full) else None
        if gap is not None and gap<=1.e-10*max(1.,abs(full[keep-1]),abs(full[keep])):
            raise ValueError('retained states split a degeneracy')
        ge=(g@c)*e
        metrics=dict(k=k,n=n,kept=keep,up=int(t['up']),down=int(t['down']),
                     gap=gap,spin_tail=tails,merged_tail=float(occupation[-2:].max()),
                     eigenvalue=float(np.max(np.abs(e-full[:keep]))),
                     orthogonal=relative(c.conj().T@g@c,np.eye(keep)),
                     residual=relative(projected@c,ge),
                     original_residual=relative(original@c,ge),files=files)
        batch.append((metrics,full,cfull,e,c))
    # Each rank sees all merged spectra, but stores its own two spin edges.
    merged=max(m['merged_tail'] for m,*_ in batch)
    for t,(m,*_) in zip(trials,batch,strict=True):
        top=max(merged,*m['spin_tail'])
        if 'top' in t and not math.isclose(top,float(t['top']),rel_tol=1.e-9,abs_tol=1.e-15):
            raise ValueError('mismatch in unweighted edge occupations')
    mu_direct=chemical([full[:len(e)] for _,full,_,e,_ in batch],electrons,kbt)
    mu_full=chemical([full for _,full,_,_,_ in batch],electrons,kbt)
    result=dict(temperature=temperature,electrons=electrons,common_mu=mu,mu_direct=mu_direct,
                mu_full=mu_full,delta_mu_full=mu_full-mu_direct,kpoints=[])
    number=band_delta=0.
    for m,full,cfull,e,c in batch:
        keep=len(e)
        density,edm,u,count=occupied(e,c,mu,kbt)
        d0,edm0,u0,_=occupied(full[:keep],cfull[:,:keep],mu_direct,kbt)
        d1,edm1,u1,_=occupied(full,cfull,mu_full,kbt)
        number+=count/len(batch)
        band_delta+=(u1-u0)/len(batch)
        m.update(density=relative(density,d0),energy_density=relative(edm,edm0),
                 delta_band=abs(u-u0),density_full=relative(d1,d0),
                 energy_density_full=relative(edm1,edm0))
        result['kpoints'].append(m)
    result.update(number=number,delta_band_full=band_delta)
    if (abs(mu-mu_direct)>1e-8 or abs(number-electrons)>1e-7 or
            any(m[key]>1e-8 for m in result['kpoints']
                for key in ('eigenvalue','orthogonal','residual','density','energy_density','delta_band'))):
        raise ValueError(f'projected eigensolve mismatch {result}')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    log=(args.directory/'full-log').read_text(errors='replace')
    data=check(args.directory,list(records(log,'<nc_projected_k> ')))
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
