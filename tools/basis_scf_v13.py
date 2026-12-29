#!/usr/bin/env python3
"""Check a captured, refined Band solve against FP64 on its own operator.

Z is the actual orthogonalizing map used by the code. The effective pair
is H=Z^{-H} A Z^{-1}, S=Z^{-H} Z^{-1}. These are the operators after the
application's overlap regularization and transformation, not a fresh
assembly of the original matrices. No matrix I/O enters standard timings.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy import linalg as la
from scipy.special import expit

from benchmark_adaptive_scf import digest
from report_scf_v7 import write_csv


def load(path):
    data=np.fromfile(path,dtype=np.float64)
    if data.size<11 or data[0]!=13 or not np.all(np.isfinite(data)):
        raise ValueError(f'invalid capture {path}')
    n,m=map(int,data[1:3])
    if not 1<=m<=n or data[3]<=0 or (data[1],data[2])!=(n,m):
        raise ValueError('invalid dimensions or temperature')
    setup=dict(n=n,m=m,beta=float(data[3]),mu=float(data[4]),
               **{name:int(value) for name,value in
                  zip(('owner','step','k','spin','pass','warm'),data[5:11],strict=True)})
    if path.name!='refined-{owner}-{step}-{pass}.bin'.format(**setup):
        raise ValueError('capture metadata mismatch')
    offset=11
    def read(length):
        nonlocal offset
        offset+=length
        return data[offset-length:offset]
    def matrix(columns):
        return read(2*n*columns).view(np.complex128).reshape((n,columns),order='F')
    f0=read(n)
    a,z=matrix(n),matrix(n)
    ok,columns,products,corrections=map(int,read(4))
    setup.update(ok=ok,columns=columns,products=products,corrections=corrections,
                 first_particles=float(np.sum(f0)),sha256=digest(path))
    if ok!=1:
        if offset!=data.size:
            raise ValueError('unexpected data after failed solve')
        return setup,None
    e,x=read(m),matrix(m)
    if offset!=data.size:
        raise ValueError('truncated or extra vector data')
    return setup,(a,z,e,x)


def metrics(a,z,e,x,beta,mu,columns):
    n,m=x.shape
    if a.shape!=(n,n) or z.shape!=(n,n) or e.shape!=(m,) or not 0<m<=n or beta<=0:
        raise ValueError('shape or smearing mismatch')
    norm=la.norm
    if norm(a-a.conj().T)>1.e-11*max(1.,norm(a)):
        raise ValueError('expected the Hermitian operator actually used by refinement')
    exact,y=la.eigh(a,driver='evd')
    # C = Z X, H C = Z^{-H} A X and S C E = Z^{-H} X E.
    # Solve with one factorization rather than forming either inverse.
    xw=x*e
    factor=la.lu_factor(z.conj().T)
    residual=la.lu_solve(factor,a@x-xw)
    scale=la.lu_solve(factor,xw)
    gram=x.conj().T@x-np.eye(m)
    # Occupation weighting and degenerate subspaces are invariant under
    # changes in eigenvector phase. Use the solve's single chemical potential.
    f=expit((mu-e)*beta)
    fref=expit((mu-exact)*beta)
    c=z@x
    d=z@y
    rho=(c*f)@c.conj().T
    target=(d[:,:m]*fref[:m])@d[:,:m].conj().T
    full=(d*fref)@d.conj().T
    k=int(np.count_nonzero(exact<=mu))
    while 0<k<n and exact[k]-exact[k-1]<=1.e-10*max(1.,abs(exact[k]),abs(exact[k-1])):
        k+=1
    # Match the full cluster at the Fermi edge, never individual columns.
    angle=occupied_residual=occupied_eigen_max=None
    block_residual=ritz_error=None
    if 0<k<=m:
        which=np.argsort(e,kind='stable')[:k]
        angle=float(la.subspace_angles(y[:,:k],x[:,which]).max())
        denominator=norm(scale[:,which])
        if denominator>0:
            occupied_residual=float(norm(residual[:,which])/denominator)
        occupied_eigen_max=float(np.max(np.abs(e[which]-exact[:k])))
        # Remove only the choice of axes *inside* the computed occupied
        # space. A large per-column residual can then be separated from
        # leakage into the complement. This is a diagnostic, never an SCF
        # correction. QR avoids assuming the returned columns are unitary.
        q,r=la.qr(x[:,which],mode='economic')
        if np.min(np.abs(np.diag(r)))<=np.finfo(float).eps*n*norm(r):
            raise ValueError('rank-deficient occupied basis')
        aq=a@q
        h=q.conj().T@aq
        ritz_error=float(np.max(np.abs(la.eigvalsh(h)-exact[:k])))
        block=q@h
        block_scale=norm(la.lu_solve(factor,block))
        if block_scale>0:
            block_residual=float(norm(la.lu_solve(factor,aq-block))/block_scale)
    largest=int(np.argmax(norm(residual,axis=0)))
    active=min(m,columns)
    if active<1 or norm(scale)==0 or norm(target)==0:
        raise ValueError('empty corrected subspace or normalization')
    def ratio(r,b):
        return float(norm(r)/norm(b))
    return dict(residual_F=float(norm(residual)),relative_residual=ratio(residual,scale),
                corrected_relative=ratio(residual[:,:active],scale[:,:active]),
                orthogonality_F=float(norm(gram)),corrected_orthogonality_F=float(norm(gram[:active,:active])),
                occupied=k,max_angle_rad=angle,density_relative=ratio(rho-target,target),
                occupied_relative=occupied_residual,occupied_eigen_max=occupied_eigen_max,
                occupied_block_relative=block_residual,occupied_ritz_max=ritz_error,
                largest_residual_column=largest+1,largest_residual_occupation=float(f[largest]),
                weighted_relative=ratio(residual*f,scale*f) if norm(scale*f)>0 else None,
                density_vs_full_relative=ratio(rho-full,full),
                missing_occupancy=float(fref[m:].sum()),
                eigen_max=float(np.max(np.abs(np.sort(e)-exact[:m]))),
                electron_difference=float(abs(f.sum()-fref[:m].sum())))


def analyse(paths, destination):
    rows=[]
    for path in sorted(paths):
        row,matrices=load(path)
        if matrices:
            result=metrics(*matrices,row['beta'],row['mu'],row['columns'])
            if any(v is not None and not np.isfinite(v) for v in result.values()):
                raise ValueError('nonfinite solution check')
            row.update(result)
        rows.append(row)
    if not rows:
        raise ValueError('no basis captures')
    write_csv(destination,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    analyse(args.source.glob('refined-*.bin'),args.output)
