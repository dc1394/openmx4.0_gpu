#!/usr/bin/env python3
"""Check the real NC column selector against a direct 2n generalized solve.

The energy in this noninteracting model is the occupied eigenvalue sum.
These are not OpenMX total energies or Fe64 results. Only the +z case is a
candidate for production. The rotated case checks the basis convention.
"""
import argparse
import ctypes as c
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import scipy
from scipy import linalg as la
from scipy.special import expit

from benchmark_adaptive_scf import ROOT, digest


class Column(c.Structure):
    _fields_ = [('value',c.c_double), ('spin',c.c_int), ('column',c.c_int)]


def load_selector(work, compiler):
    module=ROOT/'modules/scf'
    src=module/'src/nc_prediction.cpp'
    header=module/'include/openmx/scf/nc_prediction.h'
    lib=work/'selector.so'
    subprocess.run([compiler,'-std=c++20','-shared','-fPIC','-O2','-I'+str(module/'include'),
                    str(src),'-o',str(lib)],check=True)
    dll=c.CDLL(str(lib))
    selector=dll.openmx_scf_nc_merge
    vec=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
    selector.restype=c.c_int
    selector.argtypes=[c.c_int,c.c_int,c.c_int,vec,vec,c.c_double,c.POINTER(Column)]
    return selector,{f.name:digest(f) for f in (header,src)}


def adj(a):
    return a.conj().T


def norm(a):
    return float(la.norm(a,'fro'))


def observe(e, v, electrons, kbt=.025):
    if not (0<electrons<len(e)):
        raise ValueError('insufficient states for Fermi energy')
    lo,hi=e[0]-64*kbt,e[-1]+64*kbt
    for _ in range(96):
        mid=(lo+hi)*.5
        if expit((mid-e)/kbt).sum()<electrons:
            lo=mid
        else:
            hi=mid
    mu=(lo+hi)*.5
    occ=expit((mu-e)/kbt)
    density=(v*occ)@adj(v)
    energy_density=(v*(occ*e))@adj(v)
    return dict(mu=float(mu),particles=float(occ.sum()),band=float(occ@e),tail=occ[-2:].tolist(),
                density=density,edm=energy_density)


def model(selector,n,requested,ne,rotate,seed):
    rng=np.random.default_rng(seed)
    def normal():
        return (rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))/np.sqrt(2*n)
    def make(e):
        u=la.qr(normal())[0]
        return (u*e)@adj(u)
    # Represent H and S in a common nonorthogonal basis with bounded condition.
    t=np.eye(n)+.08*normal()
    s=adj(t)@t
    if n==832:
        u=.0024*np.arange(n)-1.25
        d=u+123.25*.0024
    else:
        pairs=.07*(np.arange(2*n)-n)
        if rotate:
            pairs[35]=pairs[34]
        u,d=pairs[::2],pairs[1::2]
    hu=adj(t)@make(u)@t
    hd=adj(t)@make(d)@t
    cross=adj(t)@(.081*normal())@t
    theta,phi=(.73,.51) if rotate else (0.,0.)
    a=np.cos(theta/2)
    b=np.sin(theta/2)*np.exp(1j*phi)
    spin=np.array([[a,-np.conj(b)],[b,a]])
    lab=np.kron(spin,np.eye(n))
    h=np.block([[hu,cross],[adj(cross),hd]])
    if rotate:
        h=lab@h@adj(lab)
    g=la.block_diag(s,s)
    in_axis=adj(lab)@h@lab if rotate else h
    h1,h2=in_axis[:n,:n],in_axis[n:,n:]
    projected=la.block_diag(h1,h2)
    if rotate:
        projected=lab@projected@adj(lab)
    # Independently solve the projected 2n problem and both n problems.
    exact,full=la.eigh(projected,g,driver='gvd')
    e1,x1=la.eigh(h1,s,driver='gvd')
    e2,x2=la.eigh(h2,s,driver='gvd')
    storage=(Column*(2*n))()
    keep=selector(n,requested,2*n,e1,e2,1e-11,storage)
    if keep!=requested+int(rotate):
        raise ValueError('degeneracy handling differs from expected fixture')
    if rotate and selector(n,requested,requested,e1,e2,1e-11,storage):
        raise ValueError('split degeneracy accepted')
    e=np.array([col.value for col in storage[:keep]])
    x=np.zeros((2*n,keep),complex)
    spin_counts=[0,0]
    for j,col in enumerate(storage[:keep]):
        k=col.spin
        if col.column!=spin_counts[k]:
            raise ValueError('nonmonotone spin indices')
        x[k*n:(k+1)*n,j]=(x1,x2)[k][:,col.column]
        spin_counts[k]+=1
    if rotate:
        x=lab@x
    if n==832 and spin_counts!=[599,476]:
        raise ValueError('unequal state allocation failed')
    split=observe(e,x,ne)
    direct=observe(exact[:keep],full[:,:keep],ne)
    expanded=observe(exact,full,ne)
    def rel(k,other):
        return norm(split[k]-other[k])/norm(other[k])
    gx=g@x
    rhs=gx*e
    tail=[expit((split['mu']-block[used-2:used])/.025).tolist()
          for block,used in zip((e1,e2),spin_counts,strict=True)]
    errors=dict(eigenvalue=float(np.max(np.abs(e-exact[:keep]))),
                density=rel('density',direct),energy_density=rel('edm',direct),
                orthogonality=norm(adj(x)@gx-np.eye(keep))/np.sqrt(keep),
                electron_count=abs(float(np.trace(g@split['density']).real)-ne),
                projected_residual=norm(projected@x-rhs)/norm(rhs))
    if not all(np.isfinite(y) and y<1.e-10 for y in errors.values()):
        raise ValueError(errors)
    unprojected=norm(h@x-rhs)/norm(rhs)
    if not unprojected>.01:
        raise ValueError('coupling control is ineffective')
    return dict(n=n,requested=requested,kept=keep,particles=ne,theta=theta,phi=phi,seed=seed,
                split=spin_counts,errors=errors,original_residual=unprojected,mu=split['mu'],
                tail=split['tail'],spin_tail=tail,max_tail=max(map(max,tail+[split['tail']])),
                full_change=dict(mu=expanded['mu']-split['mu'],density=rel('density',expanded),
                                 band=expanded['band']-split['band'],edm=rel('edm',expanded)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--cxx',default='g++')
    args=p.parse_args()
    data=dict(kBT=.025,weight=1,numpy=np.__version__,scipy=scipy.__version__,models=[])
    with tempfile.TemporaryDirectory() as d:
        selector,data['sources']=load_selector(Path(d),args.cxx)
        for i,case in enumerate([(24,48,28,False),(24,35,28,True),(832,1075,896,False)]):
            row=model(selector,*case,1305300+i)
            data['models'].append(row)
            print(row['n'],row['kept'],row['split'],row['errors'],row['original_residual'],flush=True)
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
