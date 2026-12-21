"""Orthogonal-space diagnostics for matched one-k-per-rank grid probes."""
import math
import numpy as np


def read(directory, rank):
    def load(name):
        return np.fromfile(directory / f'{name}-{rank}.bin', dtype=np.float64)

    a, x, b = map(load, ('A', 'X', 'next'))
    if not (np.array_equal(a[:3], x[:3]) and np.array_equal(a[:3], b[:3])):
        raise ValueError('operator dimensions or temperature changed')
    n, m = map(int, a[:2])
    beta = a[2]
    e = x[3:3+m]
    vectors = x[3+m:].view(np.complex128).reshape((n,m), order='F')
    current, basis = a[3:].view(np.complex128).reshape((n,n,2), order='F').transpose(2,0,1)
    following, other = b[3:].view(np.complex128).reshape((n,n,2), order='F').transpose(2,0,1)
    if not np.array_equal(basis, other):
        raise ValueError('operator basis changed at the next step')
    mu = float((directory/'mu.txt').read_text())
    f = 1/(1+np.exp(np.clip((e-mu)*beta, -60, 60)))
    return current, following, basis, e, vectors, f, (e-mu)*beta


def hermitian(a):
    return np.tril(a,-1) + np.tril(a,-1).conj().T + np.diag(a.diagonal().real)


def compare_operators(trial, reference, ranks):
    """Compare both inputs, density matrices and the next projected operators.

    The rankwise maxima are diagnostics, not another SCF acceptance test.
    For gapped spectra include at least the two nearest states. Group the
    measured density error in the *returned* FP64 eigenspace only.
    """
    maxima = {}
    bins = np.zeros((4,4))
    for rank in range(ranks):
        a,b,s,_,x,f,_ = read(trial, rank)
        h,k,t,e,y,g,d = read(reference, rank)
        if not np.array_equal(s,t):
            raise ValueError('different orthogonalizing maps, direct projection is invalid')
        p = (x*f)@x.conj().T - (y*g)@y.conj().T
        window = np.argsort(np.abs(d))[:max(2,np.count_nonzero(np.abs(d)<=5))]
        near = y[:,window]
        base = hermitian(a-h)
        change = hermitian(b-k)
        projected = near.conj().T @ change @ near
        shift = projected.trace().real/len(window)
        split = np.linalg.eigvalsh(projected-shift*np.eye(len(window)))
        in_basis = y.conj().T @ p @ y
        gap = np.abs(d[:,None]-d[None,:])
        distance = np.maximum(np.abs(d[:,None]),np.abs(d[None,:]))
        # Edges in kBT. Distinguish diagonal terms from nearly degenerate pairs.
        which = 1 + (gap>1.).astype(int) + (gap>10.).astype(int)
        np.fill_diagonal(which,0)
        np.add.at(bins,(which,np.digitize(distance,[1.,5.,20.])),np.abs(in_basis)**2)
        values = dict(input_H_max=np.max(np.abs(base)), density_max=np.max(np.abs(p)),
                      density_fro=np.linalg.norm(p), next_H_max=np.max(np.abs(change)),
                      fermi_shift=abs(shift), splitting_span=np.ptp(split),
                      eig_residual=np.max(np.abs(hermitian(h)@y-y*e)))
        for key,value in values.items():
            if not math.isfinite(value):
                raise ValueError('nonfinite operator data')
            maxima[key] = max(maxima.get(key,0.), float(value))
    return dict(**maxima, density_power_by_gap_and_distance=bins.tolist())
