#!/usr/bin/env python3
"""Compare eigenvalues and all thermal projector entries from --replay-si216.

Use exp(-beta * energy) only through the same clipped Fermi function as
the unmodified NC probe. Phases and rotations within degenerate clusters
can give large vector differences even at negligible projector error.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def maximum(x):
    return float(np.max(np.abs(x), initial=0.))


def projectors(x, f, u, g, block=512):
    """Maximum component error, both expanded before GEMM and subtracted after."""
    if x.shape != u.shape or f.shape != g.shape or x.shape[1] != len(f):
        raise ValueError('incompatible projector shapes')
    dx = x-u
    if not np.any(dx) and np.array_equal(f, g):
        return 0., 0.
    expanded = direct = 0.
    xh, uh, dh = x.conj().T, u.conj().T, dx.conj().T
    for start in range(0, len(x), block):
        i = slice(start, start+block)
        # xf x* - ug u* = ((x-u)f + u(f-g)) x* + ug (x-u)*
        ug = u[i]*g
        r = (dx[i]*f + u[i]*(f-g)) @ xh + ug @ dh
        d = (x[i]*f) @ xh - ug @ uh
        if not np.isfinite(r).all() or not np.isfinite(d).all():
            raise ValueError('non-finite density difference')
        expanded, direct = max(expanded, maximum(r)), max(direct, maximum(d))
    return expanded, direct


def compare(path, left, right):
    head = np.fromfile(path, dtype=np.float64, count=10)
    n, m = 5616, 1987
    if (head.size != 10 or not np.isfinite(head).all() or tuple(head[:3]) != (n, m, 1)
            or head[8] <= 0 or head[9] != 0):
        raise ValueError(f'{path}: expected a Si216 snapshot')
    mu, beta = head[7:9]

    def read(label):
        buf = np.memmap(f'{path}.{label}', mode='r', dtype=np.float64)
        if len(buf) != m + 2*n*n or not np.isfinite(buf).all():
            raise ValueError(f'{path}.{label}: invalid replay output')
        energy = buf[:m]
        vectors = buf[m:].view(np.complex128).reshape((n, n), order='F')
        weights = 1./(1.+np.exp(np.clip((energy-mu)*beta, -60., 60.)))
        return energy, vectors, weights

    a, x, f = read(left)
    b, u, g = read(right)
    expanded, direct = projectors(x[:, :m], f, u[:, :m], g)
    return dict(compare=f'{left}-{right}', step=int(path.stem.split('-')[-1]),
                lambda_max=maximum(a-b), active_basis_max=maximum(x[:, :m]-u[:, :m]),
                other_basis_max=maximum(x[:, m:]-u[:, m:]), occupation_max=maximum(f-g),
                weighted_projector_max=expanded, direct_max=direct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshots', type=Path, nargs='+')
    args = parser.parse_args()
    out = None
    failed = False
    for a, b in [('7a', '7b'), ('5a', '5b'), ('7a', '5a'), ('5b', '7b')]:
        for path in args.snapshots:
            row = compare(path, a, b)
            if out is None:
                out = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator='\n')
                out.writeheader()
            out.writerow(row)
            failed |= (row['lambda_max'] > 1.e-9 or row['weighted_projector_max'] > 1.e-10
                       or row['direct_max'] > 1.e-10)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
