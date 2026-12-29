#!/usr/bin/env python3
"""Generate and freeze new SCF inputs before any calculation (plan v13 pp. 8, 17)."""
import argparse
import math
from pathlib import Path
import re

import numpy as np

from benchmark_adaptive_scf import ROOT, digest
from benchmark_scf_v3 import material_hashes
from inputs_scf_v10 import FCC, SPECIES, geometry, probe
from plan_scf_v10 import freeze
from report_scf_v7 import write_csv

# Ambient structures and cell lengths in Angstrom. See launch/holdout.md.
# Each conventional cell is repeated on all three axes. These choices are
# fixed before observing any electronic structure or SCF iteration count.
BULK = {'Li': ('bcc', 3.5093, 2), 'K': ('bcc', 5.3280, 2), 'Ca': ('fcc', 5.5884, 1),
        'Sr': ('fcc', 6.0849, 2), 'Ag': ('fcc', 4.0857, 1), 'Au': ('fcc', 4.0783, 2),
        'Pd': ('fcc', 3.8902, 1), 'Pt': ('fcc', 3.9235, 2), 'Mo': ('bcc', 3.1469, 2),
        'W': ('bcc', 3.1650, 1)}
BINARY = {'LiF': ('Li', 'F', 4.0280, 'rocksalt'), 'NaCl': ('Na', 'Cl', 5.6402, 'rocksalt'),
          'InAs': ('In', 'As', 6.0584, 'zincblende'), 'GaSb': ('Ga', 'Sb', 6.0959, 'zincblende')}
# Minimal PAO radius from the bundled 2019 sets, physical valence and
# separate effective electron count. Deliberately keep the V10 Cu convention.
ELEMENTS = {'Li': (8, 3, 1), 'K': (10, 9, 1), 'Ca': (9, 10, 2), 'Sr': (10, 10, 2),
            'Ag': (7, 17, 11), 'Au': (7, 17, 11), 'Pd': (7, 16, 10), 'Pt': (7, 16, 10),
            'Mo': (7, 14, 6), 'W': (7, 12, 6), 'F': (5, 7, 7), 'Cl': (7, 7, 7),
            'In': (7, 13, 3), 'As': (7, 15, 5), 'Ga': (7, 13, 3), 'Sb': (7, 15, 5)}
CHEMISTRY = {**SPECIES, **{k: (f'{k}{r}.0', k+'_PBE19', n, z)
                           for k, (r, n, z) in ELEMENTS.items()}}


def describe(data):
    return geometry(data, species_table=CHEMISTRY)


def film(element, a, gap, face):
    height = a/math.sqrt(3) if face==111 else a/2
    width = a/math.sqrt(2)
    span = gap + 5*height
    if face==111:
        axes = [[width,0,0],[width/2,width*math.sqrt(.75),0],[0,0,span]]
        shift = [(j%3)/3 for j in range(6)]
    else:
        axes = np.diag([width,width,span])
        shift = [(j%2)/2 for j in range(6)]
    basis = [[s,s,(gap/2+j*height)/span] for j,s in enumerate(shift)]
    return axes,basis,[element]*6


def inputs():
    for gap in (10,15,25):
        system=f'Al24slabV{gap}'
        yield 'floor',system,'vacuum',4.05,'fcc111',gap,(2,2,1),film('Al',4.05,gap,111)
    yield 'floor','Al64k2T600','bulk-metal',4.05,'fcc',0,(2,2,4),(np.eye(3)*4.05,FCC,['Al']*4)
    for element,(kind,a,n) in BULK.items():
        basis = FCC if kind=='fcc' else np.array([[0,0,0],[.5,.5,.5]])
        yield ('bulk',element+'Bulk','bulk-metal',a,kind,0,(n,)*3,
               (a*np.eye(3),basis,[element]*len(basis)))
    for element,a,face in [('Cu',3.6147,100), ('Ag',4.0857,111)]:
        yield ('limit',element+'Film','vacuum',a,'fcc'+str(face),15,(2,2,1),
               film(element,a,15,face))
    for system,(a,b,length,kind) in BINARY.items():
        delta=[.5,0,0] if kind=='rocksalt' else [.25,.25,.25]
        basis=np.vstack([FCC,(FCC+delta)%1])
        yield ('limit',system+'Bulk','nonmetal' if kind=='rocksalt' else 'unknown',length,
               kind,0,(1,1,1),(length*np.eye(3),basis,[a]*4+[b]*4))


def generate(root,v10):
    out=root/'inputs'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    hashes={}
    old={digest(p) for p in (v10/'inputs').glob('*.dat')}
    prior={'Al24slabV15':'Al24slabk2T600','Al64k2T600':'Al64k2T600'}
    for group,name,scope,length,kind,gap,repeats,cell in inputs():
        data=probe(name,repeats,600,2,structure=cell,species_table=CHEMISTRY)
        if name in prior and data!=(v10/'inputs'/(prior[name]+'.dat')).read_text():
            raise ValueError('changed existing probe '+name)
        target=out/(name+'.dat')
        if target.exists() and target.read_text()!=data:
            raise ValueError('conflicting frozen input '+name)
        if not target.exists():
            target.write_text(data)
        if group!='floor' and digest(target) in old:
            raise ValueError('not a new input '+name)
        for element in set(cell[-1]):
            _,vps,valence,_=CHEMISTRY[element]
            source=ROOT/'DFT_DATA19/VPS'/(vps+'.vps')
            physical=re.search(r'^valence.electron\s+(\S+)',source.read_text(),re.M)
            if not physical or float(physical[1])!=valence:
                raise ValueError('incorrect VPS occupation '+vps)
        hashes.update(material_hashes(data))
        rows.append(dict(system=name,group=group,scope=scope,lattice_A=length,structure=kind,
                         gap_A=gap,repeats='x'.join(map(str,repeats)),sha256=digest(target),
                         **describe(data)))
    if len(set(row['sha256'] for row in rows))!=20:
        raise ValueError('duplicate v13 geometry')
    sides={row['S_FE']>=.80 for row in rows if row['group']=='bulk'}
    if sides!={True,False}:
        raise ValueError('no cross-threshold coverage')
    freeze(root/'launch'/'holdout.json',rows)
    freeze(root/'launch'/'holdout-materials.json',hashes)
    write_csv(root/'registration.csv',rows)
    for row in rows:
        print(row['system'],row['atoms'],row['electrons'],row['model_electrons'],round(row['S_FE'],4))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('v10',type=Path)
    args=parser.parse_args()
    generate(args.root,args.v10)
