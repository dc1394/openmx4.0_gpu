#!/usr/bin/env python3
"""Create the prospective SCF probes and compute S_FE without running OpenMX."""
import argparse
from itertools import product
import math
from pathlib import Path
import re

import numpy as np

from benchmark_adaptive_scf import digest
from benchmark_scf_v3 import material_hashes
from report_scf_v7 import write_csv

BOHR = 0.529177249  # Angstrom, same conversion as source/openmx_common.h
# Element, orbital basis, VPS and actual vs effective valence.
SPECIES = {
    'Al': ('Al7.0', 'Al_PBE19', 3, 3), 'Cu': ('Cu6.0S', 'Cu_PBE19S', 11, 11),
    'Mg': ('Mg7.0', 'Mg_PBE19', 8, 2), 'Na': ('Na9.0', 'Na_PBE19', 9, 1),
    'Ge': ('Ge7.0', 'Ge_PBE19', 4, 4), 'O': ('O6.0', 'O_PBE19', 6, 6),
    'Si': ('Si7.0', 'Si_PBE19', 4, 4)}
FCC = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
PRIMITIVE = np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])


def cell(crystal):
    cubic = np.eye(3)
    if crystal in ('Al', 'Cu'):
        return cubic*(4.05 if crystal == 'Al' else 3.61), FCC, [crystal]*4
    if crystal == 'CuP':
        return PRIMITIVE*3.61, [[0, 0, 0]], ['Cu']
    if crystal == 'Ge':
        return cubic*5.658, np.vstack((FCC, FCC+.25)), ['Ge']*8
    if crystal == 'MgO':
        return cubic*4.212, np.vstack((FCC, (FCC+[.5, 0, 0]) % 1)), ['Mg']*4+['O']*4
    if crystal == 'Na':
        return cubic*4.23, [[0, 0, 0], [.5, .5, .5]], ['Na']*2
    if crystal == 'Mg':
        return ([[3.21, 0, 0], [-1.605, 3.21*math.sqrt(.75), 0], [0, 0, 5.21]],
                [[0, 0, 0], [2/3, 1/3, .5]], ['Mg']*2)
    if crystal == 'slab':
        d, a = 4.05/math.sqrt(3), 4.05/math.sqrt(2)
        length = 5*d+15
        planes = [[(i%3)/3, (i%3)/3, (7.5+d*i)/length] for i in range(6)]
        return [[a, 0, 0], [a/2, a*math.sqrt(.75), 0], [0, 0, length]], planes, ['Al']*6
    raise ValueError(crystal)


def probe(crystal, repeats, temperature, k, defect=None, *, structure=None, species_table=SPECIES):
    primitive, basis, types = cell(crystal) if structure is None else structure
    lattice = np.diag(repeats) @ primitive
    atoms = [(species, (offset+np.array(shift)) @ primitive)
             for offset in product(*map(range, repeats)) for shift, species in zip(basis, types)]
    if defect == 'vacancy':
        atoms.pop()
    atoms[0][1][:] += [.175, .06, .04] if defect == 'shift' else [.025, 0, 0]
    kinds = list(dict.fromkeys(types))
    text = ['System.Name probe', 'level.of.stdout 2', 'level.of.fileout 2',
            f'Species.Number {len(kinds)}', '<Definition.of.Atomic.Species']
    for name in kinds:
        pao, vps, _, _ = species_table[name]
        text.append(f'{name} {pao}-s2p2d1 {vps}')
    text += ['Definition.of.Atomic.Species>', f'Atoms.Number {len(atoms)}',
             'Atoms.SpeciesAndCoordinates.Unit Ang', '<Atoms.SpeciesAndCoordinates']
    for i, (name, xyz) in enumerate(atoms, 1):
        n = species_table[name][2]/2
        text.append(f'{i} {name} '+ ' '.join(f'{x:.12f}' for x in xyz)+f' {n} {n}')
    text += ['Atoms.SpeciesAndCoordinates>', 'Atoms.UnitVectors.Unit Ang', '<Atoms.UnitVectors']
    text += [" ".join(f"{x:.12f}" if x else "0" for x in xyz) for xyz in lattice]
    text += ['Atoms.UnitVectors>', 'scf.XcType GGA-PBE', 'scf.SpinPolarization off',
             f'scf.ElectronicTemperature {temperature}', 'scf.energycutoff 110', 'scf.maxIter 90',
             'scf.EigenvalueSolver Band', f'scf.Kgrid {k} {k} {k}', 'scf.Mixing.Type rmm-diisk',
             'scf.Init.Mixing.Weight 0.10', 'scf.Min.Mixing.Weight 0.001', 'scf.Max.Mixing.Weight 0.4',
             'scf.Mixing.History 7', 'scf.Mixing.StartPulay 5', 'scf.Mixing.EveryPulay 1',
             'scf.criterion 1.0e-10', 'scf.stress.tensor on', 'MD.Type Nomd', 'MD.maxIter 1']
    return '\n'.join(text)+'\n'


def registrations():
    for name, material, repeats, temp, defect in [
        ('Cu108', 'Cu', (3,3,3), 450, None), ('Cu32', 'Cu', (2,2,2), 450, None),
        ('Al64', 'Al', (2,2,4), 600, None), ('Al16', 'Al', (2,2,1), 600, None),
        ('Mg96', 'Mg', (4,4,3), 600, None), ('Na54', 'Na', (3,3,3), 300, None),
        ('Cu27', 'CuP', (3,3,3), 450, None), ('Al108', 'Al', (3,3,3), 450, None),
        ('Al107', 'Al', (3,3,3), 900, 'vacancy'), ('Al108shift', 'Al', (3,3,3), 900, 'shift'),
        ('Ge64', 'Ge', (2,2,2), 600, None), ('MgO64', 'MgO', (2,2,2), 600, None),
        ('Al24slab', 'slab', (2,2,1), 600, None)]:
        group = ('slab' if material=='slab' else 'control' if material in ('Ge', 'MgO') else
                 'variant' if repeats==(3,3,3) and material=='Al' else 'metal')
        yield group, f'{name}k2T{temp}', probe(material, repeats, temp, 2, defect)
    for name, temp, k in product(('Al', 'Cu'), (300, 450, 600, 900), (2, 3)):
        yield 'panel', f'{name}32k{k}T{temp}', probe(name, (2,2,2), temp, k)


def reciprocal_axes(data):
    if not re.search(r'^Atoms.UnitVectors.Unit\s+Ang\b', data, re.I | re.M):
        raise ValueError('expected a cell in Angstrom')
    axes = data.split('<Atoms.UnitVectors\n')[1].split('Atoms.UnitVectors>')[0].split()
    lattice = np.array(axes, float).reshape((3, 3))/BOHR
    return abs(np.linalg.det(lattice)), 2*math.pi*np.linalg.inv(lattice).T


def kerker_factor(data):
    """As printed by Input_std.c, using the three axis lengths even for skew cells."""
    _, axes = reciprocal_axes(data)
    lengths = np.linalg.norm(axes, axis=1)
    delta = np.mean(np.abs(lengths-np.roll(lengths, 1)))
    return round(float((1+2*delta/np.mean(lengths))/(2*min(lengths))), 12)


def geometry(data, *, species_table=SPECIES):
    volume, reciprocal = reciprocal_axes(data)
    atoms = [line.split() for line in data.split('<Atoms.SpeciesAndCoordinates\n')[1].split(
        'Atoms.SpeciesAndCoordinates>')[0].splitlines() if line.strip()]
    n = sum(species_table[row[1]][2] for row in atoms)
    mobile = sum(species_table[row[1]][3] for row in atoms)
    if len(atoms) != int(re.search(r'Atoms.Number\s+(\d+)', data)[1]) or any(
            float(row[5])+float(row[6]) != species_table[row[1]][2] for row in atoms):
        raise ValueError('incorrect atom count or spin population')
    # ||i B|| >= sigma_min(B) ||i||. Enumerate every integer vector that
    # can improve the shortest axis, including combinations in skew cells.
    radius = math.ceil(min(np.linalg.norm(reciprocal, axis=1)) /
                       min(np.linalg.svd(reciprocal, compute_uv=False)))
    g = min(np.linalg.norm(i @ reciprocal) for i in product(range(-radius,radius+1), repeat=3) if any(i))
    fe = 4/math.pi * (3*math.pi**2*mobile/volume)**(1/3)
    return dict(atoms=len(atoms), electrons=n, model_electrons=mobile, volume=volume,
                min_g2=g*g, free_k2=fe, S_FE=fe/(g*g+fe))


def generate(root):
    root.mkdir(exist_ok=True, parents=True)
    rows = []
    for group, name, data in registrations():
        path = root/(name+'.dat')
        if path.exists() and path.read_text() != data:
            raise ValueError(f'conflicting probe {path}')
        path.write_text(data)
        material_hashes(data)
        rows.append(dict(group=group, system=name, sha256=digest(path), **geometry(data)))
    write_csv(root.parent/'registration.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    generate(parser.parse_args().root)
