"""Two 64-site validation inputs with a 0.025 Angstrom displacement and a held-out temperature."""
from itertools import product
from pathlib import Path
import math
V = Path(__file__).resolve().parent
lines = (V.parents[1]/'inputs/adaptive/Si64k2.dat').read_text().splitlines()
start = lines.index('<Atoms.SpeciesAndCoordinates')+1
cell = lines.index('<Atoms.UnitVectors')+1
for element, basis, spin, half, distance in [('Cu','Cu6.0S-s2p2d1 Cu_PBE19S', 5.5,1.805,3.61/math.sqrt(2)),
                                             ('C','C6.0-s2p2d1 C_PBE19', 2,1.7835,3.567*math.sqrt(3)/4)]:
    data = list(lines)
    data[data.index('Si Si7.0-s2p2d1 Si_PBE19')] = element+' '+basis
    data[data.index('scf.ElectronicTemperature 600')] = 'scf.ElectronicTemperature 450'
    if element=='C':
        data[data.index('scf.energycutoff 110')] = 'scf.energycutoff 120'
        positions = [[float(v)/2.715*half for v in row.split()[2:5]] for row in data[start:start+64]]
        positions[0][0] = 0.
        direct = [[4*half*int(i==j) for j in range(3)] for i in range(3)]
    else:
        positions = [[half*(i+j),half*(i+k),half*(j+k)] for i,j,k in product(range(4),repeat=3)]
        direct = [[4*half*int(i!=j) for j in range(3)] for i in range(3)]
    assert len(positions)==64
    shifts = [[sum(i*j for i,j in zip(n,axis)) for axis in zip(*direct)] for n in product((-1,0,1),repeat=3)]
    for i,p in enumerate(positions):
        minimum = min(math.dist(p,[x+y for x,y in zip(q,v)]) for j,q in enumerate(positions) if i!=j for v in shifts)
        assert abs(minimum-distance)<1e-10, minimum
    positions[0][0] += .025
    for i,xyz in enumerate(positions):
        data[start+i]=f'{i+1} {element} '+ ' '.join(f'{v:.12f}' for v in xyz)+f' {spin} {spin}'
    data[cell:cell+3] = [' '.join(f'{v:.12f}' for v in abc) for abc in direct]
    path = V/'inputs'/f'{element}64k2T450.dat'
    content = '\n'.join(data)+'\n'
    if path.exists():
        if path.read_text()!=content:
            raise ValueError(f'held-out coordinates or settings changed in {path.name}')
    else:
        with path.open('x') as out:
            out.write(content)
    print(path.name, 'sites',len(positions),'unperturbed nearest distance (Angstrom)',distance)
