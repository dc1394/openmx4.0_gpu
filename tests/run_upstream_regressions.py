#!/usr/bin/env python3
"""Two-rank regressions for upstream issues 4–9 and 12–15. Use isolated working directories."""

import argparse
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import tempfile

from run_scf_output_regression import ROOT, input_text, stop_job


HYDROGEN = """System.Name pair
System.CurrentDirectory ./
level.of.stdout 1
Species.Number 1
<Definition.of.Atomic.Species
 H H6.0-s2p1 H_PBE19
Definition.of.Atomic.Species>
Atoms.Number 2
<Atoms.SpeciesAndCoordinates
 1 H 2.10 2.5 2.5 0.5 0.5
 2 H 2.84 2.5 2.5 0.5 0.5
Atoms.SpeciesAndCoordinates>
<Atoms.UnitVectors
 5 0 0
 0 5 0
 0 0 5
Atoms.UnitVectors>
scf.XcType GGA-PBE
scf.energycutoff 90
scf.criterion 1e-9
scf.maxIter 65
scf.EigenvalueSolver Band
scf.Kgrid 3 3 3
scf.Mixing.Type rmm-diisk
MD.Type Nomd
"""

GROUPS = """<CWF.MO.Grouped.Atoms
 1 1
 2 1
CWF.MO.Grouped.Atoms>
"""
SELECTION = """<CWF.MO.Selection
 1 1
CWF.MO.Selection>
"""
CUBES = """<CWF.fileout.cube
 1
CWF.fileout.cube>
"""
CWF = """CWF.Calc on
CWF.Guiding.Orbitals MO
CWF.Dis.vs.H off
CWF.fileout.flag on
CWF.fileout.Num 1
CWF.Plot.SuperCells 0 0 0
""" + GROUPS + SELECTION + CUBES


def check_inputs(run):
    for name, text, diagnostic in [
        ('no-groups', CWF.replace(GROUPS, ''), 'CWF.MO.Grouped.Atoms'),
        ('bad-label', CWF.replace(' 2 1\n', ' 2 1x\n'), 'CWF.MO.Grouped.Atoms'),
        ('no-selection', CWF.replace(SELECTION, ''), 'CWF.MO.Selection'),
        ('large-selection', CWF.replace(SELECTION, SELECTION.replace(' 1 1', ' 1 11')), 'dimension 10'),
        ('no-list', CWF.replace(CUBES, ''), 'CWF.fileout.cube'),
        ('overflow-index', CWF.replace(CUBES, CUBES.replace(' 1\n', ' 4294967297\n')), 'CWF.fileout.cube'),
        ('bad-range', CWF.replace(' 0 0 0', ' -1 0 0'), 'CWF.Plot.SuperCells'),
        ('order-n', '<orderN.FNAN+SNAN\n1 1 1\n2 1 1\norderN.FNAN+SNAN>\n', 'orderN.FNAN+SNAN'),
        ('empty', 'empty.states.flag on\n', 'empty.states.orbitals'),
        ('empty-index', 'empty.states.flag on\n<empty.states.orbitals\n4294967297 H s1\nempty.states.orbitals>\n',
         'empty.states.orbitals'),
        ('empty-spin', 'empty.occupation.flag on\nempty.occupation.num 1\n'
         '<empty.occupation.orbitals\n4294967296 1\nempty.occupation.orbitals>\n', 'empty.occupation.orbitals'),
        ('cohp-pairs', 'Dos.fileout on\nCOHP.calc.flag on\n', 'COHP.pairs'),
        ('lnao-index', 'LNAO.calc.flag on\n<LNAO.Atoms\n1 3\nLNAO.Atoms>\n', 'LNAO.Atoms'),
        ('lnbo-row', 'LNBO.calc.flag on\n<LNBO.Atoms\n1 1 2 0 0\nLNBO.Atoms>\n', 'LNBO.Atoms'),
        ('nbo-centers', 'NBO.switch on2\n', 'NBO.CenterAtoms'),
        ('fermi-kbt', CWF + 'CWF.window.function Fermi\nCWF.disentangling.smearing.kBT 0.1 0\n', 'smearing kBT'),
        ('unit-cell', 'Band.Nkpath 1\n<Band.kpath.UnitCell\n1 0 0\n0 1 0\n1 1 0\nBand.kpath.UnitCell>\n',
         'Band.kpath.UnitCell'),
    ]:
        run(name, HYDROGEN + text, diagnostic)
    for name, old, new, diagnostic in [
        ('bad-dir', 'Directory ./', 'Directory ./absent/', 'Cannot use System.CurrentDirectory'),
        ('legacy-dir', 'CurrentDirectory ./', 'CurrrentDirectory ./absent/', 'Cannot use System.CurrentDirectory'),
        ('cutoff', 'cutoff 90', 'cutoff -10', 'scf.energycutoff'),
        ('no-shells', 'H6.0-s2p1', 'H6.0-', 'Definition of Atomic Species'),
        ('bad-atoms', ' 2.5 2.5 0.5 0.5', ' 2.5 2.5 0.5', 'Atoms.SpeciesAndCoordinates'),
        ('zero-volume', ' 0 0 5', ' 5 5 0', 'singular or non-finite'),
    ]:
        run(name, HYDROGEN.replace(old, new), diagnostic)
    # A well-formed calculation exercises the same group and one-based cube indices.
    run('valid-cwf', HYDROGEN + CWF)
    run('cell-write', HYDROGEN, 'pair.UCell', lambda folder: (folder / 'pair.UCell').mkdir())


def energy(log):
    value = float(re.search(r'(?m)^\s*Utot\s*=\s*(\S+)', log)[1])
    assert math.isfinite(value), value
    return value


def check_restart(run):
    seed, log = run('fresh', HYDROGEN)
    reference = energy(log)
    marker = 'pair.crst_check'
    checkpoint = seed / 'pair_rst'
    assert len((checkpoint / marker).read_text().split()) == 5
    found = '<Restart>  Found restart files'
    post = HYDROGEN + 'scf.restart pp\n'
    required = 'require complete, compatible restart files'
    run('no-post', post, required)
    run('skip-post', post.replace('s2p1', 's2>1p1>1') + 'orbitalOpt.Method atoms\n', 'requires orbitalOpt.Method off')
    c2n = HYDROGEN + 'scf.restart c2n\nscf.SpinPolarization nc\n'
    run('no-collinear', c2n, 'Could not validate or repartition restart')
    # The original collinear seed is read once. The second MD step has no
    # newly written spinor files and must not try to consume the seed again.
    motion = input_text(c2n, {'MD.Type': 'NVE', 'MD.maxIter': 2, 'MD.TimeStep': 0.1})
    _, log = run('seed-once', motion, setup=lambda folder: shutil.copytree(checkpoint, folder / 'pair_rst'))
    assert log.count(found) == 1 and re.search(r'MD=\s*2\b', log), log[-1500:]

    def damage(folder, case):
        rst = folder / 'pair_rst'
        shutil.copytree(checkpoint, rst)
        if case == 'truncated':
            (rst / 'pair.rst2').write_bytes(b'bad')
        elif case == 'failed-write':
            path = rst / 'pair.adrst1'
            path.unlink()
            path.mkdir()
        elif case in ('bad-density', 'bad-hamiltonian'):
            density = case == 'bad-density'
            path = rst / ('pair.crst0_1_0' if density else 'pair.rst2')
            with path.open('r+b') as f:
                # Last complete FP64 entry. Header and file length still match.
                f.seek(-8, os.SEEK_END)
                f.write(struct.pack('=d', math.nan))

    run('damaged-collinear', c2n, required, lambda folder: damage(folder, 'bad-density'))
    for case in ('intact', 'truncated', 'bad-density', 'bad-hamiltonian', 'failed-write'):
        source = post if case in ('intact', 'truncated') else HYDROGEN + 'scf.restart on\n'
        error = {'truncated': required, 'failed-write': 'Failed to save restart file'}.get(case)
        folder, log = run(case, source, error, lambda folder: damage(folder, case))
        if case == 'failed-write':
            assert not (folder / 'pair_rst' / marker).exists()
        elif case != 'truncated':
            assert (found in log) == (case == 'intact'), case
            if case != 'intact':
                assert '<Restart>  Could not find restart files' in log, case
            assert abs(energy(log) - reference) < 1e-7, case


def check_transport(run):
    # Exercise real lead files and the second input pass in the transmission
    # postprocessor. Short SCFs suffice for these control-flow checks.
    examples = ROOT / 'work' / 'negf_example'
    common = {'scf.maxIter': 3, 'scf.energycutoff': 90}
    lead = (examples / 'Lead-Chain.dat').read_text().replace('C5.0-s2p2d1', 'C5.0-s2p1')
    lead_dir, _ = run('lead', input_text(lead, {**common, 'scf.Kgrid': '24 1 1'}))
    source = (examples / 'NEGF-Chain.dat').read_text().replace('C5.0-s2p2d1', 'C5.0-s2p1')
    source = input_text(source, {**common, 'NEGF.Num.Poles': 24, 'NEGF.SCF.Iter.Band': 1,
                                'NEGF.bias.voltage': 0, 'NEGF.tran.Channel': 'off',
                                'NEGF.tran.energydiv': 8, 'NEGF.tran.energyrange': '-2 0 0.001',
                                'scf.Mixing.History': 4, 'scf.Mixing.StartPulay': 2})

    def leads(folder):
        shutil.copyfile(lead_dir / 'lead-chain.hks', folder / 'lead-chain.hks')

    missing = re.sub(r'(?ims)^<Atoms[.]SpeciesAndCoordinates[ \t]*\n.*?^Atoms[.]SpeciesAndCoordinates>.*?\n',
                     '', source, count=1)
    run('no-center', missing, 'Atoms.SpeciesAndCoordinates', leads)
    channels = input_text(source, {'NEGF.tran.Channel': 'on', 'NEGF.tran.on': 'off',
                                   'NEGF.current.cutoff': 0, 'NEGF.Channel.Num': 1})
    for name, block, row in [('short-k', 'kpoint', '0.1'), ('suffix', 'energy', '0.0xyz')]:
        invalid = re.sub(rf'(?im)(^<NEGF[.]Channel[.]{block}\s*\n)[^\n]*', rf'\g<1>{row}', channels, count=1)
        assert invalid != channels
        run(name, invalid, 'NEGF.Channel.', leads)
    folder, log = run('channel-only', channels, setup=leads)
    assert 'Parameters for the calculation of the current' not in log
    assert not (folder / 'negf-chain.tran0_0').exists()
    assert any(folder.glob('*.traneval*'))
    for name, settings, error in [
        ('bad-div', {'NEGF.tran.energydiv': 1}, 'NEGF.tran.energydiv'),
        ('bad-broadening', {'NEGF.tran.energyrange': '-2 2 0'}, 'positive imaginary part'),
        ('bad-step', {'NEGF.current.energy.step': 0}, 'NEGF.current.energy.step'),
        ('bad-cutoff', {'NEGF.current.cutoff': 0}, 'NEGF.current.cutoff'),
        ('bad-neq', {'NEGF.bias.neq.cutoff': 0}, 'NEGF.bias.neq.cutoff'),
        ('no-convergence', {'NEGF.Surfgreen.iterationmax': 2}, 'surface Green function failed'),
        ('disabled', {'NEGF.tran.on': 'off'}, None),
        ('endpoint', {}, None),
    ]:
        folder, log = run(name, input_text(source, settings), error, leads)
        spectrum = folder / 'negf-chain.tran0_0'
        conductance = folder / 'negf-chain.conductance'
        if name == 'endpoint':
            seed_col = folder
            assert spectrum.stat().st_size > 0
            row = conductance.read_text().strip().splitlines()[-1].split()
            assert len(row) == 6 and all(math.isfinite(float(x)) for x in row), row
        elif name == 'disabled':
            assert not conductance.exists() and not spectrum.exists()
        elif name.startswith('bad-'):
            assert 'Your input file was normally read.' not in log

    # Reuse the actual endpoint archive. Bias interpolation of identical
    # files must reduce to the single-file spectrum, including the leads.
    def archive_checks(prefix, text, seed, setup):
        archive = (seed / 'negf-chain.tranb').read_bytes()
        baseline = seed / 'negf-chain.tran0_0'
        settings = {'System.CurrentDirectory': 'results', 'NEGF.tran.SCF.skip': 'on',
                    'NEGF.tran.interpolate': 'on',
                    'NEGF.tran.interpolate.file1': 'first.tranb',
                    'NEGF.tran.interpolate.file2': 'second.tranb',
                    'NEGF.tran.interpolate.coes': '0.5 0.5'}

        def write(folder, case):
            results = folder / 'results'
            results.mkdir()
            setup(results)
            second = bytearray(archive)
            if case == 'layout':
                struct.pack_into('=i', second, 4, 1)
            if case == 'nan':
                struct.pack_into('=d', second, len(second)-8, math.nan)
            if case in ('short-first', 'short-second'):
                del second[-8:]
            (results / 'first.tranb').write_bytes(archive)
            (results / 'second.tranb').write_bytes(second)

        def rows(path):
            return [[float(token) for token in row.split()] for row in path.read_text().splitlines()
                    if row.strip() and not row.lstrip().startswith('#')]

        for case in ('same', 'short-first', 'short-second', 'layout', 'nan'):
            opts = settings
            if case == 'short-first':
                opts = {**settings, 'NEGF.tran.interpolate': 'off', 'NEGF.tranb.file': 'second'}
            error = None if case == 'same' else 'Invalid NEGF transport file'
            dest, _ = run(prefix + case, input_text(text, opts), error, lambda p: write(p, case))
            spectrum = dest / 'results' / baseline.name
            if error:
                assert not spectrum.exists()
                continue
            actual, expected = rows(spectrum), rows(baseline)
            assert len(actual) == len(expected) == 8
            for a, b in zip(actual, expected):
                assert len(a) == len(b) and len(a) >= 7
                assert all(math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-6) for x, y in zip(a, b)), (a, b)

    archive_checks('col-', source, seed_col, leads)

    def nc_input(text):
        text = re.sub(r'(?m)^([ \t]*\d+[ \t]+C[ \t]+[^\n]*)$', r'\1 0 0 0 0 0 off', text)
        return input_text(text, {'scf.SpinPolarization': 'nc', 'scf.XcType': 'LSDA-CA'})

    lead_nc, _ = run('lead-nc', nc_input(input_text(lead, {**common, 'scf.Kgrid': '24 1 1'})))

    def leads_nc(folder):
        shutil.copyfile(lead_nc / 'lead-chain.hks', folder / 'lead-chain.hks')

    seed_nc, _ = run('endpoint-nc', nc_input(source), setup=leads_nc)
    archive_checks('nc-', nc_input(source), seed_nc, leads_nc)


def check_physics(run):
    """Use changes under spin reversal, translation and strain, without updating reference files."""
    def evaluate(name, text):
        folder, log = run(name, text)
        assert 'The SCF was achieved' in log, name
        return folder, log

    def compare(label, difference, limit):
        print(f'{label} = {difference:.9g} (limit {limit:.3g})')
        assert math.isfinite(difference) and abs(difference) < limit, label

    # A collinear one-electron system exercises the negative polarization
    # bound in both PW92 and PBE. Keep the grid and the atom fixed.
    hydrogen = HYDROGEN.replace('Atoms.Number 2', 'Atoms.Number 1').replace(' 2 H 2.84 2.5 2.5 0.5 0.5\n', '')
    for xc in ('LSDA-PW', 'GGA-PBE'):
        values = []
        for label, spin in [('up', '1 0'), ('down', '0 1')]:
            text = hydrogen.replace('2.10 2.5 2.5 0.5 0.5', '2.5 2.5 2.5 ' + spin)
            _, log = evaluate(f'{xc}-{label}', input_text(text, {
                'scf.XcType': xc, 'scf.SpinPolarization': 'on', 'scf.EigenvalueSolver': 'Cluster',
                'scf.Kgrid': '1 1 1', 'scf.energycutoff': 150, 'scf.criterion': '1e-10',
            }))
            values.append(energy(log))
        compare(xc + ' spin reversal (Ha)', values[0] - values[1], 1e-7)

    # With a bond exactly parallel to z, missing transverse derivatives
    # caused a jump near 6e-3 Ha/bohr for an infinitesimal displacement.
    water = (ROOT / 'work/input_example/H2O.dat').read_text()
    water = water.replace('H6.0-s1p1', 'H6.0-s2p1').replace('O6.0-s1p1', 'O6.0-s2p2d1')
    water = re.sub(r'(?s)<Atoms.SpeciesAndCoordinates\s.*?Atoms.SpeciesAndCoordinates>',
                   '<Atoms.SpeciesAndCoordinates\n1 O 4 4 4 3 3\n2 H 4 4 4.96 0.5 0.5\n'
                   '3 H 4.9294 4 3.7596 0.5 0.5\nAtoms.SpeciesAndCoordinates>', water)
    water += '\n<Atoms.UnitVectors\n8 0 0\n0 8 0\n0 0 8\nAtoms.UnitVectors>\n'
    forces = []
    for label, x in [('axial', '4'), ('displaced', '4.000001')]:
        folder, _ = evaluate(label, input_text(water.replace('2 H 4 ', '2 H ' + x + ' '), {
            'MD.Type': 'Nomd', 'scf.criterion': '1e-14', 'scf.ElectronicTemperature': 300,
            'scf.Mixing.Type': 'rmm-diis', 'scf.maxIter': 200, 'scf.Init.Mixing.Weight': 0.3,
            'scf.Max.Mixing.Weight': 0.7,
        }))
        output = (folder / 'H2O.out').read_text()
        rows = output.rsplit('<coordinates.forces', 1)[1].strip().splitlines()[1:4]
        forces.append([float(token) for row in rows for token in row.split()[5:8]])
    assert len(forces[0]) == len(forces[1]) == 9
    compare('axial max force change (Ha/bohr)', max(abs(a-b) for a,b in zip(*forces)), 1e-5)

    diamond = (ROOT / 'work/input_example/Ndia2.dat').read_text()
    # Strain the real-space grid origin along with the atoms and lattice.
    # The 12^3 grid resolves the old ~7.8e-4 Ha double count in sigma_zz,
    # but cannot resolve arbitrary force corrections at this cutoff.
    h = 5e-4
    energies = []
    for name, factor in [('minus', 1-h), ('center', 1), ('plus', 1+h)]:
        def scale(match):
            return match[1] + f'{float(match[2])*factor:.15g}'

        text = re.sub(r'(?m)^([ \t]*[12]\s+C\s+\S+\s+\S+\s+)(\S+)', scale, diamond)
        text = re.sub(r'(?m)^([ \t]*[0-9.]+[ \t]+[0-9.]+[ \t]+)([0-9.]+)[ \t]*$', scale, text)
        _, log = evaluate('strain-' + name, input_text(text, {
            'scf.stress.tensor': 'on', 'level.of.stdout': 2, 'scf.criterion': '1e-14', 'scf.Ngrid': '12 12 12',
            'scf.fixed.grid': f'-2.147988540351 -2.261372099666 {-2.233026209837*factor:.15g}',
        }))
        if name == 'center':
            tensor = log.split('Stress tensor (Hartree/bohr^3)')[-1].splitlines()
            stress = float(tensor[5].split()[2])
        energies.append(energy(log))
    volume = 2*(1.78/0.529177249)**3
    compare('sigma_zz * V - dE/dstrain (Ha)', stress*volume-(energies[2]-energies[0])/(2*h), 1.5e-4)

    # Rotate a skew lattice, its basis and its grid together. Disable the
    # separate fine-mesh correction only here to isolate the GGA gradient.
    values = []
    for name, angle in [('unrotated', 0), ('rotated', 0.1)]:
        def rotate(x, y, z):
            c, s = math.cos(angle), math.sin(angle)
            return f'{c*x-s*y:.16g} {s*x+c*y:.16g} {z:.16g}'

        coords = rotate(.94, .86, .91)
        cell = '\n'.join(rotate(*v) for v in [(1.83, 1.76, .06), (1.74, .05, 1.81), (.04, 1.79, 1.75)])
        text = diamond.replace('C_CA19', 'C_PBE19')
        text = re.sub(r'(?s)<Atoms.SpeciesAndCoordinates\s.*?Atoms.SpeciesAndCoordinates>',
                      f'<Atoms.SpeciesAndCoordinates\n1 C 0 0 0 2 2\n2 C {coords} 2 2\nAtoms.SpeciesAndCoordinates>', text)
        text = re.sub(r'(?s)<Atoms.UnitVectors\s.*?Atoms.UnitVectors>',
                      f'<Atoms.UnitVectors\n{cell}\nAtoms.UnitVectors>', text)
        _, log = evaluate(name, input_text(text, {
            'scf.XcType': 'GGA-PBE', 'scf.Exc0.correction.flag': 'off', 'scf.criterion': '1e-12',
            'scf.Ngrid': '15 15 15', 'scf.energycutoff': 150,
            'scf.fixed.grid': rotate(-2.295387167461, -2.362157485724, -2.332551778569),
        }))
        values.append(energy(log))
    compare('PBE rotation (Ha)', values[1]-values[0], 1e-7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--launcher', default='mpirun --oversubscribe --bind-to none')
    parser.add_argument('--solver', default='elpa2')
    parser.add_argument('--transport', action='store_true', help='also run the carbon-chain lead and NEGF cases')
    parser.add_argument('--physics', action='store_true', help='also check spin, pole, stress and grid symmetries')
    args = parser.parse_args()
    command = shlex.split(args.launcher) + ['-np', '2', str(args.binary.resolve(strict=True)), 'check.dat', '-nt', '1']
    settings = {'DATA.PATH': ROOT / 'DFT_DATA19', 'scf.eigen.lib': args.solver}
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

    with tempfile.TemporaryDirectory(prefix='openmx-upstream-') as tmp:
        def run(name, source, error=None, setup=None):
            folder = Path(tmp) / name
            folder.mkdir()
            if setup:
                setup(folder)
            (folder / 'check.dat').write_text(input_text(source, settings))
            with subprocess.Popen(command, cwd=folder, env=env, start_new_session=True, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
                try:
                    log, _ = proc.communicate(timeout=120)
                except subprocess.TimeoutExpired:
                    stop_job(proc)
                    raise
            success = 'The calculation was normally finished.' in log
            crash = re.search(r'segmentation fault|sigsegv|signal:\s*11|double free', log, re.I)
            if crash or proc.returncode != int(bool(error)) or success != (not error) or (error and error not in log):
                raise RuntimeError(f'{name}: status {proc.returncode}, expected {error or "success"}\n{log[-2400:]}')
            print(f'PASS {name} (status {proc.returncode})', flush=True)
            return folder, log

        check_inputs(run)
        check_restart(run)
        if args.transport:
            check_transport(run)
        if args.physics:
            check_physics(run)


if __name__ == '__main__':
    main()
