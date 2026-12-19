#!/usr/bin/env python3
"""Exercise collective setup, rank-local I/O errors and one-point unfolding."""
import argparse
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from run_scf_output_regression import ROOT, input_text, stop_job


def check_case(command, folder, case):
    template = (ROOT / 'work/unfolding_example/BCC_Fe_C_SP_Perfect.dat').read_text()
    # A single SCF iteration suffices to exercise all ranks in the output stage.
    text = input_text(template, {
        'DATA.PATH': ROOT / 'DFT_DATA19', 'System.Name': 'probe',
        'level.of.stdout': 2, 'level.of.fileout': 1, 'scf.Kgrid': '3 1 1',
        'scf.maxIter': 1, 'scf.energycutoff': 105, 'scf.eigen.lib': 'elpa2',
        'scf.restart': 'off', 'Unfolding.desired_totalnkpt': 14,
    })
    if case in ('single', 'blocked', 'publish'):
        text = re.sub(r'Unfolding.Nkpoint\s+5.*?Unfolding.kpoint>',
                      'Unfolding.Nkpoint 1\n<Unfolding.kpoint\n G 0 0 0\nUnfolding.kpoint>',
                      text, flags=re.S)
    else:
        # Twice the supercell edge maps distinct periodic copies to one
        # translation. Previously only rank zero returned on this error.
        edge = 5.74 if case == 'duplicate' else 0
        text = re.sub(r'<Unfolding.ReferenceVectors\s.*?Unfolding.ReferenceVectors>',
                      f'<Unfolding.ReferenceVectors\n {edge} 0 0\n 0 5.74 0\n 0 0 5.74\nUnfolding.ReferenceVectors>',
                      text, flags=re.S)
    if case in ('blocked', 'publish'):
        previous = folder / 'probe.unfold_totup'
        previous.write_text('previous good data\n')
        obstacle = folder / ('probe.unfold_totup_1' if case == 'blocked' else 'probe.unfold_orbup')
        obstacle.mkdir()
    (folder / 'input.dat').write_text(text)
    env = dict(os.environ, OPENMX_GPU='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1')
    log = folder / 'run.log'
    with log.open('w') as output:
        proc = subprocess.Popen(command, cwd=folder, env=env, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=120)
        except BaseException:
            stop_job(proc)
            raise
    message = log.read_text()
    assert proc.returncode == 0 and 'The calculation was normally finished.' in message, message[-1200:]
    if case in ('blocked', 'publish'):
        prefix = 'Unfolding skipped:' if case == 'blocked' else 'Unfolding output failed:'
        assert message.count(prefix) == 1 and obstacle.name in message, message[-1200:]
        assert 'Unfolding calculations end' not in message
        assert previous.read_text() == 'previous good data\n' and obstacle.is_dir()
        assert set(folder.glob('probe.unfold_*')) == {previous, obstacle}
        return
    if case != 'single':
        reason = 'Duplicate translation' if case == 'duplicate' else 'singular or non-finite'
        assert message.count('Unfolding skipped:') == 1 and reason in message, message[-1200:]
        assert not list(folder.glob('probe.unfold_*'))
        return
    assert 'The number of selected k points is 1.' in message
    plot = (folder / 'probe.unfold_plotexample').read_text()
    assert "set xtics('G' 0.000000)" in plot
    for spin in ('up', 'dn'):
        rows = (folder / ('probe.unfold_tot' + spin)).read_text().splitlines()
        orbitals = (folder / ('probe.unfold_orb' + spin)).read_text().splitlines()
        assert rows and len(rows) == len(orbitals)
        for total, orbital in zip(rows, orbitals):
            k, energy, weight = map(float, total.split())
            values = list(map(float, orbital.split()))
            assert k == 0 and values[:2] == [k, energy] and len(values) == 46
            assert all(math.isfinite(x) for x in values + [weight]) and min(values[2:] + [weight]) >= 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--launcher', default='mpirun --bind-to none')
    args = parser.parse_args()
    command = shlex.split(args.launcher) + ['-np', '2', str(args.binary.resolve(strict=True)),
                                            'input.dat', '-nt', '1']
    for case in ('duplicate', 'singular', 'single', 'blocked', 'publish'):
        with tempfile.TemporaryDirectory(prefix='openmx-unfold-') as folder:
            check_case(command, Path(folder), case)
        print(f'Unfolding {case} passed on two ranks')


if __name__ == '__main__':
    main()
