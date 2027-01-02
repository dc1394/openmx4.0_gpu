#!/usr/bin/env python3
"""Check failure statuses and conversion data preservation in the installed tools (#8)."""

import argparse
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='CMake utilities output directory')
    parser.add_argument('--launcher', default='mpirun --oversubscribe --bind-to none')
    args = parser.parse_args()
    directory = args.directory.resolve(strict=True)

    with tempfile.TemporaryDirectory(prefix='openmx-tools-') as tmp:
        root = Path(tmp)

        def run(tool, *files, success=False):
            launch = shlex.split(args.launcher) + ['-np', '2'] if tool == 'jx' else []
            result = subprocess.run([*launch, directory / tool, *files], cwd=root, timeout=40,
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True)
            assert result.returncode == (0 if success else 1), (tool, files, result)
            assert 'Sanitizer' not in result.stderr and 'runtime error:' not in result.stderr, result
            print(f'PASS {tool} {" ".join(files)} ({result.returncode})', flush=True)
            return result.stdout

        for tool, files in (
            ('ADenBand', []), ('esp', []), ('jx', []), ('check_lead', ['absent.dat']),
            ('cohp', ['absent.cohp']), ('OpticalConductivityMain', ['absent.opt', 'absent.val', 'out']),
            ('diff_geo', ['absent.xyz', 'other.xyz', '-d', 'rmsd']),
            ('add_gcube', ['absent.cube', 'other.cube', 'out.cube']),
            ('diff_gcube', ['absent.cube', 'other.cube', 'out.cube']),
            ('gcube2oned', ['absent.cube', '1']), ('cube2xsf', ['absent.cube']),
            ('bin2txt', ['absent.grid.bin']),
            ('intensity_map', 'absent.dat -c 3 -k 0.2 -e 0.1 -l -10 -u 10'.split()),
        ):
            run(tool, *files)

        # The spin/version word is version*4+spin. Test a legacy version
        # as well as a valid header with only a partial payload.
        for version in (2, 3):
            (root / 'bad.scfout').write_bytes(struct.pack('=6i', 1, version * 4, 0, 0, 0, 0))
            run('jx', 'bad.scfout', 'jx.config')

        xyz = struct.pack('=3i3d', 1, 1, 1, 0.5, -2., 4.)
        grid = root / 'sample.grid.bin'
        out = root / 'sample.grid'
        grid.write_bytes(xyz)
        out.mkdir()
        run('bin2txt', grid.name)
        assert grid.read_bytes() == xyz and out.is_dir()
        out.rmdir()
        out.write_text('previous output')
        grid.write_bytes(xyz[:-1])
        run('bin2txt', grid.name)
        assert grid.read_bytes() == xyz[:-1] and out.read_text() == 'previous output'
        grid.write_bytes(xyz + b'partial second record')
        run('bin2txt', grid.name)
        assert grid.read_bytes() == xyz + b'partial second record' and out.read_text() == 'previous output'
        grid.write_bytes(xyz)
        run('bin2txt', grid.name, success=True)
        assert not grid.exists() and list(map(float, out.read_text().split())) == [0., 0.5, -2., 4.]

        # A one-atom 1x1x1 cube is accepted in both supported encodings.
        comments = struct.pack('=200s200s', b'density\n', b'test\n')
        cell = [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]
        vectors = b''.join(struct.pack('=i3d', 1, *axis) for axis in cell)
        cube = root / 'rho.cube.bin'
        cube.write_bytes(comments + struct.pack('=i3d', 1, 0., 0., 0.) + vectors
                         + struct.pack('=6d', 1., 0., 0., 0., 0., 0.125))
        run('cube2xsf', cube.name, success=True)
        converted = (root / 'rho.xsf').read_text()
        run('bin2txt', cube.name, success=True)
        run('cube2xsf', 'rho.cube', success=True)
        assert (root / 'rho.xsf').read_text() == converted and '1.250E-01' in converted
        (root / 'rho.cube').write_text('incomplete\n')
        run('cube2xsf', 'rho.cube')
        assert (root / 'rho.xsf').read_text() == converted

        # Three text utilities used to accept a truncated payload, including
        # a cube with no density values. Check non-cubic grids and comments.
        header = 'a title with spaces\n\n1 0 0 0\n1 1 0 0\n2 0 1 0\n2 0 0 1\n1 0 0 0 0\n'
        (root / 'a.cube').write_text(header + '1 2\n3 4\n')
        (root / 'b.cube').write_text(header + '4 1\n2 3\n')
        (root / 'short.cube').write_text(header)
        (root / 'long.cube').write_text(header.replace('2 0 1 0', '4294967298 0 1 0') + '1 2 3 4')
        (root / 'small.cube').write_text(header.replace('2 0 1 0', '1 0 1 0') + '1 2')
        for tool, expected in [('add_gcube', [5, 3, 5, 7]), ('diff_gcube', [-3, 1, 1, 1])]:
            run(tool, 'a.cube', 'b.cube', 'out.cube', success=True)
            result = (root / 'out.cube').read_text()
            assert list(map(float, result.split()[-4:])) == expected
            for bad in ('short.cube', 'small.cube', 'long.cube'):
                run(tool, 'a.cube', bad, 'out.cube')
                assert (root / 'out.cube').read_text() == result
        run('gcube2oned', 'short.cube', '2')
        for axis, expected in [('1', [2.5]), ('2', [1.5, 3.5]), ('3', [2.0, 3.0])]:
            rows = run('gcube2oned', 'a.cube', axis, success=True).splitlines()
            assert [int(row.split()[0]) for row in rows] == list(range(len(expected)))
            assert [float(row.split()[-1]) for row in rows] == expected
        run('cube2xsf', 'a.cube', success=True)
        data = (root / 'a.xsf').read_text().split('DATAGRID_3D_UNKNOWN\n')[1].split('END_DATAGRID_3D')[0]
        # XSF order is x-fastest, with periodic closure in each dimension.
        assert list(map(float, data.split()[15:])) == [1, 1, 3, 3, 1, 1, 2, 2, 4, 4, 2, 2, 1, 1, 3, 3, 1, 1]

        # The header line of a .md frame ends with scf_conv= since OpenMX 4.0,
        # with the cell in older files and NEB images. Thirty temperature
        # groups (NVT_VS4) make it longer than the line buffer of md2axsf.
        lattice = 'Cell_Vectors= 10.00000  0.00000  0.00000  0.00000 11.00000  0.00000  0.00000  0.00000 12.00000 '
        groups = ''.join(f'Temperature[{i}]=  300.000 ' for i in range(1, 31))
        heights = (0.1, 0.2, 0.3, 0.4)
        for start, end in (('', ' scf_conv=1'), (groups, ' scf_conv=0'), ('', '')):
            (root / 'run.md').write_text(''.join(
                f'2 \ntime=    0.000 (fs) Energy= -17.20000 (Hartree) {start}{lattice}{end}\n'
                f'   O    0.00000  0.00000 {z:8.5f}' + '  0.50000' * 10 + '\n'
                f'   H    0.00000  0.75000 {-z:8.5f}' + '  0.50000' * 10 + '\n' for z in heights))
            run('md2axsf', 'run.md', 'run.axsf', success=True)
            header, *frames = (root / 'run.axsf').read_text().split('PRIMVEC')
            assert header.split() == ['ANIMSTEPS', '4', 'CRYSTAL']
            for number, (frame, z) in enumerate(zip(frames, heights, strict=True), 1):
                vectors, atoms = (list(map(float, part.split())) for part in frame.split('PRIMCOORD'))
                assert vectors == [number, 10, 0, 0, 0, 11, 0, 0, 0, 12]
                assert atoms == [number, 2, 1, 8, 0, 0, z, 1, 0, 0.75, -z]

        vector = root / 'spin.xsf.bin'
        vector.write_bytes(comments + b''.join(struct.pack('=3d', *axis) for axis in cell)
                           + struct.pack('=ii4s9d', 1, 1, b'H', 0., 0., 0., 1., 1., 1., 2., 3., 4.))
        run('bin2txt', vector.name, success=True)
        assert not vector.exists() and 'PRIMCOORD' in (root / 'spin.xsf').read_text()


if __name__ == '__main__':
    main()
