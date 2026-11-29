"""Numerical postprocessor regression; these are analytic IO fixtures, not SCF results."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def check(executable):
    ev = 27.2113845
    with tempfile.TemporaryDirectory(prefix="openmx-native-dos-") as folder:
        root = Path(folder)
        base = root / "analytic"
        metadata = f"""mode 1
NonCol 0
N 1
Erange {-2/ev:.17g} {2/ev:.17g}
irange 1 1
Nspin 0
Kgrid 1 1 1
atomnum 1
<WhatSpecies
0
WhatSpecies>
SpeciesNum 1
<Spe_Total_CNO
4
Spe_Total_CNO>
MaxL 1
<Spe_Num_CBasis
1 1
Spe_Num_CBasis>
ChemP 0
<Eigenvalues
0 0 0 0
Eigenvalues>
"""
        base.with_suffix(".Dos.val").write_text(metadata, encoding="ascii")
        # Deliberately include CR/LF bytes in an otherwise valid IEEE float.
        # Its complementary second orbital makes the total population one.
        weight = struct.unpack("<f", bytes.fromhex("000d0a3f"))[0]
        other = struct.unpack("<f", struct.pack("<f", 1 - weight))[0]
        payload = struct.pack("<iii", 0, 0, 0) + struct.pack("<ffff", weight, other, 0, 0)
        assert b"\r\n" in payload
        base.with_suffix(".Dos.vec").write_bytes(payload)
        for todo in (1, 2):
            result = subprocess.run(
                [str(executable), str(base.with_suffix(".Dos.val")), str(base.with_suffix(".Dos.vec"))],
                input=f"0.2\n{todo}\n", encoding="ascii", stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=30, cwd=root,
            )
            if result.returncode:
                raise AssertionError(result.stdout)
        total = [[float(v) for v in row.split()] for row in base.with_suffix(".DOS.Gaussian").read_text().splitlines() if row.strip()]
        integral = sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(total,total[1:]))
        assert abs(integral-2)<5e-5, integral
        for x,y,_ in total:
            expected = 2*math.exp(-(x/.2)**2)/(.2*math.sqrt(math.pi))
            assert abs(y-expected)<3e-5, (x,y,expected)
        orbital = [[float(v) for v in row.split()] for row in Path(str(base)+".PDOS.Gaussian.atom1.s1").read_text().splitlines() if row.strip()]
        peak = min(orbital, key=lambda row: abs(row[0]))
        expected = 2*weight*math.exp(-(peak[0]/.2)**2)/(.2*math.sqrt(math.pi))
        assert abs(peak[1]-expected)<3e-5, (peak,expected)
        print("PASS native Gaussian TDOS/PDOS normalization, peak and binary projection IO")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
