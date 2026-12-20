Single-point band probes for tools/benchmark_adaptive_scf.py

Run each calculation in an empty directory. The driver supplies DATA.PATH,
scf.eigen.lib, the reference precision overrides and scf.Adaptive. Each input
uses System.Name probe and scf.criterion 1e-10. These are regression cases.
The small basis sets, k grids and cutoffs do not define material benchmarks
at a converged basis or Brillouin-zone resolution.

K, V and H in the names designate RMM-DIISK, RMM-DIISV and RMM-DIISH.
The first number counts atoms and the second gives the grid along x.

* Al, Cu and Ni use conventional fcc cells. Si uses diamond and Fe uses bcc.
  The first atom moves 0.025 angstrom along x to produce nonzero forces.
  The electronic temperature is 600 K, except for Al4k3cold at 40 K.
  Al32, Al108 and Si64 are supercells. Al4k3slab and Al4v3slab add
  10 angstrom along z and sample 3 x 3 x 1 k points. Al4v3wide adds
  20 angstrom instead and keeps the slab centered.
* Fe2k5 and Fe2h5 differ in mixer and history length. Fe64h2 uses a
  4 x 4 x 2 bcc supercell with 832 basis functions. Fe64k2 keeps its
  12 history entries and changes only the mixer to RMM-DIISK.
  Fe64h2max360 and Fe64k2max360 raise each cap from 90 to 360 steps.
  Fe2h5U adds a 2 eV Hubbard term on the 1d shell with dual occupations.
  Fe2h5af starts
  the two Fe atoms with opposite spins. Ni4h4low reduces the starting
  spin imbalance from 0.8 to 0.2 electrons on every site. Ni4h4low200
  repeats the low-spin seed with a 200-step cap in place of the 90-step
  cap. The SCF criterion stays at 1e-10 in both cases.
* FePt4h3, FePt4k3 and FeO4h2 adapt work/FePt-NC-SCF.dat and work/FeO_NC.dat
  for smaller k grids and the common convergence check. They exercise
  constrained noncollinear FePt with SOC and noncollinear DFT+U with SOC
  in FeO. FePt4k3 uses density mixing with positive mixing weights and
  12 history entries. These spinor cases use 300 K.

Compare each run to its own initial-state control. An unconverged run is
a failed control even when OpenMX exits normally. Never use one to infer
a speedup.

See docs/ADAPTIVE_SCF.md for the protocol and the measured results.
