# OpenMX 4.0 upstream issue review, 2026-12-28

This review covers [issues 1 through 15](https://github.com/tai-ozaki/OpenMX-GitHub/issues)
on the GPU fork based on `d674bb88`. The tests used the HIP build for one
Radeon (`gfx1200`), Open MPI and AOCL. CPU and HIP below are two execution
paths of that build. All 769 CTest cases passed and the HIP global usage
audit covered 277 translation units with no new dependencies. The audit
baselines track the renumbered OpenMP regions and remove the obsolete
GGA regions. CUDA hardware and multi-GPU runs were outside this check.

## Numerical changes

| Upstream issue | Change or existing behavior | Check |
|---|---|---|
| [13](https://github.com/tai-ozaki/OpenMX-GitHub/issues/13) | Count the damping derivative once in the nonlocal and VNA forces and stress. Preserve the full weight in the spinor contraction without the extra prefactor. | The isolated derivative agreed with central differences to 1.74e-10 in 228 checks. |
| [14](https://github.com/tai-ozaki/OpenMX-GitHub/issues/14) | Use analytic transverse derivatives at both poles for two-centre integrals. | Moving an axial H atom in water by 1e-6 Å along x gave a maximum absolute change in force components of 9.73e-8 Ha/bohr, down from 5.77e-3, on both routes. |
| [15](https://github.com/tai-ozaki/OpenMX-GitHub/issues/15) | Use central differences along the grid vectors and transform by the inverse lattice grid matrix for the GGA gradient and divergence. | Rotating the skew diamond cell and fixed grid together by 0.1 rad about z reduced the absolute energy change from 6.35e-6 to 1.44e-8 Ha. |
| [12](https://github.com/tai-ozaki/OpenMX-GitHub/issues/12) | The shared PW92 and PBE kernels already clamp both ends symmetrically at ±0.99. | Swapping spin channels at four high polarizations preserved the energies and interchanged the potential and gradient components exactly. |
| [9](https://github.com/tai-ozaki/OpenMX-GitHub/issues/9) | Solve the GR-Pulay system with pivoting, reject nonfinite or cancelling weights, bound the angle argument, guard temporary grid capacity and initialize CWF window weights. | Water with GR-Pulay agreed to 5e-12 Ha. The mixing test covers solver failure, NaN and cancellation. |

The rotation test used C5.0-s1p1, PBE, 150 Ry, a 15³ real-space grid, a 7³
k mesh and `scf.Exc0.correction.flag off` to isolate the grid derivative.
The water and diamond checks used two MPI ranks and two OpenMP threads per rank.

For Ndia2 on a fixed 12³ grid, the zz stress times volume changed from
−0.0068453 to −0.0075707 Ha. A central energy difference at strain ±0.0005
gave −0.0076081 Ha. The numerical derivative varies with step size. In
particular, whole-system force differences at this grid resolution did
not resolve the small damping correction reliably. The isolated derivative
test held the undamped matrix element fixed and varied the interatomic
distance inside the cutoff window. The separate core-hole term was not
part of the reported HNL and HVNA correction.

## Restart, input and solver behavior

| Upstream issue | Outcome |
|---|---|
| [1](https://github.com/tai-ozaki/OpenMX-GitHub/issues/1) | The shared tridiagonal solver already implements DSTEQR. On Si the CPU energy matched DSTEVX at printed precision. The HIP energy differed by 7.2e-11 Ha. |
| [2](https://github.com/tai-ozaki/OpenMX-GitHub/issues/2) | Langevin uniforms lie strictly inside (0,1) and depend on the global atom, step, axis and draw. The final printed coordinates of four He atoms agreed between one and four ranks. This changes the noise sequence from older builds. |
| [3](https://github.com/tai-ozaki/OpenMX-GitHub/issues/3) | A failed DIIS solve or nonfinite weights terminate optimization with an error. In a two-rank test of the production solve and its error branch, singular and NaN inputs returned status 1, and the control returned 0. NEB also rejects failed solves. |
| [4](https://github.com/tai-ozaki/OpenMX-GitHub/issues/4) | Surface Green function nonconvergence and invalid inverses stop the job. A one-orbital test returned the analytic resolvent. Singular, NaN and iteration-limit cases each returned status 1 with two MPI ranks. The optional Sanvito source passed a separate syntax check. |
| [5](https://github.com/tai-ozaki/OpenMX-GitHub/issues/5) | Check Hamiltonian records before restoring matrices. The existing density reader already checked for missing records. An intact restart loaded and three incomplete cases restarted from scratch. |
| [6](https://github.com/tai-ozaki/OpenMX-GitHub/issues/6), [7](https://github.com/tai-ozaki/OpenMX-GitHub/issues/7), [8](https://github.com/tai-ozaki/OpenMX-GitHub/issues/8) | Validate CWF cube lists, atom records and solver-specific input. Preserve existing checks for grouped atoms, basis names and empty orbitals. Return errors to job launchers. All 11 malformed input examples returned status 1 on two ranks. |
| [10](https://github.com/tai-ozaki/OpenMX-GitHub/issues/10) | The existing unfolding planner retained the final W point without `Unfolding.desired_totalnkpt`. Both routes produced 43 spectral rows. |
| [11](https://github.com/tai-ozaki/OpenMX-GitHub/issues/11) | Use ZGEMM for the three collinear Wannier transformations. On Si with a 3³ mesh, all printed final spreads agreed and the maximum difference among 270 eigenvalues was 4.95e-10 eV. Total times of 11.79 and 11.74 s on this small example do not establish a speedup. |

**Geometry restart compatibility.** The new `.rst4gopt` record includes
dimensions, optimizer identity, step count and the lattice history. Older
unversioned, incompatible or truncated history files are ignored. The
optimizer then starts with empty history while keeping the absolute MD step
number. A Si8 RFC5 test restored the cell history and 35 × 35 Hessian after
step 3 and ran through step 5. This format change applies only to the
geometry history. The SCF restart format is unchanged.

## Standard suite

The 14 small cases ran together with four MPI ranks and two threads per
rank. `tools/compare_gpu_suites.py --require-converged` compared the two
routes using 1e-7 Ha for energy and 1e-7 Ha/bohr for force components.
All 14 converged and passed the CPU versus HIP comparison. The maximum
absolute differences were 7.4e-11 Ha and 2.13e-10 Ha/bohr.
Both routes passed 10 of 14 against the original bundled outputs.
The table shows rounded absolute differences for the remaining four cases.

| Case | Energy (Ha) | Largest force difference (Ha/bohr) | Independent check |
|---|---:|---:|---|
| C60 | <1e-10 | 1.22e-7 | Reinstating the previous force calculation restored agreement with the reference. |
| Ndia2 | <1e-10 | 3.28e-6 | Reinstating the previous force calculation restored agreement with the reference. |
| Crys-MnO | 0.0998 | <1e-9 | The original central-difference implementation reproduced the new CPU result. |
| GaAs | 0.0151 | 5.36e-4 | The original central-difference implementation reproduced the new CPU result. |

The central-difference control used the original `Set_XC_Grid.c` with
`dDen_Grid_calc_method = 1`. Energies agreed at printed precision and
force components agreed to about 1e-12 Ha/bohr. The bundled outputs and
comparison tolerances were left unchanged.
