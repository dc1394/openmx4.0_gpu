# Optional thermal charge screening for Band RMM-DIISK

For a periodic metal, try the following settings with the existing
`scf.EigenvalueSolver Band` calculation. The filter is **off by default**.
It is available for nonmagnetic and collinear spin calculations on both
CPU and GPU builds.

```text
scf.Mixing.Type                rmm-diisk
scf.Mixing.EveryPulay          1
scf.Adaptive                   mixing
scf.Adaptive.Width             none
scf.Adaptive.SpinMix           shared
scf.Adaptive.ChargeScreening   on
scf.Adaptive.AutoPath          off
```

Only `scf.Adaptive.ChargeScreening on` is needed if the solver and mixing
method are already set. An explicit `scf.Adaptive off` overrides it. The
Pulay interval and history length stay under user control. The only
supported width, spin and automatic selection settings are the ones shown
above. The filter is inactive for noncollinear spins, spin spirals, orbital
optimization, XANES and exact exchange.

After Pulay extrapolation, the filter multiplies the **charge correction**
at nonzero reciprocal vectors by $G^2/(G^2+\kappa^2)$, where
$\kappa^2=4\pi(\partial N/\partial\mu)/\Omega$ in atomic units.
The derivative uses the Fermi occupations at the accepted chemical potential
and electronic temperature for that SCF step. The zero mode, magnetization
correction, Kerker weights, Pulay coefficients, step limiter and convergence
test keep their usual definitions. Screening changes neither the eigensolver
nor the precision settings.

The original update is used for a large squared residual (above 1), modified
occupations, a missing or stale spectrum, an electron-count error above
`1e-8`, an occupation above `1e-9` at the top of a truncated spectrum, or
an invalid or vanishing response. The `<SCF_screening>` summary counts
applied and skipped updates by reason. Set `scf.Adaptive.Trace on` for
per-update widths, screening strengths and occupation checks.

Compare convergence and the final magnetic state with screening off at
the same temperature, k mesh and history length. Screening can increase
the iteration count, especially for systems with little charge sloshing.
The model uses the full cell volume, including any vacuum in slab cells.
