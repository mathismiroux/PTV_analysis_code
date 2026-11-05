# Downstream stress-gradient integrals over the upper rotor radius

Run from the repository root:

```powershell
python scripts/plot_integrated_stress_gradients.py
```

The source is the existing `transport_valid_gt50/stress_gradients` output.
No raw velocity or stress recalculation is needed. The default output is
`outputs/figures/transport_valid_gt50/integrated_stress_gradients`.

Columns compare Static, Surge LF and Pitch LF. Rows show (1) the total vertical,
lateral and combined transverse terms; (2) vertical total/coherent/residual;
and (3) lateral total/coherent/residual. Static has no phase decomposition.
The three-row structure follows Messmer et al. (2025), Figure 6, but the first
row contains the computed transverse terms rather than a complete recovery
budget. Mean transverse advection, streamwise normal-stress divergence,
pressure and a measured mean recovery-rate curve are not included.

## Integration and missing support

The integration direction is vertical: `0 < y/D < 0.5`. The principal figure
uses the central vertical plane `z/D=0`, obtained by linear interpolation
between supported neighbouring planes. Derivatives are calculated before
this plane interpolation. Every original derivative-support condition is
retained, including the common intersection across cases and stencil widths.

At each measured x and z, the script calculates the clipped-cell-length sum
representing the observed-support integral of each dimensionless gradient
term G over the requested y interval. These results are exported for **every
measured lateral plane**, without axial averaging, in `all_lateral_planes.csv`.

The downstream figures additionally average over the original 0.1D streamwise
slabs, preserving the earlier geometric end trimming. The integration interval
is clipped against cell edges rather than selected using cell centres alone.
Separate acquisitions are not connected, and no symmetry about the hub is assumed.

Three reductions are saved:

- `*_integral`: observed y/D integral, averaged over the requested axial slab
  width (and requested lateral width when a lateral band is used).
- `*_interval_mean`: the same integral divided by the requested height 0.5.
  This fixed-span normalization gives a scale comparable to a radius-averaged
  gradient term. It is still only the contribution on observed support.
- `*_supported_mean`: the integral divided by the supported measure. This is
  explicitly a conditional average over observed samples.

For complete support, the normalized versions coincide. For incomplete support,
neither reconstructs the missing contribution. The observed integral omits the
unknown contribution; it is not an estimate that the missing field is zero.
Coverage is exported separately. Markers are hollow for 50–80% spatial coverage;
below 50% is omitted from figures by default but retained in the CSV. This display
convention does not alter the >50% **temporal** voxel-validity rule.

Solid/dashed line and colour conventions distinguish terms. Shading spans the
two derivative stencil estimates and is not a statistical confidence interval.
Total/coherent/residual integral closure is checked before rendering.

## Figures and other comparisons

- `integrated_gradients_interval_mean.png/pdf/svg`: fixed-span-normalized
  observed integral, closest in normalization to the Messmer comparison.
- `integrated_gradients_integral.png/pdf/svg`: unnormalized observed y/D integral.
- `integrated_gradients_supported_mean.png/pdf/svg`: observed-support mean.
- `integration_coverage.png/pdf/svg`: supported fraction of the integration window.
- `downstream_integrals.csv`: all three reductions, per slab/case/stencil.
- `all_lateral_planes.csv`: reductions at each original x and z.
- `manifest.json`: source fingerprints, settings and definitions.

The saved central-plane run has supported fractions of approximately 79–100%
in the 1D acquisition, 94–100% at 2.25D, and 96–100% in the 3.5D and 4.75D
acquisitions. These fractions refer to the selected 0–0.5D interval and axial
slabs, not the whole measurement volume.

A companion lateral-band comparison was also generated:

```powershell
python scripts/plot_integrated_stress_gradients.py --z-half-width 0.2 --output-folder outputs/figures/transport_valid_gt50/integrated_stress_gradients/lateral_band
```

This averages over `|z/D|<0.2` while integrating over `0<y/D<0.5`.
For a different individual lateral plane, use `--z-plane 0.1` and a separate
output folder. For the high-frequency cases:

```powershell
python scripts/plot_integrated_stress_gradients.py --cases Static SurgeHF PitchHF --output-folder outputs/figures/transport_valid_gt50/integrated_stress_gradients/high_frequency
```

Changing an interval or plane should use a separate output folder to preserve
the previous figure. The source gradients and previous analysis outputs are
read-only.

Reference: Messmer, T., Peinke, J., Croce, A. and Hölling, M. (2025), *The role
of motion-excited coherent structures in improved wake recovery of a floating
wind turbine*, Journal of Fluid Mechanics 1018, A23.
https://doi.org/10.1017/jfm.2025.10509
