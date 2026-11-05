# Full-volume Reynolds shear-stress comparison

Run from the repository root:

```powershell
python scripts/plot_reynolds_shear_stresses.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-folder outputs/figures/reynolds_shear_stresses
```

The script reads full 50%-overlap `interpolated_velocity.nc` records. It does
not read Q, swirling strength, or the 75%-overlap thin-slab exports. No existing
velocity, mean, phase, or energy product is changed. Native covariance caches
are reused only if source and reference file paths, sizes and modification
times match. Running again regenerates figures and comparisons in this output
folder; use a different output folder to retain an earlier version.

## Physical coordinates and signs

The convention is x/u streamwise, y/v vertical, z/w lateral, as in the repository
README and current component-energy plots. There is no component swap. The
figures show signed velocity covariances, not minus density times covariance:

`R_uv = mean((u - mean(u)) * (v - mean(v)))`.

At the upper wake boundary, negative R_uv corresponds to a downward fluctuating
flux of streamwise momentum. It is consistent with high-speed downward and/or
low-speed upward events. The mean advective contribution mean(u)*mean(v) is not
included. These plots do not constitute a complete momentum or energy budget.

## Estimation and validation

Saved `pod_energy_valid90/forcing_response/energy_maps.h5` products supply the
native support and estimator settings. All three velocity components must be
valid at a sample. Existing interpolated samples are included, matching the
reference analysis. The current products use at least 90% temporal validity,
32 phase bins, and at least three valid observations in each bin. HF is 5 Hz;
LF is 2 Hz; the frequency comes from the reference metadata, not from an
arbitrarily selected adjacent phase file.

For each voxel, the total covariance uses population normalization 1/N and the
mean of exactly those N observed vectors. Coherent covariance is the covariance
of phase-bin means about that overall mean, weighted by observed bin counts.
Residual covariance is total minus coherent. This is the exact in-sample
between/within-bin covariance partition. A shifted origin improves numerical
accuracy while streaming the record. All six independent tensor components are
saved to allow validation and reuse.

At each supported native voxel, half the tensor trace is verified against the
saved total, coherent and residual energies. Positive semidefiniteness of the
three covariance tensors is also checked. Static has no imposed phase reference;
its coherent and residual arrays are NaN, not invented zeros. Its total covariance
is the appropriate unforced comparison, though it includes any unforced coherent
structures as well as turbulence and measurement noise.

The saved harmonic cosine/sine coefficients supply a separate uniform-cycle
first-harmonic covariance `(a_u*a_v + b_u*b_v)/2`. Its amplitude capacity is
`A_u*A_v/2`. The ratio of their spatial means is an amplitude-weighted cosine
of the u-v phase difference. It is not coherence, a confidence measure, or an
energy fraction. It is not expected to equal the all-waveform, observed-count
phase-bin covariance exactly.

## Spatial comparisons

Static, SurgeLF, SurgeHF, PitchLF and PitchHF are compared at 1D, 2.25D, 3.5D
and 4.75D. Following the existing paper figures, 1.625D is excluded. Statistics
are linearly aligned onto the Static grid cropped to the common coordinate
extent; there is no extrapolation. Every contributing source voxel must pass
its native support mask. The five case masks are intersected, and exactly the
same support is used for total, coherent and residual comparisons.

Profiles use clipped cell-volume weights in 0.1D axial slabs. The first and last
geometric slabs of each original volume are removed. Separate acquisitions are
plotted as separate segments. There is no stitching of time series.

Fixed integration regions, in rotor-centred coordinates:

| Region | y/D | z/D | Interpretation |
|---|---|---|---|
| upper_band | 0.35 to 0.65 | -0.2 to 0.2 | Band around the nominal upper blade tip |
| core | 0 to 0.25 | -0.2 to 0.2 | Measured upper portion of the wake core |
| negative_z | 0 to 0.5 | -0.23 to -0.1 | Negative-z part of the measured inner wake |
| positive_z | 0 to 0.5 | 0.1 to 0.23 | Positive-z part of the measured inner wake |

The upper band is not a dynamically tracked shear layer. The lateral regions
do not span the full wake radius and must not be described as outer lateral
shear layers. Keeping lateral sides separate avoids cancellation of opposite
signs. Spatial coverage is reported against the complete requested region, not
just against available voxels. Common support can change downstream.

Profiles use open markers and dotted lines for 10-50% spatial coverage. Values
below 10% coverage are omitted from the quantitative curves but remain in the
CSV and coverage plot. These are explicit display conventions, not statistical
confidence thresholds or a claim that 50% coverage establishes representativeness.
No threshold is applied to the reported covariances themselves. The current
dataset has no common support in the upper band at the 4.75D station; it cannot
support an upper-shear-layer transport conclusion there.

Maps average over the central lateral slab |z/D| < 0.05. A pixel is shown only
if at least half that slab thickness is supported. They use a common symmetric
colour scale for all cases and decomposition parts; missing regions remain blank.

## Outputs

- `uv_maps`: signed vertical-stress maps, total/coherent/residual for all cases.
- `uv_profiles`: upper-band and core vertical-stress comparisons.
- `uv_changes_from_static`: moving total and residual covariances relative to
  Static total, on the same spatial support. Negative differences correspond
  to more downward fluctuating streamwise-momentum flux.
- `uw_profiles`: lateral-stress comparisons with the two sides kept separate.
- `uv_harmonic_diagnostics`: harmonic covariance, phase alignment, coherent
  covariance, and upper-band coverage.
- `coverage`: spatial coverage for every integration region.
- Figures are saved as PNG, PDF and SVG.
- `shear_profiles.csv`: normalized covariances and coverage for every slab,
  case and region. Missing Static phase statistics are NaN.
- `native/*.h5`: native covariance fields in velocity-squared units, coordinates,
  reference metadata, provenance and validation results.
- `aligned_*D.h5`: aligned fields in velocity-squared units and shared masks.
- `manifest.json`: definitions, regions, sources, limitations and checks.

These are descriptive estimates with no confidence intervals. The coherent
partition is estimated and evaluated on the same short record and can absorb
random fluctuations. Residual includes measurement noise, unforced coherent
structures and within-bin periodic variation. Stress differences support a
transport interpretation but do not by themselves prove causal energy transfer,
vortex breakdown, or net wake entrainment.
