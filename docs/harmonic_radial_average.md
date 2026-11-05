# Radially averaged harmonic recap

Add `--radial-average` (equivalent to `--radial-average amplitude`) to
`scripts/plot_harmonic_recap.py`. At each x, this computes the equal-voxel
arithmetic mean of the stored local harmonic amplitudes in y-z annuli about
`--axis-y 0 --axis-z 0`. The radius is sqrt((y-axis_y)^2+(z-axis_z)^2).
Only the upper half, y >= axis_y, is included by default, before averaging
and common-support selection. Use --include-below-nacelle to include the lower half.
This averages the selected Cartesian component; v is not converted into
cylindrical radial velocity.

`--radial-bin-width 25` sets annulus width in the input coordinate units.
Bins include their lower edge and exclude their upper edge. There is no
averaging along x. The plot uses r/D from 0 to 0.6. Each measurement volume
is averaged separately; the existing composite overlap priority is retained.
`--plane-value` does not apply to this full-volume mode.

The original quality filters apply to each voxel before averaging:
component-specific R2 must be strictly greater than `--min-r2`, and valid
fractions must be strictly greater than `--min-valid-fraction` in every
phase bin (unless that filter is disabled). R2 is not refitted after averaging.
`--radial-min-cells 1` sets the minimum contributing voxel count; empty or
undersampled bins remain missing. Annuli can have partial angular coverage:
no extrapolation or angular-coverage correction is applied.

The `.radial.csv` sidecar records per-volume bin amplitudes and contributing
voxel counts before composite overlap masking. The usual `.csv` records run
settings and source-volume metadata. Counts are not independent sample sizes
or uncertainty estimates, particularly for overlapping/interpolated voxels.
Spatial averaging can suppress scatter but can also smooth physical angular
variation and retain selection bias from the quality filters.

An alternative, `--radial-average coherent`, computes
sqrt(mean(a)^2 + mean(b)^2) from the stored cosine/sine coefficients.
It includes cancellation between different harmonic phases, unlike the
requested mean of local amplitudes. Ordinary planar plotting remains the
default when `--radial-average` is omitted.

## Fixed angular support diagnostic

Use `--angular-support common --angular-sectors 12 --radial-x-crop 0.1`
with `--radial-average`. This excludes 10% of each volume's physical x span
at each end and divides the upper semicircle into 12 equal 15-degree sectors,
from -90 to +90 degrees measured from positive y toward positive z.
The --angular-sectors count covers the selected domain (180 degrees by
default, 360 degrees with --include-below-nacelle); use 24 for 15-degree
sectors in the full-wake override. Points on both ends of the axis plane
are retained in the adjacent upper-half sectors. At each radius, a sector must
contain at least one quality-accepted voxel at **every retained x position**
to contribute. Selection is separate for each source volume, component, and
radial bin; it is not shared between cases, components, or different radii.

Within each sector the method averages accepted voxels, then averages the
sector means with equal sector weights. Complex coefficients remain complex
through both means in coherent mode. `--radial-min-cells` is still a threshold
on total contributing voxels per x/r bin, not on each sector. No sectors in
common means missing data; there is no fallback to variable support.
The radial CSV also reports contributing sector counts.

For a controlled comparison use `--angular-support available` with identical
crop, sector count, quality thresholds, and color limits. This uses the same
equal-sector weighting but permits sectors to change with x. The default
`--angular-support voxel` retains the original equal-voxel mean. Comparing
common support directly to the original plot mixes support, weighting, and
crop changes.

The actual voxel positions within a retained sector may still change with x.
This test controls angular support at the chosen sector resolution, not exact
pointwise support. It neither establishes axisymmetry nor identifies the wake
centre. Requiring support at every x can remove physical regions and produces
rectangular radial support boundaries by construction. Read internal amplitude
patterns, rather than the newly straight outer mask boundaries, when assessing
whether coverage contributed to curvature.

Example:

```powershell
python scripts/plot_harmonic_recap.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --components u v --radial-average --angular-support common --angular-sectors 12 --radial-x-crop 0.1 --radial-bin-width 25 --min-r2 0.9 --vmin 0 --vmax 0.85 --output outputs/figures/harmonic_recap_u_v_radial_common_r2_90.png
```
