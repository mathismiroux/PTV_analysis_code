# Compare momentum transport with the mean wake and shear

Run from the repository root:

```powershell
python scripts/compare_transport_mean_shear.py
```

Defaults compare Static, SurgeLF, SurgeHF, PitchLF and PitchHF around 2.25D
and 3.5D. Figures use the predefined 0.1D slabs centred at 2.25D and 3.45D.
Numerical region summaries cover all retained 0.1D slabs within these
acquisitions. Both five-case common support and direct SurgeLF–PitchLF support
are analysed. The original core, lower shifted band and upper band are retained.

## CLI examples

Focus on the LF comparison:

```powershell
python scripts/compare_transport_mean_shear.py --masks SurgeLF_PitchLF --output-folder outputs/figures/transport_mean_shear_lf
```

Compare the original and narrower core at 3.5D:

```powershell
python scripts/compare_transport_mean_shear.py --stations 3.5 --masks SurgeLF_PitchLF --regions core core_narrow --output-folder outputs/figures/transport_mean_shear_core
```

Rerender the default comparison from exported HDF5 and CSV files:

```powershell
python scripts/compare_transport_mean_shear.py --plot-only
```

`--stations` also accepts 1 and 4.75, provided the corresponding validated
stress and mean results are available. `--profile-half-width` controls the
lateral half-width of the central-strip profiles (default 0.1D).
`--stencils 1 2` compares gradients using one- and two-grid-spacing neighbours.
`--min-coverage` changes the plotting threshold, not the saved estimates.
Masks may also be selected for a moving case versus Static. The five-case
coordinate grid is retained even for pairwise comparisons so the grid does
not change with the mask.

## Existing inputs and validation

The inputs are `native/*.h5` in the earlier Reynolds-stress output folder and
the corresponding existing `mean.nc` files. No instantaneous velocity arrays
are reread or recomputed. Native stress provenance is validated by the earlier
loader. Each mean file must have matching coordinates, source file size and
shared valid-vector counts at the supported voxels. All ten default
case–station mean files passed with zero count discrepancy.

Mean streamwise velocity is divided by Uinf = 4 m/s, coordinates by the rotor
diameter, and velocity covariances by Uinf squared. Coordinates use x/u
streamwise, y/v vertical and z/w lateral. Mean and stress fields are linearly
aligned to the same grid, without extrapolation and with all contributing
source voxels valid.

## Gradients and fixed spatial support

Derivatives use a three-point quadratic central formula on the actual
coordinate spacing. A step of 1 uses the immediately adjacent samples; 2
uses samples two spacings away. Every intervening voxel must also be valid:
a wider stencil cannot jump across a missing sample. Boundaries and invalid
neighbourhoods remain undefined; no one-sided derivatives, gap filling or
additional smoothing is introduced.

For each comparison mask, the same locations must support both y and z
derivatives, every compared case and **all selected stencil widths**. The
intersection is fixed before comparing estimates. Thus the stencil-sensitivity
range is not caused by changing spatial coverage. Selecting a different
stencil set in a separate run may change support; consult the coverage table.

Mean deficit, gradients and all stress components are averaged on that same
mask. Requested-volume coverage is exported alongside the less restrictive
original stress coverage. Region means use clipped cell-volume weights. The
vertical profiles use the central strip |z/D| <= 0.1 and one 0.1D slab. Map
pixels require at least half the slab thickness to be supported; summary
tables retain the three-dimensional clipped-volume integral.

## Interpretation of the flux–shear diagnostic

In addition to directly plotting mean deficit, dU/dy, dU/dz and uv/uw, the
script computes the local products

`P_y = -R_uv * dU/dy`,

`P_z = -R_uw * dU/dz`,

`P_cross = P_y + P_z`.

These are evaluated separately for total, coherent and residual stresses,
and then spatially averaged. Multiplying region-averaged stress by
region-averaged shear would give a different and potentially misleading result.
Dimensionless values are normalized by Uinf cubed divided by D.

Positive P_cross indicates an aggregate down-gradient contribution relative
to the mean streamwise velocity; negative indicates a counter-gradient
contribution. This is the cross-stream mean-shear contribution associated with
the streamwise fluctuation energy, not full turbulent kinetic-energy
production. It omits streamwise normal-stress/gradient terms and terms involving
gradients of the other mean velocity components. Static has only a total
covariance, not an imposed-phase coherent/residual decomposition.

The alignment statistic is the volume average of P_cross divided by the
volume average of `sqrt(R_uv^2+R_uw^2)*sqrt((dU/dy)^2+(dU/dz)^2)`. It lies
between −1 and 1 and weights the local directional relation by stress and
gradient magnitude. It is not a Pearson correlation or an eddy-viscosity fit.

This analysis **does not calculate momentum-flux convergence**
`-dR_uv/dy-dR_uw/dz`, a complete momentum/energy budget, or a wake recovery rate.
Those are distinct quantities. A case having a larger positive P_cross at one
location does not establish that its wake recovers faster. The relationship
between mean shear and stress is a useful intermediate diagnostic; spatial
divergence and the remaining balance terms are needed for a recovery budget.
The broader distinction between stress directions and velocity-gradient
directions is also documented in this
[NASA/Stanford direct numerical simulation study](https://ntrs.nasa.gov/citations/19900066016).

## Coverage, shear-layer location and uncertainty

Derivative support is stricter than stress support. Near the upper edge of
these recordings, the observed vertical-shear maximum lies at the end of
the usable profile. `observed_shear_peaks.csv` flags such maxima explicitly.
They cannot establish the position or magnitude of the full upper shear-layer
peak. The core is much better supported, especially for the LF pair at 3.5D.

Profiles and summary figures omit coverage below 10%; this is only a display
rule. The small ranges in the summary figure show stencil-width sensitivity,
not confidence intervals. No new temporal-bootstrap uncertainty of the
stress–gradient product is computed here. Derivative-width agreement does
not remove measurement bias, temporal uncertainty or missing spatial regions.
Comparison masks are fixed within each station; differing spatial support
between stations prevents treating a change in their regional mean deficit
as a matched-volume recovery rate.

## Outputs

- `context_*.h5`: aligned mean, stress and gradient fields with fixed masks.
- `context_uv_*`, `context_uw_*`: cross-section maps of mean deficit, gradients
  and total/coherent/residual shear stress. Black contours mark deficit levels.
- `profiles_*`: mean-deficit, vertical-shear, uv and vertical stress–shear profiles.
- `flux_shear_*`: regional cross-stream stress–shear comparison and stencil range.
- `region_summary.csv`: all retained slab estimates and directional diagnostics.
- `vertical_profiles.csv`: central-strip profiles and represented coverage.
- `coverage.csv`: stress support versus gradient support.
- `observed_shear_peaks.csv`: observed vertical-shear maximum and edge flags.
- `manifest.json`: methods, source fingerprints and mean consistency checks.

Tests cover exact quadratic derivatives on a nonuniform grid, missing samples
inside wider stencils, local-product signs and covariance-partition closure,
and the distinction between interior and boundary-limited shear maxima:

```powershell
python -m pytest tests/test_compare_transport_mean_shear.py -q
```
