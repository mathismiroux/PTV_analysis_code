# Spatial sensitivity and uncertainty of Reynolds shear stresses

Run after `plot_reynolds_shear_stresses.py` has produced all 20 native caches:

```powershell
python scripts/reynolds_stress_robustness.py
python scripts/plot_reynolds_stress_robustness.py
```

The default output is `outputs/figures/reynolds_shear_stresses/robustness`.
Raw velocity, energy and original stress products are read-only. This analysis
uses the full-volume 50%-overlap data. It does not depend on Q criterion.

## Spatial comparisons

Every retained 0.1D slab is evaluated on the five-case common mask, each moving
case's intersection with Static, and the direct SurgeLF–PitchLF intersection.
Each contrast therefore compares the same spatial locations. Comparing two
different moving-versus-Static pairs is not a direct surge–pitch comparison:
their spatial supports can differ. Individual and leave-one-case-out coverage
are exported separately to diagnose which case limits shared support.

All comparisons use the same Static coordinate grid, cropped to the common
geometric extent, with the existing conservative linear alignment: every
contributing source voxel must be supported. Fixed coordinates isolate mask
sensitivity from changes in grid interpolation. Coverage divides represented
cell volume by the entire requested rectangular volume, including its missing
portion. Missing observations are never inserted as zero stress.

The original four regions are retained. Three specified alternatives test
whether results depend on the selected position and width. Coordinates use
y/v vertical and z/w lateral, in rotor diameters:

| Region | y/D | z/D |
|---|---|---|
| Upper band | 0.35 to 0.65 | −0.20 to 0.20 |
| Upper narrow | 0.40 to 0.60 | −0.10 to 0.10 |
| Lower shifted band | 0.25 to 0.45 | −0.20 to 0.20 |
| Core | 0 to 0.25 | −0.20 to 0.20 |
| Core narrow | 0 to 0.15 | −0.10 to 0.10 |
| Negative z | 0 to 0.50 | −0.23 to −0.10 |
| Positive z | 0 to 0.50 | 0.10 to 0.23 |

The shifted/narrower regions measure different locations. Agreement is useful
sensitivity evidence; disagreement may reflect real spatial structure. The
lower shifted band is not a replacement measurement of an unobserved upper
shear layer. The lateral regions assess uw as well as uv.

## Temporal uncertainty

Uncertainty is calculated at one **preselected** 0.1D slab per station: the
retained centre nearest the nominal station, choosing upstream in a tie. This
gives x/D = 0.95, 2.25, 3.45 and 4.75. Spatial sensitivity is available for all
retained slabs, but the intervals are not continuous downstream confidence
bands. No slabs are selected by effect size or apparent significance.

At each station and case, the complete velocity record in the contributing
native voxels is read once. Per-cycle, per-phase-bin counts, three velocity
sums and uv/uw product sums are cached. The original full-record estimate must
match the existing native covariance maps before bootstrapping is accepted.

For periodic records, non-circular moving blocks of 1, 2 and 4 consecutive
forcing cycles are sampled with replacement. Concatenation is truncated to
the original record length in cycles: 20 LF cycles at 2 Hz or 50 HF cycles at
5 Hz. Thus LF blocks span 0.5, 1 and 2 s; HF blocks span 0.2, 0.4 and 0.8 s.
Static is segmented into 0.1 s units and resampled with the same physical block
durations as the moving case being compared. Static has no phase decomposition.

Each of 1,000 draws resamples the entire spatial field with one temporal
multiplicity vector, preserving spatial dependence. At every native voxel,
the overall mean, phase-bin means, total covariance, coherent covariance and
residual covariance are recomputed from the resampled sufficient statistics.
The residual remains total minus coherent. The original count-weighted phase
partition is retained; unobserved phase bins in a draw have zero observed
weight. An empty whole voxel record raises an error rather than changing
spatial support.

The fixed spatial weights are the transpose of the original interpolation
operator applied to the region weights. Consequently the calculation is
equivalent to computing native stress maps, aligning them and integrating
over the fixed mask in every draw. It does not mix spatial mean differences
into the covariance and does not assume independent voxels.

Different cases and acquisitions are resampled independently. Differences
are calculated from bootstrap draws of both cases, including Static. Static
total stress is compared with moving total stress or moving residual stress;
it is not relabelled as a known turbulent residual. The latter contrast has
the explicit CSV quantity `residual_uv_minus_static_total` (and uw equivalent).

Reported bounds are pointwise 2.5th and 97.5th percentiles, with the original
estimate and bootstrap median also retained. The two-cycle plot is accompanied
by a block-length sensitivity plot; no length is chosen to obtain a preferred
answer. Longer blocks do not guarantee wider intervals in short records.
The seed is deterministic and case-specific. The numerical tests compare a
resampled partition against an explicit refit of duplicated raw observations
with missing vectors and different spatial means, and verify the interpolation
transpose and block-length bookkeeping.

## What these intervals mean

They describe variability supported by these individual records under the
moving-block assumption. They do not measure reproducibility across independent
experiments, measurement-systematic uncertainty, interpolation error, or the
missing portion of a spatial region. The in-sample phase partition can absorb
some random variability; bootstrapping does not remove that phase-fit bias.
There are only 20 LF cycles, and longer dependencies may exceed the block
lengths checked here. No stationarity or temporal independence is established
by a narrow interval. An interval excluding zero is a pointwise descriptive
result, not a family-wide significance claim across all regions and stresses.

Plots omit regions below 10% coverage and show 10–50% coverage with open
symbols; these are display rules, not statistical reliability thresholds.
The CSV retains even very small-coverage estimates. Conclusions should be
qualified by represented coverage even if the temporal interval is narrow.

## Products

- `spatial_sensitivity.csv`: all-slab stresses by region, mask and case.
- `support_diagnostics.csv`: individual, common, pairwise and leave-one-out coverage.
- `uncertainty.csv`: point estimates, percentile bounds, medians and contrasts
  for each tested block length, including both uv and uw.
- `contrast_block_summary.csv`: whether a contrast retains its direction
  across tested block lengths. Extreme endpoints are a sensitivity summary,
  not a new combined confidence interval.
- `cycles/*.h5`: sufficient statistics with source and estimator provenance.
- `draws/*.h5`: reduced resampled averages, fixed weights and original estimates.
- `manifest.json`: region definitions, slab selection and method limitations.
- Eight figure sets in PNG, PDF and SVG: coverage, omitted-case coverage gains,
  uv/uw mask sensitivity, uv/uw uncertainty, uv region sensitivity and uv block
  sensitivity.

The scripts reject stale source/reference caches and changed estimator or
spatial-weight settings. Unchanged reruns reuse saved draws. Use a separate
output folder to retain an earlier run with different settings.
