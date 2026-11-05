# Phase-resolved momentum transport comparisons

Run from the repository root:

```powershell
python scripts/compare_phase_transport.py
```

This compares SurgeLF, PitchLF, SurgeHF and PitchHF at the four retained
measurement stations. The default regions are the upper band and core, with
the five-case common mask and direct LF-pair mask. Both uv (vertical) and uw
(lateral) transport are exported. All existing input result files remain
unchanged.

## Inputs and reuse

The script uses the `cycles/*.h5` and `draws/*.h5` results from
`reynolds_stress_robustness.py`, and their matching native covariance maps.
These supply validated phase counts, velocity sums, fixed spatial weights and
the previous full-record total/coherent/residual estimates.

Those cycle caches did not retain velocity cross-products **by phase**.
On the first full run, the script extracts the missing uv/uw product sums from
the existing full-volume `interpolated_velocity.nc` files. It reads only the
spatial bounding box needed for the predefined slabs, then stores per-cycle,
per-phase, per-voxel products in a separate cache. It checks the sample counts
and velocity sums against the saved cycle results, and the phase-summed
products against the original cycle product sums. Subsequent comparisons
reuse this cache. This is not a rerun of PTV processing or interpolation.

The shared cache defaults to
`outputs/figures/phase_transport/phase_products`; use `--products-folder` to
choose another location. Provenance mismatches raise an error. Coherent-only
comparisons can run from the saved statistics without the velocity files:

```powershell
python scripts/compare_phase_transport.py --coherent-only --output-folder outputs/figures/phase_transport_coherent
```

The script deliberately uses the validated cycle frequencies (LF 2 Hz, HF
5 Hz), not arbitrary `phase_average_*.nc` files next to a velocity file.
During inspection, an HF folder contained `phase_average_2Hz.nc` with a 2 Hz
metadata value. Such a file does not define the required 5 Hz forcing phase.

## Useful CLI comparisons

Focus on vertical transport in LF surge versus LF pitch:

```powershell
python scripts/compare_phase_transport.py --cases SurgeLF PitchLF --masks SurgeLF_PitchLF --pairs uv --output-folder outputs/figures/phase_transport_lf
```

Check the original and narrower core near 3.5D, including block sensitivity:

```powershell
python scripts/compare_phase_transport.py --cases SurgeLF PitchLF --stations 3.5 --regions core core_narrow --masks SurgeLF_PitchLF --pairs uv --block-cycles 1 2 4 --output-folder outputs/figures/phase_transport_core
```

Compare lateral transport on the two sides of the wake:

```powershell
python scripts/compare_phase_transport.py --regions negative_z positive_z --pairs uw --output-folder outputs/figures/phase_transport_lateral
```

Skip bootstrap intervals for a faster exploratory comparison:

```powershell
python scripts/compare_phase_transport.py --replicates 0 --output-folder outputs/figures/phase_transport_quick
```

Regenerate plots from an existing comparison without reading velocity,
sufficient-statistic or product caches:

```powershell
python scripts/compare_phase_transport.py --plot-only --output-folder outputs/figures/phase_transport
```

`--plot-only` restores the analysis settings from the saved manifest. To
change cases, regions or masks, run the comparison command instead. Use a
separate output folder to preserve an earlier comparison. See `--help` for
all selections. The available slab centres are x/D = 0.95, 2.25, 3.45 and
4.75; `--stations` selects their nominal station labels 1, 2.25, 3.5 and 4.75.
Arbitrary downstream slices require additional cycle statistics and are not
silently substituted. Spatial weights and Uinf = 4 m/s match the prior
Reynolds-stress comparison.

## What the phase curves mean

At each native voxel, decompose velocity as

`u(t) = U + u_tilde(phi) + u_residual(t)`.

The temporal mean U and the phase-bin mean are computed from the same valid
velocity vectors as the earlier stress analysis. For uv, three separate
quantities are plotted:

- **Coherent:** `C_uv(phi) = u_tilde(phi) * v_tilde(phi)`.
- **Residual:** `R_uv(phi) = mean(u_residual * v_residual | phi)`.
- **Total fluctuation transport:**
  `T_uv(phi) = mean((u-U)*(v-V) | phi) = C_uv(phi) + R_uv(phi)`.

The same definitions apply to uw. "Total" here refers to fluctuating transport;
it excludes mean advection and the mean–coherent cross terms in the full
instantaneous advective flux `u*v`. A product of phase-mean velocities alone
does not measure residual stress. The separation of organized motion from
background stress follows the distinction discussed by
[Reynolds & Hussain (1972)](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/mechanics-of-an-organized-wave-in-turbulent-shear-flow-part-3-theoretical-models-and-comparisons-with-experiments/0D38C5E7F34321F377672DC4749D0664).

Products are formed at each voxel **before** spatial averaging. Multiplying
two region-averaged velocities would lose transport when opposing motions
cancel spatially. Native products are spatially integrated with the transpose
of the previous interpolation operator, preserving the exact fixed-mask
comparison. Every phase uses the same spatial support.

The phase curves show the supported-volume average at each phase. To recover
the earlier cycle-averaged stresses exactly, each voxel's phase product must
be weighted by that voxel's observed phase fraction `n_phi / N`. These
occupancy-weighted contributions are also exported; their sum is checked
against the previous total, coherent and residual stresses. An unweighted
average of 32 plotted phase values need not close when missingness changes
phase occupancy. No residual stress is synthesized by subtracting a phase
curve from a single cycle-average total value.

## Coherent velocity-sign quadrants

The quadrant figures classify the **local coherent velocities**, not
instantaneous turbulence events:

| Quadrant | u_tilde | v_tilde | uv contribution |
|---|---|---|---|
| Q1 | positive | positive | positive |
| Q2 | negative | positive | negative |
| Q3 | negative | negative | positive |
| Q4 | positive | negative | negative |

At the upper wake boundary, Q2 describes lower-streamwise-speed coherent
motion upward and Q4 describes higher-streamwise-speed coherent motion
downward, relative to the local temporal mean. Both contribute negative uv.
They should not be described as measured instantaneous ejection/sweep event
frequencies. For uw the second sign is lateral w, not vertical v.

Signed cycle contributions sum to the coherent stress. The exported
`net_to_gross_ratio` is absolute net coherent stress divided by the sum of
absolute contributions classified locally over space and phase. Values near
zero indicate cancellation between opposing contributions; they do not
necessarily indicate weak coherent motion. Q2/Q4 fractions refer only to the
negative coherent contribution.

## Phase origin and uncertainty

The default axis is the saved recording phase, derived from frequency and
timestamps. It is not verified against platform displacement, velocity or
pitch angle. Do not interpret differences between the coloured curves' phase
locations as a physical lead/lag between cases, or infer convection delays
between separate acquisitions. Cycle means and cancellation measures do not
depend on this arbitrary phase origin.

If calibrated offsets become available, supply a JSON mapping such as:

```json
{"SurgeLF_1D": 35.0, "PitchLF_1D": -12.0}
```

Then run with `--phase-offsets-json path/to/offsets.json` and a meaningful
`--phase-reference-label`. Keys match `Case_stationD`; a case-wide key such
as `SurgeLF` is a fallback. The displayed phase is
`(saved_phase + offset_degrees) mod 360`. Offsets relabel the existing bins;
they neither rebin samples nor establish synchronization by themselves.
CSV files retain both the original and displayed phase.

Default bands use 1,000 moving-block resamples of two consecutive motion
cycles: 1 s for LF, 0.4 s for HF. Each draw refits both overall and phase means
and reconstructs coherent, residual and total transport. The entire spatial
field is resampled together. An empty phase bin causes an error rather than
a changing spatial mask. Multiple `--block-cycles` values export separate
interval columns; figures show the first supplied length.

Bands are pointwise 95% percentile intervals, not simultaneous bands or
independent-experiment reproducibility. Phase-fit bias, systematic measurement
error and unobserved spatial regions are not removed. Peak/trough phase bins
are descriptive extrema; their selection is not a statistical test. Curves
with less than 10% coverage are omitted and 10–50% coverage is dashed. These
are display conventions, not confidence thresholds. No Static phase curve
is invented because Static has no imposed motion cycle.

## Outputs and tests

`phase_transport.csv` contains phase curves, count-weighted cycle contributions,
coherent component means and pointwise bounds. `cycle_summary.csv` contains
cycle stresses, coherent quadrants, cancellation measures and descriptive
extrema. `manifest.json` records inputs, settings, phase offsets and closure.
Figures are saved as PNG, PDF and SVG. The `decomposition_*` figures put each
case in a separate row to distinguish its coherent and residual phase curves.

With lower temporal coverage, a voxel can have samples in every phase bin over
the complete recording but lack a bin in a bootstrap resample. The full-record
estimate still requires every bin. For bootstrap draws, an empty bin invalidates
the entire affected region/draw on its unchanged spatial support. No voxel is
dropped, no phase value is imputed, and no failed draw is replaced. If any draw
is invalid, that region's phase uncertainty bounds are NaN rather than percentiles
conditional on successful draws. Full-record curves remain available.
`cycle_summary.csv` reports `L*_valid_draws`, `L*_requested_draws`, and
`L*_interval_status`. This limitation concerns phase-conditioned curves; the
cycle-integrated covariance bootstrap can allow zero-occupancy phase bins,
whose contribution to its observed-count-weighted integral is zero.

Numerical tests check unequal phase occupancy, local products despite spatial
cancellation, arbitrary velocity-origin shifts, quadrant closure and an
explicit raw-sample calculation of phase-conditioned total/residual transport
after cycle resampling with missing vectors:

```powershell
python -m pytest tests/test_compare_phase_transport.py -q
```
