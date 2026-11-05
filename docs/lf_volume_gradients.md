# LF volume comparison and PitchLF decrease

Generated on 2026-10-09. Results are under
`outputs/figures/transport_valid_gt50/lf_volume_comparison/`.

## Reproduce

From the repository root:

```powershell
python scripts/compare_lf_volumes.py
```

This reuses validated >50% caches, prepares the two missing 1.625D references
and covariance caches when necessary, and runs the existing stress-gradient
and integration scripts. Previously generated four-volume figures are retained.
For subsequent runs from the prepared caches:

```powershell
python scripts/compare_lf_volumes.py --skip-preparation
```

To regenerate only the diagnostic figures/tables:

```powershell
python scripts/diagnose_lf_volume_gradients.py
python scripts/audit_lf_volume_overlap.py
```

The comparison uses LF-pair support, the SurgeLF reference grid at each volume,
strictly more than 50% valid velocity vectors, the existing phase-bin estimator
and both central derivative stencils. The older figures used a Static reference
grid cropped across five cases; the new comparisons consistently use the LF
pair across all five stations. Values therefore need not be identical away
from fully supported interior regions. No raw input files are modified.

## Figures

- `diagnostics/lf_volumes_comparison.png`: acquisition-specific colours for
  total vertical, coherent vertical and coherent lateral terms.
- `central_plane/integrated_gradients_interval_mean.png`: original multi-panel
  format, now including the 1.625D acquisition (dotted curves).
- `lateral_band/integrated_gradients_interval_mean.png`: companion lateral
  average over -0.2<z/D<0.2.
- `diagnostics/pitch_2.25D_decline_diagnostics.png`: original versus fixed
  downstream support; normalization check; coherent stress and gradient
  profiles; upper-strip component variances and signed normalized covariance.
- `diagnostics/overlap_common_grid.png`: overlapping recordings aligned to one
  grid and restricted to the same mask, for 1.9<x/D<2.0. Profiles display at
  least 90% axial coverage; integrated coverage is 93.9975%.

PNG, PDF and SVG versions are available. Numerical tables accompany each plot.

## Definition and comparison

Coordinates: x streamwise, y vertical, z lateral, normalized by D.
Gy = -(1/Ustar) d(Ruv/Uinf^2)/d(ystar), with Ustar=U/Uinf;
Gz is the corresponding Ruw derivative in z. Positive values are positive
contributions to the mean streamwise momentum equation. They are not the
measured recovery rate or a closed momentum budget.

All reported integrated terms here are observed integrals over 0<y/D<0.5,
divided by the full requested height 0.5, with 0.1D axial averaging. Missing
contributions are not estimated. Centre-plane and lateral-band averages must
be distinguished.

At x/D=1.65 in the 1.625D volume, centre-plane support is 100%:

| Case | Coherent Gy | Coherent Gz | Coherent Gy+Gz |
|---|---:|---:|---:|
| SurgeLF | 0.030899 | 0.010295 | 0.041194 |
| PitchLF | 0.039557 | 0.015260 | 0.054817 |

Both motions have substantial positive coherent contributions. Pitch's sum is
33% larger on the centre plane, but only 6.4% larger in the lateral-band average
(0.045446 versus 0.042725, 97.87% common coverage). The relative size is therefore
sensitive to lateral sampling. Pitch's centre-plane coherent Gy peaks near
x/D=1.65 within this acquisition; Surge's peaks near 1.55. These do not establish
the unique global peak location because adjacent recordings do not match fully.

## Why the 2.25D PitchLF term decreases

Between x/D=1.95 and 2.55 in this recording:

- Centre-plane coherent Gy decreases from 0.056583 to 0.021138 (63%).
- Centre-plane geometric derivative coverage decreases from 100% to 93.60%.
- Repeating with exactly the same y support at every retained x plane leaves
  88.86% of the requested height. Coherent Gy decreases from 0.062679 to
  0.019295 (69%); the wider stencil gives 0.061165 to 0.019728. This is not
  explained by the changing sampled interval or by the choice of these two
  stencil widths. Fixed-support values can exceed original-support values
  because excluded local contributions can be negative.
- On this fixed support, coherent My (before division by local Ustar) decreases
  from 0.027540 to 0.009065 (67%). Supported mean Ustar increases only from
  0.468809 to 0.490907 (4.7%). The U normalization is not the main source of
  the decrease. A mean-U ratio is a diagnostic, not an exact attribution of
  the locally weighted Gy integral.
- In the lateral-band average, coherent Gy also decreases, from 0.047207 to
  0.022259 (53%), while coverage improves from 81.50% to 87.27%.
- In the fixed-support upper strip 0.35<y/D<0.45 on the centre plane, coherent
  Ruv/Uinf^2 weakens from -0.009908 to -0.002905. The ratio of strip-averaged
  covariance to sqrt(strip-averaged Ruu times strip-averaged Rvv) changes from
  -0.809 to -0.255. Coherent Ruu decreases by about 18%, whereas coherent Rvv
  increases by about 6%. This describes a weaker signed u-v covariance relative
  to component amplitudes, not disappearance of all coherent motion.

The measured negative coherent shear-stress lobe in the upper wake becomes
shallower downstream, and the corresponding positive vertical-gradient lobe
weakens. That directly accounts for much of the plotted decrease. It does not
identify a unique physical cause: phase relationships, waveform changes,
spatial redistribution, and recording/processing differences have not been
separated. There is no demonstrated vortex-breakdown or conversion-to-residual
mechanism here. Gradient statistics have not been bootstrapped; the above
checks address support and stencil sensitivity, not sampling uncertainty.

## Overlap prevents a simple stitched interpretation

The independent 1.625D and 2.25D recordings overlap near x/D=1.95. The overlap
audit aligns all four LF recordings onto the SurgeLF_2.25D grid within their
geometric intersection, then uses one derivative mask across cases, volumes,
partitions and stencil widths. For 1.9<x/D<2.0, z/D=0, 0<y/D<0.5, common coverage
is 93.9975%:

| Case | Recording | Coherent Gy | Coherent Gz | Sum |
|---|---|---:|---:|---:|
| SurgeLF | 1.625D | 0.020662 | 0.008136 | 0.028798 |
| SurgeLF | 2.25D | 0.020959 | 0.014828 | 0.035787 |
| PitchLF | 1.625D | 0.031017 | 0.016247 | 0.047264 |
| PitchLF | 2.25D | 0.052978 | 0.004534 | 0.057512 |

Surge's vertical terms differ by about 1.4%; its lateral terms do not agree as
closely. Pitch's vertical term is about 71% larger in the 2.25D recording, while
its lateral term is smaller. The wider stencil retains the pitch vertical
mismatch (0.031209 versus 0.052097). Mean Ustar also differs for pitch (0.460249
versus 0.489044). The stress profiles themselves differ in the overlap. Both source files record
the same interpolation method, axes, gap limits (spatial 5, temporal 2) and
10 interpolation passes; there is no recorded difference in those settings.

Thus the pitch mismatch persists after harmonizing coordinates and masks;
it is not solely a display or spatial coverage issue. Its origin remains
unresolved. Finite-record variability, experimental repeatability, coordinate
registration and the underlying interpolation should be checked before treating
these independent acquisitions as one continuous downstream curve. It does not
invalidate the observed within-recording decrease, but limits a universal
physical interpretation of its magnitude and downstream location.

## Verification

Both new native covariance caches pass the existing energy/decomposition
consistency checks. All gradient and integrated coherent+residual closure checks
passed. Nineteen existing tests covering native covariance, alignment,
robustness, mean validation, gradients, integration and rerun settings passed.
The comparison and diagnostic plots were visually inspected.
