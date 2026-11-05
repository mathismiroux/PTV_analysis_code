# Numerical completion of the Results text

The completed text is in `Results_text_completed.tex` and the identical `Results_text_completed.txt`. Existing figure references and placement comments are retained. The original pasted text and PowerPoint are unchanged.

## Sources checked

Only the first 16 slides of `Results_paper.pptx` were inspected. The streamwise-deficit figures were selected, not the mean-instantaneous-speed alternatives on slides 7, 9 and 12, or the older plots on slides 10 and 13.

| Slide | Figure | Numerical source under the experiment's `figures` folder |
|---|---|---|
| 4 | Streamwise radial deficit maps | `radial_wake_deficit/5/radial_wake_deficit_run.json` and its referenced CSV |
| 5–6 | Continuous/binned deficit cross-sections | `wake_deficit_yz/above_y0_8slices` and `wake_deficit_yz/above_y0_8slices_binned` |
| 8 | Streamwise radial line profiles | `plane_profiles_thirds_004/radial_wake_deficit_profiles_data.csv` |
| 11 | Annular-area-weighted streamwise deficit | `rotor_radial_deficit_integrated/from_radial_5/integrated_wake_deficit.csv` and its run JSON |
| 15 | TI cross-sections | `turbulence_intensity_yz/above_y0_8slices_autumn_RdBu/turbulence_intensity_yz_combined.json` and NPZ |
| 16 | Radial TI profiles | `radial_turbulence_intensity_profiles/radial_turbulence_intensity_profiles.csv` and JSON |

The embedded images on slides 5, 6, 8, 11, 15 and 16 were matched exactly, by decoded RGB pixel hashes, to these saved figure images. Slides 15–16 had no commands in their notes; image matching identifies their sources unambiguously.

## Definitions and numerical choices

- Selected near-wake slice: x/D = 0.8783083089192708. Selected final line-profile slice: x/D = 4.892475179036459. The final integrated location is farther downstream, x/D = 5.121824951171875; these are distinct samples.
- Radius is measured about y=z=0, with D=1200 mm. Radial bins have width 25 mm. Positions in the text are bin centres, not fitted maxima or continuous peak estimates.
- The downstream near-axis comparison uses the first bin centre, r/D=0.0104166667, not r=0.
- The specified TI inner interval 0.20<=r/D<=0.30 is an explicit reporting choice. The final-volume inner-wake comparison uses 0<r/D<=0.30. Neither interval is presented as an independently fitted wake boundary.
- The deficit outer interval approximately 0.45–0.61 describes the conspicuous positive differences, not a threshold-defined interval containing all changes. The text explicitly acknowledges inner-wake reductions.
- All differences are calculated before rounding. Deficit and TI values are reported to four decimal places; positions generally to three decimals; relative percentage reductions to two decimals. TI is a fraction, and TI differences are absolute fraction changes, not relative percentages.
- The TI field is sqrt(mean((u-mean(u))^2))/abs(mean(u)), with population RMS about the temporal mean. Annular TI profiles average this local ratio. Coherent and residual fluctuations are both included.
- The integrated deficit is sum(delta_i * (r_outer_i^2-r_inner_i^2)/R^2), R=D/2, over 24 bins. The measured upper-half annular means are used with full normalized annular weights. This assumes representativeness of the incompletely sampled annuli. A normalized half-annulus weighting gives the same weights; neither is a direct full-disk measurement.
- All required bins must be finite. Missing bins cause rejection of that x point; no missing-bin filling or partial-area renormalization is used. Case-specific voxel coverage is retained: the implementation does not create a common angular/voxel mask. All 640 saved integrated values were checked against recalculation from the source radial CSV.

## Necessary changes to the draft's wording

1. Distinguished the largest reduction anywhere in a near-wake profile (Surge LF, -0.0396 at r/D=0.552) from the largest reduction at the static peak radius (Pitch HF, -0.0191 at r/D=0.365).
2. Replaced the unsupported assertion of common spatial support with the actual common radial-bin geometry and case-specific measured coverage.
3. Qualified downstream decrease as a general trend: small local increases exist in every case after the first volume.
4. Separated the largest LF-surge separation (final volume) from the largest LF-pitch separation (start of the second volume).
5. Corrected the final case ordering: Surge HF (0.2395) is slightly below Pitch LF (0.2413); Pitch HF (0.2796) is slightly above static (0.2767).
6. Qualified the final-volume TI statement: Pitch HF has a small positive inner-wake difference (+0.002858 at x/D=4.6401835124, r/D=0.28125), so not every moving case is lower at every inner-wake radius.

`numerical_audit.json` and `numerical_audit.csv` retain 54 unrounded values, their calculations, absolute source paths and original CSV rows. Run `python artifacts/numerical_gap_fill/extract_numbers.py` from the repository to reproduce that audit.

