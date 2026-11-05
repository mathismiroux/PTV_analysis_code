# LF transport robustness audit

This audit tests the previously identified LF surge–pitch contrast at 2.25D
and 3.5D. It uses the existing five-case and LF-pair masks, original and
narrower cores, and lower/upper bands. It does not estimate wake recovery.

From the repository root:

```powershell
python scripts/compare_transport_mean_shear.py --regions core core_narrow upper_lower upper_band --output-folder outputs/figures/transport_robustness_audit/shear
python scripts/audit_transport_robustness.py
```

The first command extends the existing mean-shear comparison to the narrower
core, using the same mask rules and native results. The second directly reuses
saved spatial weights and cycle sufficient statistics in
`outputs/figures/reynolds_shear_stresses/robustness`. No instantaneous velocity
files are reread and no wake boundaries are detected. Original results remain
unchanged. CLI options allow different input/output folders, a shear-results
folder and selected stations; the existing LF cycle caches are required.

Existing 1, 2 and 4-cycle bootstrap contrasts are exported with their original
pointwise 95% intervals. The extrema across these intervals are a block-length
sensitivity summary, not a newly constructed confidence interval.

New temporal diagnostics refit the mean and phase mean in four disjoint
5-cycle windows and two disjoint 10-cycle windows. At 2 Hz these are 2.5 s
and 5 s windows. Entire spatial fields are processed together using saved
weights. Reconstructed full-record estimates must match the existing cache;
total = coherent + residual is checked for each window.

Windows are not established independent replicates. The two cases are separate
recordings, so no same-index window pairing is assumed. `window_contrasts.csv`
reports the range of *all* pitch-window minus surge-window combinations within
each chosen window length. This is descriptive, not a confidence interval or
a significance test. Overlap does not refute a full-record mean contrast;
separation does not establish experimental reproducibility. Short-window
refitting can change phase-fit bias and removes each window's mean separately.
Window estimates therefore need not average to the full-record covariance.

If any supported voxel lacks a phase bin within a window, that design/window
is undefined. Its spatial mask is not shrunk and no phase is filled. Affected
weight and validity are exported. Any incomplete set of windows has an
undefined all-pairs difference range and `complete_windows=False`.

Mean-shear checks use local products `-Ruv*dUdy - Ruw*dUdz`, then average
spatially. Both derivative widths share support, and both masks are checked.
Their signs describe a contribution associated with streamwise fluctuation
energy. They do not establish momentum-flux convergence or a complete energy
budget. No temporal confidence interval of the stress–gradient product is
computed; uncertainty of stress alone cannot supply that interval.

Outputs include contrast intervals, block-length summaries, chronological
windows, unpaired window ranges, selected-slab shear values, shear sign
sensitivity, source fingerprints and four PNG/PDF figures. The result report
is `outputs/figures/transport_robustness_audit/README.md`.

Validation:

```powershell
python -m pytest tests/test_audit_transport_robustness.py tests/test_reynolds_stress_robustness.py tests/test_compare_transport_mean_shear.py -q
```
