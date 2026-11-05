# Plot the completed plane GPOD

From the PTV_code root:

```powershell
python scripts/plot_pooled_plane_pod.py --root outputs/pooled_planes_valid50_validated_modes100 --output outputs/pooled_plane_pod_figures
```

The command reads only the completed `pod.h5`; it does not read velocity sources or
recompute POD. Choose a new output directory for each run. Existing directories
are protected from overwriting.

To show all saved modes in energy heatmaps and change the modes inspected:

```powershell
python scripts/plot_pooled_plane_pod.py --output outputs/pooled_plane_pod_figures_all100 --display-modes 100 --selected-modes 1 2 3 5 7 9 --pair 3 5
```

`--selected-modes` controls spatial maps and downstream plots. `--pair` controls
phase comparisons for both LF and HF. These are explicit inspection choices, not
automatically inferred significant mode pairs. CSV phase90_modes ranks modes by
their contribution to phase-averaged energy if you want to choose other modes.

Other options: `--bins 32`, `--band-half-width 0.2` (Hz). LF and HF frequencies
retain the established 2 Hz and 5 Hz conventions.

Outputs include absolute/relative modal energy and changes from Static for each
volume, cumulative energy capture, phase-energy capture, forcing-band activity,
shared mode maps, phase-pair comparisons, downstream modal activity, local
Static-subspace capture, and Surge/Pitch similarity. Each figure is saved in PNG,
PDF and SVG. CSVs contain all saved modes, even when heatmaps display only 30.
`analysis.h5` stores per-dataset spectra, covariance and phase decomposition.
The generated README documents each figure's denominator and interpretation.

Reuse:

- `scripts/plot_modal_phase_energy.py`: phase partition, cycle-held-out prediction,
  plotting colors, CSV and figure export.
- `scripts/analyze_pooled_mode_activity.py`: covariance, Static-subspace projection,
  energy-ranked sets and modal-distribution overlap.
- `ptv_flow/pod_spectra.py`: full-record rectangular/Hann and Welch spectra.

All temporal processing remains separate per recording and plane. There are no
PSD joins between independent acquisitions. Phase zero is recording-based;
cross-case absolute platform phase alignment is not inferred. Selected-pair
relative harmonic phase is reported with the saved arbitrary mode-sign convention.

Validation:

```powershell
python -m pytest tests/test_plot_pooled_plane_pod.py tests/test_modal_phase_energy.py tests/test_pooled_mode_activity.py -q
```
