# Five-panel coherent wake figure

```powershell
python scripts/plot_wake_phase_maps.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --component u --plane-axis y --plane-value 0 --crop-fraction 0.1 --exclude-1-625d --min-valid-fraction 0.5
```

Saves PNG, PDF and settings JSON under `figures/wake_phase_maps` (override with
`--output-folder`). The top row shows the saved temporal component mean; the
remaining rows show the saved coherent component divided by U_inf at 0, 90,
180 and 270 degrees. The mean is not subtracted twice. Periodic linear
interpolation between phase-bin centres produces the requested angles without
a harmonic fit. Phase zero retains the saved reference: frequency-based phase
does not by itself establish a platform displacement maximum.

Use `--component v` or `--component w` to change both mean and coherent fields.
Override only the top panel with `--mean-component u`, `v`, `w`, or `mean-speed`.
The last option reads `mean_instantaneous_speed` from sibling `mean.nc`, the
temporal mean of instantaneous magnitude, not magnitude of temporal mean.
It requires that field to have been generated previously. The lower panels
remain the signed coherent component selected with `--component`.

`--plane-axis z --plane-value 0` selects the alternative centre plane. The
nearest measured coordinate is used and recorded in JSON. Default colormaps
are `magma` and `RdBu_r`; change them with `--mean-cmap` and `--phase-cmap`.
`--mean-limits MIN MAX` and `--phase-limit LIMIT` fix normalized colour scales.
All four phase panels share the same symmetric limits. White areas are missing
measurements; the fluctuation footprint requires sufficient valid samples at every phase.
The mean panel defaults to its own overall-time validity mask from `mean.nc`.
Use `--mean-mask shared-phase` to reproduce the original all-five-panel mask.
Zero coherent velocity is valid. The original phase products' sample-validity
rules are retained. Separate measurement volumes are cropped individually and
plotted without filling spatial gaps.

## Radial version

Add `--radial --radial-bin-width 25 --min-radial-cells 3`. This uses the
measured upper half-wake (`y >= rotor_y`), with radius measured from
`--rotor-y` and `--rotor-z` (both default zero). It is not a z=0 slice.
For each radial bin and x, at least three spatial cells must each have
strictly more than `--min-valid-fraction` valid samples in every saved phase
bin. These same cells are equally weighted at all phases. The mean uses
its own overall-time threshold and requires three cells too; use
`--mean-mask shared-phase` to restrict it to phase-qualified cells.
Counts are saved in JSON. Three contributing cells do not imply full
annular coverage. `--transverse-limits 0 0.6` now sets r/D limits.
