# Combined case energy plot

Run from the repository root:

```powershell
python scripts/plot_case_energy.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-folder outputs/figures/case_energy_common_valid90
```

Choose a new output folder for each run. The script saves one four-panel figure
as PNG, PDF and SVG, plus `case_energy.csv` and a provenance `manifest.json`.
It uses existing `*/pod_energy_valid90/forcing_response/energy_maps.h5` products
from the reference energy-profile analysis; trial folders are excluded.
`--pod-run` selects another saved analysis explicitly.

All five cases are included by default, with the existing integrated-wake plot
palette: Static black, Surge LF blue, Surge HF pink, Pitch LF green, Pitch HF
orange. Legends show St=0.6 for LF and St=1.5 for HF, matching the existing
case-label convention. `--cases` selects a subset. Every retained station must contain each
selected case. No velocity statistics, PODs or interpolation products are rerun.

Defaults exclude the 1.625D volume and the first and last geometric slab of
each original volume, using the saved 0.1D slab definition. These are streamwise
edge exclusions; the transverse region is the intersection of the saved
requested y-z windows. `--exclude-stations` and `--edge-slabs` override these
defaults. Lines do not connect separate measurement volumes.

Saved energy maps are linearly aligned onto the cropped Static grid at each
station (the first selected case if Static is absent), using the existing
alignment helper without extrapolation. All contributing voxels must be valid.
The intersection of all case masks is used for every plotted energy at that
station. Existing clipped cell-volume weights and energy reductions are reused.
The common mask may vary downstream; the CSV records its volume
fraction. Requiring common support changes averages relative to the original
single-case plots, while using exactly the same underlying energy maps.

Panels run from top to bottom, then left to right: coherent energy, total
energy, coherent/total, and residual/total. Coherent means the
in-sample phase-locked energy, which sums to total with residual energy. Static
has no forcing phase reference, so only its total is shown. All energies sum
u, v and w; the saved maps do not contain component-resolved shares. Energy
units are (m/s)², assuming input velocities in m/s. Fractions are ratios of averaged
energies. Coverage is identical across cases and retained in the CSV.

For component-resolved coherent/total shares comparing Surge and Pitch at
St=0.6, see [the component comparison](coherent_component_comparison.md).
