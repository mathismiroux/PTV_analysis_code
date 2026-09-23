# Surge–Pitch coherent component shares

```powershell
python scripts/plot_coherent_components.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-folder outputs/figures/coherent_components_lf
```

Use a new output folder. The script compares SurgeLF and PitchLF (2 Hz,
St=0.6), excluding 1.625D and the first/last 0.1D slab of every volume.
`--pod-run`, `--exclude-stations` and `--edge-slabs` override those selections.

The y-axis is `100 * mean(E_coherent,i) / mean(E_total,u+v+w)` for each
component i. The three curves for each case sum to its coherent/total fraction;
they are not percentages of coherent energy alone or of individual component
total energy. Coherent means the observed-count, in-sample phase-locked energy
used by the reference analysis, including all resolved phase waveform content.

Colors and markers match the Flow–Static component TKE plot: u blue circles
(`#0072B2`), v orange squares (`#D55E00`), w green triangles (`#009E73`).
Surge uses solid lines and filled markers; Pitch uses dashed lines and open
markers. Separate station segments are not connected.

The original `pod_energy_valid90/forcing_response/energy_maps.h5` products
provide the settings, masks, total energy and coherent energy for validation.
The script reads adjacent `interpolated_velocity.nc` records because the
saved maps lack component-resolved phase energy. It uses the original phase
bins, offsets and missing-vector policy, and reuses the existing group-sum
function. At every supported native voxel it verifies that component energies
sum to the original saved coherent and total energies.

Both cases are then aligned onto the cropped Surge grid without extrapolation.
Every contributing voxel must be valid; all three components and total energy
use the same intersection mask and clipped cell-volume weights. The transverse
window is the intersection of saved requested y-z windows. This comparison's
mask involves only SurgeLF and PitchLF, whereas the five-case plot intersects
all five cases, so averaged fractions can differ.

Outputs: `coherent_components.png`, PDF and SVG; a CSV with component energies,
percentages, totals and coverage; native component maps in HDF5; and a manifest.
