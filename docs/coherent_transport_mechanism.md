# Coherent velocity components and maps

```powershell
python scripts/explain_coherent_transport.py
```

Default regional comparisons cover LF surge and LF pitch at 2.25D and 3.5D,
using saved five-case and LF-pair weights for the original and narrower core.
Full-record and half-record temporal/phase means are independently refitted
from the existing cycle counts and velocity sums. Fixed voxel offsets cancel.
No instantaneous velocity files are read and no wake boundary is detected.

The default maps cover 3.5D. Options include `--stations`, `--map-stations`,
`--input-folder`, `--context-folder` and `--output-folder`. The context folder
contains the earlier mean-shear HDF5 results and their saved stress masks.
To make regional comparisons without maps, pass `--map-stations` with no values.
To regenerate figures using only exported CSV/HDF5 files:

```powershell
python scripts/explain_coherent_transport.py --plot-only
```

Regional phase curves export spatial means of coherent u and v, their RMS
amplitudes across space, and the spatial mean of the **local** product uv.
The product of spatial means is exported separately and is never substituted
for the local-product average. Cycle RMS values use local observed phase
occupancy. The signed alignment is <uv>/sqrt(<u²><v²>), where brackets average
local products over supported space and observed phase. It is not a fitted
physical phase lag or a correlation between regional-mean curves.

Q1/Q3 contributions have positive coherent uv and Q2/Q4 negative uv. Products
are classified locally before integration. They describe coherent velocities,
not instantaneous turbulence event counts. All velocities are normalized by
Uinf=4 m/s; products by Uinf². Case/half comparisons do not establish independent
experimental repeatability, and no new temporal confidence intervals are added.

Maps use the same cross-sectional coordinate grid as the saved context,
its LF-pair **stress** support, and the cached native voxels for the predefined
0.1D slab. All interpolation contributors must be cached and phase-supported
in both cases and all three selections. Their intersection remains fixed
for every panel. Linear interpolation follows the existing tensor-product
operator; no extrapolation is permitted. The local product is formed before
interpolation and axial averaging. A map pixel requires at least half the slab
thickness to be observed; this is a display rule, not confidence in missing data.

Only the original core is displayed. The chosen phase bins are uniformly spaced
(5.625°, 95.625°, 185.625°, 275.625°); they are not selected extrema. All 32 bins
are saved. Colour limits and arrow scale are fixed across cases and halves.
The top row overlays (w,v) vectors on full-record mean streamwise deficit;
the other rows show coherent u and local coherent uv with mean-deficit contours.
Vectors cannot depict u on a yz plane. The same mean background is used in
both half-record figures, so it is not a measurement of a moving wake boundary.
Mean source grids and vector counts are validated against native caches.

The phase origin is recording-relative. Comparing the same labelled phase
between cases does not imply the same platform position. The observed core
cannot establish whole-wake displacement or distinguish it uniquely from
deformation/local velocity changes.

Outputs: `phase_components.csv`, `component_summary.csv`,
`phase_maps_3.5D.h5`, `manifest.json`, four component figures and six map figures
in PNG/PDF. Full findings are in the output README.

```powershell
python -m pytest tests/test_explain_coherent_transport.py tests/test_compare_phase_transport.py -q
```
