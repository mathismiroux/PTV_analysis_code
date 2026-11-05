# Q-region tracking pilot

From the repository root:

```powershell
python scripts/pilot_vortex_tracking.py
python scripts/review_vortex_pilot.py
```

The pilot uses original Static and SurgeLF exports in
`D:/binning64voxel75overlap_z0`, at 3.5D. The first command extracts a cached
plane, detects/tracks candidates, and generates tables and animations. The
second checks threshold persistence, spacing and component-coalescence flags,
creates visual review sheets, and replaces the overview animations/trajectory
figures with the threshold-persistent subset. Input exports are read-only.

No PitchLF file was found in this directory or the adjacent 75%-overlap
directory. This is a two-case feasibility pilot, not the intended complete
Static–surge–pitch comparison. Do not substitute the 50%-overlap full-volume
files for the missing case in this comparison.

The converted `allvar_invalidnan` folder is not used: its converter writes
`vorz` into `qcri` and `vory` into `swir`. Original Q and vorticity are distinct.
The pilot does not recompute Q. It uses exported omega_z for circulation.

## Selections and normalization

Defaults: first 2 s, every second native frame (200 Hz effective sampling),
nearest exported plane to z=0, and thresholds Q*=5,10,20. Actual plane location
is z/D=0.0050168 (z=6.02019 mm); no interpolation to exactly zero is performed.
D=1.2 m and Uinf=4 m/s. Coordinates are converted from mm; Q*=Q D²/Uinf²,
omega*=omega D/Uinf, and time*=t Uinf/D. Q/vorticity units are not explicitly
labelled in the raw exports. A sparse interior check of exported omega_z against
dv/dx-du/dy supports the assumed sign and scale but is not an instrument calibration.

Use `--start`, `--duration`, `--stride`, `--station`, `--cases`, `--thresholds`,
`--min-cells` and `--min-track-frames` for alternative pilots. Use a separate
output folder for a changed time selection, e.g.:

```powershell
python scripts/pilot_vortex_tracking.py --start 2 --duration 2 --output-folder outputs/figures/vortex_tracking_second_window
python scripts/review_vortex_pilot.py --folder outputs/figures/vortex_tracking_second_window
```

The review command currently targets Static/SurgeLF and Q*=5/10/20; its
cross-threshold rules assume those settings. Other detector settings can be
run with the first command and inspected in its CSVs.

## Detection and association

Q-positive components are separated by the sign of omega_z and labelled with
8-connectivity. The minimum size is six grid cells. This is a numerical size
filter, not six independent spatial measurements: 75% voxel overlap makes
adjacent cells dependent. Centres are Q-weighted centroids, not fitted vortex
cores. Circulation is integral omega_z dA over the detected component, using
cell areas; its nondimensional value is Gamma/(Uinf D).

Validity requires finite u,v,w,Q,omega_z and rejects vectors whose three
velocity components are all zero. Zero individual velocity components are
retained. Components within one grid cell of invalid data or touching the
domain edge are flagged. Sixteen consecutive analysed frames (75 ms span),
at least 0.04D streamwise displacement and no boundary contact are required
for a review candidate.

Centres are predicted using component-mean velocity. Association requires
mutual nearest predicted positions, matching vorticity sign, area ratio
between 0.25 and 4, and a displacement gate corresponding to 2 Uinf plus half
a grid spacing. Alternatives within a quarter grid spacing cause the link
to be rejected. No gaps are bridged. Tracks are component trajectories, and
changes in component shape can move their centroids without vortex translation.

## Threshold persistence and measurements

For each middle-threshold review track, same-frame/same-sign centres are
matched within 0.025D at each other threshold. At least 70% of its frames must
match a single track at each threshold. This is a transparent sensitivity
screen, not proof of identity. CSVs retain actual match fractions.
Convection slopes and circulation are also compared on matched time samples.

Spacing is the distance to the nearest downstream same-sign review track
within 0.05D vertically, at the same frame. It is a candidate pairing rule,
not tip-vortex identification. Whether both tracks pass the threshold screen
is exported. Repeated framewise pairs are not independent events.

## Component coalescence is not vortex merging

The first screen flags two same-sign parent masks whose velocity-advected
pixels each overlap a single child by at least 25%. The second screen checks
at least three shared parent-history samples, decreasing parent separation,
five child samples without boundary contact, area/circulation ratios within
0.5–2, and proximity of flags at other thresholds (within three frames and
0.03D). These are exploratory screening tolerances, not validated physical
merger criteria. Flags can repeat within one interaction and are not rates.

Q connectivity and vorticity-sign connectivity can change without two vortex
cores merging. Separate peaks may persist within one labelled component;
out-of-plane motion can also end a track. The visual review therefore remains
necessary, and the present pilot confirms no physical vortex mergers.

Outputs include cached planes, detections, track histories, matched-threshold
measurements, spacing, raw/screened coalescence flags, GIFs, PNG/PDF trajectory
figures and Q/vorticity review sheets. See the output README for findings.

```powershell
python -m pytest tests/test_pilot_vortex_tracking.py -q
```
