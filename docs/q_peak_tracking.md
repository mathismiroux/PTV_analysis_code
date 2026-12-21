# Tracking local Q peaks

```powershell
python scripts/track_q_peaks.py
```

Defaults cover Static and LF surge at 1D, 1.625D, 2.25D and 3.5D, using the
existing two-second plane caches. Outputs are separate under
`outputs/figures/q_peak_tracking`; earlier region-based results are preserved.
No raw velocity reread or Q recalculation is required. Source fingerprints in
the cached planes must still match the original exports.

## Detector

1. Detect topographic local maxima of Q with minimum prominence h=2 in
   Q*=QD²/Uinf², using h-maxima reconstruction. No smoothing is applied.
2. Retain peaks above each absolute threshold Q*=5,10,20.
3. Represent a flat maximum once. Suppress weaker maxima closer than 0.023D
   to a stronger one, approximately two grid spacings in these exports.
4. Track the location of the maximum on the native grid, not a region centroid.
   No sub-grid localization is claimed. The local omega_z sign is retained.

Prominence describes how far a maximum rises above the saddle connecting it
to a higher maximum; it is different from its absolute Q value. The h-maxima
operation suppresses small topographic fluctuations without selecting an
arbitrary percentage of the detections. The settings remain analysis choices,
not a calibrated noise or physical-resolution threshold.

## Association and region measurements

The existing predictive, mutual-nearest association is reused: peak velocity
predicts the next position, the vorticity sign must match, distance/ambiguity
gates remain unchanged, and no gaps are bridged. Basin area ratios no longer
control association. This prevents changes in an enclosing Q region from
automatically breaking a peak identity.

Marker-based watershed partitions the sign-separated above-threshold Q regions
between detected peaks. These basins are used only for size and circulation.
A basin below six cells receives undefined circulation but its maximum remains
a detection. Basin edge contact is recorded separately. A peak is boundary-
flagged if its own grid neighbourhood touches missing data/domain edges.
Consequently review-track eligibility differs from the old detector, which
discarded small regions and flagged contact anywhere on the region.

The existing minimum 16-frame duration, 0.04D displacement and no peak-boundary
contact requirements define the review-track subset. Cross-threshold matching
uses the same 0.025D proximity and 70% single-track agreement at each other
threshold as before. These are still candidate identities, not verified
three-dimensional vortex tubes. Grid jitter, competing peaks, sign changes
and disappearing maxima can fragment trajectories.

Circulation remains a threshold-/partition-dependent basin integral of omega_z;
it is not total vortex circulation. The old coalescence screen is deliberately
not run on watershed basins. A maximum disappearing or two basins joining does
not establish merging. The existing streamwise-order exchange screen is
exported as a candidate diagnostic only; it does not establish leapfrogging.

## CLI and figures

```powershell
python scripts/track_q_peaks.py --stations 1D
python scripts/track_q_peaks.py --render-only
python scripts/track_q_peaks.py --stations 1D --prominence 1 --no-animation --output-folder outputs/figures/q_peak_sensitivity/prominence1
python scripts/track_q_peaks.py --stations 1D --prominence 4 --no-animation --output-folder outputs/figures/q_peak_sensitivity/prominence4
```

`--separation` changes the minimum peak separation in D; use another output
folder for alternatives. `--cache-root` points to the parent containing the
existing per-volume pilot folders. `--no-animation` retains the comparison
snapshot and tables while skipping GIF generation. `--render-only` regenerates
PNG/GIF figures from the saved CSVs and plane caches without rerunning detection
or changing analysis tables; it does not require the original raw exports.

Comparison animations place the old connected-region detector on the left
and peak detector on the right using the same Q background. Every detection
is circled, including short tracks. All currently active peak tracks have IDs and trails covering the previous
25 analysed frame intervals (125 ms at the default sampling). Cyan denotes
other tracks; lime highlights threshold-persistent tracks. New tracks begin
as circles with no history; ended tracks disappear. These remain candidate
identities, not confirmed vortices.
The animation uses every fourth analysed frame; all 400 frames enter tracking.

Each station exports detections, tracks, threshold matches, persistent tracks,
overtaking candidates, PNG/GIF comparisons and a manifest recording changes
and settings. Sample sizes/counts should not be compared between detectors
as physical populations because both localization and eligibility changed.

Tests check separation of two maxima in one connected region, explicit
prominence/separation controls, retaining a small-basin peak without inventing
circulation, and the existing tracking/interaction checks:

```powershell
python -m pytest tests/test_track_q_peaks.py tests/test_pilot_vortex_tracking.py -q
```

## Filtered 1D inspection over ten seconds

```powershell
python scripts/preview_filtered_q_peaks.py --threshold 60 --min-y 0.3 --duration 10 --output outputs/figures/q_peak_1D_Q60_y030_10s
python scripts/plot_peak_order_exchanges.py --source outputs/figures/q_peak_1D_Q60_y030_10s
```

The preview command extracts the nearest z=0 plane from the original Static
and SurgeLF 1D exports into a separate cache, checks recording coverage, and
analyses every second native frame. The original recordings have 4,000 frames
from 0 to 9.9975 s; the ten-second run uses 2,000 frames through 9.995 s.
The peak-height filter `y/D > 0.3` is applied after full-plane detection and
before association. The absolute threshold is `Q* >= 60`; prominence and
separation remain 2 and 0.023D. All selected peaks participate, including
short or boundary-contact segments. There is no cross-threshold persistence
classification in this inspection.

Each GIF displays every second analysed frame at 10 fps: 1,000 display frames
and 100 seconds of playback, with 200 ms trails. GIF encoding streams frames
to avoid retaining the entire animation in memory. `--render-only` reuses
saved detections; retain the same selection settings when using it.

The comparison command exports x(t) plots, readable two-second windows for
long recordings, candidate crossing tables, and example x(t), y(t) and x–y
paths. Circles indicate crossings of pairs with matching vorticity sign,
at least 16 shared samples and separation reaching both sides of ±0.02D.
These are exploratory projected order exchanges, not validated leapfrogging
events. Counts are conditional on visibility and track selection, not
independent-event rates. Crossing brackets, vertical separation and boundary
contact are included in the CSVs.

## Other cases at 1D

`preview_filtered_q_peaks.py --cases` accepts Static, SurgeLF, SurgeHF,
PitchLF and PitchHF. The current default source directory contains only
Static and SurgeLF. Point `--source-folder` to a directory with the original
matching `Case_1D__*allvar*.nc` exports for other cases. Keep spatial processing
and exported variables consistent across the comparison; do not use the
converted `allvar_invalidnan` files whose Q field is incorrectly mapped.

For example, replace the placeholder source path below before running:

```powershell
python scripts/preview_filtered_q_peaks.py --cases Static PitchLF --duration 10 --threshold 60 --min-y 0.3 --source-folder "D:/path/to/original_exports" --output outputs/figures/Static_PitchLF_1D_Q60_10s
python scripts/plot_peak_order_exchanges.py --source outputs/figures/Static_PitchLF_1D_Q60_10s --cases Static PitchLF
```

Append `--dry-run` to the first command to check all source paths without
processing. Substitute `SurgeHF` or `PitchHF` in the case arguments and use a
separate output directory. The extraction command can process more than two
cases together; the plot command selects exactly two, in left-to-right order.
When `--cases` is supplied to the plot command, comparisons go into
`order_exchanges_LEFT_RIGHT` inside the source directory. `--output` overrides
that plot destination. Cases without screened crossings still produce a
comparison and an empty crossing table.

## Interactive tracking review

Use `--station` on the extraction command to select a different volume, e.g.
the same ten-second Static–LF surge analysis at 1.625D:

```powershell
python scripts/preview_filtered_q_peaks.py --station 1.625D --cases Static SurgeLF --duration 10 --threshold 60 --min-y 0.3 --fps 10 --output outputs/figures/q_peak_1.625D_Q60_y030_10s
python scripts/plot_peak_order_exchanges.py --source outputs/figures/q_peak_1.625D_Q60_y030_10s
python scripts/review_peak_tracks.py --source outputs/figures/q_peak_1.625D_Q60_y030_10s --case SurgeLF
```

Supported station labels are `1D`, `1.625D`, `2.25D`, `3.5D` and `4.75D`.
The plotting and review commands read the station from the output manifest.
Each station has its own tracks and annotations; reviewed identity links from
one volume must not be transferred to another. The same height selection is
in global y/D coordinates, not relative to a fitted wake centre.

Open the saved ten-second results in a desktop window:

```powershell
python scripts/review_peak_tracks.py --source outputs/figures/q_peak_1D_Q60_y030_10s --case SurgeLF --time 1.025
```

The case dropdown lists every case in the source manifest. The two linked
panels show Q* and signed omega_z* on the cached central plane, with the actual
z/D displayed. Colours identify tracks (colours are reused); larger markers
and thicker trails identify selected IDs. The viewer reads one cached frame
at a time and shows the existing detections without rerunning or editing them.

- Left/right arrows step one analysed frame (5 ms for the current run).
  Up/down arrows step forward/back ten frames. Home/End jump to the ends.
- Drag the time slider or enter seconds beside **Go**. Space toggles slow
  playback (one analysed frame per 100 ms).
- Scroll over either plot to zoom about the pointer. Both views share zoom
  and pan; the toolbar also supports rectangle zoom and pan. Frame changes
  preserve the view. **Full plane** restores the full spatial extent.
- With toolbar pan/zoom turned off, click a peak to select or deselect its ID.
  Select both IDs for a suspected swap, or click empty space to mark the
  location of a missed peak. Selection persists as you step through time;
  the sidebar reports when a selected ID is absent from the current frame.
- Choose a flag category, enter a note, and click **Save flag** (or press F
  while the plot has keyboard focus). Flags can also record correctly tracked
  passages. Arrow keys edit text normally when a text entry has focus.
- Double-click a saved flag to return to its frame and selected IDs. The list
  shows flags for the current case and exact saved tracking dataset.
- **Previous/Next crossing** selects the corresponding pair and jumps to its
  crossing time, when crossing tables are available in `order_exchanges*`.

Flags are saved immediately to `SOURCE/review/flags.sqlite3` and mirrored to
`SOURCE/review/flags.csv`. They include case, analysed frame, physical time,
plane, selected IDs, optional clicked location, category and note, plus source
provenance and a detection-file hash. These are review annotations, not automatic
track corrections. Reopening the window restores saved flags. **Remove selected
flag** removes an annotation without changing tracking data.

This viewer shows every **analysed** frame, unlike the GIFs which skip alternate
analysed frames. It does not invent detections at the skipped native 400 Hz
samples and does not interpolate the plane to exactly z=0.

## Applying a completed review

`scripts/apply_peak_review.py` snapshots the annotation database, verifies that
the flags refer to the current detection-file hashes, and applies explicitly
specified identity links in a new output directory. It does not infer edits
from free-text notes. For the 21 October review, the saved specification links
SurgeLF segments 39/45 (flag 6) and 443/445/447/450/456 (flag 35).

```powershell
python scripts/apply_peak_review.py --source outputs/figures/q_peak_1D_Q60_y030_10s --identity-links outputs/figures/q_peak_1D_Q60_y030_10s/review/identity_links_20261021.json --output outputs/figures/q_peak_1D_Q60_y030_10s_reviewed_20261021
```

Use a new output directory for a later review export. The earliest segment's
ID becomes the reviewed identity. For explicitly linked segments with the
same vorticity sign, overlapping detections are reduced to one point at the
arithmetic mean of their x and y positions. `source_track_ids` lists the
contributing IDs and `source_detection_count` records how many were averaged.
Joins with different vorticity signs are rejected. Timestamps and missing
frames are preserved. Crossing detection is rerun on continuous shared
histories, so no order exchange is inferred through a gap.
The interactive reviewer also leaves gaps in these linked trajectories.

The new directory contains a manifest pointing to the original plane caches,
corrected detection CSVs, the annotation snapshot, identity-link audit, all
crossings with their review status, accepted-only crossing tables, follow-up
tables and a comparison figure. `False peak` annotations are exclusions from
the accepted encounter set, not automatic deletion of measured data. Correctly
tracked, uncertain, excluded and unreviewed encounters remain distinguishable.
Acceptance of tracking is not a declaration of the physical interaction mechanism.

## Cross-window encounter comparison

Generate relative pair trajectories, recording-relative forcing phase, and
crossing-location distributions with:

```powershell
python scripts/compare_vortex_encounters.py --sources outputs/figures/q_peak_1D_Q60_y030_10s_reviewed_20261021 outputs/figures/q_peak_1.625D_Q60_y030_10s --output outputs/figures/vortex_encounter_comparison_20261021
```

Accepted crossing tables are used where available. Otherwise continuous-history
screening is recomputed and labelled unreviewed. The default frequency is 2 Hz
(`--frequency` overrides it); zero phase is recording start, not a verified
platform position. Separate station recordings are never joined. CSV tables,
example trajectories, selection details, and PNG/PDF/SVG figures are exported.
