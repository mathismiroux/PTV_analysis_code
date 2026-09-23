# PTV Flow Visualization

Small Python tools for reading and visualizing 3D PTV velocity fields stored in
NetCDF4/HDF5 `.nc` files.

The expected file layout is:

```text
t                 (time)
z, y, x           (grid coordinates)
u, v, w           (velocity components)
u/v/w shape       (time, z, y, x)
```

The reader is lazy: it reads one frame or one `z` plane at a time instead of
loading the full multi-GB dataset into memory.

## Coordinate System

The physical coordinate convention used throughout this repository is:

```text
x: streamwise direction
y: vertical direction
z: lateral direction completing the right-handed coordinate system
```

The NetCDF velocity arrays are still stored in memory/file order as
`(time, z, y, x)`. That storage order does not change the physical meaning of
the coordinates.

For wake plots:

- `--rotor-y` is the vertical rotor-axis coordinate.
- `--rotor-z` is the lateral rotor-axis coordinate.
- `--plane-axis z` selects a constant lateral plane and plots vertical profiles.
- `--plane-axis y` selects a constant vertical plane and plots lateral profiles.

## Free-flow characterization and integral scales

Use the dedicated workflow for mean flow, turbulence intensity, TKE, Reynolds
stresses and directional spatial integral-scale estimates:

```powershell
python scripts/characterize_freeflow.py "path\to\freeflow.nc" --output outputs/freeflow_baseline --length-unit mm --velocity-unit m/s --time-unit s
```

Add `--temporal` only for time-resolved snapshots to calculate point time scales
and optional Taylor-converted streamwise lengths. Interpolated samples are
excluded when fill masks are available. Correlations without a supported zero
crossing produce an unresolved status, rather than an asserted integral length.
See [the workflow guide](docs/freeflow_workflow.md) for ROI selection, units,
outputs, estimator definitions, scientific references and quality checks.

## Quick Start

From a fresh clone, create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that the default local file can be read:

```powershell
python main.py
```

Read a specific file:

```powershell
python main.py "U:\FWExp data\DATA_2025_02_OJF__FW_PTV\postprocessed PTV data v2\Static_3.5D__b96.nc"
```

## Development Setup

Install the development dependencies to run tests and pre-commit hooks:

```powershell
python -m pip install -r requirements-dev.txt
```

Run the test suite manually:

```powershell
python -m pytest
```

Install the pre-commit hook once per clone:

```powershell
pre-commit install
```

After that, `python -m py_compile ...` and `python -m pytest` run automatically
before each commit.

The tests use `tests\data\tiny_flow.nc`, a 13 KB fixture extracted from the
local `Static_3.5D__b128f.nc` file. To regenerate it:

```powershell
python scripts\extract_test_fixture.py
```

## Command Reference

All commands use the same basic form:

```powershell
python main.py "path\to\file.nc" [options]
```

If no path is provided, the code uses `Static_3.5D__b128f.nc` in the repository
root.

### Case Registry Workflow

For paper postprocessing, use `cases.yaml` as the source of truth for case
metadata and file paths:

```powershell
python main.py --case static_x3p5d --cases-file cases.yaml --temporal-average
```

This reads the velocity file from the selected case and writes the default
case output:

```text
outputs\static_x3p5d\mean.nc
```

The YAML key, for example `static_x3p5d`, is the unique case selected at the
CLI and the default output folder name. Include `downstream_distance` in that
key when needed to distinguish repeated static, surge, or pitch exports. If
that output product already exists, the next default run writes to
`static_x3p5d_02`, `static_x3p5d_03`, and so on, unless `--overwrite` is
passed.

Case paths in `cases.yaml` are resolved relative to the registry file. Cases
whose data paths are not available yet can remain in the registry with `null`
file entries; they only fail when you try to process that specific case.

To compute the first complete statistical product set for one case:

```powershell
python main.py --case static_x3p5d --postprocess-basic
```

This writes:

```text
outputs\static_x3p5d\mean.nc
outputs\static_x3p5d\tke.nc
outputs\static_x3p5d\reynolds_stresses.nc
```

For several cases:

```powershell
python main.py --cases static_x0p6d static_x3p5d --postprocess-basic
```

`--postprocess-basic` computes the temporal mean first, then uses that exact
`mean.nc` to compute TKE and Reynolds stresses in the same output folder.

### Adding A New Case Safely

When you copy a new DaVis/exported `.nc` file into the project, do this before
running postprocessing:

1. Put the raw file somewhere stable.

   Good options are the repository root for quick local work, or a data folder
   outside Git. Large `.nc` files should not be committed.

2. Choose a unique `case_id`.

   The `case_id` is the YAML key in `cases.yaml`, the CLI name, and the default
   output folder. Include the downstream distance and any export/binned-data
   distinction needed to avoid ambiguity, for example:

   ```text
   static_x0p6d
   static_x3p5d_b96
   surge_st06_x1p5d_b128
   pitch_st15_x3p5d_davis_v2
   ```

3. Add or update the entry in `cases.yaml`.

   Minimal example:

   ```yaml
   cases:
     static_x3p5d_b96:
       label: "Static baseline, x/D=3.5, b96"
       motion_type: static
       downstream_distance: 3.5D
       frequency_hz: null
       reduced_frequency: null
       amplitude: null
       u_inf: 4.0
       rotor_diameter: 1.2
       rotor_frequency_hz: 8.0
       blade_passing_frequency_hz: 24.0
       files:
         velocity: "path/to/Static_3.5D__b96.nc"
         vorticity: null
         q_criterion: null
         phase_signal: null
   ```

   Relative paths are resolved relative to `cases.yaml`. Absolute paths are also
   allowed.

4. Check that the raw file can be read.

   ```powershell
   python main.py --case static_x3p5d_b96
   ```

   This prints the file shape, coordinate ranges, voxel size, and one frame
   summary. If the path or variables are wrong, fix this before postprocessing.

5. Run the basic postprocessing.

   ```powershell
   python main.py --case static_x3p5d_b96 --postprocess-basic
   ```

   This creates:

   ```text
   outputs\static_x3p5d_b96\mean.nc
   outputs\static_x3p5d_b96\tke.nc
   outputs\static_x3p5d_b96\reynolds_stresses.nc
   ```

6. If you rerun intentionally, decide whether you want a new folder or an
   overwrite.

   By default, existing products are not overwritten. A second run creates:

   ```text
   outputs\static_x3p5d_b96_02\mean.nc
   ```

   To replace the existing product instead:

   ```powershell
   python main.py --case static_x3p5d_b96 --postprocess-basic --overwrite
   ```

7. Use `--processing-id` when several processed versions exist.

   ```powershell
   python main.py --case static_x3p5d_b96 --processing-id static_x3p5d_b96_02 --tke
   ```

   This prevents accidentally using the wrong `mean.nc`.

### Inspect A Raw Time-Series File

Print file metadata, grid dimensions, coordinate ranges, voxel size, and one
frame summary:

```powershell
python main.py "path\to\raw_file.nc"
python main.py "path\to\raw_file.nc" --frame 100
```

Options:

- `--frame N`: choose the time index used for the printed velocity statistics.

### Animate A Raw Time-Series File

Animate one `z` plane from the raw 4D time series:

```powershell
python main.py "path\to\raw_file.nc" --animate --z 0 --fps 40
```

The visualization shows velocity magnitude as the color field and in-plane
`(u, v)` velocity vectors as arrows. GIF export works with the default
dependencies; MP4 export needs FFmpeg.

Options:

- `--z VALUE`: requested `z` plane. The nearest available plane is used.
- `--fps VALUE`: animation frame rate.
- `--start N`: first time index to animate.
- `--stop N`: one-past-last time index to animate.
- `--step N`: time-index stride. Use `--step 2` to animate every other frame.
- `--quiver-step N`: arrow spacing. Larger values draw fewer arrows.
- `--save path.gif`: save a GIF instead of opening an interactive window.

### Inspect Raw Values And Averages

Open an interactive inspection GUI for a raw time-series file:

```powershell
python main.py "path\to\raw_file.nc" --inspect --z 0 --frame 0
python main.py "path\to\raw_file.nc" --inspect --z 0 --frame 0 --min-valid-fraction 0.8
```

In the GUI, use the sliders to choose the frame and minimum valid fraction.
The `z` plane is fixed when the GUI opens from the `--z` command-line value.
Click a cell in the slice to inspect:

- the selected indices and coordinates
- raw `u`, `v`, `w`, and speed at the selected frame
- selected-voxel temporal mean computed on demand from the raw time series
- selected-voxel phase coverage, when phase information is available

The inspector does not compute a full averaged volume. It only reads the time
series for the one clicked voxel, which is why this value appears quickly.
The minimum valid fraction can be changed interactively in the GUI. The
selected-voxel means update immediately and are shown as accepted or rejected
using the corresponding valid-count threshold. In the displayed slice, the
raw frame colors stay unchanged, rejected cells are marked with a translucent
red overlay, and their arrows are suppressed. The side panel still reports the
raw value at the selected frame. Passing
`--min-valid-fraction` sets the initial slider value.

To check whether phase averaging is well populated at one location, pass the
motion frequency or use a case that already defines `frequency_hz`:

```powershell
python main.py --case surge_st06_x3p5d --inspect --z 0 --n-phase-bins 16 --min-valid-fraction 0.8
python main.py "path\to\raw_file.nc" --inspect --frequency-hz 2.0 --n-phase-bins 16
```

The side panel then shows one row per phase bin with the number of raw samples
in that bin, the minimum valid count required by the current valid-fraction
slider, the finite/non-NaN `u`, `v`, and `w` counts at the clicked voxel, and
the phase-averaged `u_bar`, `v_bar`, and `w_bar` values. This makes it visible
when a point has acceptable temporal coverage overall but poor coverage in one
or more phase bins.

If you already computed `phase_average.nc`, inspect its stored phase-counts
directly without reopening the raw file:

```powershell
python main.py outputs\surge_st06_x3p5d\phase_average.nc --inspect-phase-average --x 0 --y 0 --z 0 --min-valid-fraction 0.8
```

This prints the same per-bin count table for the nearest stored grid point.

If you already computed a temporal-average output file, pass it too:

```powershell
python main.py "path\to\raw_file.nc" --inspect --z 0 --frame 0 --compare-average --average-file outputs\temporal_mean.nc
```

With `--compare-average --average-file`, the side panel also shows the stored
`u_mean`, `v_mean`, `w_mean`, and counts from the postprocessed file so you can
compare them with the value computed from the raw series. It also reports the
proportion of the full averaged volume, plus the currently shown `z` plane,
that is empty/under-covered at the current minimum valid fraction. A voxel is
counted as empty when any velocity component has fewer valid samples than the
current threshold.

The comparison file must have the same grid shape and `x`, `y`, `z`
coordinates as the raw file. This prevents accidentally comparing, for example,
a `b128` raw file with a `b96` temporal average.

### Prepare Mean Wake Products For Figures

Before plotting paper figures, create reusable 3D mean wake files from the
interpolated velocity outputs. This keeps expensive averaging separate from
plotting:

```powershell
python scripts\prepare_mean_wake_products.py "D:\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-root "D:\outputs\postprocessed" --dry-run
python scripts\prepare_mean_wake_products.py "D:\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-root "D:\outputs\postprocessed"
```

By default this processes interpolated files matching
`*\interpolated_velocity.nc`. The case name comes from the parent folder, so
`interpolation_x5_t2_t-x-y-z_N10\Static_case_a\interpolated_velocity.nc`
writes to `postprocessed\Static_case_a\mean.nc`.

Use one shared postprocessed output root for all products from the same case:

```text
D:\
  outputs\
    interpolation_x5_t2_t-x-y-z_N10\
      Static_case_a\interpolated_velocity.nc
      SurgeLF_case_b\interpolated_velocity.nc
    postprocessed\
      mean_wake_manifest.csv
      mean_wake_manifest.json
      Static_case_a\
        mean.nc
      SurgeLF_case_b\
        mean.nc
        phase_average.nc
```

Dry runs write separate files and do not block the real run:

```text
postprocessed\
  mean_wake_dry_run_manifest.csv
  mean_wake_dry_run_manifest.json
```

You must provide either `--output-name` or `--output-root`. With
`--output-root`, the root can already exist so phase averages and mean products
can share the same case folders. The script has no `--overwrite` option; it
refuses existing `mean.nc` files and refuses to replace existing mean-wake
manifest files.

With `--output-name`, a new output root is written next to the input folder:

```text
D:\
  outputs\
    interpolation_x5_t2_t-x-y-z_N10\
      case_a\interpolated_velocity.nc
    mean_wake_figure1\
      case_a\mean.nc
      mean_wake_manifest.csv
      mean_wake_manifest.json
```

Each batch `mean.nc` contains `x`, `y`, `z`, `u_mean`, `v_mean`, `w_mean`,
`vector_count`, `speed_from_mean`, and `abs_U`. It also contains
`u_over_u_inf`, `wake_deficit`, and `wake_mask_u09` when `--u-inf` is provided.
The shared `vector_count` dataset is stored by default so the interactive mean
visualizer can support valid-fraction masking without storing three redundant
count arrays. When the source file contains a shared interpolation
`filled_mask`, the batch mean file copies that mask and the `t` coordinate.
File attributes and the mean-wake manifest record the source file, command
line, invalid-sample policy, zero-mask mode, chunk size, minimum valid fraction,
and whether counts and filled masks were stored.

Useful options:

- `--pattern "*/interpolated_velocity.nc"`: choose which files in the input
  folder are processed.
- `--output-name NAME`: required unless `--output-root` is used; write to
  `..\outputs\NAME` relative to the input folder. `NAME` must be new.
- `--output-root path`: explicitly choose the shared postprocessed output
  folder.
- `--dry-run`: write the dry-run manifest and show what would be processed.
- `--invalid-samples {zero,nan,zero-or-nan,none}`: choose which raw samples are
  excluded.
- `--zero-mask {component,vector}`: choose independent component masking or
  whole-vector masking.
- `--min-valid-fraction F`: set means to `NaN` if too few samples are valid.
- `--chunk-size N`: number of time frames loaded at once.
- `--u-inf 4.0`: free-stream velocity used for wake-recovery products.
- `--no-store-counts`: skip valid-sample counts to make smaller files when
  interactive valid-fraction masking is not needed.

### Compute A Temporal Average

Create a 3D mean velocity volume from a raw 4D time series. By default,
`NaN` and infinite samples are ignored in the average.

```powershell
python main.py "path\to\raw_file.nc" --temporal-average --output outputs\temporal_mean.nc
python main.py "path\to\raw_file.nc" --temporal-average --min-valid-fraction 0.8 --output outputs\temporal_mean_80pct.nc
```

Options:

- `--output path.nc`: output file for the averaged volume.
- `--overwrite`: allow replacing an existing output file. Without this flag,
  the command refuses to overwrite existing results.
- `--chunk-size N`: number of time steps read at once. Larger values can be
  faster but use more memory.
- `--zero-mask component`: default. When zeros are treated as invalid, apply
  the zero mask independently for `u`, `v`, and `w`.
- `--zero-mask vector`: when zeros are treated as invalid, reject a sample only
  when `u`, `v`, and `w` are all exactly zero.
- `--invalid-samples {zero,nan,zero-or-nan,none}`: choose which raw samples are
  treated as missing. The default is `nan`. Use `zero` for old exports where
  missing values are exact zeros, or `zero-or-nan` during a transition period
  where both conventions may appear.
- `--min-valid-fraction F`: discard averaged values with fewer than this
  fraction of valid time samples. Use `--min-valid-fraction 0.8` to require
  80 percent valid data at each voxel/component.

The output file contains `x`, `y`, `z`, `u_mean`, `v_mean`, `w_mean`,
`speed_from_mean`, and valid-sample counts. With `--zero-mask vector`, the
counts are stored once as `vector_count`; with `--zero-mask component`, they are
stored as `u_count`, `v_count`, and `w_count`.

When run with `--case`, the output also contains plot-ready wake products:
`wake_deficit = (U_inf - u_mean) / U_inf` and
`wake_mask_u09 = u_mean / U_inf < 0.9`. The file attributes include case
metadata such as `case_id`, `motion_type`, `u_inf`, `rotor_diameter`,
`frequency_hz`, and rotor/blade-passing frequencies.

Processed files store provenance metadata in the file attributes and in a
`provenance` group, including the source file path, source file name, source
file size, creation time, operation, zero-mask mode, chunk size, and minimum
valid-count settings. They also store the `invalid_samples` mode used for the
analysis.

### Compute A Phase Average

Create phase-locked velocity fields over one imposed-motion cycle:

```powershell
python main.py --case surge_st06_x3p5d --phase-average --n-phase-bins 16
python main.py "path\to\raw_file.nc" --phase-average --frequency-hz 2.0 --output outputs\phase_average.nc
```

With `--case`, the phase is inferred from `frequency_hz` in `cases.yaml`, unless
the case provides `files.phase_signal`. For raw-file workflows, pass either
`--frequency-hz` or `--phase-signal`.

Options:

- `--n-phase-bins N`: number of equal phase bins over one cycle.
- `--frequency-hz F`: imposed sinusoidal motion frequency.
- `--phase-signal path`: one phase value per raw time step. Text, `.npy`, and
  HDF5 files with `phase`, `phase_signal`, or `phi` are supported.
- `--phase-offset R`: phase offset in radians added when phase is inferred from
  frequency.
- `--chunk-size`, `--zero-mask`, `--invalid-samples`, `--min-valid-fraction`,
  `--output`, and `--overwrite`: same meaning as temporal averaging.

The output file contains `phase`, `phase_degrees`, `u_phase_mean`,
`v_phase_mean`, `w_phase_mean`, matching phase counts, temporal means,
coherent fields such as `u_coherent = u_phase_mean - u_mean`, and
first-harmonic products `u_harmonic_a`, `u_harmonic_b`,
`u_harmonic_amplitude`, and `u_harmonic_phase` for each velocity component.
When `u_inf` is available, it also stores `wake_deficit_phase` and
`wake_deficit_coherent`.

Incomplete samples are handled independently at each voxel, phase bin, and
velocity component. With the default `--invalid-samples nan`, only finite values
are accumulated into the phase-bin sums and counts; NaNs do not contribute to
the numerator or denominator. A phase-bin mean is written only when its valid
count passes `--min-valid-fraction` for that bin. The coherent field is then the
phase-bin mean minus the valid-sample temporal mean at the same voxel. The
first-harmonic fit is computed as an explicit least-squares fit to
`offset + a cos(phase) + b sin(phase)` using the phase-bin means. Bins that are
NaN are skipped. The stored harmonic amplitude is `sqrt(a^2 + b^2)`, so the
constant offset/mean does not contribute to the amplitude. The harmonic fit is
therefore coverage-aware through the valid/NaN phase means, but it is not
weighted by the number of raw samples inside each valid bin.

To visually inspect the resulting phase-averaged velocity, open an interactive
plane viewer:

```powershell
python main.py outputs\surge_st06_x3p5d\phase_average.nc --phase-average-plane --plane z --plane-value 0 --quantity speed
python main.py outputs\surge_st06_x3p5d\phase_average.nc --phase-average-plane --plane y --plane-value 0 --quantity u
python main.py outputs\surge_st06_x3p5d\phase_average.nc --phase-average-plane --plane z --plane-value 0 --quantity u --phase-field coherent
```

The phase slider and arrow buttons move through the stored phase bins. Use
`--phase-field phase_mean` to see the phase-averaged velocity itself, or
`--phase-field coherent` to see the phase-locked fluctuation relative to the
mean.

To check the phase-locked waveform at one voxel, plot all three components
against phase:

```powershell
python main.py outputs\surge_st06_x3p5d\phase_average.nc --phase-voxel --x 4200 --y 0 --z 0 --phase-field phase_mean --min-valid-fraction 0.5
python main.py outputs\surge_st06_x3p5d\phase_average.nc --phase-voxel --x 4200 --y 0 --z 0 --phase-field coherent --save outputs\phase_voxel.png
```

The upper panel shows `u`, `v`, and `w` versus phase, closed over one cycle.
The lower panel shows the valid-sample count in each phase bin together with
the count required by `--min-valid-fraction`. Rejected bins are omitted from the
lines and marked with crosses when their stored value is finite. This is a
quick diagnostic for whether the selected voxel has enough phase coverage to
support a phase-averaged analysis. The plot reads only the final
`phase_average.nc` file, so it cannot show convergence versus the number of
processed cycles; that would require storing partial phase averages during the
original run or rereading the raw time series.

For true convergence versus the number of motion cycles at one voxel, reread
the source raw/interpolated time series and accumulate the selected phase-bin
means cycle by cycle:

```powershell
python scripts\plot_phase_voxel_convergence.py outputs\surge_st06_x3p5d\phase_average.nc --x 4200 --y 0 --z 0 --phases-deg 0,90,180,270 --min-valid-fraction 0.5 --output outputs\phase_voxel_convergence.png
python scripts\plot_phase_voxel_convergence.py outputs\surge_st06_x3p5d\phase_average.nc --raw-file path\to\interpolated_or_raw.nc --x 4200 --y 0 --z 0 --field coherent
```

By default, the script uses the `source_file`, `frequency_hz`, `phase_offset`,
`n_phase_bins`, `invalid_samples`, and `zero_mask` metadata stored in
`phase_average.nc`. Pass `--raw-file`, `--frequency-hz`, `--phase-signal`,
`--invalid-samples`, or `--zero-mask` to override those values. The PNG shows
four requested phases, using the nearest stored phase-bin center for each one;
the dashed horizontal lines are the final values stored in `phase_average.nc`.
A matching CSV is written next to the PNG with the cumulative means and counts
for each cycle, component, and selected phase bin.

The same `phase_average.nc` file also stores the first-harmonic fit. Plot a
single harmonic map with:

```powershell
python main.py outputs\surge_st06_x3p5d\phase_average.nc --harmonic-plane --plane z --plane-value 0 --harmonic-component u --harmonic-quantity amplitude
python main.py outputs\surge_st06_x3p5d\phase_average.nc --harmonic-plane --plane z --plane-value 0 --harmonic-component u --harmonic-quantity phase
```

Available harmonic quantities are `amplitude`, `phase`, `a`, `b`, `offset`, and
`r2` when the file has been updated with harmonic R2 fields. The plotted
harmonic amplitude is the coherent first-harmonic response after the missing-bin
handling described above. The phase map is displayed in degrees.

Existing `phase_average.nc` files can be updated with full-volume first-harmonic
R2 fields without rerunning phase averaging:

```powershell
python scripts\add_harmonic_r2_to_phase_average_files.py "D:\outputs\mean_wake_001"
python scripts\add_harmonic_r2_to_phase_average_files.py "D:\outputs\mean_wake_001" --components u,v --overwrite
```

This adds `u_harmonic_r2`, `v_harmonic_r2`, and `w_harmonic_r2` datasets when
the required phase means and harmonic coefficients are present. Existing R2
datasets are skipped unless `--overwrite` is passed. Use `--dry-run` to write a
manifest without editing files.

To make a reproducible PNG for phase-coherent amplitude maps, use the standalone
plot helper. When given a postprocessed root, it searches all
`phase_average.nc` files and composites all distances for one moving case in a
single figure. When given one `phase_average.nc` file directly, it plots just
that file:

```powershell
python scripts\plot_harmonic_amplitude_z0.py "D:\outputs\mean_wake_001" --case SurgeLF --harmonic-component u --output "D:\outputs\figures\surgeLF_u_harmonic_amplitude_z0.png"
python scripts\plot_harmonic_amplitude_z0.py outputs\surge_st06_x3p5d\phase_average.nc --harmonic-component u --plane z --plane-value 0 --harmonic-quantity amplitude --vmin 0 --vmax 0.5 --cmap magma --output outputs\surge_u_harmonic_amplitude_z0.png
```

The defaults are `--plane z --plane-value 0 --component u
--harmonic-quantity amplitude`. The plotter also accepts `--component v/w`,
or the equivalent `--harmonic-component v/w`, `--harmonic-quantity
phase/a/b/offset/r2`, `--min-valid-fraction`, `--cmap`, `--vmin/--vmax`,
`--title`, and `--dpi`. A CSV manifest is written beside each PNG with the
source file, selected plane, color limits, overlap mask, and visible-cell count.
Static cases are rejected; this plot is intended for moving phase-averaged
cases such as SurgeLF, surge, pitch, or wave.
To intentionally plot static `phase_average.nc` files as a comparison baseline,
pass `--include-static`:

```powershell
python scripts\plot_harmonic_amplitude_z0.py "D:\outputs\mean_wake_001" --case Static --include-static --harmonic-component u --output "D:\outputs\figures\static_u_harmonic_amplitude_z0.png"
```

To show harmonic amplitude only where the same component has **R2 > 0.90**,
add `--min-r2 0.90` (a fraction, not 90):

```powershell
python scripts\plot_harmonic_amplitude_z0.py "D:\outputs\mean_wake_001" --case Static --include-static --harmonic-component u --harmonic-quantity amplitude --min-r2 0.90 --output "D:\outputs\figures\static_u_harmonic_amplitude_z0_r2_gt90.png"
```

The plotter and R2 update helper discover both `phase_average.nc` and
`phase_average_*Hz.nc`. For frequency-suffixed files, add `--frequency-hz 2`
to select `phase_average_2Hz.nc` (or `--frequency-hz 5` for 5 Hz). This selector
matches the filename suffix, excludes unsuffixed files, and does not recompute
phase averaging. Mixed frequency suffixes require an explicit selection.
Use a distinct `--output` filename for each frequency, such as
`static_u_amplitude_2Hz.png`.

Harmonic maps use dimensionless axes (`x/D` and `y/D` for a z plane), with
`--rotor-diameter 1200` by default in source coordinate units. Coordinates are
divided by D without shifting the origin. Composite maps omit volume labels
and outlines. The diameter is recorded in the CSV manifest.

To compare all moving cases on one harmonic-amplitude figure:

```powershell
python scripts\plot_harmonic_recap.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --harmonic-component u --output "outputs\figures\harmonic_recap_u.png"
```

Rows are Surge LF, Pitch LF, Surge HF, Pitch HF.
Side labels show Surge or Pitch with `St=0.6` for LF and `St=1.5` for HF
(override labels with `--st-lf` and `--st-hf`). LF uses only
`phase_average_2Hz.nc`; HF uses only `phase_average_5Hz.nc`. Stored frequency
metadata, when present, must agree with the filename. Missing cases produce an
error. All rows share dimensionless axes and one magma colorbar with limits
from zero to the largest retained amplitude (override with `--vmin` and `--vmax`).
The script reuses the harmonic plotter's loading, masking and composite drawing
functions. Defaults are R2 > 0.90, minimum phase-bin coverage > 0.5, D = 1200,
and exclusion of 1.625D. Use `--include-all-distances` or `--no-r2-filter` to
disable those selections; `--exclude-distance 1.625 2.25` replaces the default
distance exclusion. A CSV records selected files, frequencies, masks and limits.

Add `--exclude-distance 1.625` to omit the 1.625D volume from the composite.
Repeat this option to exclude several distances (values are in rotor diameters).

Use `--harmonic-component v` for the v-amplitude map. Cells with R2 at or below
the threshold, or nonfinite R2, are hidden. This filter combines with the
phase-bin coverage mask below and is disabled when omitted. The threshold is
shown in the plot title and saved in the CSV manifest; `visible_cells` counts
cells remaining after all masks. The matching `u_harmonic_r2` or
`v_harmonic_r2` dataset must exist; use the R2 update command above if needed.
R2 measures the fit to phase-bin means, not confidence in the amplitude estimate.

By default `--min-valid-fraction 0.5` masks every voxel whose weakest phase-bin
valid fraction for the selected component is not above 0.5. Use
`--min-valid-fraction 0` to disable this display mask, or pass another threshold
to make the mask looser or stricter.

To phase-average every volume in one folder, use the batch helper:

```powershell
python scripts\phase_average_folder.py "D:\outputs\interpolated_velocity_001" --output-root "D:\outputs\mean_wake_001" --dry-run
python scripts\phase_average_folder.py "D:\outputs\interpolated_velocity_001" --output-root "D:\outputs\mean_wake_001"
```

By default this processes only interpolated files matching
`SurgeLF*\interpolated_velocity.nc`, because the other cases are static. The
input folder should be the interpolation output root, for example
`D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10`. The
output root should already contain one subfolder per case, usually from the
mean batch script. The phase output is written beside the existing `mean.nc`:

```text
outputs\
  mean_wake_001\
    phase_average_manifest.csv
    phase_average_manifest.json
    SurgeLF_case_a\
      mean.nc
      phase_average.nc
    SurgeLF_case_b\
      mean.nc
      phase_average.nc
```

The script has no `--overwrite` option. It refuses to replace an existing
output file (by default `phase_average.nc`) and refuses to replace existing
phase-average manifest files. Use `--output-filename` to choose a descriptive
filename, for example `phase_average_5Hz.nc`, while preserving an existing
phase-average product. Dry runs write `phase_average_dry_run_manifest.csv` and
`phase_average_dry_run_manifest.json`, so they do not block the real run.
If you want to keep several dry-run manifests in the same output root, give the
new manifest a suffix:

```powershell
python scripts\phase_average_folder.py "D:\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-root "D:\outputs\mean_wake_001" --dry-run --manifest-suffix all_cases
```

This writes `phase_average_dry_run_manifest_all_cases.csv` and
`phase_average_dry_run_manifest_all_cases.json` without replacing the existing
dry-run manifest.

For the 5 Hz surge and pitch cases, `*HF*` matches both the `SurgeHF_*` and
`PitchHF_*` case folders. The following dry run writes no phase-average data and
shows the files that would be processed:

```powershell
python scripts\phase_average_folder.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --pattern "*HF*/interpolated_velocity.nc" --output-root "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-filename "phase_average_5Hz.nc" --frequency-hz 5.0 --manifest-suffix 5hz --dry-run
```

After checking the dry-run output, remove `--dry-run` to compute the products:

```powershell
python scripts\phase_average_folder.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --pattern "*HF*/interpolated_velocity.nc" --output-root "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-filename "phase_average_5Hz.nc" --frequency-hz 5.0 --manifest-suffix 5hz
```

These commands leave files such as `phase_average_2Hz.nc` untouched. The output
collision check applies to the selected filename, so a case that already has
`phase_average_5Hz.nc` is reported as existing and skipped.

The SurgeLF batch defaults are:

- `--pattern "SurgeLF*/interpolated_velocity.nc"`
- `--output-filename "phase_average.nc"`
- `--frequency-hz 2.0`
- `--n-phase-bins 32`
- `--invalid-samples nan`
- `--zero-mask vector`
- `--min-valid-fraction 0.3`
- `--chunk-size 50`
- `--u-inf 4.0`

The file stores phase counts, so later visualization can apply a stricter
display threshold, for example:

```powershell
python main.py "D:\outputs\mean_wake_001\SurgeLF_case_a\phase_average.nc" --phase-average-plane --plane z --plane-value 0 --quantity u --min-valid-fraction 0.8
```

To combine the main quality checks for one voxel in a single figure, run:

```powershell
python scripts\assess_phase_average_quality.py outputs\surge_st06_x3p5d\phase_average.nc --x 4200 --y 0 --z 0 --min-valid-fraction 0.5 --output outputs\phase_quality.png
```

The script rereads the source raw/interpolated time series for the selected
voxel. It plots phase-bin means with standard-error bars, valid-count coverage
per phase bin, cycle-by-cycle convergence for the first requested phase, and a
summary panel with accepted phase-bin counts, coherent-RMS to residual-RMS
ratios, and first-harmonic `R2` values. It also writes a CSV next to the PNG.
Use `--raw-file`, `--frequency-hz`, or `--phase-signal` if the stored metadata
does not point to the desired source file or phase definition.

### Extract A Z Slab

For fast sensitivity studies, extract a thin raw-style slab around a selected
`z` plane:

```powershell
python main.py "path\to\raw_file.nc" --extract-z-slab --z-slab-center 0 --z-slab-width 3 --output outputs\z0_w3_slab.nc
```

With `--z-slab-width 3`, the output keeps the nearest plane to
`--z-slab-center` plus one neighboring `z` plane on each side. The output file
still contains `t`, `z`, `y`, `x`, `u`, `v`, and `w`, but its velocity arrays
have shape `(time, 3, y, x)`. The selected source z indices and nearest center
coordinate are stored in the file metadata.

The slab width must be odd so the slice has a clear center plane. If the
requested slab would run outside the available z range, the command stops
instead of silently clipping the selection.

You can then run interpolation sensitivity tests on the smaller slab:

```powershell
python main.py outputs\z0_w3_slab.nc --interpolate-velocity --zero-mask vector --invalid-samples zero-or-nan --max-temporal-gap 1 --output outputs\z0_w3_interp_gap1.nc
```

### Interpolate Velocity Holes

Fill holes in a raw 4D velocity time series before computing wake products:

```powershell
python main.py "path\to\raw_file.nc" --interpolate-velocity --output outputs\interpolated_velocity.nc
python main.py --case static_x3p5d --interpolate-velocity
python main.py "path\to\raw_file.nc" --interpolate-velocity --invalid-samples zero-or-nan --interpolation-axes t z y x --max-temporal-gap 1 --max-spatial-gap 5 --interpolation-passes 3 --output outputs\interpolated_velocity.nc
```

This is a non-physics-informed interpolation. The code converts selected holes
to `NaN`, then applies one-dimensional linear interpolation sequentially along
the requested axes. Original valid samples are preserved. The default axis order
is `t z y x`, so temporal neighbors are used first, then the spatial grid.
Gap limits can keep the interpolation from crossing large missing regions.

Options:

- `--interpolation-axes t z y x`: choose the interpolation axes and their
  order. Use fewer axes when you want a stricter fill, for example
  `--interpolation-axes t`.
- `--interpolation-passes N`: repeat the selected axis sequence up to `N`
  times. Later passes may use values filled by earlier passes. The command
  stops early if a pass fills nothing.
- `--max-temporal-gap N`: limit temporal interpolation to brackets at most `N`
  frames away on each side of the missing frame. Use `--max-temporal-gap 1`
  for strict `t-1` and `t+1` interpolation. If omitted, temporal brackets can
  be farther away.
- `--max-spatial-gap N`: limit spatial interpolation to brackets at most `N`
  voxels away on each side along `z`, `y`, or `x`. Use this to avoid filling
  wide spatial gaps; for example, `--max-spatial-gap 5` will not fill a point
  whose nearest valid spatial brackets are 30 voxels away.
- `--interpolation-workers N`: interpolate multiple velocity components at the
  same time. Use `--interpolation-workers 3` to process `u`, `v`, and `w` in
  parallel when RAM allows it.
- `--invalid-samples {zero,nan,zero-or-nan,none}`: choose which samples are
  treated as holes.
- `--zero-mask component`: default. Fill holes independently for `u`, `v`,
  and `w`.
- `--zero-mask vector`: treat a full velocity vector as missing only when all
  selected invalid-value conditions apply to the vector. Use this when holes
  occur at the same locations for `u`, `v`, and `w`; the interpolation reuses
  one shared hole mask for all three components. Interpolation along each
  selected axis is vectorized across all grid lines for speed.
- `--output path.nc`: output file. Without `--output`, raw-file workflows write
  to `outputs\{raw_stem}_interpolated.nc`; case workflows write an
  `interpolated_velocity.nc` product in the case output folder.
- `--overwrite`: allow replacing an existing interpolated file.

The output file keeps the raw-style datasets `t`, `z`, `y`, `x`, `u`, `v`, and
`w`, plus `{component}_filled_mask` datasets showing which cells were filled.
File metadata records the source file, interpolation axes, invalid-sample
policy, and filled/remaining hole counts.

To visualize what was added, open the inspector with the raw file and the
interpolated file together:

```powershell
python main.py "path\to\raw_file.nc" --inspect --compare-interpolated --interpolated-file outputs\interpolated_velocity.nc --z 0 --frame 0
```

The displayed velocity field comes from the interpolated file. Cells where any
velocity component was filled are drawn semi-transparent. Click a cell to see
raw values, interpolated values, per-component filled flags, and the velocity
deltas. Use the `<` and `>` buttons next to the frame slider to move exactly
one frame at a time.

To interpolate every raw velocity file in one folder, use the batch helper:

```powershell
python scripts\interpolate_velocity_folder.py "D:\my_case_exports" --output-name interpolated_velocity_001 --dry-run
python scripts\interpolate_velocity_folder.py "D:\my_case_exports" --output-name interpolated_velocity_001
```

The script writes one output per input file:

```text
my_case_exports\
  case_a.nc
  case_b.nc
outputs\
  interpolated_velocity_001\
    manifest.csv
    manifest.json
    case_a\interpolated_velocity.nc
    case_b\interpolated_velocity.nc
```

Use `--pattern "*.nc"` to choose input files, `--limit N` for a small test run,
and `--output-root path` when you want to choose the output folder explicitly.
The output root must be new. This script has no `--overwrite` option, so each
interpolation run needs a new `--output-name` or `--output-root`.

The batch defaults are `--invalid-samples nan`, `--zero-mask vector`,
`--max-temporal-gap 2`, `--max-spatial-gap 5`, and
`--interpolation-passes 10`, with `--interpolation-workers 3` to process
`u`, `v`, and `w` concurrently.

Batch outputs store one shared `filled_mask` dataset instead of separate
`u_filled_mask`, `v_filled_mask`, and `w_filled_mask` datasets. This saves
space when the filled-mask locations are identical for all velocity components.
The inspector can read both mask layouts.

For very large files, reduce memory pressure with `--interpolation-workers 1`.
The interpolation itself processes grid lines in blocks to avoid multi-GB
temporary index arrays, but each worker still needs a full velocity component
in memory.

### Plot Mean Wake Z-Plane Composites

After `prepare_mean_wake_products.py` has created reusable `mean.nc` files, plot
the `z=0` mean wake plane for all files in one prepared output folder:

```powershell
python scripts\plot_mean_wake_z0.py "D:\outputs\test_mean_wake_results" --output-folder "D:\outputs\figures\figure1_mean_wake_z0_001" --z 0 --quantity u_over_u_inf
```

The plotting output folder must be new. The script refuses to write into an
existing folder. Each group writes a PNG and a small plot manifest CSV.

All plots created by one command use the same colorbar range, computed from all
loaded `mean.nc` files before any group is plotted. This makes the generated
case figures visually comparable. To force an identical scale across separate
plotting runs, pass explicit limits:

```powershell
python scripts\plot_mean_wake_z0.py "D:\outputs\test_mean_wake_results" --output-folder "D:\outputs\figures\figure1_mean_wake_z0_002" --z 0 --quantity u_over_u_inf --vmin 0 --vmax 1
```

Use `outputs\figures\...` for final/reproducible figure folders, and keep
processed intermediate data in sibling folders such as
`outputs\test_mean_wake_results\...`.

Files are grouped by case name inferred from labels such as
`Static_1D__b64...` and `Static_1.625D__b64...`; those become one `Static`
figure with multiple downstream stations. Volumes are ordered upstream to
downstream by the distance in `D`. If downstream volumes overlap earlier
volumes, overlapping downstream cells are masked so the upstream values are
kept.

Useful quantities:

- `u_over_u_inf`: default wake recovery plot.
- `wake_deficit`: normalized streamwise deficit.
- `abs_U` or `speed_from_mean`: mean velocity magnitude.
- `u_mean`, `v_mean`, `w_mean`: component means.

### Plot Radial Wake Deficit

Use the full 3D averaged volume to make a radius-versus-`x` wake-deficit plot.
Here `x` is streamwise, `y` is vertical, and `z` is the lateral direction that
completes the right-handed coordinate system. This averages all voxels in
annular bins around the rotor axis in the vertical-lateral `y-z` plane:

```powershell
python scripts\plot_radial_wake_deficit.py "D:\outputs\test_mean_wake_results" --output-folder "D:\outputs\figures\figure1_radial_wake_deficit_001" --rotor-y 0 --rotor-z 0 --radial-bin-width 25 --invalid-samples zero-or-nan --contour-step 0.05 --contour-label-step 0.1
```

By default, 10% of each coordinate span is discarded at both ends of x, y,
and z before radial averaging. Use `--crop-fraction 0` to disable this.
Source files are unchanged. Axes use `x/D` and `r/D`, with
`--rotor-diameter 1200` by default (in coordinate units). Volume labels are
omitted. Add `--exclude-1-625d` to discard the 1.625D volumes.
CSV data includes `x_over_d` and `r_over_d`.
Each invocation also writes `radial_wake_deficit_run.json` in the output folder
(with a numeric suffix on subsequent runs). It records the command and working
directory, all CLI values including defaults, processing assumptions, input paths
and file size/modification times, resolved per-file `u_inf` and crop ranges,
script hash and package versions, output paths, and completion/failure status.
Input file contents are not hashed; size and modification time identify their
recorded state.

Pass the common parent folder to plot all discovered case groups and distances,
for example `...\interpolation_x5_t2_t-x-y-z_N10`. You can also pass one
distance folder such as `...\Static_1D`; in that case the script automatically
includes same-case sibling folders such as `Static_1.625D`, `Static_2.25D`,
and so on. Pass `--no-sibling-distances` to use only the explicit `mean.nc`
file or distance folder. Folders matching `*_z0`, such as
`SurgeLF_4.75D_z0`, are excluded by default so auxiliary plane-only products do
not duplicate a distance in the radial composite. Pass `--include-z0` to include
them, or add `--exclude-pattern PATTERN` for extra path filters.

The plotting output folder may already exist. Existing files are not
overwritten; when needed, the script appends suffixes such as `_001`, `_002`,
and so on to the new PNG/CSV outputs.

`--rotor-y` and `--rotor-z` are required and must be given in the same
coordinate units as the `mean.nc` file, usually millimetres for the current
DaVis exports. `--rotor-y` is the vertical hub coordinate. `--rotor-z` is the
lateral hub coordinate.
For each voxel, the plotted quantity is:

```text
(U_inf - u_mean) / U_inf
```

By default, `NaN` and infinite values are excluded before radial averaging.
Use `--invalid-samples none` only when you explicitly want to use every value
exported by DaVis. Use `--invalid-samples zero-or-nan` for products where old
exact-zero holes should also be removed. Use `--require-all-components` when a
voxel should be used only if `u_mean`, `v_mean`, and `w_mean` are all valid.
Use `--min-valid-fraction 0.8` to include only voxels with at least 80 percent
valid raw samples before radial averaging. This requires stored count data,
either `vector_count` or component counts, in the `mean.nc` files.

Contour lines are drawn every `0.05` wake-deficit units by default, with
numeric labels every `0.1`. Use `--contour-step 0` to disable contours, or
`--contour-label-step 0` to keep contour lines without numeric labels.

As with the `z=0` composite plot, files are grouped by case and ordered by
downstream distance. If downstream volumes overlap earlier volumes, overlapping
downstream `x` columns are masked so upstream values are kept.

To create a combined figure with a static deficit row followed by moving-minus-static
rows sharing `x/D` and `r/D` axes, add `--combined`:

```powershell
python scripts\plot_radial_wake_deficit.py "D:\outputs\test_mean_wake_results" --output-folder "D:\outputs\figures\combined" --rotor-y 0 --rotor-z 0 --rotor-diameter 1200 --invalid-samples zero-or-nan --exclude-1-625d --combined
```

The static row uses `--cmap magma`; moving rows share `--difference-cmap RdBu_r`
with symmetric limits around zero. Negative differences mean reduced deficit.
Use `--difference-limit 0.1` to fix the range to [-0.1, 0.1]. Static limits use
the finite minimum/maximum. Combined plots omit contours and volume labels.
The reference case defaults to `--static-case Static`. Comparisons use matching
downstream distance labels and identical radial bins, interpolating static values
in x onto each moving grid without extrapolating or filling missing samples.
Unmatched coverage remains blank; a moving case with no valid comparison fails.
Each case uses its own stored `u_inf` unless `--u-inf` overrides all inputs.
LF/HF labels default to math-mode St=0.6/1.5 from the reference figure; override
with `--st-lf` and `--st-hf` for your experiment. These are display labels only.
The combined CSV exports both deficits and the plotted difference, and the JSON
run manifest records the comparison method, case order, labels, and color limits.

### Plot Integrated Wake Deficit

To compare cases quantitatively with one value per downstream distance, average
the wake deficit over one cross-plane from each `mean.nc`:

```powershell
python scripts\plot_integrated_wake_deficit.py "D:\outputs\test_mean_wake_results" --output-folder "D:\outputs\figures" --rotor-y 0 --rotor-z 0 --rotor-diameter 1200 --min-valid-fraction 0.8
```

The x-axis is the parsed downstream distance in `D`, for example `1D`,
`1.625D`, and `2.25D`. The y-axis is the area-averaged normalized wake deficit:

```text
mean((U_inf - u_mean) / U_inf)
```

By default the script samples the centre `x` location within each volume and
averages the full measured `y-z` plane. Pass `--rotor-diameter 1200` to average
inside one rotor radius, or `--integration-radius R` to set the radius
directly. It accepts the same discovery conveniences as the radial plotter:
passing `...\Static_1D` automatically includes same-case sibling distances,
`*_z0` folders are excluded by default, and existing output files receive
suffixes such as `_001`.

The integrated command now crops 10% of the physical coordinate span at both
ends of **x, y and z** before reduction (`--crop-fraction 0.1`, default).
Use `--crop-fraction 0` for the original uncropped reduction. The default
`--edge-slices-to-drop` is now 0; a nonzero value trims extra x slices after
cropping. `--exclude-1-625d` optionally excludes that distance for every case.

To regenerate the all-x integrated plot from the current dataset with 10% cuts:

```powershell
python scripts\plot_integrated_wake_deficit.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-folder "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10\figures\integrated_crop10" --rotor-y 0 --rotor-z 0 --rotor-diameter 1200 --all-x-slices --min-valid-fraction 0.8 --min-plane-valid-fraction 0.8 --invalid-samples nan --crop-fraction 0.1 --edge-slices-to-drop 0
```

To integrate the existing radial deficit map, append `--averaging rotor-annular`
and use a separate output folder, e.g. `figures\rotor_radial_bins_crop10`.
This reuses the radial-map averaging function with the same crop, hub coordinates,
validity filters and `--radial-bin-width` (default 25 in coordinate units).
Each radial-bin deficit is weighted by `(r_outer/R)^2 - (r_inner/R)^2`,
where `R=D/2`. The last annular area is clipped to R if needed; the existing
bin mean is unchanged. Choose a bin width dividing R for an exact rotor boundary.

**Every radial bin intersecting `0 <= r < R` must contain at least one valid
voxel and have a finite mean.** If any required bin is missing, the entire x
point is excluded from the plotted averages. No partial-area normalization is
used. The CSV retains rejected points as NaN for auditing, with
`required_radial_bins`, `valid_radial_bins`, and `rotor_area_fraction`.
Neither `--min-plane-valid-fraction` nor `--min-rotor-area-fraction` adds a
coverage filter in this mode; all required radial bins must be populated.

The previous single hub-to-tip profile method is available explicitly as
`--averaging rotor-profile`, with `--rotor-side upper` (default) or `lower`.
It uses the nearest retained z plane to `--rotor-z`, annular-area weights for
the profile samples, and `--min-rotor-area-fraction` (default 1) to control
profile coverage. Both rotor modes reject `--z-plane`.
`--quantity velocity` plots normalized rotor velocity as in the paper;
the default `--quantity deficit` plots its complement. Both are exported to CSV.

Each output has a matching `*_run.json` with the CLI defaults and explicit
values, resolved crop ranges, per-file free-stream velocity, input file metadata,
script hash, assumptions, and output paths. Numbered output names preserve
previous runs. Figures show unconnected scatter points without a title. Static appears first
in black, followed by Surge LF/HF and Pitch LF/HF, with math-mode St labels
controlled by `--st-lf` (0.6) and `--st-hf` (1.5). Axes use `x/D` and
`<delta>_rotor`, the rotor-area mean of the same normalized deficit delta used
in the combined radial map.

### Plot Plane Wake-Deficit Profiles

To make a figure closer to a paper-style wake recovery profile plot, take one
selected plane from each mean volume and extract a 1D deficit profile at the
centre of each volume:

```powershell
python scripts\plot_plane_wake_deficit_profiles.py "D:\outputs\test_mean_wake_results" --output-folder "D:\outputs\figures\figure1_plane_profiles_001" --plane-axis z --plane-value 0 --rotor-y 400 --rotor-diameter 1200 --invalid-samples zero-or-nan
```

For `--plane-axis z`, the script uses the nearest `z` plane and plots the
deficit against `(y - y_rotor) / D`, where `y` is vertical. Pass `--rotor-y`
for this case. For `--plane-axis y`, it uses the nearest `y` plane and plots
against `(z - z_rotor) / D`, where `z` is lateral. Pass `--rotor-z` for this
case. The streamwise profile location is the centre of each volume by default;
pass `--x-value` to force a specific `x`.

The output folder must be new. The script writes the profile PNG, a manifest
CSV, and a `*_data.csv` table with the plotted coordinate, normalized
coordinate, wake deficit, validity flag, selected plane, and selected `x`.

`NaN` and infinite mean values are excluded by default. Use
`--invalid-samples zero-or-nan` for products where old exact-zero holes should
also be removed.

Use `--two-planes --exclude-1-625d` for a 2-row by 4-column figure with
two samples per retained volume (1D, 2.25D, 3.5D and 4.75D), at one-third
and two-thirds of its full physical x span. Panels are sorted by sampled x/D
left to right, continuing on the second row. Titles display x/D to two decimal
places, using the Static sample coordinate (first available case if absent). The nearest
stored x coordinate is selected and both requested and actual coordinates
are recorded in the CSV. This option does not crop the volume and cannot be
combined with `--x-value`. Without it, the single center-profile mode remains.

```powershell
python scripts\plot_plane_wake_deficit_profiles.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-folder "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10\figures\plane_profiles_thirds" --plane-axis z --plane-value 0 --rotor-y 0 --rotor-diameter 1200 --invalid-samples zero-or-nan --two-planes --exclude-1-625d
```

Profile colors match the rotor-averaged plot: Static black first, Surge LF/HF
blue/pink, Pitch LF/HF green/orange. Legends use math-mode St (override with
`--st-lf` and `--st-hf`), and the deficit axis is delta. A JSON run manifest
records the CLI options and sampling assumptions alongside the profile CSVs.

### Compute Turbulent Kinetic Energy

Compute turbulent kinetic energy from a raw 4D time series and an already
computed mean velocity file:

```powershell
python main.py "path\to\raw_file.nc" --tke --mean-file outputs\temporal_mean.nc --output outputs\tke.nc
python main.py --case static_x3p5d --tke
python main.py --case static_x3p5d --processing-id static_x3p5d_02 --tke
```

The command computes:

```text
k = 0.5 * (mean(u_prime^2) + mean(v_prime^2) + mean(w_prime^2))
```

where `u_prime = u - u_mean`, `v_prime = v - v_mean`, and
`w_prime = w - w_mean` at each voxel. Missing raw samples are ignored using the
same `--zero-mask` and `--invalid-samples` modes as temporal averaging.

Options:

- `--mean-file path.nc`: temporal-average file containing `u_mean`, `v_mean`,
  and `w_mean`. It must have the same `x`, `y`, `z` grid as the raw file.
- `--processing-id ID`: with `--case`, choose which case output folder supplies
  `mean.nc`, for example `static_x3p5d_02`. If omitted, exactly one matching
  `outputs/{case_id}*/mean.nc` file must exist.
- `--output path.nc`: output file for the TKE volume.
- `--overwrite`: allow replacing an existing output file.
- `--chunk-size N`: number of time steps read at once.
- `--zero-mask component`: default. When zeros are treated as invalid, apply
  the zero mask independently for `u`, `v`, and `w`.
- `--zero-mask vector`: when zeros are treated as invalid, reject a sample only
  when `u`, `v`, and `w` are all exactly zero.
- `--invalid-samples {zero,nan,zero-or-nan,none}`: choose whether missing raw
  samples are exact zeros, `NaN`/infinite values, both, or nothing.

The output file contains `x`, `y`, `z`, `u_prime2_mean`, `v_prime2_mean`,
`w_prime2_mean`, component counts, and `tke`. Provenance metadata records both
the raw source file and the mean velocity file used to create the result.
With `--case`, the default output is written beside the mean file, for example
`outputs\static_x3p5d\tke.nc`.

### Compute Reynolds Stresses

Compute selected Reynolds stress components from a raw 4D time series and an
already computed mean velocity file:

```powershell
python main.py "path\to\raw_file.nc" --reynolds-stress --mean-file outputs\temporal_mean.nc --stress-components uv --output outputs\reynolds_uv.nc
python main.py "path\to\raw_file.nc" --reynolds-stress --mean-file outputs\temporal_mean.nc --stress-components uu vv ww --output outputs\reynolds_diagonal.nc
python main.py "path\to\raw_file.nc" --reynolds-stress --mean-file outputs\temporal_mean.nc --stress-components all --output outputs\reynolds_all.nc
python main.py --case static_x3p5d --reynolds-stress --stress-components all
python main.py --case static_x3p5d --processing-id static_x3p5d_02 --reynolds-stress --stress-components uv
```

The available components are `uu`, `uv`, `uw`, `vv`, `vw`, and `ww`, where:

```text
uv = mean(u_prime * v_prime)
```

and similarly for the other components. Missing raw samples are ignored using
the same `--zero-mask` and `--invalid-samples` modes as temporal averaging.

Options:

- `--mean-file path.nc`: temporal-average file containing `u_mean`, `v_mean`,
  and `w_mean`. It must have the same source file provenance and `x`, `y`, `z`
  grid as the raw file.
- `--processing-id ID`: with `--case`, choose which case output folder supplies
  `mean.nc`, for example `static_x3p5d_02`. If omitted, exactly one matching
  `outputs/{case_id}*/mean.nc` file must exist.
- `--stress-components uu uv ...`: one or more components to compute. Use
  `all` to compute all six independent components.
- `--output path.nc`: output file for the Reynolds stress volume.
- `--overwrite`: allow replacing an existing output file.
- `--chunk-size N`: number of time steps read at once.
- `--zero-mask component`: default. When zeros are treated as invalid, apply
  the zero mask independently for each component used in a stress product.
- `--zero-mask vector`: when zeros are treated as invalid, reject a sample only
  when `u`, `v`, and `w` are all exactly zero.
- `--invalid-samples {zero,nan,zero-or-nan,none}`: choose whether missing raw
  samples are exact zeros, `NaN`/infinite values, both, or nothing.

The output file contains `x`, `y`, `z`, one `{component}_reynolds_stress`
dataset for each requested component, and matching `{component}_count`
datasets. Provenance metadata records both the raw source file and the mean
velocity file used to create the result.
With `--case`, the default output is written beside the mean file, for example
`outputs\static_x3p5d\reynolds_stresses.nc`.

### Apply A Valid-Fraction Cutoff To An Existing Average

If you already have a temporal-average file, apply a valid-count cutoff without
re-reading the raw 4000-frame time series:

```powershell
python main.py outputs\temporal_mean.nc --apply-valid-fraction 0.8 --output outputs\temporal_mean_80pct.nc
```

This reads `u_count`, `v_count`, and `w_count`, sets means to `NaN` where the
valid count is below the requested fraction, recomputes `speed_from_mean`, and
writes a new file. The source average file is not modified.

This command also refuses to overwrite existing outputs unless `--overwrite`
is passed.

### Compare Raw Export Planes

Before choosing which DaVis/export parameters to use, compare the temporal mean
and standard deviation on matching planes from several raw exports:

```powershell
python scripts\compare_export_planes.py Static_3.5D__b128.nc Static_3.5D__b128f.nc --labels b128 b128f --output outputs\export_planes_speed.png
```

By default, the script compares `speed` on three planes:

- two planes perpendicular to the streamwise direction, at one-third and
  two-thirds of the common overlapping `x` range
- one streamwise-vertical plane, centered in the common overlapping `y` range

The output figure has one row per export. For each plane it shows the temporal
mean and temporal standard deviation with shared color scales.
When the command starts, it prints all received arguments and all defaults used,
including the resolved default plane coordinates and nearest plane indices for
each file.

If two exports have different physical overlap, use difference mode to project
one export onto the other export's plane grid over the common domain:

```powershell
python scripts\compare_export_planes.py b96.nc b128.nc --labels b96 b128 --quantity speed --difference --reference-grid second --output outputs\b128_minus_b96_planes.png
```

In this mode the figure shows, for each plane, the reference field, the
comparison field interpolated onto the reference grid, and the difference.
Values outside the common overlap are not extrapolated.

Useful options:

- `--quantity {speed,u,v,w}`: choose what to compare.
- `--invalid-samples {zero,nan,zero-or-nan,none}`: choose which raw samples are
  excluded from the temporal mean and standard deviation.
- `--x-planes X1 X2`: choose the two streamwise-normal planes manually.
- `--y-plane Y`: choose the streamwise-vertical plane manually.
- `--labels name1 name2 ...`: display names for each export.
- `--difference`: for two files, plot projected differences on a shared grid.
- `--reference-grid {first,second}`: choose which file supplies the plotted
  grid in difference mode.
- `--output path.png`: output figure path.

### Visualize A Temporal-Average Volume

Plot one `x`, `y`, or `z` plane from a postprocessed temporal-average file:

```powershell
python main.py outputs\temporal_mean.nc --average-plane --plane z --plane-value 0
python main.py outputs\temporal_mean.nc --average-plane --plane x --plane-value 0 --quantity u
python main.py outputs\temporal_mean.nc --average-plane --plane y --plane-value 0 --quantity speed
python main.py outputs\temporal_mean.nc --average-plane --plane z --plane-value 0 --min-valid-fraction 0.8
python main.py outputs\temporal_mean.nc --average-plane --plane z --plane-value 0 --save outputs\temporal_mean_z0.png
python main.py outputs\temporal_mean.nc --average-plane --plane z --plane-value 0 --quantity u --vmin 3 --vmax 4 --contour-step 0.05
```

Options:

- `--plane {x,y,z}`: slice direction. The selected coordinate is held
  constant.
- `--plane-value VALUE`: requested coordinate value for the selected plane.
  The nearest available coordinate is used.
- `--quantity {speed,u,v,w}`: scalar field shown as the color background.
  `speed` is the 3D velocity magnitude from the mean vector.
- `--min-valid-fraction F`: mask the displayed slice without modifying the
  file. For `speed`, a pixel is masked if any velocity component is below the
  threshold.
- `--quiver-step N`: arrow spacing. Larger values draw fewer arrows.
- `--save path.png`: save the figure instead of opening an interactive window.

When opened interactively, the temporal-average plane viewer includes sliders
and editable `Color min` / `Color max` fields. Press Enter to apply a color
limit; leave a field blank for automatic scaling. The `--vmin` and `--vmax`
options set initial limits and also apply to saved figures. Contour lines are
drawn every 0.05 velocity units (0.05 m/s for data stored in m/s), with labels,
within the displayed color range. Use `--contour-step VALUE` to change this
interval or `--contour-step 0` to disable contours. Contours follow the selected
plane and valid-sample mask. Explicit color limits persist when changing planes.

The sliders control the selected plane index and minimum valid-sample fraction. The `<` and
`>` buttons beside the plane slider move exactly one plane at a time. The
left/down arrow keys also move to the previous plane, and the right/up arrow
keys move to the next plane. `--min-valid-fraction` sets the initial slider
value. Valid-fraction masking requires valid-sample counts in the mean file:
`vector_count` for vector-mask products, or `u_count`, `v_count`, and `w_count`
for component-mask products. Batch products store `vector_count` by default
unless created with `scripts\prepare_mean_wake_products.py --no-store-counts`.
If counts are missing, the figure title reports that the mask is unavailable.
Saving with `--save` writes a static PNG using the requested command-line
values.

### Compare Single And Double Precision

Compare fluctuation and TKE quantities between the double-precision
`Static_3.5D__b128.nc` file and the single-precision `Static_3.5D__b128f.nc`
file in a wake shear-layer cube:

```powershell
python scripts\compare_precision_fluctuations.py --output outputs\precision_fluctuation_comparison_b128_180mm.txt
```

By default, the cube is centered at `y = 600 mm`, the center of the `x` range,
and `z = 0 mm`, with a half-width of `90 mm` in every direction. This gives a
180 mm x 180 mm x 180 mm analysis volume. Use `--half-width 30` for the
original 60 mm cube. Use `--invalid-samples {zero,nan,zero-or-nan,none}` to
choose which raw samples are excluded from the fluctuation statistics.

### Compare Squared Swirling-Strength Exports

Compare two table-like 3D exports that already contain squared swirling
strength, without recomputing velocity gradients:

```powershell
python scripts\compare_squared_swirling_strength_exports.py fine_export.csv coarse_export.csv --label-a fine --label-b coarse --coordinate-unit mm --output-folder outputs\swirl_compare
```

The script looks for `x`, `y`, `z`, and a squared swirling-strength column with
names such as `lambda_ci_squared`, `lambda_ci^2`, `LambdaCi2`,
`swirling_strength_squared`, `swirl2`, or `lambda2`. If `u` is present it also
plots the centre-plane `u/U_inf`.

Useful options:

- `--rotor-diameter 1.2`: rotor diameter `D` in metres.
- `--u-inf 4.0`: inflow velocity in m/s.
- `--coordinate-unit {m,mm}`: convert coordinates to metres before analysis.
- `--min-component-size N`: remove detected vortex regions with fewer than
  `N` grid cells.
- `--remove-boundary-components`: ignore components touching the domain
  boundary.

Outputs include grid-quality diagnostics, field-comparison metrics, detected
component properties, component matches, plots, and a recommendation report.

### Detect Vortex Cores From Exported Swirling Strength

For vortex-core detection, the code follows the swirling-strength criterion
described in the VortexFitting methodology:
<https://guilindner.github.io/VortexFitting/methodology.html#swirling-strength-criterion>.
In this repository we use the already exported squared swirling-strength field
directly; we do not recompute `lambda_ci` from velocity gradients.

For the DaVis NetCDF exports where `swir` appears to store `-lambda_ci^2`, use
`--use-davis-values` when you want to avoid any zero or velocity-hole masking
and inspect exactly what DaVis exported:

```powershell
python scripts\compare_squared_swirling_strength_exports.py "D:\Static_3.5D__b64v50oallvar_f.nc" --detect-only --label-a b64 --frame 0 --swirl-variable swir --swirl-sign negative --use-davis-values --coordinate-unit mm --core-threshold p99 --min-component-size 3 --output-folder outputs\vortex_cores_b64_frame0
```

This saves `vortex_core_overview.png`, `detected_components.csv`,
`grid_quality.csv`, and `vortex_core_report.json`.

To inspect how vortex-core candidates evolve over time in a `z` plane, open the
interactive viewer:

```powershell
python scripts\compare_squared_swirling_strength_exports.py "D:\Static_3.5D__b64v50oallvar_f.nc" --inspect-z --label-a b64 --frame 0 --z-value 0 --swirl-variable swir --swirl-sign negative --use-davis-values --coordinate-unit mm --inspect-percentile 99 --min-component-size 3
```

The viewer has sliders for frame, `z` index, and percentile threshold. It
displays the non-dimensionalized exported `lambda_ci^2` field, contours the
active threshold, and marks detected component weighted centroids and peaks.
If you instead want to hide missing velocity regions, replace
`--use-davis-values` with `--hole-mask velocity-zero`.

To compare two exports side by side in one interactive window, pass both files
and use `--inspect-z-compare`:

```powershell
python scripts\compare_squared_swirling_strength_exports.py "D:\Static_3.5D__b64v50oallvar_f.nc" "D:\Static_3.5D__b64v75oallvar_f.nc" --inspect-z-compare --label-a b64v50 --label-b b64v75 --frame 0 --z-value 0 --swirl-variable swir --swirl-sign negative --use-davis-values --coordinate-unit mm --inspect-percentile 99 --min-component-size 3
```

The comparison viewer uses one frame slider, one physical `z` slider, and one
threshold-percentile slider. Each file uses its nearest available `z` plane to
the requested physical value, and the two panels share the same color scale at
each slider position.

To save a GIF of the same z-plane detector through time:

```powershell
python scripts\compare_squared_swirling_strength_exports.py "D:\Static_3.5D__b64v50oallvar_f.nc" --animate-z --label-a b64 --z-value 0 --swirl-variable swir --swirl-sign negative --use-davis-values --coordinate-unit mm --inspect-percentile 99 --min-component-size 3 --fps 10 --start 0 --stop 4000 --step 1 --save outputs\vortex_cores_b64_z0.gif
```

The GIF uses one fixed color scale for the whole selected time range. By
default, the color maximum is the largest frame-wise 99.5th percentile among
the selected frames. Use `--color-vmax VALUE` to set it manually. Use a larger
`--step` for a lighter preview GIF, for example `--step 10`.

## 3D Q-criterion surfaces and GIF animation

Use `scripts/visualize_q_criterion.py` to visualize the exported `qcri` field.
Run these commands from the repository root after installing `requirements.txt`
(including Plotly and scikit-image). The default data folder is
`D:\binning64voxel75overlap_z0`; override it with `--folder`, or select an exact
export with `--file`.

Open an interactive HTML view of one station:

```powershell
python scripts/visualize_q_criterion.py --case Static --distance 1D --frame 0 --threshold 20
```

Combine all distances for one case in the same view:

```powershell
python scripts/visualize_q_criterion.py --case Static --all-distances --threshold 20
```

Replace `Static` with `SurgeLF` to select the other case. Combined plots use the
exported coordinates and a shared threshold, with separate station colors.
The HTML supports rotation, zoom, and switching to points above the threshold.
It saves to `outputs/q_criterion/<file>_frame<index>.html`, or
`outputs/q_criterion/Static_all_distances_frame0.html` for the combined example.
Use `--output path.html` to choose another destination and `--no-open` to save
without opening the browser.

Save an animated GIF of all Static stations at **Q* = 20**:

```powershell
python scripts/visualize_q_criterion.py --case Static --all-distances --threshold 20 --gif outputs/q_criterion/Static_Q20.gif --start-frame 0 --stop-frame 200 --frame-step 5 --fps 20
```

This saves 40 frames (source indices 0, 5, ..., 195) to
`outputs/q_criterion/Static_Q20.gif`. The stop index is exclusive; if omitted,
the animation runs to the end of the shortest selected recording. GIF export
uses `--start-frame`, whereas HTML uses `--frame`. `--gif` produces a GIF instead
of HTML. Use `--elevation` and `--azimuth` to adjust the fixed GIF camera, and
`--no-open` to save without opening a viewer. Larger frame steps produce shorter
previews; long GIFs require more memory because Pillow retains rendered frames.

`--threshold` is in normalized units **Q* = Q D²/U_inf²**, assuming exported Q
is in s⁻². Defaults are D = 1.2 m, U_inf = 4 m/s, and coordinates in mm;
override these with `--rotor-diameter`, `--u-inf`, and `--coordinate-unit`.
Without `--threshold`, the level is the 90th percentile of positive valid Q
values pooled across the selected stations. For GIFs this is calculated once
from the first selected frame and held fixed throughout playback, along with
the camera and axis limits. `--percentile` changes that default percentile.

The combined animation plays separate recordings together; matching frame
indices do not synchronize the acquisitions. It shows evolution within each
station, but cannot track the same structure between stations. Playback FPS
is independent of acquisition rate, and the overlay shows elapsed time within
each recording. The z0 files contain only three lateral planes, so the surfaces
represent thin slabs with gaps and overlaps retained between measured volumes.

See [the Q-criterion workflow guide](docs/q_criterion_3d.md) for masking and
additional rendering details.

## Turbulence Intensity Maps

Compute streamwise temporal fluctuation intensity from an interpolated velocity
file, reusing its adjacent `mean.nc` when available:

```powershell
python scripts/plot_turbulence_intensity.py "path/to/Flow_3.5D/interpolated_velocity.nc" --output-folder outputs/Flow_3.5D_TI
python scripts/batch_turbulence_intensity.py "path/to/case_root" --dry-run
python scripts/batch_turbulence_intensity.py "path/to/case_root" --vmax 5
.\scripts\batch_turbulence_intensity.bat "path/to/case_root" --vmax 5
python scripts/plot_case_turbulence_intensity.py "path/to/case_root" --case Flow --vmax 5 --output outputs/Flow_TI_combined.png
```

The Python and `.bat` batch commands are alternatives. Batch outputs are saved
beside each case's mean file; single-file outputs use a new directory unless
`--alongside-mean` is passed. Products include PNG maps, full-volume NPZ fields,
and provenance manifests. The combined plot reads saved NPZs without recomputing
TI; rerunning it replaces the combined figure.

The default is `100 * u_rms / abs(u_mean)`, with at least 80% valid temporal
coverage and two samples. Use `--reference-velocity 4.0` for fixed normalization,
`--min-valid-fraction` for coverage, and `--mean-file` on the single-file command
to select a mean explicitly. Interpolated samples and coherent oscillations are
included. See [the TI guide](docs/turbulence_intensity.md) for masking, batch
selection, output protection, and definitions.

## POD Common Support And Frequency-Band Comparisons

For ordinary single-volume and batch POD commands, see
[the POD guide](docs/pod_workflow.md). To compare cases on identical spatial
support at each downstream station, first prepare a mask and inspect the saved
`review.html`, `review.md`, and coverage report:

```powershell
python scripts/pod_common_mask.py prepare --flow-folder "path/to/flow_root" --cases-folder "path/to/cases_root" --min-valid-fraction 0.8 --modes 100 --output-subfolder pod_common_valid80_modes100 --output outputs/pod_common_review
python scripts/pod_common_mask.py run outputs/pod_common_review/plan.json --volumes 1
```

Preparation does not run POD. The second command executes only the 1D station;
omit `--volumes` to run all prepared stations. Use new preview and POD output
directories. The mask intersects valid support across cases after alignment to
the reference grid, without extrapolation. Means are recomputed per case;
remaining temporal gaps become zero fluctuations, not reconstructed samples.
`scripts/pod_volume.py` and `scripts/pod_folder.py` also accept
`--spatial-mask path/to/volume_1D_mask.npz`; validity settings must match the
prepared mask, and `--mean-file` cannot be combined with it.

To save separate velocity copies aligned only in z, without running POD:

```powershell
python scripts/align_velocity_z.py "path/to/PitchHF_1D/interpolated_velocity.nc" "path/to/PitchLF_1D/interpolated_velocity.nc" --reference "path/to/Flow_1D/interpolated_velocity.nc" --output-root outputs/pitch_aligned
```

This requires matching x/y grids, preserves timestamps, and writes into a new
root with the source case folder names. See
[the common-mask guide](docs/pod_common_mask_workflow.md) for alignment rules,
mask provenance, and saved-plan validation.

Generate spectra from saved PODs, integrate a band, then compare the Flow and
turbine-case CSVs at matching downstream stations:

```powershell
python scripts/pod_spectra_folder.py "path/to/flow_root" --pattern "*/pod_common_valid80_modes100/pod.h5" --output-subfolder modal_spectra
python scripts/pod_spectra_folder.py "path/to/cases_root" --pattern "*/pod_common_valid80_modes100/pod.h5" --output-subfolder modal_spectra
python scripts/integrate_pod_band.py "path/to/flow_root" --pattern "*/pod_common_valid80_modes100/modal_spectra/modal_spectra.h5" --band-hz 0 1 --output outputs/flow_band_0_1Hz.csv
python scripts/integrate_pod_band.py "path/to/cases_root" --pattern "*/pod_common_valid80_modes100/modal_spectra/modal_spectra.h5" --band-hz 0 1 --output outputs/cases_band_0_1Hz.csv
python scripts/compare_pod_band.py --flow-csv outputs/flow_band_0_1Hz.csv --cases-csv outputs/cases_band_0_1Hz.csv --output outputs/pod_band_comparison
```

These commands read saved products and protect existing outputs. Band energy
includes only saved modes, while fractions retain the full POD energy
denominator. Integration includes bin centres at both boundaries, so adjacent
bands can share a bin. The comparison does not itself enforce common support;
choose matching processing runs. See [the spectra guide](docs/pod_spectra_workflow.md)
for estimators, output columns, and interpretation.

## Flow–Static TKE Slab Comparison

Use the existing `--tke` command (above) to create `tke.nc` beside each case's
`mean.nc`, matching its missing-sample policy. For the interpolated files with
vector masking and NaN missing values, for example:

```powershell
python main.py "path/to/Flow_1D/interpolated_velocity.nc" --tke --mean-file "path/to/Flow_1D/mean.nc" --zero-mask vector --invalid-samples nan --chunk-size 250 --output "path/to/Flow_1D/tke.nc"
python scripts/compare_slab_tke.py --flow-root "D:\binning64voxel50overlap\outputs_flow" --static-root "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output-folder outputs/figures/flow_static_tke
```

The comparison requires matching `Flow_<station>D/tke.nc` and
`Static_<station>D/tke.nc` files. It saves PNG/PDF plots, a CSV and a manifest
in a new output folder (SVG is also saved for editing). A single panel shows
Static contributions `0.5*mean(u_prime^2)`, `0.5*mean(v_prime^2)`,
`0.5*mean(w_prime^2)` in m²/s² on the left axis (solid lines), with
`100 * Flow_component / Static_component` on the right axis (dashed lines).
Total TKE is not plotted. Blue circles denote u, vermilion squares v, and
green triangles w; open markers distinguish percentages. Vector PDF/SVG and
300 dpi PNG are saved. Undefined ratios (Static energy <= 0) are left missing.

For this and subsequent TKE comparisons, defaults exclude the **1.625D volume**
and the **first and last 0.1D slab of every remaining volume**. This is geometric
edge trimming, performed before checking whether the bins contain valid voxels.
`--exclude-stations` (default 1.625) and `--edge-slabs` (default 1 per end) expose
these selections. The CSV contains only the retained slabs; the manifest records
the exclusions and plotting conventions.

Defaults are `--slab-width-d 0.1`, `--rotor-diameter 1200` in coordinate units,
and `--min-valid-fraction 0.8` (strictly greater than). Spatial averages use
equal voxel weights and shared support across both cases and all components.
The cropped Flow grid is the reference; differing grids are aligned linearly
without extrapolation. There is no wake-deficit mask. Slabs are anchored at
x/D=0, edge slabs are removed as above, and station segments remain separate.
The CSV records retained/available voxels and sampled x extents. Interpolated
samples are included when present in the TKE input. The difference measures
excess fluctuation energy, not a turbine energy-production budget.

## Flow–Static POD Mode Comparison Panels

Compare the first five modes at 1D, 3.5D and 4.75D using existing common-support
PODs and saved Welch spectra only:

```powershell
python scripts/compare_flow_static_modes.py --flow-root "D:\binning64voxel50overlap\outputs_flow" --static-root "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output outputs/figures/flow_static_mode_comparison
```

Use a new output directory. Defaults read `pod_common_valid80_modes100/pod.h5`
and its `modal_spectra_common100/modal_spectra.h5`; override with `--pod-folder`
and `--spectra-folder`. `--stations 1 3.5 4.75` selects the volumes. The script
requires identical coordinates, support and weights within each Flow–Static pair.
It never reads raw velocity files or recomputes POD or spectra.

Open `index.html` to browse eight panels, or `flow_static_mode_panels.pdf` for
all pages. Individual PNG/PDF files include a spatial/spectral similarity
overview, a 5-by-3 frequency panel, and first-five-mode x-y and y-z panels at
each station with u/v/w shown side by side for both cases. Spatial fields share
a symmetric color scale within each page; gray denotes excluded support.
Display signs are fixed without changing mode ranks, and their choices and slice
coordinates are recorded in `manifest.json`. The x-y slice is nearest z=0 with
support; the y-z slice is nearest the interior streamwise midpoint with support.

Spatial comparisons omit one 0.1D bin from each end (`--edge-slabs 1`,
`--slab-width-d 0.1`, diameter 1200 coordinate units via `--diameter`). Saved
spectra and energy fractions still describe the original POD volumes. Spectral
curves are normalized over their full frequency range; `--max-hz 20` limits only
the display. Spectral overlap is the integral of the minimum of unit-area PSDs
over the shared saved frequency range, not cross-record coherence.

`best_matches.csv`, `report.md`, and `similarity_matrices.npz` compare the leading
five Flow modes against both the first five and all saved Static modes. Spatial
similarity is the absolute weighted vector-field cosine on the interior support;
it is sign invariant. Matches are independent, not a one-to-one assignment, and
similarity alone does not establish a shared physical mechanism. Modes with
similar energies can mix within their subspace; saved higher modes are approximate.

## Mean Slab Velocities And Wake Geometry

Export equal-voxel spatial averages of temporal mean velocity over each y-z
slab, using case folders containing `mean.nc` and valid-sample counts:

```powershell
python scripts/plot_slab_vertical_velocity.py "path/to/flow_root" --case-pattern "Flow*" --quantity v --output-folder outputs/slabs/Flow
python scripts/plot_slab_vertical_velocity.py "path/to/cases_root" --case-pattern "Static*" --quantity v --output-folder outputs/slabs/Static
python scripts/compare_slab_vertical_velocity.py outputs/slabs --central-fraction 0.6 --output-folder outputs/slabs_comparison
python scripts/common_mask_slab_velocity.py outputs/slabs --quantity v --reference-case Flow --output-folder outputs/slabs_common
python scripts/compare_slab_vertical_velocity.py outputs/slabs_common --central-fraction 0.6 --mask-description "Common spatial support" --output-folder outputs/slabs_common_comparison
```

Repeat the export for other case patterns before comparing. The exporter accepts
`--quantity u`, `v` (vertical, default), or `w`; the comparison command reads
vertical-velocity CSVs only. Coverage must be **strictly greater than**
`--min-valid-fraction` (default 0.8). `--rotor-diameter` defaults to 1200 in
coordinate units. Exports contain CSV, PNG, PDF, HTML, and a manifest; comparisons
preserve separate volume segments and optionally select their central extent.

The common-mask command discovers original mean files through the vertical-slab
export manifests, then recomputes averages on their shared valid support. Every
station must contain all discovered cases. It crops the reference grid to the
shared extent, aligns differing grids linearly without extrapolation, and saves
per-case CSVs, manifests, and `common_masks.npz`. Its `--quantity` can also select
u or w, but those CSVs cannot be passed to the vertical comparison command.
Use new output directories for all these commands.

For static wake geometry, input folders must contain `Static*/mean.nc` with
`u_mean` and a positive `u_inf` attribute. Export two interior y-z slices per
volume, then build an interactive 3D view from those saved slices:

```powershell
python scripts/plot_static_wake_yz.py "path/to/cases_root" --output-folder outputs/static_yz
python scripts/plot_static_wake_3d.py outputs/static_yz --output outputs/static_slices.html
```

The slices are nearest to one-third and two-thirds of each volume's downstream
extent. Outputs include PNG/PDF figures, `planes.npz`, and `manifest.json`.
The 3D command reads the latter two files; it does not create a full volume.

For full-volume deficit isosurfaces and measured wake-centre traces:

```powershell
python scripts/plot_static_wake_volume.py "path/to/cases_root" --min-valid-fraction 0.8 --output-folder outputs/static_volume
python scripts/fit_static_wake_center.py outputs/static_volume/measured_wake_center.csv --edge-fraction 0.2 --output-folder outputs/static_center_fits
```

The volume command writes `static_wake_volume.html`, `measured_wake_center.csv`,
and a manifest. `--case-pattern` and `--case-label` select other cases; the
optional coverage cutoff requires counts and uses a strict greater-than test.
The fit command reads that CSV and adjacent manifest, excludes 20% from each
end of each volume by default, and saves individual/pooled linear fits, CSVs,
PNG/PDF/HTML figures, and edge-selection sensitivity in its manifest. The centre
is the positive-deficit centroid within measured coverage; truncation can shift
it, and fit R² is descriptive. These tools use new output paths and default to
a rotor diameter of 1200 coordinate units. Plotly and scikit-image are included
in `requirements.txt` for the interactive volume plots.

## 7-Hole-Probe Profiles And Spectra

Compare the predefined floor/no-floor recording pairs, or calculate velocity
PSDs for selected recordings and heights:

```powershell
python scripts/compare_7hp_floor.py --data-dir "path/to/Data7HPpost" --output outputs/7hp_floor_comparison
python scripts/psd_7hp.py 1028 --data-dir "path/to/Data7HPpost" --component 6
python scripts/psd_7hp.py 1028 --compare 1020 1060 --data-dir "path/to/Data7HPpost" --component 5 --heights 200 600 1000
```

The floor comparison saves profile/distribution figures, tables, and a manifest;
reruns can replace its outputs. It retains MATLAB's streamwise profile
convention and labels transverse components by column number unless
`--vertical-column 5` or `6` is supplied (`--vertical-sign` controls its sign).
The physical mapping of those transverse columns is not confirmed.

PSD component aliases are `u`/`4`, `v`/`5`, and `w`/`6`; these are column aliases.
The default sample rate is 245 Hz (`--fs` overrides it), with 1024-sample Welch
segments and 50% overlap. Each PSD run creates a new output directory with
PNG/PDF figures, PSD and summary CSVs, and a manifest; `--output` selects it.
Recording 1061 includes continuation 1063 unless `--no-continuation` is used.
See [the 7HP PSD guide](docs/7hp_psd.md) for data paths, height selection,
sampling assumptions, and spectral settings.

After an editable install, `ptv-7hp-psd` provides the same PSD command;
`python -m ptv_flow.probe_psd` also works.

## Optional Editable Install

For repeated use, install the repository as a local Python package:

```powershell
python -m pip install -e .
```

Then run the command from anywhere:

```powershell
ptv-flow "path\to\file.nc" --animate --fps 40
```

The direct script still works:

```powershell
python main.py "path\to\file.nc" --frame 0
```

## Repository Layout

```text
.
├── main.py                 # Backward-compatible command-line entry point
├── ptv_flow/
│   ├── cli.py              # Command-line arguments
│   ├── inspect.py          # Interactive raw/average cell inspector
│   ├── postprocess.py      # Temporal averaging and averaged-volume reader
│   ├── reader.py           # Lazy NetCDF/HDF5 reader
│   └── visualize.py        # Matplotlib animation code
├── scripts/
│   └── extract_test_fixture.py
├── tests/
│   ├── data/tiny_flow.nc   # Small committed fixture for unit tests
│   ├── test_cli.py
│   ├── test_inspect.py
│   ├── test_postprocess.py
│   └── test_reader.py
├── requirements.txt        # Fast dependency install
├── requirements-dev.txt    # Test and pre-commit dependencies
├── pyproject.toml          # Optional editable/package install
├── .pre-commit-config.yaml # Commit-time checks
├── .gitattributes          # Stable Python line endings
└── .gitignore              # Keeps data, caches, and exports out of git
```

## Data Files

Large `.nc` files are intentionally ignored by git. Keep them locally, on a
shared drive, or in a `data/` directory. Pass the file path explicitly when it
is not named `Static_3.5D__b128f.nc` in the repo root.

## Python API

```python
from ptv_flow import FlowDataset

with FlowDataset("path/to/file.nc") as flow:
    print(flow.describe())
    print(flow.voxel_size())
    plane = flow.read_z_plane(time_index=0, z_index=flow.nearest_z_index(0.0))
    speed = plane.speed
```
