# Expanded temporal coverage for the stress/transport analysis

From the repository root, run:

```powershell
python scripts/rerun_transport_valid50.py
```

If the data drive has moved, use:

```powershell
python scripts/rerun_transport_valid50.py --root "E:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10"
```

Use `--preflight-only` to check the input files without calculating anything.
The default output is `outputs/figures/transport_valid_gt50`. Existing data and
previous analysis outputs are preserved. The previous native stress caches show
90% temporal validity; their metadata is the settings template for this rerun.

The new rule is strictly **more than 50% valid simultaneous u, v, w samples per
voxel**, evaluated across the recording. A voxel with exactly 50% is excluded.
This differs from the acquisition's 50% voxel overlap, regional spatial coverage,
and plotting display gates. The latter gates are retained so figures still flag
poor spatial support. No missing velocities are reconstructed. The previous
policy on existing interpolated samples is retained.

The saved 90% stress caches only contain stresses on their original support;
lowering a plotting gate cannot recover the missing stresses. The workflow first
generates expanded energy references from the original velocity records, then
runs the existing stress and transport scripts with separate caches. The same
geometry, 32 phase bins, minimum three samples per bin, phase origin, and
decomposition are retained. Phase-resolved estimates still require those phase
sampling checks; temporal coverage alone does not guarantee phase eligibility.
Shared-case masks and derivative-neighbour requirements still apply to comparisons.

The workflow covers the previous full-volume five-case comparison at 1D, 2.25D,
3.5D and 4.75D. The 1.625D data were part of the separate vortex study. Instantaneous
Q-peak tracking on the 75%-overlap z0 volumes has no corresponding recording-wide
validity threshold and is unchanged. The previously abandoned partial momentum
integrals are not rerun.

Stages run in this order: energy references; stress profiles/maps; energy figures;
spatial and block-bootstrap robustness; phase-resolved coherent/residual transport;
mean-shear context; temporal-window audit; convergence/cancellation; coherent
transport maps; transverse stress-gradient analysis; old/new coverage and stress comparisons. The default bootstrap
count remains 1000. Mean-shear and detailed temporal diagnostics retain their
previous 2.25D and 3.5D scope.

`native_coverage_comparison.csv` reports added native voxels and the original
threshold. `stress_profile_comparison.csv` joins the previous and expanded
estimates, shared spatial coverage and signed changes. Added voxels can change
both the stress estimates and the spatial averaging region; a difference between
runs alone does not demonstrate a physical change or improved accuracy.

`run.log` records subprocess output, and `run_status.json` records completed
stages. Source/reference fingerprints protect cache reuse. An interrupted energy
reference without a completed provenance record is refused rather than silently
accepted. Inspect that partial output before choosing a fresh output folder.
Use `--stages` to select stages with existing prerequisites, for example:

```powershell
python scripts/rerun_transport_valid50.py --stages stresses energy comparison
```

If an earlier version stopped at `A phase bin became empty on fixed support`,
the stress and robustness stages have already completed. With the updated
phase script, resume using the existing caches:

```powershell
python scripts/rerun_transport_valid50.py --stages phase shear audit convergence mechanism comparison
```

The phase script retains full-record estimates and fixed masks. A bootstrap
resample missing any phase at a contributing voxel invalidates the affected
region/draw. Bounds remain unavailable if any requested draw is invalid;
valid/requested draw counts and the reason are saved in `cycle_summary.csv`.
Successful draws are not selected to manufacture an interval.

The transverse stress-gradient stage can be run independently from existing
native stress caches and mean files:

```powershell
python scripts/rerun_transport_valid50.py --stages gradients
```

For station, mask, region or derivative-stencil choices, use
`python scripts/compare_stress_gradients.py --help`. Its output folder is
`outputs/figures/transport_valid_gt50/stress_gradients`. The associated notation
and manuscript methods are in `docs/manuscript_transport_methods.md`.

Until all required original result files are available and the stages finish,
there are no new measured results or revised physical conclusions from this run.
