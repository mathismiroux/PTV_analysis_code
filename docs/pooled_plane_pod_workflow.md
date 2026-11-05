# Common POD across transverse planes and cases

Run from the PTV_code repository root:

```powershell
python scripts/pooled_plane_pod.py --output outputs/pooled_planes_valid50_modes100
```

This uses the saved 420-point candidate transverse mask in
`outputs/common_plane_coverage_40_60_80_without_1p625D`, the planes at 40%, 60% and
80% of the saved streamwise coordinate interval, and the original source paths in
`outputs/pod_common_wake_valid50_review/plan.json`.
The volumes are 1D, 2.25D, 3.5D and 4.75D; cases are Static, SurgeLF, SurgeHF,
PitchLF and PitchHF. There are 60 case-plane datasets.

For a read-only input check without processing velocity arrays:

```powershell
python scripts/pooled_plane_pod.py --check-inputs
```

The strict default preserves the requested mask. If any candidate point fails
the >=50% temporal completeness requirement after interpolation in any dataset,
the script saves the validity audit and stops. To permit removing those points
from every dataset consistently, use an explicit option and a new output folder:

```powershell
python scripts/pooled_plane_pod.py --mask-policy shrink --output outputs/pooled_planes_valid50_validated_modes100
```

`--scratch C:/path/to/existing/local/temp` selects temporary storage. Default is
the system temporary directory. Temporary arrays need about 3.63 GB for the
current 60 datasets of 4,000 snapshots and 420 points, plus output space and
working memory. Temporary files are cleaned up on normal completion or caught
errors. Existing output directories are never overwritten. Interrupted runs
are not resumable; use a new output directory.

## Calculation

This follows the case/location snapshot-pooling construction in section 2.3,
Equation 4 of [Firpo et al.](https://wes.copernicus.org/preprints/wes-2026-141/),
with explicit spatial weights and equal dataset weights.

1. Read the original instantaneous three-component velocity fields. Interpolate
   directly to all three requested planes and the saved transverse grid.
   All contributing native vectors must be valid, with no extrapolation.
   Filled/zero-value handling follows the original mask plan.
2. Check completeness separately for every case-plane dataset, with at least two
   valid observations at each retained point. The common mask is fixed for all
   datasets; `shrink` only removes candidate points and never adds points.
3. Subtract each case-plane's own valid-data temporal mean. Missing samples
   receive zero fluctuation. This is mean imputation, not reconstruction.
4. Use transverse cell area divided by total retained area as the spatial
   weight. Components u, v and w are combined in one vector POD.
5. For each of J case-plane datasets, form X_d = Q_d W^(1/2) and stack
   X_d / sqrt(J N_d). This gives C = (1/J) sum_d X_d.T X_d / N_d.
   There is no case-energy normalization and no artificial pairing between
   locations. Separate datasets retain their own time coordinates.
6. Solve for 100 leading shared modes using the existing randomized spatial
   covariance solver (15 oversampling vectors, four requested iterations).
   Project each dataset onto that basis. Save numerical eigenpair residuals.

Modes are dimensionless; temporal coefficients have velocity units. Modal
energy is mean(a_j²)/2 in m²/s². Each dataset's relative energies use its full
mean-imputed fluctuation energy on the final common support as denominator,
including the energy outside the saved modes.

The same modes apply at every plane and case, but they describe transverse
patterns, not structures connecting downstream planes simultaneously.
Nearby planes from one recording can be statistically dependent: equal
weighting does not make these observations independent.

## Outputs

- `manifest.json`: status, settings, source-plan and mask hashes, weighting,
  retained area, energy capture and numerical residual summary.
- `validated_support.npz`: source-mm y/z coordinates, candidate and final masks,
  validity counts at all candidate points for each dataset (plan iteration order,
  then ascending plane position).
- `pod.h5`: coordinates, mask, spatial weights, mode_u/v/w arrays shaped
  `(mode,z,y)`, pooled eigenvalues, energy fractions and eigenpair residuals.
- `pod.h5/datasets/CASE_STATIOND_pPOSITION`: original time, temporal coefficients,
  coefficient covariance, modal variance, energy fractions, compact mean
  `(3,retained_points)` and validity fraction. Metadata records case, plane
  position, original source fingerprint and full fluctuation energy.
- `datasets/*/coefficients.csv` and `modal_energy.csv`: per-dataset exports.
- `case_plane_summary.csv`, `pooled_modal_energy.csv`: full/captured/residual
  energies and the shared spectrum of modal energies.

This script computes POD and saves coefficients. It does not concatenate
recordings for temporal spectra or compute PSDs automatically.

## Validation

```powershell
python -m pytest tests/test_pooled_plane_pod.py -q
```

Synthetic tests compare eigenvalues against an independently constructed exact
covariance using unequal recording lengths and known interpolation. They check
full reconstruction, output protection, strict completeness rejection and
explicit common-mask shrinking. Runtime checks verify weighted orthogonality,
pooled versus per-dataset energies, and source fingerprints.
