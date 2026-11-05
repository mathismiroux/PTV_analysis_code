# Pooled instantaneous POD per downstream volume

This analysis pools Static, SurgeLF, SurgeHF, PitchLF and PitchHF into one
spatial basis **at each downstream volume independently**, including 1.625D.
It uses the full instantaneous velocity fields, not phase averages. Cases are
additional samples, not spatial pieces of a simultaneous flow realization.

## Run

```powershell
python scripts/pooled_pod.py outputs/pod_common_wake_valid50_review/plan.json --output outputs/pooled_pod_valid50_modes100 --scratch C:/Users/mathismiroux/AppData/Local/Temp --modes 100 --iterations 4 --oversampling 15
```

Use a new output root for subsequent runs. `--volumes 1 1.625` selects a subset.
The input plan supplies common masks, exact source fingerprints, validity
settings and grid registration. The solver checks mask hashes and fingerprints
before running and verifies completeness again while reading. No source data
or earlier POD products are modified. A root manifest records completion or
failure per volume. Original mask and plan copies are included in the output.

## Definition

Within each volume, the shared mask retains voxels with finite valid vectors
in at least 50% of snapshots **in every case**, with at least two samples.
Declared fill values are excluded. Existing interpolated samples count as valid,
consistent with the prepared plan. The reference grid is the Static grid cropped
to shared bounds. Differing grids are aligned linearly, requiring every
contributing native vector to be valid, without extrapolation.

For each case c, subtract its own mean of valid aligned samples. Fill remaining
missing vectors with that mean, giving zero fluctuation at those times. This
is mean imputation, not a reconstruction of missing turbulence. Both energies
and spectra inherit its attenuation and sampling artifacts, especially near
the 50% threshold. Saved energy denominators describe these mean-imputed fields.

Let X_c have one snapshot per row and three velocity components over retained
voxels as columns, multiplied by the square root of spatial weights. Spatial
weights are cell volume divided by total retained volume. The pooled covariance is

`C = (1/K) * sum_c(X_c.T @ X_c / N_c)`.

Each case therefore receives equal weight even when recording lengths differ.
Cases retain physical velocity units and are not normalized by their energy.
More energetic cases can consequently have greater influence on the basis.
Independent recordings retain separate time axes; no synchronization is assumed.

A streamed randomized spatial subspace solver avoids forming the full covariance.
The leading 100 modes are approximate; each mode has a saved relative eigenpair
residual. The total variance is calculated from all retained data, not only
the saved modes. Orthogonality and pooled/per-case energy consistency are checked.
Actual per-case residual energy is evaluated from reconstructed weighted fields.

## Outputs

Each `volume_*D/` contains:

- `pod.h5`: all shared 3D u/v/w modes, coordinates, spatial weights, support,
  pooled eigenvalues and energy fractions, numerical residuals, and case groups.
- `common_mask.npz`: exact reused common mask and its provenance.
- `modal_energy.csv/png`: pooled modal energy and cumulative fractions.
- `mode_01_z0.png` through `mode_06_z0.png`: initial mode slices; all saved modes
  are available in HDF5.
- `case_comparison.csv/png`: case total energies, captured fractions, reconstruction
  residuals and modal comparisons in the same shared mode order.
- `summary.json`: solver settings, provenance, assumptions and numerical checks.
- `cases/CASE/pod.h5`: relative HDF5 links to shared modes and that case's data.
  Keep the volume directory together when moving or sharing these files.
- `cases/CASE/coefficients.csv`: original time and every saved modal coefficient.
- `cases/CASE/modal_energy.csv`: physical modal energies, fractions relative to
  that case's full imputed fluctuation energy, and its share of each pooled mode.
- `cases/CASE/summary.json`: case reconstruction and energy summary.
- `cases/CASE/spectra/`: full-record Hann and rectangular PSDs, Welch PSDs,
  all-mode spectral plots, peak-frequency summaries and forcing-band tables.

The case HDF5 groups also store all three means, valid fractions, coefficient
covariance and modal variances. Reconstruction is
`case_mean + sum_k(case_coefficient[:, k] * shared_mode[k])`.
Shared modes are dimensionless; coefficients have velocity units. Modes are
ordered by pooled energy, not reordered independently for each case. Coefficients
need not be uncorrelated within individual cases, and case modal variances are
not eigenvalues of that case's covariance. Spatial orthogonality still makes
their energies additive over the retained volume.

Spectra are computed per recording, never across joins between cases. Existing
spectral defaults are used: 4-second Hann Welch windows, 50% overlap, and forcing
bands of +/-0.2 Hz around the first three harmonics (LF 2 Hz; HF 5 Hz; Static has
no forcing reference). All frequencies through Nyquist are saved, with plots
focused on 0-20 Hz. Band energy includes broadband fluctuations and leakage;
it is not an isolated phase-locked energy estimate.

## Validation

```powershell
python -m pytest tests/test_pooled_pod.py tests/test_pod.py tests/test_pod_common_mask.py tests/test_pod_spectra.py -q
```

Synthetic unequal-length cases are compared against an exact pooled covariance,
including mean imputation, reconstruction, spatial orthogonality, source-change
rejection, output protection and spectra through the saved case views.
