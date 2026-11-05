# Modal energy, frequency and phase-conditioned coefficients

Run `python scripts/plot_modal_phase_energy.py ROOT --output NEW_OUTPUT_DIRECTORY`.
The default stations are the 1D, 2.25D, 3.5D and 4.75D measurement volumes. Sources
are `CASE_STATION/pod_common_valid80_modes100/pod.h5` and the adjacent
`modal_spectra_common100/modal_spectra.h5`. Original PODs are read-only.
Static and all four sinusoidal cases enter the energy/spectral comparison;
Static has no imposed phase reference and no phase partition is assigned.

## Estimator

For saved coefficient a_j(t), subtract its sample mean and use population
variance with equal snapshot weights: E_j = var(a_j)/2. Forcing phase is
2*pi*f*t, with LF=2 Hz, HF=5 Hz and zero recording-phase offset. Bin the phase
into 32 equal intervals. The coherent coefficient is its bin mean minus its
full-record mean; residual is the coefficient minus its bin mean.
E_coh,j and E_res,j are half the observed-sample mean squared coefficients.
Observed bin counts weight the coherent energy, so E_j=E_coh,j+E_res,j exactly.

Report three distinct quantities:

- Per-mode phase fraction: E_coh,j / E_j.
- Capture by modes 1..n: sum_1^n E_coh,j / sum_1^100 E_coh,j.
- Absolute contribution on the full POD denominator:
  sum_1^n E_coh,j / original total_fluctuation_energy.

The first two denominators differ. “Resolved coherent energy” means only the
100 saved modes, not the complete velocity field's coherent energy. The full
POD denominator includes unsaved fluctuation energy. No renormalization of
saved total modal energy to 100% is performed.

The decomposition is applied directly to the complete saved coefficients.
It inherits the original common mask, spatial weights, interpolation and
voxel temporal-mean filling. No additional missing-data filling is performed.
It is not the valid-observation energy estimator used in the earlier energy
figures, and their numerical fractions should not be equated.

## Figures and captions

1. **Modal energy and frequency.** Cumulative fractions of complete POD
   fluctuation energy (top) and summed energy PSD of modes 1–2 (bottom) for
   the five wake cases in four independently acquired measurement volumes.
   Pair PSD is one half of the sum of saved coefficient PSDs. Welch spectra
   use four-second periodic Hann windows with 50% overlap, giving four
   segments and approximately 0.25 Hz frequency-bin spacing for these records.
   Vertical references mark 2 and 5 Hz. The plotted frequency window is
   0–8.5 Hz; it does not establish absence of higher-frequency content.
   Pair spectra avoid an arbitrary sign or rotation interpretation within
   the pair. They do not show every mode or measure forcing coherence.

2. **Phase content by mode.** Color gives the fraction of each mode's own
   variance explained by its in-sample phase-bin means. The logarithmic mode
   axis enlarges leading modes while retaining all 100. This is not an
   absolute-energy map; weak high-order modes can have large fractions.

3. **Concentration of phase-locked energy.** Upper panels show the share of
   the 100-mode resolved phase energy captured by modes 1–2, 1–5 and 1–10.
   Lower panels use complete POD fluctuation energy as denominator. The
   all-100 curve is identically 100% in the upper panels. Symbols represent
   separate measurement volumes; connecting lines guide the eye and do not
   imply measurements through gaps or a shared downstream mask. Beyond 1D, HF
   fractions in the upper row describe a very small, non-predictive in-sample response.

## Validation and limitations

The script checks identical coordinates, support and spatial weights between
cases at each station, and matching missing-data/weighting settings. It checks
coefficient energies against saved eigenvalues, saved spectral variances
against coefficients, and exact coherent/residual energy closure. Synthetic
tests verify closure with uneven phase counts, offset invariance, and summed
energy invariance under an orthogonal rotation of a mode pair.

Held-out-cycle prediction errors are saved by mode and cumulative mode set.
Each cycle is predicted from the other cycles' phase means and compared with
their temporal mean. Score = 1 - phase prediction squared error / baseline
squared error. Scores remain negative when the phase model is worse. This
score is not an additive energy, confidence interval, or independently held-out
POD validation: the spatial POD basis was fitted using the complete record.
Neighbouring cycles may be dependent. Finite-sample phase fitting, imputation
and phase-dependent availability can affect weak results.

Common support includes Flow in the original preparation, even though Flow
is not plotted here. It covers about 37.3%, 12.7%, 22.0% and 18.8% of the respective
target grids. Regions differ downstream; volume labels are not point samples.
Original high-order randomized eigenpairs are approximate; per-mode numerical
residuals are exported. No claim of dynamical energy transfer is made.

Outputs include PNG/PDF/SVG figures, all 2,000 mode rows, capture tables,
phase means/counts and prediction errors in HDF5, and a provenance manifest.
