POOLED POD FINAL REVIEW -- 22 NOVEMBER 2026

Scope
POD methods (section 2.3) and results (section 3.3, figures 12--14) of
C:/Users/mathismiroux/Downloads/PTV_paper (10).pdf.
No full manuscript source exists locally; the user requested a standalone
LaTeX file instead. Unrelated manuscript sections and original outputs are
unchanged. No experimental POD or raw-velocity preprocessing was repeated.

Start here
pod_section_standalone.tex: consolidated, standalone LaTeX source.
pod_section_standalone.pdf: compiled and visually inspected six-page review copy.
The source requires the three figure PDFs in this directory.
pod_methods.tex, pod_results.tex, pod_appendix.tex: editable source sections.
pod_review.tex: modular wrapper equivalent to the consolidated source.

Verified figure replacements
figure_A_energy_frequency.pdf/png: four-station cumulative energy and pair1-2
spectra; added near-rotor HF pair1-2 versus3-4 spectra and mode-resolved coherent
contributions. All pair spectra equal half the SUM of coefficient PSDs.
figure_B_coherent_energy.pdf/png: requested two panels only; LF pair/resolved
coherent energy and all100 coherent/full energy for all moving cases.
figure_C_pair_organisation.pdf/png: LF coefficient means and instantaneous
harmonic fits at2.25D/3.5D; actual pair reconstructions for u/v at2.25D,
recording phases0/90 degrees, common symmetric scale and support mask.
No phase origins were shifted to match cases. The displayed z/D is0.000969358.
reconstructions.h5 stores the full reconstructed fields, coefficients, masks,
coordinates and phase convention.

Scientific and editorial corrections
1. Quoted numerical values in the updated draft agree with the saved outputs
   at their stated precision. Recomputed20 case/station datasets independently
   of the prose and compared with the previous numerical exports.
2. HF modes3/4 are the two largest coherent contributors at1D. Their pair
   captures49.7295%/59.1647% of resolved HF coherent energy (surge/pitch),
   versus16.0929%/15.0047% in modes1/2. Figure A now displays this evidence.
3. Figure13's existing image had eight panels but its caption described two;
   Figure B fixes this. Figure14 was a placeholder; Figure C replaces it.
4. Define spatial weights explicitly as sqrt(cell volume/retained volume),
   equal case weighting without energy normalisation, and population N
   variance. The saved coefficient means are numerically negligible; saved
   mean-square modal values agree with centred population variances.
5. Specify equal-weight least-squares harmonic fits to instantaneous
   coefficients, including intercept, 1-SSE/SST, complex phase convention,
   saved signs, and the distinction from fitting phase-bin means.
6. Define the held-cycle score as a ratio of accumulated prediction errors;
   temporal prediction is conditional on a basis fitted to the full records.
7. Describe the decline of harmonic R2 as a larger fraction of non-harmonic
   variance; do not infer an absolute increase in residual energy.
8. Add an inspected, descriptive spatial interpretation of reconstructed
   fields. Do not infer convection, vortex identity, or cross-record timing.
9. Keep resolved-energy denominators explicit and distinct from preceding
   valid-observation energy estimates. State different bases/support at
   different stations, with no downstream mode tracking.
10. Main figures and new appendix use1D,2.25D,3.5D,4.75D only. Detailed
    phase portraits, similarity figures and heatmaps remain preserved at their
    old locations; they are not automatically carried into this concise section.
    The new appendix contains actual energy, prediction, harmonic, component
    and numerical diagnostics cited by the methods/results.

Audit and validation files
numerical_audit.csv:29 compact claim/source/value/correction entries.
verified_values.csv:20 case/station rows with full-precision derived results.
verification.json:source hashes, support, spectra and numerical checks.
reproduction.json:plotting/dependency script hashes and station selection.

Checks completed
All100-mode spatial orthogonality; pooled eigenvalue/case-variance consistency;
case full-energy versus saved-mode plus reconstruction-residual closure;
modal variance and coefficient covariance consistency; minimum availability;
Welch-spectrum recomputation; rectangular-periodogram Parseval check;
independent phase group-by and explicit leave-one-cycle-out calculation;
phase total=coherent+residual closure; harmonic-fit explained variance;
full-volume pair component-energy closure including cross terms;
agreement with previous saved modal and pair CSVs; all numerical manuscript
claims checked at their printed precision. The11 existing relevant tests passed.
The final standalone source compiled twice with no LaTeX warnings, unresolved
references, or over/underfull boxes. All compiled pages and regenerated figures
were visually inspected; an orphaned final paragraph was removed through layout
and wording adjustments. Text uses embedded vector Latin Modern fonts; figures
use embedded fonts with vector lines and rasterised spatial maps.

Reproduction from the PTV_code repository root
python scripts/finalize_pooled_pod_section.py --output artifacts/pod_review_NEW
python scripts/write_pooled_pod_review_audit.py artifacts/pod_review_NEW
The first command protects existing output folders. It uses the saved pooled
PODs under outputs/pooled_pod_valid50_modes100 and compares against the old
outputs/pooled_pod_figures_10_13 numerical exports. The second builds the audit
and appendix; if the three editorial sources and wrapper have been copied to
the new folder, it also assembles pod_section_standalone.tex.
Compile inside this delivery folder, twice:
pdflatex -interaction=nonstopmode -halt-on-error pod_section_standalone.tex

Tests
python -m pytest tests/test_pooled_pod.py tests/test_modal_phase_energy.py tests/test_compare_pod_pair.py tests/test_pod_spectra.py -q

Precise limitations / TODO for later manuscript integration
TODO(INTEGRATION): insert the verified sections and A/B/C assets into the
actual paper source when available; compile the full paper and check global
numbering/layout. This delivery compiles the standalone POD document only.
TODO(RAW-PROVENANCE, only if a fresh raw-data audit is required): the20 original
velocity sources on D:/binning64voxel50overlap/outputs/interpolation_x5_t2_t-x-y-z_N10
are not available. Thus raw mean calculation, velocity-to-mode projection,
raw-source fingerprints, and complete energy trace cannot be independently
recomputed from raw velocities in this review. Their implementation and saved
metadata were inspected, and derived quantities are verified against saved
coefficients, modes, masks and spectral outputs. A full POD rerun is outside
this review and is not claimed.
TODO(PHYSICAL PHASE, only for cross-case phase claims): hardware synchronisation
has not been independently established. No such synchronisation is assumed by
the replacement text or reconstruction; no input is needed for the present scope.

Previous artefacts preserved; no user files deleted or overwritten.
