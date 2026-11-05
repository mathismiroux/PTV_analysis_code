# LF pair spatial organization

Run from the repository root:

```powershell
python scripts/plot_lf_pair_structure.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --output outputs/figures/lf_pair_structure_review
```

Choose a new output directory for subsequent runs. Sources are the existing
`pod_common_valid80_modes100/pod.h5` files for SurgeLF and PitchLF at 1D,
2.25D and 3.5D by default. Use `--stations 2.25 3.5` to reproduce the older
station selection. No raw velocity processing or POD is repeated.

For the 50% masks, including the 1D volume in every spatial-analysis figure:

```powershell
python scripts/plot_lf_pair_structure.py "D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10" --pod-subfolder pod_common_wake_valid50_modes100 --stations 1 2.25 3.5 --output outputs/figures/lf_pair_structure_review_valid50_with_1D
```

This adds both 1D cases to the mode views, coefficient relationships,
harmonic maps, component comparison and numerical exports, and generates
`03_phase_reconstruction_1D` alongside the other station reconstructions.
Shared color limits are recalculated across all selected volumes.

## Method

The original three-component spatial modes 1 and 2, normalized cell-volume
weights and complete coefficient series are read. Coordinates retain the
original origin and are divided by D=1200 mm. The analysis verifies common
coordinates and weights across cases at each station, weighted spatial
orthonormality, and closure between coefficient and reconstructed-field energy.
It inherits the original 80% temporal availability threshold, common mask,
grid alignment and temporal-mean filling of remaining missing velocities.

Individual mode maps show phi_j times the standard deviation of a_j, in m/s.
Signs are retained as saved and have no independent physical significance.
Near-degenerate pairs can rotate: reconstructed fields and pair subspaces,
rather than sign-sensitive comparisons of individual modes, carry the
physical interpretation. XY maps use the plane nearest z/D=0; XZ maps use
the plane nearest y/D=0.2. Exact positions are exported. XY views crop the
empty outer region to the bounding supported y interval, shared across cases
and stations. Grey cells remain unsupported, not zero velocity.

Coefficient phase means use 32 equal bins of theta=2*pi*2*t, weighted by
observed bin counts. After subtracting each full-record coefficient mean,
the pair reconstruction is q_pair(theta)=sum_{j=1}^2 a_tilde_j(theta)*phi_j.
Four phase views (0,90,180,270 degrees) are obtained by periodic linear
interpolation between bin centres. The mean flow is omitted. Capture fractions
use the original count-weighted bins, not these four interpolated views.

The phase-locked reconstruction includes the resolved waveform and is not
restricted to the fundamental. Separately, each original coefficient is fit
to intercept + b_cos*cos(theta) + b_sin*sin(theta). Its R2 measures the
fraction of original coefficient variance explained by 2 Hz. Complex phase
is arg(b_cos - i*b_sin); phase differences are wrapped to +/-180 degrees.
The signed difference changes under arbitrary mode signs. Distance of its
absolute value from 90 degrees is the quadrature diagnostic. Fits are also
computed in both chronological five-second halves using the original full-
record spatial basis. They test the coefficient relationship, not independent
reproducibility of the POD or statistical stationarity.

The harmonic reconstruction has two vector spatial fields A and B, so
q_harmonic=A*cos(theta)+B*sin(theta). The exported spatial-axis ratio is
sqrt(lambda_min/lambda_max) of their volume-weighted 2x2 Gram matrix. A value
near one indicates two comparably weighted spatial directions; a value near
zero would indicate a nearly separable standing oscillation. This ratio and
temporal quadrature do not by themselves prove spatial propagation. The
streamwise complex phase map and reconstructed phase sequence provide the
additional spatial evidence. Phase maps suppress amplitude below 10% of
each panel's maximum; they show wrapped recording-reference phase, not
estimated convection speed. Neither a phase correction nor an alignment
between separate acquisitions is fitted.

Component energies are calculated over the FULL retained 3D support, not
only the displayed slice. For the count-weighted coefficient covariance C,
M_cd=sum_x w(x) sum_ij C_ij phi_ci(x) phi_dj(x). Component shares are
M_cc/trace(M). Signed u-v alignment is M_uv/sqrt(M_uu*M_vv).
All pair cross terms are retained; phase-averaged coefficients need not be
mutually uncorrelated even though the original POD coefficients are.
Products are calculated locally before spatial averaging.

These shares and alignments describe ONLY the phase-conditioned leading
pair. They are not full residual or coherent stresses, and they use a
different support from earlier core-transport analyses. They cannot be used
as a direct quantitative replacement for those results.

For a sign/rotation-invariant spatial comparison, the cross Gram matrix
between SurgeLF and PitchLF pairs is computed on common 3D support. Its
singular values are principal-angle cosines; they quantify similarity of
the two-dimensional spatial subspaces, not synchronized phase coherence or
proof of an identical physical mechanism.

## Figures and suggested placement

- `01_modes_xy`: RMS-scaled u/v/w views of modes 1 and 2 for four datasets;
  one common color scale. Main-paper candidate.
- `01_modes_xz`: second plane for checking lateral organization; supplementary,
  particularly because supported coverage at 2.25D is sparse at this height.
- `02_coefficient_relationship`: phase means and 2 Hz fits normalized by each
  coefficient's original RMS; grey points are the original coefficient cloud,
  black curve phase means, colored curve fitted cycle. Pair-validation figure.
- `03_phase_reconstruction_2.25D` and `03_phase_reconstruction_3.5D`: phase-
  conditioned u/v/w pair reconstructions. Shared color scale across components,
  cases, stations and phases. Equal phase labels denote recording phase;
  they do NOT establish equal physical platform state across acquisitions.
- `04_spatial_harmonic_phase`: u amplitude and phase of the 2 Hz pair response;
  supporting evidence for spatial phase progression. Not a new all-mode
  harmonic-amplitude analysis.
- `05_component_organization`: full supported-volume component shares and
  signed u-v alignment. Quantifies differences beyond visual inspection.

All figures are PNG/PDF/SVG. HDF5 retains the full 3D modes, harmonic fields,
four-phase reconstruction, phase means/counts, weights and component moments.
CSV and JSON provide results, source metadata, half-record fits and subspace
comparisons. Existing sources and outputs remain unchanged.

## Supported findings and limitations

All four fits are near quadrature (absolute phase differences about 89--94
degrees); half-record departures from quadrature stay below 5.6 degrees.
The original coefficient R2 values are 0.676/0.660 (SurgeLF 2.25D),
0.792/0.776 (PitchLF 2.25D), 0.441/0.616 (SurgeLF 3.5D), and
0.696/0.694 (PitchLF 3.5D). Thus a smooth phase-conditioned pair does not
mean the instantaneous pair is purely harmonic; SurgeLF mode 1 at 3.5D
contains substantial variance outside its fitted fundamental.

Coherent pair shares (u/v/w) are 45.5/38.7/15.8% for surge and
53.7/38.6/7.7% for pitch at 2.25D; at 3.5D they are 31.1/62.5/6.5%
and 42.6/49.6/7.8%. These describe component composition, not absolute
amplitude. At 3.5D the pair's signed u-v alignment is +0.268 for surge
and -0.236 for pitch; there are differences in component relationships,
not just a uniform amplitude rescaling. No uncertainty intervals are
estimated for these component contrasts.

Reconstructed sign lobes shift downstream with increasing phase, and the
streamwise harmonic phase varies downstream within each retained volume.
This is consistent with a travelling phase pattern. It does not establish
that an identifiable vortex or the same material structure traverses the
volume, that the whole wake translates, or that one pattern connects the
separately acquired stations. No convection speed is estimated.

The masks mainly retain the inner wake in these views. Their whole-grid
coverage is 12.7% at 2.25D and 22.0% at 3.5D, so claims about the outer
shear layer, complete-wake symmetry or entrainment are not supported.
The spatial basis is separately computed at each station. Pair coherent
capture is 91.3/96.9% for surge/pitch at 2.25D and 83.7/92.2% at 3.5D,
with the 100 saved modes' coherent energy as denominator. Missing modes'
coherent contribution is unknown.

Tests cover quadrature, masked orthonormality, local-products-before-averaging,
pair rotation invariance, and periodic interpolation. Experimental validation
checks are performed during the run.
