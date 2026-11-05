# Velocity decomposition, momentum transport and stress-gradient analysis

## Coordinates, averaging and valid observations

The Cartesian coordinates \(x\), \(y\) and \(z\) denote the streamwise, vertical and lateral directions, respectively, with corresponding velocity components \(u\), \(v\) and \(w\). Coordinates are referenced to the rotor centre and normalized by the rotor diameter \(D\); velocities are normalized by the free-stream speed \(U_\infty\). In the present measurements, \(D=1.2\,\mathrm{m}\) and \(U_\infty=4\,\mathrm{m\,s^{-1}}\). Dimensional input coordinates are converted using their original millimetre units. A superscript \(*\) denotes normalization, such that \(x^*=x/D\), \(u^*=u/U_\infty\) and \(R_{ij}^*=R_{ij}/U_\infty^2\).

At each voxel, a sample is retained only when all three velocity components are valid. The temporal average of a quantity \(a\) is defined over the \(N(\boldsymbol{x})\) retained observations,

\[
\overline{a}(\boldsymbol{x})=
\frac{1}{N(\boldsymbol{x})}\sum_{n\in\mathcal{V}(\boldsymbol{x})}a(\boldsymbol{x},t_n),
\]

where \(\mathcal{V}\) is the set of valid simultaneous velocity observations. The full-volume stress analysis retains voxels satisfying \(N/N_t>0.5\), where \(N_t\) is the number of acquired snapshots. This recording-wide temporal-validity criterion is distinct from the overlap of adjacent processing voxels and from the spatial coverage of a subsequently averaged region. Existing interpolated velocity values are retained, consistently with the preceding valid-observation analysis; no additional velocities are filled during the stress or gradient calculation.

## Phase conditioning and triple decomposition

For sinusoidally forced cases, the recording phase is defined as

\[
\phi(t)=(2\pi f_m t+\phi_0)\bmod 2\pi,
\qquad St=\frac{f_mD}{U_\infty},
\]

where \(f_m=2\) or \(5\,\mathrm{Hz}\), corresponding to \(St=0.6\) or \(1.5\). The phase reference is inherited from each recording; identical phase labels do not establish identical physical platform positions between separately acquired cases. Each cycle is divided into \(B=32\) bins. For voxel \(\boldsymbol{x}\), \(n_b\) is the number of valid observations assigned to bin \(b\), \(p_b=n_b/N\), and

\[
U_{i,b}=\frac{1}{n_b}\sum_{n\in\mathcal{V}_b}u_i(t_n).
\]

The velocity is decomposed as

\[
u_i(t_n)=\overline{u_i}+\widetilde{u}_{i,b(n)}+u_i''(t_n),
\qquad
\widetilde{u}_{i,b}=U_{i,b}-\overline{u_i},
\qquad
u_i''(t_n)=u_i(t_n)-U_{i,b(n)}.
\]

The coherent component thus represents the complete phase-bin waveform, rather than only its fitted first harmonic. Phase-conditioned estimates require at least three valid observations in every bin, in addition to the recording-wide validity criterion. With the observed-count weighting, \(\sum_b p_b\widetilde{u}_{i,b}=0\), and the residual has zero sample mean within each phase bin. Residual fluctuations include non-phase-locked flow variations, unresolved waveform content and measurement noise; they are not identified exclusively with stochastic turbulence. The static case has no imposed motion-phase reference and is assigned only total statistics.

## Reynolds stresses and fluctuation energies

The total Reynolds covariance and its coherent and residual contributions are defined as

\[
R_{ij}^{\mathrm{tot}}=
\frac{1}{N}\sum_{n\in\mathcal{V}}
(u_i(t_n)-\overline{u_i})(u_j(t_n)-\overline{u_j}),
\]

\[
R_{ij}^{\mathrm{coh}}=\sum_{b=1}^{B}p_b\widetilde{u}_{i,b}\widetilde{u}_{j,b},
\qquad
R_{ij}^{\mathrm{res}}=
\frac{1}{N}\sum_{n\in\mathcal{V}}u_i''(t_n)u_j''(t_n).
\]

All covariances use population normalization \(1/N\). Since the coherent and residual cross terms vanish within each phase bin, the in-sample partition closes exactly:

\[
R_{ij}^{\mathrm{tot}}=R_{ij}^{\mathrm{coh}}+R_{ij}^{\mathrm{res}}.
\]

The streamwise–vertical and streamwise–lateral fluxes are denoted \(R_{uv}\) and \(R_{uw}\). These are signed velocity covariances, not the dynamic stresses \(-\rho R_{ij}\). In the adopted convention, negative \(R_{uv}\) denotes a downward fluctuating flux of streamwise momentum. The corresponding fluctuation energies are \(k^\alpha=\tfrac12(R_{uu}^\alpha+R_{vv}^\alpha+R_{ww}^\alpha)\), for \(\alpha\in\{\mathrm{tot},\mathrm{coh},\mathrm{res}\}\). Their partition does not itself establish a dynamical transfer of energy between independently measured volumes.

## Spatial comparison and phase cancellation

Statistics are aligned to the static-case grid within the geometric overlap of the compared cases, using linear interpolation without extrapolation. All contributing interpolation nodes must be supported. A common mask is formed separately for the five-case comparison and the direct low-frequency surge–pitch comparison. For a prescribed region \(\Omega\), the supported-volume average is

\[
\langle a\rangle_\Omega=
\frac{\sum_q m_q\,\Delta V_{q,\Omega}\,a_q}
{\sum_q m_q\,\Delta V_{q,\Omega}},
\qquad
\gamma_\Omega=
\frac{\sum_q m_q\,\Delta V_{q,\Omega}}{|\Omega|},
\]

where \(m_q\) is the common mask and \(\Delta V_{q,\Omega}\) is the cell volume clipped to the requested region. The coverage \(\gamma_\Omega\) describes the fraction of the requested volume represented in the average. Streamwise slabs have width \(0.1D\), and the geometric end slabs of each acquisition are omitted. The upper band is \(0.35<y/D<0.65\), \(|z/D|<0.2\); the inner-wake region is \(0<y/D<0.25\), \(|z/D|<0.2\). A narrower inner region, \(0<y/D<0.15\), \(|z/D|<0.1\), tests sensitivity to these bounds. The regions are fixed geometrical windows, not tracked wake boundaries.

Positive and negative coherent transport contributions are classified locally before spatial averaging:

\[
C^+_{uv}=\left\langle\sum_b p_b\max(\widetilde{u}_b\widetilde{v}_b,0)\right\rangle_\Omega,
\qquad
C^-_{uv}=\left\langle\sum_b p_b\min(\widetilde{u}_b\widetilde{v}_b,0)\right\rangle_\Omega.
\]

Then \(\langle R_{uv}^{\mathrm{coh}}\rangle_\Omega=C^+_{uv}+C^-_{uv}\), and

\[
\eta_{uv}=\frac{|C^+_{uv}+C^-_{uv}|}{C^+_{uv}-C^-_{uv}}
\]

quantifies the fraction of gross signed contributions retained in the net stress. The ratio is undefined when the denominator is zero. A small value indicates cancellation, rather than necessarily weak coherent velocities. Phase-resolved curves show spatial averages of local products; neither products of regional mean velocities nor unweighted averages across phase bins replace the observed-count-weighted stress.

## Transverse stress gradients and their relation to wake recovery

Following the recovery-equation approach discussed by [Messmer et al. (2025)](https://doi.org/10.1017/jfm.2025.10509), the transverse contributions of the Reynolds stresses are examined through their spatial derivatives. For a statistically stationary incompressible mean flow of constant density, the streamwise momentum equation can be written

\[
\overline{u}\,\partial_x\overline{u}
=-\overline{v}\,\partial_y\overline{u}
-\overline{w}\,\partial_z\overline{u}
-\rho^{-1}\partial_x\overline{p}
-\partial_xR_{uu}^{\mathrm{tot}}
-\partial_yR_{uv}^{\mathrm{tot}}
-\partial_zR_{uw}^{\mathrm{tot}}
+\nu\nabla^2\overline{u}.
\]

This equation provides the interpretation of the evaluated terms; statistical stationarity over the finite recording is not established by writing it. The normalized transverse momentum-flux-convergence terms are

\[
M_y^\alpha=-\frac{D}{U_\infty^2}\partial_yR_{uv}^\alpha
=-\partial_{y^*}R_{uv}^{\alpha,*},
\qquad
M_z^\alpha=-\frac{D}{U_\infty^2}\partial_zR_{uw}^\alpha,
\qquad M_\perp^\alpha=M_y^\alpha+M_z^\alpha.
\]

Positive \(M_\perp\) is a positive contribution to the mean streamwise momentum equation. Dividing locally by the normalized mean streamwise speed gives

\[
G_y^\alpha=\frac{M_y^\alpha}{\overline{u}/U_\infty}
=-\frac{D}{U_\infty\overline{u}}\partial_yR_{uv}^\alpha,
\qquad
G_z^\alpha=-\frac{D}{U_\infty\overline{u}}\partial_zR_{uw}^\alpha,
\qquad G_\perp^\alpha=G_y^\alpha+G_z^\alpha.
\]

These are transverse-stress contributions to \((D/U_\infty)\partial_x\overline{u}\) under the stationary mean-flow interpretation. They are formed locally before spatial averaging; \(\langle M/\overline{u}^*\rangle_\Omega\) is not replaced by \(\langle M\rangle_\Omega/\langle\overline{u}^*\rangle_\Omega\). Positive finite mean velocities are required. The coherent and residual contributions sum to the total on the same derivative support.

Derivatives of the aligned stress fields are evaluated using a three-point quadratic central formula on the actual coordinate spacing. Two stencil widths, using neighbours one and two grid spacings from the central voxel, are compared. Every intervening voxel must be supported; the wider stencil cannot span a hole. No extrapolation, one-sided boundary derivative, additional smoothing or filling is applied. A fixed intersection across cases, stress partitions, both derivative directions and both stencil widths ensures that their comparison is not caused by a change of support. Spatial coverage is recalculated for this more restrictive derivative mask. Central-strip profiles average over \(|z/D|<0.1\) and one selected \(0.1D\) slab. Cross-sectional display pixels require at least half the slab thickness to be supported.

The gradient terms differ from the previously evaluated stress–mean-shear products,

\[
P_{\perp,u}^\alpha=-R_{uv}^\alpha\partial_y\overline{u}
-R_{uw}^\alpha\partial_z\overline{u},
\]

which describe the cross-stream-shear contribution to streamwise fluctuation-energy production, with dimensions \(U^3/L\). They are not momentum-flux-convergence terms, which have dimensions \(U^2/L\), and are not the full turbulent kinetic-energy production. Neither diagnostic alone closes a recovery budget. Pressure, mean transverse advection, streamwise normal-stress divergence and viscous terms are not evaluated in the present gradient comparison. Independent acquisitions are not stitched to calculate streamwise derivatives, and averages on incomplete support are not interpreted as complete wake integrals.

## Temporal uncertainty and numerical sensitivity

For the regional stress comparisons, uncertainty is assessed using 1000 moving-block resamples of complete forcing cycles, with block lengths of one, two and four cycles. Each draw resamples the spatial field jointly, refits local temporal and phase means, and retains the original spatial weights. Separate recordings are resampled independently. Intervals are pointwise percentile intervals and characterize within-record resampling variability; they do not include experiment-to-experiment repeatability, interpolation systematics or uncertainty associated with unmeasured regions.

For phase-conditioned curves, any draw lacking a phase bin at a contributing voxel invalidates the entire affected region/draw. The spatial mask is not reduced and failed draws are not filled, replaced or selectively discarded. If any requested draw is invalid, the corresponding phase-conditioned interval is left undefined; valid/requested draw counts are reported. Cycle-integrated covariance partitions can retain empty phase bins as zero-occupancy contributions when observations remain at the voxel, so their uncertainty calculation is distinct from that of a complete phase-conditioned curve.

Stress-gradient results are accompanied by stencil-width and support sensitivity, not temporal confidence intervals. The regional stress-bootstrap intervals cannot be propagated directly into gradient intervals because spatial covariance of the estimated stresses is required. Half-record and shorter-window refits provide additional diagnostics of temporal variation. Differentiation can amplify measurement and interpolation errors; agreement between the two stencil widths does not establish independence from spatial resolution.

---

## Implementation and editorial notes (not manuscript text)

- This section is a methods companion to `manuscript_coherent_momentum_transport.md`; redundant introductory definitions can be shortened in the results section.
- Gradient CLI: `python scripts/compare_stress_gradients.py`.
- Default source: `outputs/figures/transport_valid_gt50/reynolds_shear_stresses`; default output: `outputs/figures/transport_valid_gt50/stress_gradients`.
- The analysis reuses saved stresses and reads existing mean files; no instantaneous velocity record is reread or stress recalculated.
- Outputs include full 3D gradient fields, regional summaries, vertical profiles, signed case contrasts, source checks, and figures. The default comparison covers all four stress stations; cross-sectional maps cover 2.25D and 3.5D.
- Mesh differentiation is performed after stress alignment, consistently across cases. The method therefore retains dependence on that alignment and the original gridding resolution.
- Reference: Messmer, T., Peinke, J., Croce, A. and Hölling, M. (2025). The role of motion-excited coherent structures in improved wake recovery of a floating wind turbine. *Journal of Fluid Mechanics*, **1018**, A23. https://doi.org/10.1017/jfm.2025.10509
