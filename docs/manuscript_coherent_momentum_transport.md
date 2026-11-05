# Coherent and residual momentum transport

Companion methodology: [Velocity decomposition, momentum transport and stress-gradient analysis](manuscript_transport_methods.md). Remove this editorial link when transferring the text into the manuscript.

The preceding energy and modal analyses identify a substantial phase-coherent response to low-frequency platform motion. Its contribution to momentum transport depends additionally on the relationship between the velocity components. To examine this relationship, the streamwise–vertical Reynolds shear stress was separated into coherent and residual contributions,

\[
R_{uv}=R_{uv}^{\mathrm{coh}}+R_{uv}^{\mathrm{res}}
=\overline{\widetilde{u}\widetilde{v}}
+\overline{u''v''},
\]

where the overbar denotes an average over valid observations and the coherent fluctuations are departures of the phase-conditioned velocity from the temporal mean. Phase bins contribute in proportion to their observed sample counts. The coordinate convention is streamwise \(x,u\), vertical \(y,v\), and lateral \(z,w\); stresses are reported as signed covariances normalized by \(U_\infty^2\). Comparisons use voxels with valid simultaneous three-component velocities in more than 50% of the recording, with at least three observations in every phase bin for the moving cases. Spatial averages use cell-volume weights on common support within each measurement station. The following regional comparisons distinguish an upper band, \(0.35<y/D<0.65\), from an inner-wake region, \(0<y/D<0.25\), both restricted to \(|z/D|<0.2\). These fixed regions sample the measured upper wake and do not represent detected wake boundaries.

## Spatial distribution of coherent and residual shear stress

The upper-band profiles show a substantial coherent contribution at low forcing frequency near \(x/D=2.25\) (Fig. X). At the selected slab, \(R_{uv}^{\mathrm{coh}}/U_\infty^2\) is approximately \(-4.57\times10^{-3}\) for surge and \(-6.95\times10^{-3}\) for pitch, compared with total stresses of \(-9.46\times10^{-3}\) and \(-9.71\times10^{-3}\), respectively. Coherent fluctuations therefore account for approximately 48% and 72% of the corresponding signed total stresses, with coherent and residual contributions acting in the same direction. The negative sign describes a downward fluctuating flux of streamwise momentum, consistent with downward fluctuating transport in the upper wake. These regional estimates do not, however, measure the net momentum gained by the wake.

The partition differs farther downstream. At \(x/D=3.45\), the upper-band coherent stress is approximately \(-5.03\times10^{-4}\) for surge and \(+6.28\times10^{-5}\) for pitch, whereas the residual stresses are \(-6.31\times10^{-3}\) and \(-6.66\times10^{-3}\). Residual fluctuations consequently dominate the negative stress in this region. Residual dominance is also observed at the selected \(x/D=4.75\) slab. Moreover, the total upper-band stress magnitudes of the low-frequency moving cases are smaller than the static reference at both downstream slabs. Platform motion therefore does not produce a uniform downstream increase in local shear-stress magnitude. These comparisons describe changes in the measured stress partition; they do not establish transfer of coherent energy into residual fluctuations between the independently acquired volumes.

Extending the temporal-validity criterion from 90% to more than 50% substantially increases the spatial support of these upper-band estimates. Supported fractions of the requested band rise from approximately 25% to 65% at \(x/D=2.25\), from 18% to 79% at \(x/D=3.45\), and from zero to 72% at \(x/D=4.75\). The upper-band coherent surge stress at \(x/D=3.45\) changes from positive to negative when this additional support is included, demonstrating sensitivity to the sampled region. The broader estimates improve spatial representation, but their incomplete coverage and phase-sampling limitations preclude a general ranking of surge and pitch transport in the upper wake.

## Component organization and phase cancellation in the inner wake

A clearer surge–pitch distinction occurs within the inner-wake region at \(x/D=3.45\), where both comparison masks support the complete requested volume. The coherent streamwise RMS amplitudes are approximately \(0.070U_\infty\) for surge and \(0.073U_\infty\) for pitch; the corresponding vertical amplitudes are \(0.080U_\infty\) and \(0.074U_\infty\). Despite these comparable amplitudes, their coherent shear stresses differ markedly: \(R_{uv}^{\mathrm{coh}}/U_\infty^2\) is approximately \(+2.65\times10^{-3}\) for surge and \(-4.87\times10^{-5}\) for pitch. The distinction thus concerns how the components combine, rather than simply the strength of their fluctuations.

The phase-resolved local products explain this difference (Fig. Y). For surge, the spatially averaged positive and negative contributions to coherent stress are approximately \(+3.30\times10^{-3}\) and \(-6.51\times10^{-4}\), respectively. For pitch, they are \(+1.71\times10^{-3}\) and \(-1.76\times10^{-3}\), producing almost complete cancellation over the forcing cycle. Defining the net-to-gross ratio as the absolute net stress divided by the sum of the magnitudes of the positive and negative local contributions gives approximately 67% for surge and 1.4% for pitch. The product is formed locally before spatial averaging; cancellation is therefore not inferred from a product of regional mean velocities. For pitch, cancellation between phase contributions accounts for approximately 90% of the gross contribution, compared with approximately 8% cancelled within individual phases across space. The corresponding fractions for surge are approximately 24% and 9%.

The degree of cancellation depends on the chosen region, but the surge–pitch distinction persists when the comparison is restricted to \(0<y/D<0.15\) and \(|z/D|<0.1\). The net-to-gross ratios then become approximately 78% for surge and 17% for pitch. Pitch should therefore be described as having stronger cancellation in the sampled inner wake, rather than universally negligible coherent transport. The relationship also varies with streamwise position: at \(x/D=2.25\), pitch has the larger positive inner-wake coherent stress, although the surge–pitch contrast is not consistently separated from zero across the tested bootstrap block lengths.

At \(x/D=3.45\), the full-record coherent contrast is supported by both the five-case and surge–pitch comparison masks, both inner-wake regions, and resampling with blocks of one, two, or four forcing cycles. For the original region, the pitch-minus-surge contrast is approximately \(-2.69\times10^{-3}U_\infty^2\); the two-cycle, pointwise 95% bootstrap interval is \([-4.63,-0.52]\times10^{-3}U_\infty^2\). The corresponding residual contrast is not separated from zero. Nevertheless, the coherent stress magnitude varies within the ten-second acquisition: for surge, independently refitted five-second halves give approximately \(1.88\times10^{-3}\) and \(3.45\times10^{-3}\). The bootstrap contrast consequently characterizes the available recordings and does not establish repeatability between independent experiments. In more sparsely sampled regions, resamples lacking any phase bin on the fixed spatial support leave phase-conditioned uncertainty intervals undefined; the full-record estimates are retained without filling missing phases or changing the mask.

## Transverse stress-gradient contributions

To distinguish the magnitude of the local momentum flux from its contribution to mean momentum redistribution, the transverse gradients of the total, coherent and residual stresses were calculated separately. The velocity-normalized terms are denoted

\[
G_y^\alpha=-\frac{D}{U_\infty\overline{u}}\partial_yR_{uv}^\alpha,
\qquad
G_z^\alpha=-\frac{D}{U_\infty\overline{u}}\partial_zR_{uw}^\alpha,
\qquad G_\perp^\alpha=G_y^\alpha+G_z^\alpha,
\]

where \(\alpha\) denotes the total, coherent or residual partition. Under a stationary mean-flow interpretation, these are contributions to \((D/U_\infty)\partial_x\overline{u}\), rather than a complete prediction of the local recovery rate. Differentiation used central quadratic formulas with neighbours one and two grid spacings from the evaluation point. All intervening samples were required to be supported. The compared cases, partitions, derivative directions and stencil widths share a fixed mask, with no filling or one-sided derivatives (Fig. Z).

At \(x/D=3.45\), the coherent gradient contribution in the original inner-wake region is negative for both low-frequency motions. Across the two masks and stencil widths, \(\langle G_\perp^{\mathrm{coh}}\rangle\) lies between approximately \(-0.0148\) and \(-0.0142\) for surge and between \(-0.0188\) and \(-0.0183\) for pitch. Derivative support covers approximately 97.5–98.9% of the requested region. Residual gradient contributions are positive and exceed the magnitude of the negative coherent contributions, leaving a positive total transverse-stress contribution. Both coherent contributions also remain negative in the narrower inner region, although the relative surge–pitch ordering changes. Their signs are therefore more consistent across the tested region bounds than their comparative magnitudes.

The upper-band gradient partition differs from that in the inner wake. At the same slab, \(\langle G_\perp^{\mathrm{coh}}\rangle\) for surge is positive, ranging from approximately 0.0268 to 0.0274 across the tested masks and stencil widths. The corresponding pitch values are much smaller, approximately 0.00006–0.00089. This contrast is observed on derivative support covering approximately 61–65% of the requested upper band. It demonstrates that residual dominance of the regional mean shear stress does not necessarily imply residual dominance of its gradient contribution: the spatial variation of the stress is essential to the momentum-equation interpretation.

In particular, the nearly cancelled inner-wake coherent pitch stress remains associated with a nonzero negative coherent gradient contribution. Cancellation in a regional stress average must therefore be distinguished from the absence of spatially structured momentum redistribution. The gradient signs and stencil ranges are numerical and spatial sensitivity results, rather than statistical confidence intervals. The incomplete upper-band support, differentiation of spatially aligned fields and absence of gradient-bootstrap uncertainty restrict quantitative attribution of the observed mean recovery to these terms.

## Implications for interpretation of wake recovery

These observations complement the connection between motion-induced coherent structures and recovery reported by [Messmer et al. (2025)](https://doi.org/10.1017/jfm.2025.10509). Their surge–sway comparison evaluates Reynolds-stress-gradient contributions to wake recovery, whereas the present surge–pitch comparison additionally resolves differences in coherent component organization and cancellation. Comparable coherent velocity amplitudes do not imply comparable cycle-averaged shear stresses, and a small regional mean stress does not imply a small stress-gradient contribution. The gradient analysis identifies positive coherent contributions in the sampled upper band for surge at \(x/D=3.45\), alongside negative coherent contributions in the inner wake for both motions. These spatially dependent terms do not alone establish enhanced whole-wake recovery. Pressure, mean transverse advection, streamwise normal-stress divergence and viscous terms are not evaluated, and independently acquired volumes are not stitched. The present results therefore quantify selected transverse-stress contributions on the measured support, rather than closing a recovery budget.

---

## Proposed figure captions

**Figure X.** Streamwise–vertical Reynolds shear stress in the measured upper band and inner-wake region. Columns show total, coherent and residual contributions, normalized by \(U_\infty^2\), for the static reference and imposed surge and pitch motions at \(St=0.6\) and \(1.5\). Static has no imposed forcing-phase reference and is shown only for total stress. Profiles use common five-case support within each independently acquired measurement volume and cell-volume-weighted averages in 0.1D streamwise slabs. The upper band is \(0.35<y/D<0.65\); the inner-wake region is \(0<y/D<0.25\), with \(|z/D|<0.2\) in both. Gaps separate acquisitions. Coverage indicators describe spatial support and are not uncertainty intervals.

**Figure Y.** Phase organization of coherent velocities and momentum transport for low-frequency surge and pitch at \(x/D=3.45\). Panels show spatially averaged coherent streamwise velocity, vertical velocity, and the spatial mean of their local product in \(0<y/D<0.25\), \(|z/D|<0.2\). Curves distinguish the complete recording from independently refitted first and second five-second halves. The surge–pitch common mask is fixed. Phase labels refer to each recording and do not establish synchronized physical platform positions between cases. Cycle stresses use local observed-count weighting and are not obtained by taking an unweighted mean of the displayed phase-product curves.

**Figure Z.** Cross-sectional maps of the total, coherent and residual transverse stress-gradient contribution \(G_\perp\) for low-frequency surge and pitch at \(x/D=3.45\). Derivatives use the narrower central stencil on the fixed surge–pitch support, also required to support the wider stencil. Local stress gradients are divided by the local temporal mean streamwise velocity before averaging across the selected 0.1D slab. Positive values denote positive transverse-stress contributions to the stationary mean streamwise momentum equation. Blank pixels are unsupported or represent less than half the slab thickness. A common symmetric scale clips at the pooled 98th percentile. The maps do not include other terms of the recovery equation or statistical confidence bounds.

## Reference

Messmer, T., Peinke, J., Croce, A. and Hölling, M. (2025). The role of motion-excited coherent structures in improved wake recovery of a floating wind turbine. *Journal of Fluid Mechanics*, **1018**, A23. https://doi.org/10.1017/jfm.2025.10509

## Editorial placement and source notes (not manuscript text)

- Intended to complement Sections 3.3 and 3.4 of `PTV_paper (2).pdf`. Figure numbers X and Y are placeholders.
- Figure X source: `outputs/figures/transport_valid_gt50/reynolds_shear_stresses/uv_profiles.png`.
- Figure Y source: `outputs/figures/transport_valid_gt50/coherent_transport_mechanism/components_3.5D_core.png`. Its existing label “core” corresponds to the inner-wake region defined above.
- Figure Z source: `outputs/figures/transport_valid_gt50/stress_gradients/maps_SurgeLF_PitchLF_3.5D.png`.
- Stress-gradient values and support: `outputs/figures/transport_valid_gt50/stress_gradients/region_summary.csv`; reported ranges cover both masks and both stencil widths at the selected slab, not confidence intervals.
- Upper-band estimates and coverage changes: `stress_profile_comparison.csv` in the same result root.
- RMS amplitudes and signed contributions: `coherent_transport_mechanism/component_summary.csv`; use `mask=SurgeLF_PitchLF`, `selection=full`.
- Cancellation measures: `transport_convergence/cancellation.csv`.
- Bootstrap intervals: `reynolds_shear_stresses/robustness/uncertainty.csv`.
- Half-record estimates: `transport_convergence/convergence.csv`.
- The associated energy section needs updated far-downstream coherent fractions: approximately 10–11% for SurgeLF and 7–10% for PitchLF on the expanded full-window support. Do not apply these percentages to the smaller stress regions or directly substitute them for POD fractions.
