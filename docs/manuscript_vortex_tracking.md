# Tracking of vortex candidates in the static and surging wakes

To complement the statistical description of the wake, the trajectories of localized rotational features were examined in the static and low-frequency surge cases. The analysis followed local maxima of the exported Q field in a streamwise–vertical plane near the wake centreplane. It covered the first two seconds of each recording in the measurement volumes designated 1D, 1.625D, 2.25D and 3.5D. Every second native frame was retained, giving 400 analysed snapshots per case and volume at a sampling interval of 5 ms. The nearest available planes were used without interpolation to exactly \(z=0\); their lateral positions were \(z/D=0.00291\), \(-0.00420\), \(-0.00420\) and \(0.00502\), respectively. Trajectories were constructed separately within each recording, without connecting tracks between measurement volumes. The available tracking dataset did not include a corresponding low-frequency pitch case.

## Identification and temporal association

Positions, time, Q and the lateral vorticity component were normalized using the rotor diameter \(D=1.2\,\mathrm{m}\) and free-stream velocity \(U_\infty=4\,\mathrm{m\,s^{-1}}\):

\[
\boldsymbol{x}^*=\boldsymbol{x}/D,\qquad
t^*=tU_\infty/D,\qquad
Q^*=QD^2/U_\infty^2,\qquad
\omega_z^*=\omega_zD/U_\infty.
\]

The analysis used the original exported Q and vorticity fields, without recalculating Q from the sampled plane. Samples were required to have finite three-component velocity, Q and \(\omega_z\). Velocity vectors with all three components equal to zero were rejected, while individual zero components were retained. The normalization assumes exported Q and vorticity units of \(\mathrm{s^{-2}}\) and \(\mathrm{s^{-1}}\), respectively, which were not explicitly labelled in the raw files. A sparse interior comparison of exported \(\omega_z\) with \(\partial_xv-\partial_yu\) at 3.5D supported the assumed vorticity sign and scale, but did not independently validate the exported Q field.

Local Q maxima were detected using h-maxima reconstruction with a minimum topographic prominence of \(h=2\) in \(Q^*\), without smoothing. This prominence measures the height of a maximum above the saddle connecting it to a higher maximum. Detections were retained at absolute thresholds \(Q^*\geq5\), 10 and 20. Each flat maximum was represented once, and weaker maxima within \(0.023D\) of a stronger maximum were suppressed. Peak locations remained on the native grid; no sub-grid core position was fitted. The separation criterion corresponds to approximately two grid spacings, but does not establish the physical resolving power because adjacent processing voxels overlap by 75%.

Peak positions in the following frame were predicted using the local in-plane velocity. Associations required mutual nearest neighbours and the same sign of \(\omega_z\). In normalized coordinates, the permitted prediction error was \(2\Delta t^*+\Delta_g^*/2\), where \(\Delta_g^*\) is the larger median in-plane grid spacing. A link was rejected when an alternative association lay within \(\Delta_g^*/4\) of its distance. Gaps were not bridged. For subsequent review, a segment had to contain at least 16 consecutive analysed frames, corresponding to a minimum observed span of 75 ms, have an absolute net streamwise displacement of at least \(0.04D\), and avoid contact between the peak neighbourhood and invalid data or a domain edge.

Sensitivity to the absolute Q threshold was assessed relative to \(Q^*=10\). At each other threshold, same-frame, same-sign detections were matched within \(0.025D\). A reference segment was retained as threshold-persistent when at least 70% of its frames matched a single trajectory at each of \(Q^*=5\) and 20. Persistence therefore describes consistency under this specified threshold test; it does not independently establish the identity of a three-dimensional vortex.

## Persistence of the tracked features

Tracking local maxima addressed a limitation of the initial connected-region method: distinct Q peaks can be joined by an above-threshold bridge and represented by a single region centroid. In the static 1D recording at approximately \(t=0.355\,\mathrm{s}\), two maxima remained distinguishable within one connected region (Fig. X). Following the maxima retained separate candidate positions in this example, whereas a region centroid represented their combined spatial distribution. Consequently, changes in the connectivity of an enclosing Q region need not directly determine peak identity.

Table X summarizes the eligible and threshold-persistent peak segments. Both cases contained features that could be followed consistently across the three absolute Q thresholds at every measurement station. The number retained varied with station and case, from 15 to 58 for the static wake and from 9 to 40 for the surging wake.

| Measurement volume | Static: eligible | Static: persistent | LF surge: eligible | LF surge: persistent |
|---|---:|---:|---:|---:|
| 1D | 68 | 15 | 34 | 9 |
| 1.625D | 70 | 23 | 81 | 28 |
| 2.25D | 102 | 58 | 58 | 22 |
| 3.5D | 86 | 48 | 101 | 40 |

*Table X. Numbers of peak-track segments in each two-second recording. Eligible segments satisfy the duration, displacement and peak-boundary criteria at \(Q^*=10\); persistent segments additionally satisfy the matching criterion at both other thresholds. Counts describe the selected trajectories and are not estimates of independent vortex populations.*

The local-maximum method retained more threshold-persistent segments than the initial connected-region method in all eight recordings. This difference cannot be attributed solely to the change in position definition. Peak association also omitted the former region-area gate, small enclosing basins no longer excluded a peak, and boundary eligibility depended on the peak neighbourhood rather than the entire region. The results demonstrate the availability of a larger set of trackable candidates under the revised selection, rather than a measured increase in detection accuracy or a change in the physical number of vortices. Similarly, differences between stations or cases cannot be interpreted as vortex production or decay, because fragmentation, visibility and selection affect segment counts.

A supplementary prominence check at 1D yielded 16, 15 and 20 persistent static segments for \(h=1\), 2 and 4, respectively; the corresponding surge counts were 10, 9 and 9. These counts show sensitivity to the prominence choice and need not vary monotonically: removing competing maxima can lengthen surviving trajectories. This check did not establish that the same individual features were retained across prominence settings.

## Convection, circulation and interactions

For each segment, an apparent streamwise convection velocity was obtained from a linear fit,

\[
x^*(t^*)=a+(U_c/U_\infty)t^*.
\]

This quantity describes the motion of a sampled Q maximum. Grid-scale positional changes, competition between nearby maxima and the evolving intersection of a three-dimensional structure with the plane can affect the fitted velocity. The available trajectories therefore provide candidate kinematic measurements, but the present analysis does not establish a population-level difference in vortex convection between the static and surging wakes.

To characterize the surrounding rotational region separately from peak position, marker-based watershed segmentation partitioned the sign-separated, above-threshold Q field among the detected maxima. The normalized circulation assigned to a basin \(A_b\) was

\[
\Gamma_b^*=\frac{1}{U_\infty D}\int_{A_b}\omega_z\,\mathrm{d}A
=\int_{A_b^*}\omega_z^*\,\mathrm{d}A^*.
\]

Circulation was reported only for basins containing at least six grid cells; smaller basins retained their peak detections but had undefined circulation. Basin-boundary contact was recorded separately from peak-boundary contact. Thus, an eligible peak does not necessarily have an untruncated circulation basin. Because the integration area depends on both the Q threshold and the partition between neighbouring maxima, \(\Gamma_b^*\) is a basin circulation rather than the total circulation of an isolated vortex. No case ranking of vortex strength is inferred from this diagnostic.

The interaction analysis likewise requires a distinction between feature tracking and physical vortex dynamics. Visual review of selected coalescence candidates from the earlier region-based analysis at 3.5D showed changes in Q connectivity while multiple peaks remained distinguishable. Those examples did not establish physical vortex merging. The coalescence screen was not applied to the subsequent watershed basins. Streamwise-order exchanges between peak tracks were recorded as candidate interactions, but have not been validated as leapfrogging. A disappearing maximum, a connected region or an exchange of projected streamwise positions is insufficient to identify either process, particularly when motion out of the sampled plane can interrupt a trajectory.

The analysis therefore establishes that localized Q features can be followed over consecutive frames in both wakes, including features that persist under the tested absolute thresholds. It provides a basis for examining candidate trajectories alongside the statistical wake response, while leaving a quantitative comparison of vortex spacing, strength, merging rates and their contribution to momentum transport unresolved.

---

## Source and editorial notes (not manuscript text)

- This draft uses the latest **local-Q-peak** analysis as its primary result. The earlier connected-region pilot is included only to explain the detector change and the reviewed coalescence examples. Its selected centroid velocities, spacing counts and circulation ranges are not transferred to the peak results.
- Table X was checked against the eight `*_tracks.csv` and `*_persistent_tracks.csv` files under `outputs/figures/q_peak_tracking`, not only the narrative summaries. The prominence counts were checked against the corresponding saved CSVs under `outputs/figures/q_peak_sensitivity/prominence1` and `prominence4`. Plane locations and sampling settings were checked against the original pilot manifests.
- Methods: [local-Q-peak workflow](q_peak_tracking.md), [region-tracking pilot](vortex_tracking_pilot.md), [peak detector and export script](../scripts/track_q_peaks.py), [association and track summaries](../scripts/pilot_vortex_tracking.py), and [interaction screening](../scripts/review_vortex_pilot.py).
- Results: [cross-station summary](../outputs/figures/q_peak_tracking/README.md), [count table](../outputs/figures/q_peak_tracking/comparison_summary.csv), and [earlier 3.5D review](../outputs/figures/vortex_tracking_pilot/README.md).
- Suggested Fig. X: [connected-peaks example](../outputs/figures/q_peak_tracking/connected_peaks_example.png). Suggested caption: “Connected-region and local-maximum representations of the static wake in the 1D measurement volume at approximately 0.355 s. An above-threshold Q bridge joins two distinguishable maxima. The region representation supplies one centroid, while the peak detector retains separate candidate locations. These locations do not by themselves demonstrate distinct vortex tubes or a merging event.” Check final panel labels when preparing the journal figure.
- Existing per-station comparison GIFs can support supplementary material. They display every fourth analysed frame and show IDs and 125 ms trails for all active peak tracks, with threshold-persistent tracks highlighted; every displayed circle is a detection, not a confirmed vortex identity.
- Replace Fig. X and Table X with manuscript numbering and consolidate normalization definitions with the general methods section. No new tracking runs, statistical significance tests or literature claims were introduced for this draft.
