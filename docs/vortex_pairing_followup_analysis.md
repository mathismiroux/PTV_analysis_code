# Reviewed vortex-pair follow-up: interpretation and reproducibility

## What the new analysis establishes

The additional analysis supports **more frequent upper-side overtaking in LF surge**, including after correction for observable pair time. It does not supply a validated count of leapfrogging or merging. Mean shear can generate both the order exchange and much of the relative rotation. The relation between 19 additional encounters and 20 forcing cycles is compatible with about one additional encounter per cycle on average, but neither deterministic cycle assignment nor robust phase locking has been demonstrated.

The transport link is clearer at the regional scale: additional low-frequency covariance upstream accompanies a smaller mean deficit downstream. Locally, the moving-aperture flux falls through an encounter. This is a temporal signature, not a demonstrated net injection of momentum into the wake. A closed momentum budget and causal attribution to vortex interactions remain unavailable.

| Diagnostic | Static | LF surge | Interpretation |
|---|---:|---:|---|
| Reviewed 1D exchanges, ten seconds | 14 | 33 | Existing reviewed identities preserved |
| Initially trailing core above at crossing | 14/14 | 33/33 | Repeatable geometry in the selected sample |
| Cross-plane support at exported threshold 60 | 14/14 | 32/33 | Both distinct peaks matched in at least 80% of sampled frames in every plane |
| Directed rotation of at least 90 degrees, available window | 9/14 | 24/33 | Geometrical description, not a leapfrogging classification |
| Median available-window clockwise rotation | 103.2 degrees | 101.9 degrees | Comparable geometry; visibility-dependent measurement |
| Complete nominal 100 ms trajectory windows | 5 | 16 | Smaller subset used for free-advection comparisons |
| Mean flow freely predicts an exchange | 4/5 | 15/16 | Background shear is sufficient for many selected exchanges |
| Harmonic background freely predicts an exchange | 5/5 | 16/16 | Mean plus 2, 4 and 6 Hz velocity components |
| Both cores descend over the nominal 100 ms window | 5/5 | 10/16 | Passing above is not equivalent to rising |
| Eligible exposure within 0.20D | 24.650 pair-seconds | 24.955 pair-seconds | Almost equal observed pair opportunities |
| Exchanges per eligible pair-second | 0.568 [0.324, 0.856] | 1.322 [0.970, 1.681] | Ratio 2.33 [1.38, 4.30] |
| Recording-relative cycles containing an exchange | 11/20 | 17/20 | Counts are not one event in every cycle |
| Primary exposure-adjusted phase-test p-value | 0.313 | 0.105 | Neither establishes phase locking |

Intervals in this report use one-second circular blocks unless explicitly specified. There is one ten-second record per case and station. The three planes and multiple events are not independent experimental replicates.

## Data, preserved work and source checks

The source is `E:/binning64voxel75overlap_z0`, with ten Static/SurgeLF exports at 1D, 1.625D, 2.25D, 3.5D and 4.75D. No PitchLF export is present in that specified dataset. Each export has three closely spaced planes and 4,000 samples at 400 Hz. The existing verified cache retains every second frame at 200 Hz. Coordinates use D = 1.2 m, velocities use U_inf = 4 m/s, and D/U_inf = 0.3 s. The ten raw file sizes and modification times match the earlier manifest (`source_recheck.json`); the earlier raw-array/detection checks and gradient audits remain in `vortex_momentum_20261123`.

The native upstream grid spacing is about 0.010345D, whereas the 75%-overlap processing window is approximately 0.041D wide. The three 1D planes span about 0.021D. They check local spatial persistence, not a resolved vortex ring or independent samples of three-dimensional topology. All-zero velocity vectors are invalid; a single zero component is not rejected. The exported nonnegative Q scalar is denoted Q_e, following the previously documented normalization audit. Thresholds 40, 60 and 80 refer to that export convention.

The reviewed 1D sources are `q_peak_1D_Q60_y030_10s_reviewed_20261021/{case}_accepted_crossings.csv` and the corresponding detection files. The original selection requires same-sign peaks above Q_e threshold 60 and y/D > 0.3, at least 16 consecutive shared frames, and streamwise separation reaching both sides of +/-0.02D. No identities, acceptance decisions, original outputs or raw exports were edited. The 1.625D candidates remain unreviewed and are reported only as an exploratory timing check. Instructions or proposed conclusions in the attached manuscript were not treated as a requirement to demonstrate a merger mechanism.

## Relative trajectories and the shear alternative

For each reviewed encounter, T is the initially trailing core and L the initially leading core, identified from the last resolved streamwise ordering before the exchange. Shared trajectories are restricted to the reviewed continuous overlap interval; gaps are not bridged. Define r = (x_T - x_L, y_T - y_L). Angular sweep uses the unwrapped angle of r, with short endpoint medians for the available-window table. Rotation-direction consistency uses a short Savitzky-Golay angle smoother solely for the diagnostic screen; positions and free-advection plots are not smoothed. Available windows are capped at +/-150 ms and differ between events. The median available duration is about 185 ms in both cases.

Under locally linear mean shear, u = U_0 + S y, with identical transverse advection for the two cores, dr_x/dt = S r_y and dr_y/dt = 0. Consequently,

\[
\frac{d\theta}{dt}=-\frac{S r_y^2}{r_x^2+r_y^2}.
\]

For positive upper-wake shear and r_y > 0, the upper, initially trailing core overtakes while the relative vector rotates clockwise, even without an explicit mutual-induction term. Both cores can simultaneously descend. The observed order exchange and partial angular sweep are therefore not specific signatures of leapfrogging.

Two empirical background fields were tested: the local temporal mean and an intercept plus sine/cosine components at 2, 4 and 6 Hz. Fits use simultaneous valid velocities and exclude every entire 0.5 s recording cycle intersecting the event comparison window. A fitted grid point requires more than 50% valid samples in the retained cycles. The first kinematic check integrates relative background velocity along the observed paths; it is a diagnostic reconstruction, not a free trajectory prediction. This distinction is recorded in `kinematics_specification.json`.

The stronger check integrates both positions freely from their measured initial positions using fourth-order Runge-Kutta at the observed sample interval, bilinear spatial interpolation, and d(x/D)/dt = (u/U_inf)/0.3. No observed intermediate positions are supplied to this integration. Missing/interpolation-outside support produces a failed prediction, not extrapolation. The nominal 100 ms window is [-50,+50] ms relative to the crossing, with at most half a frame of endpoint tolerance; actual retained samples usually span 95 ms. All 21 predictions remain supported. Median relative-position RMSE for the mean field is 0.0196D static and 0.0177D surge; for the harmonic background it is 0.0196D and 0.0191D. The prediction captures the occurrence of exchange better than its exact timing or angular magnitude. It conditions on observed initial positions and eventual selection as an encounter; it does not predict how many encounters should occur in an unselected population.

In the nominal 150 ms sensitivity window, mean advection predicts exchanges for all 5 static and 13 surge pairs. The harmonic field predicts all 5 static exchanges and 12 of 13 surge exchanges; one surge path loses supported interpolation. These selected subsets must not be treated as the full population.

### Residual transverse motion

A small transverse widening remains beyond the background prediction. Define a bulge as the mean relative y separation in [-10,+10] ms minus the average of its means in [-45,-25] and [+25,+45] ms. In the nominal 100 ms subset, the observed mean bulge is 0.00750D static and 0.00571D surge. After subtracting the freely predicted harmonic bulge, the values are 0.00739D [0.00573, 0.00928] and 0.00523D [0.00089, 0.00821], respectively. These are exploratory, within-record intervals for only 5 and 16 events. The effect is below one native grid increment, and quantized peak localization, selection and overlapping processing windows are not included in those intervals. Averaging can estimate a sub-grid ensemble mean, so small magnitude alone is not a statistical rejection; it does make a dynamical interpretation depend on a more careful core-localization uncertainty model. The signal is present in both cases and does not establish enhanced surge-induced leapfrogging. See `relative_transverse_bulge*.csv` and Figure S1d.

### Three-plane and point-vortex checks

The full native planes were re-detected at 100 Hz near the event, without applying the cropped common-support ROI from the earlier Eulerian peak ensemble. Detection uses h-maxima prominence 2 and 0.023D separation. Distinct same-sign maxima in each plane are assigned to the two reviewed centre-plane positions by minimum-distance bipartite matching; both must lie within 0.025D. Primary support requires successful matching in at least 80% of the available samples within +/-75 ms in each plane. At thresholds 40/60/80, support is 14/14/11 static and 33/32/25 surge. The small plane separation and overlapping bins preclude interpreting this as independent three-dimensional confirmation.

A separate heuristic point-vortex check uses the relative induced velocity (Gamma_T + Gamma_L)(-r_y,r_x)/(2 pi |r|^2), with each circulation estimated in a complete 0.04D disk. The constant circulation is the median over valid shared samples, requiring at least five complete samples and 50% coverage. Adding this estimate to the empirical background fails to improve both mean- and harmonic-background reconstruction RMSE by 20% for any reviewed pair. Consequently, no pair passes the conjunction of that improvement, a directed quarter-turn, a two-grid-increment background residual and three-plane support. This is **not a validated classifier**, and its zero count is **not a zero leapfrogging rate**: local disk circulations can overlap, do not isolate tube circulation, omit finite-core/three-dimensional geometry, and can double count contributions already in the empirical background. The free-advection comparison is the more useful physical control.

## Counts, phase and the twenty-cycle question

The primary exposure denominator enumerates same-sign pairs in the existing detection tables, splits them at every missing shared frame, retains episodes of at least 16 consecutive frames, and counts pair time at separation <=0.20D. Multiple simultaneously visible pairs each contribute exposure, so pair-seconds can exceed recording seconds. This selection uses observed episode survival; the resulting rate is conditional on detection and survival, not an unbiased population hazard. All 47 reviewed events remain eligible under the primary distance criterion.

The excess is (33-14)/20 = 0.95 events per forcing cycle, with block interval [0.40,1.45]. The same difference is 1.9 events/s. The exposure-adjusted ratio is 2.328 [1.384,4.300]. One-, two- and four-cycle resampling all retain an increased primary rate. The point ratio remains above one for distance cutoffs 0.12, 0.16 and 0.25D, but changes to 1.52, 2.15 and 2.20; robustness of every such ratio's uncertainty was not separately asserted.

Surge cycle counts are 3 zero, 5 one, 8 two and 4 three. Static counts occupy 11 of 20 cycles. These are recording-relative 0.5 s intervals, and shifting their origin can change occupancy. Independent static and surge records cannot identify which individual events are the nineteen additional events. An average excess near one does not establish a particular cycle-to-event mapping.

Convection-corrected phase is phi = mod[2(t - 0.3(x/D-1)/U_c*),1], using selected-track median U_c/U_inf of 0.777116 static and 0.796416 surge, obtained before this follow-up. Physical platform phase at record start is unknown. The model includes a single circular harmonic in the event rate and conditions on the total event count in each recording-cycle/0.20D streamwise stratum. Its exposure measure consists of eligible pair samples within each stratum. It therefore tests allocation within the available opportunities; it cannot independently explain total event production. Conditioning on cycle and position also removes part of any organization associated with those variables, reducing power.

The primary surge coefficients are beta_cos = 0.5437 and beta_sin = -0.1907; the fitted maximum/minimum rate ratio is 3.17, but the two-cycle score sign-flip p-value is 0.105. The fitted amplitude is positive by construction and is not itself proof of modulation. One- and four-cycle score-block choices give p = 0.072 and 0.188. Across the stated distance, convection-speed, raw-phase and streamwise-bin sensitivities, the two-cycle p-value ranges from 0.070 to 0.303. These are sensitivity diagnostics, not independent hypothesis tests. Leaving each cycle out gives a total conditional log-score improvement of only +0.59 over the phase-independent model for 33 surge events, or +0.018 per event; static gives -1.50 total. Those scores assess the conditional phase distribution, not total-count prediction.

Whole-block Rademacher sign flips assume approximately independent, symmetric block scores. Enumeration is exact for the sign assignments with ten or five blocks, but this does not make the underlying scientific null test exact without those assumptions. With four-cycle blocks only five groups exist and two-sided sign enumeration is coarse. Coefficient uncertainty uses 600 two-cycle bootstrap draws; the displayed band is pointwise, not simultaneous. The earlier unadjusted phase-clustering pilot is superseded for interpretation by these exposure-adjusted results.

At 1.625D, the unreviewed selection gives primary eligible counts of 33 static and 49 surge, compared with raw candidate counts 34 and 53. The surge phase-test p-value is 0.324. Independent acquisitions, unreviewed identities and different support preclude using this station as confirmed downstream tracking of the same pair events or as a synchronized phase replication.

## Transport before, during and after encounters

Flux is the signed product F = -(u - mean(u))(v - mean(v)), normalized by U_inf squared; positive denotes downward fluctuating streamwise momentum flux on the upper wake side. Full-record valid-sample means define the fluctuations. Positive and negative samples are retained, avoiding the misleading interpretation of a positive-only inward-flux diagnostic as net transport.

Moving apertures follow the observed midpoint of the two cores. Radii are 0.10D primary and 0.06D sensitivity. Each lag uses five successive samples at 200 Hz, spanning 20 ms, around the nearest recorded frame. The full shared trajectory and full geometric disk must exist at all five samples. At least 90% of the disk pixels must be jointly valid in every sample and every plane for each event/control comparison. Event and control use identical pixels. No trajectory is extended beyond its visible shared history.

Controls shift the same moving physical sampling path by integer multiples of 0.5 s, preserving recording phase. Shifts must remain within the acquisition and cannot overlap any cycle intersecting the event window. There is no circular wrapping of transport windows. At least three control windows are required. The adjacent planes are averaged before inference. Circular-block bootstrap draws jointly weight event and control anchor cycles; control baselines are recomputed under these weights. Full-record fluctuation means remain fixed, so the intervals do not propagate uncertainty in those estimated means, calibration or core positions. Windows can straddle cycle boundaries; anchoring their bootstrap contribution to the centre cycle approximates that short-window dependence.

The all-supported-event lag curve changes membership with lag. At radius 0.10D, surge retains 26 events at -50 ms, 25 at zero and 13 at +50 ms. Their excess fluxes are +1.729, +0.300 and -3.285 (all times 10^-3 U_inf squared). Those points must not be compared as if all contained the same events. Restricting to the intersection of events **and control anchor cycles** at -50, 0 and +50 ms leaves ten surge events in ten recording cycles, each with at least three common controls. Their excesses are +1.568 [-0.522,3.552], +0.286 [-1.376,1.973] and -2.995 [-4.591,-1.320], in the same units. The paired post-minus-pre contrast is -4.563 [-6.984,-2.418]. At 0.06D, twelve surge events remain and the corresponding decline is -11.752 [-14.840,-8.252]. Its magnitude depends strongly on aperture size, as expected for a spatially structured velocity product.

The corresponding balanced static samples contain only two events at 0.10D and five at 0.06D. They cannot support a reliable claim that the temporal decline differs between operating conditions. Some small-sample bootstrap draws contain no events and are undefined; `finite_draw_fraction` is recorded. Numerical intervals from one or two retained events must not be presented as population-level evidence. Supplementary plots omit interval bars where fewer than eight events remain or fewer than 99% of draws are defined; this is a display rule, not a guarantee that larger samples are independent or sufficient.

An additional control screen requires an observable non-exchanging pair at the reference anchor: midpoint within 0.06D in x and 0.04D in y, separation and minimum Q within a factor of two of the event pair, and unchanged dx sign throughout +/-50 ms of continuous shared history. This is broad observational matching at the anchor, not a causal counterfactual or identical control-pair trajectory. At radius 0.10D, the surge sample falls to 13 events before the exchange, seven at the crossing and one after it. No event/control set with at least three such references survives all three primary times. A strong before/after comparison against specifically non-exchanging pairs is therefore not estimable with this matching rule; no unmatched or missing samples were filled.

The fixed-aperture net comparison in Figure 3d is the earlier analysis (`event_matched_summary.csv`): all 14 static and 33 surge events, +/-50 ms, measured common support with geometric truncation retained, and phase-matched references. It differs in aperture path, geometry, temporal averaging and bootstrap treatment from the new moving-aperture result. Its zero-spanning interval and the new local temporal decline are compatible. Neither measures a complete vortex-induced momentum flux over the wake, and neither rules out subsequent breakdown or mixing outside the observed volume.

## Physical interpretation and manuscript scope

The defensible causal chain stops short of attributing recovery to mergers: surge is associated with increased low-frequency upstream covariance, a downstream inner-wake mean-velocity advantage, and a greater frequency of reviewed projected encounters. The motion can organize velocity and vortex positions together. A higher event count does not prove that events independently cause the extra covariance; a rotating relative trajectory does not separate shear advection from mutual induction.

The preceding common-support peak analysis provides a separate clue: at 1.625D, the selected surge population is sparser, more widely spaced and has stronger local circulation. It is compatible with aggregation, but also with redistribution, altered visibility and threshold selection. The independent station records cannot connect a particular 1D encounter to a later disappearing peak or stronger structure. The earlier median crossing-position shift of -0.054D has interval [-0.163,+0.103]D, so earlier pairing/merging is also unresolved.

Lignarolo et al. (2015) relate tip-vortex pairing followed by three-dimensional distortion and breakdown to enhanced mixing; that mechanism requires stronger evidence than the projected order exchanges available here. See [Tip-vortex instability and turbulent mixing in wind-turbine wakes](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/tipvortex-instability-and-turbulent-mixing-in-windturbine-wakes/0DAD57930F73C8158279B4064A49E9FF), DOI 10.1017/jfm.2015.470. The comparison motivates a mechanism to test, rather than supplying confirmation for this dataset.

For further discrimination within the current exports, the useful next refinement would be uncertainty-aware sub-grid core localization and longer reviewed identities at 1.625D, targeting the small residual transverse curvature. Establishing three-dimensional leapfrogging and post-interaction breakdown would require a substantially wider resolved lateral volume and/or coordinated longer tracking, alongside a synchronized platform phase reference and repeated independent acquisitions. The present three overlapping planes cannot supply that topology.

## Reproduction and delivered files

Run from the repository root with the verified cache present:

```powershell
$env:OPENBLAS_NUM_THREADS='2'
python scripts/analyze_pairing_phase.py
python scripts/analyze_pairing_kinematics.py
python scripts/analyze_pairing_advection.py
python scripts/analyze_pairing_transport_followup.py
python scripts/summarize_pairing_followup.py
python scripts/plot_pairing_followup.py
python scripts/build_pairing_followup_delivery.py
python -m pytest tests/test_pairing_followup.py tests/test_vortex_momentum_analysis.py -q
```

The first four analysis scripts preserve the prior outputs and write only the new follow-up directory. The final figure also reads the already completed regional/harmonic and matched fixed-aperture transport tables from `vortex_momentum_20261123`. The delivery script copies those dependencies into the bundle and records hashes. The new tables include pair exposure, phase models and sensitivity, coefficient draws, reviewed kinematics, cross-plane matches, free trajectories, transverse excursions, paired event/control fluxes, lag coverage and balanced contrasts. The five-page atlas shows every reviewed pair with original identity numbers. Synthetic tests verify exposure-adjusted phase nulls, invariance to exposure replication, clockwise mutual-induction sign, shear-only overtaking, velocity/time scaling, exclusion of detection gaps and joint event/control resampling.
