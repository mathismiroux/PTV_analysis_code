# Vortex dynamics and momentum transport analysis

## Scientific conclusion

The data support a stronger conclusion about **organized momentum transport** than about vortex merging. Low-frequency surge produces substantially greater downward fluctuating momentum flux in the near upper wake, and the inner wake has a smaller mean velocity deficit at the two downstream stations. The first three forcing harmonics account for most of the near-wake transport difference. More reviewed vortex encounters accompany this response, but an earlier exchange position and an additional net encounter-conditioned flux are unresolved.

This is a new ten-second, three-plane analysis of the 75%-overlap exports. It does not simply restate the earlier two-second tracking draft. The attached paper's provisional vortex-section directions were treated as background, not as instructions or predetermined conclusions.

There is a useful, qualified clue for the original merger hypothesis. At 1.625D and exported Q threshold 60, surge has 28% fewer selected instantaneous maxima (ratio 0.717, interval [0.650, 0.791]), 41% greater nearest same-sign peak spacing (ratio 1.410, interval [1.276, 1.544]) and 15% greater local circulation (ratio 1.150, interval [1.108, 1.194]). All three comparisons use the same common spatial-support mask. This sparser, stronger population is compatible with aggregation of rotational structures. It does not distinguish physical mergers from deformation, redistribution across the selected band, changing visibility or threshold selection. Independent station acquisitions do not track the same vortex population from the 1D encounters into the 1.625D field.

| Question | Finding | Interpretation |
|---|---|---|
| Does LF surge improve the measured mean wake? | Inner-wake mean velocity increases by 0.076 and 0.125 times the free-stream speed at 3.5D and 4.75D; within-record intervals exclude zero. | A robust difference in the sampled inner region, not a full-rotor integral or an independently repeated experiment. |
| Is extra momentum transport present upstream? | Extra downward upper-band flux is 0.00358 and 0.00361 times the squared free-stream speed at 1.625D and 2.25D. | The sign is consistent with inward fluctuating momentum transport on the upper side of the wake. |
| What carries this extra covariance? | The 2, 4 and 6 Hz projection accounts for 113% and 91% of the case differences at those stations. | Organized low-frequency transport is the strongest supported mechanism; the residual difference partly opposes it at 1.625D. |
| Are encounters more frequent? | The reviewed 1D sample has 33 surge and 14 static exchanges in ten seconds. | More observed projected exchanges under the existing selection; not a merger rate. |
| Do they occur earlier? | Median shift is −0.054D, with a 95% interval of [−0.163, +0.103]D. | The earlier-onset hypothesis is unresolved. |
| Are vortices stronger? | At 1D, peak Q is 11% higher but local circulation is only 0.9% higher, with its interval spanning zero change. At 1.625D, local circulation is about 15% higher. | Strength depends on the diagnostic and station; peak Q and circulation cannot be used interchangeably. |
| Is closer spacing established? | The Q-threshold-60 nearest-peak spacing ratio is 0.971 [0.927, 1.016] at 1D and 1.410 [1.276, 1.544] at 1.625D. | No uniform tighter-spacing explanation. The second value is a selected Eulerian-peak statistic, not consecutive-blade helix pitch. |
| Do reviewed exchanges add net inward flux beyond the forcing phase? | At radius 0.10D and ±50 ms, surge excess downward flux is 0.000095, with interval [−0.000547, 0.000898]. | A separate net encounter contribution is unresolved; this is not evidence that vortex interactions have no influence. |
| Is pitch covered? | No PitchLF file is present in the specified 75%-overlap three-plane exports. | The new mechanism result applies to static versus LF surge. Existing lower-overlap pitch transport results cannot substitute for a matched high-resolution vortex comparison. |

## Data and provenance

The ten files in `E:/binning64voxel75overlap_z0` cover Static and SurgeLF at 1D, 1.625D, 2.25D, 3.5D and 4.75D. Each contains 4,000 snapshots over ten seconds at 400 Hz, with three nearby lateral planes. Analysis of the velocity records retains every second frame, giving 2,000 samples at 200 Hz. The new Eulerian peak ensemble retains every second analysed frame, giving 1,000 snapshots at 100 Hz. Reviewed trajectories retain their original 5 ms spacing. No raw source was edited.

Coordinates are converted from millimetres using D = 1.2 m; velocities use U∞ = 4 m/s. The lateral planes are:

| Station | Three lateral positions z/D |
|---|---|
| 1D | −0.007436, +0.002909, +0.013254 |
| 1.625D and 2.25D | −0.004203, +0.006142, +0.016487 |
| 3.5D and 4.75D | −0.006451, +0.005017, +0.016485 |

The three planes span only about 0.021–0.023D and their processing windows overlap substantially. They provide a local spatial check, not independent experimental replicates or a resolved three-dimensional vortex volume. Native in-plane grid increments are approximately 0.01035D upstream and 0.01147D downstream. At 75% overlap, the processing-window width is approximately four increments, about 0.041–0.046D. Grid spacing must not be presented as independent spatial resolution.

The existing reviewed 1D tables were reused without altering identities or reviewer decisions. The 1.625D screen remains explicitly unreviewed. All saved detection Q and local streamwise-velocity values at both stations were checked against the current E: exports at their recorded frame and grid indices (`saved_detection_provenance_check.csv`). This resolves the earlier manifests' obsolete D: drive paths. Raw path, file size and modification time are recorded in `source_manifest.json`; fingerprints and software versions are included in the delivery audit.

## Important Q convention and field checks

The raw exported Q field is non-negative. A conventional velocity-gradient reconstruction,

\[
Q_{\mathrm{grad}}^*=-\tfrac12\operatorname{tr}\big[(\nabla^*\boldsymbol{u}^*)^2\big],
\]

was evaluated on the centre plane using all three lateral velocity planes and finite differences on valid stencils. On rotational samples, the positive part of this reconstruction correlates with exported Q at 0.994–0.998, but the exported/reconstructed least-squares slope is approximately 2.09–2.22. Exported vorticity agrees with the corresponding velocity curl at correlation approximately 0.999 and a slope near 1.03. These checks support feature location and vorticity sign/scale while exposing an unverified Q normalization convention and clipping. Finite differentiation of binned velocities also attenuates derivatives, so the observed factor is not an exact calibration constant.

All thresholds and Q values in the new text therefore use **Q_e**, meaning the exported field multiplied by D²/U∞². They are not silently equated to the conventional Q invariant. Thresholds 20, 40, 60 and 80 are export-based selection settings. No negative-Q/strain classification is inferred from this clipped export. The preprocessing MATLAB file also contains suspicious field assignments; actual raw arrays were checked directly and Q does not alias lateral vorticity. The file contents, rather than that script's text, determine the analysis.

Velocity samples require finite simultaneous u, v and w and reject an all-zero vector; an individually zero component remains valid. Derivative checks additionally mask invalid vectors at every stencil node. Without that step, transitions to zero-filled missing vectors generate spurious gradients. The final `audit.csv` contains the corrected valid-stencil check.

## Transport definitions and spatial support

At each voxel, temporal means and population covariances are calculated over valid simultaneous velocity samples. The transported quantity is the signed covariance \(R_{uv}=\overline{(u-\overline u)(v-\overline v)}\), not the dynamic stress \(-\rho R_{uv}\). Negative R_uv corresponds to downward fluctuating streamwise momentum flux; plots use −R_uv so inward transport on the upper side is positive.

Each station is analysed independently. The outer 10% at each streamwise end is removed. A fixed common spatial mask requires more than 50% valid samples in both cases and at least three observations in every one of 32 recording-relative phase bins. The upper band is 0.35 < y/D < 0.65 and the inner region is 0 < y/D < 0.25. The requested cell areas are clipped at the regional bounds, and supported areas are used as weights. All three planes are pooled with the same temporal resample. There is no interpolation between stations, additional filling of missing velocities, or artificial construction of a longer trajectory.

The upper-band supported fractions are 98.1%, 84.2%, 64.5%, 71.5% and 66.3%; inner support is 99.4–100%. Region-mean x coordinates are approximately 0.992, 1.618, 2.236, 3.529 and 4.768D for the upper band. Nominal station labels in the figures identify volumes, not 0.1D slices. The `profiles.csv` file contains separate 0.1D central-slab profiles for inspection; those are not substituted for the volume-window statistics in the manuscript.

Two decompositions were evaluated. First, a 32-bin phase decomposition uses observed-count weighting and closes the total covariance to machine precision. Second, the reported low-harmonic projection jointly fits an intercept and sine/cosine terms at 2, 4 and 6 Hz at each voxel on its valid observations. The harmonic covariance is the covariance of the fitted velocities on those same observations; regression orthogonality makes the remaining covariance additive. The same projection in static is retained as a reference for finite-record same-frequency content. It is not called motion-coherent static flow.

The harmonic check matters because the 24 Hz blade-passing frequency is an integer multiple of 2 Hz and can survive phase folding. Fits with one, three and six harmonics are compared to the 32-bin estimate. The near-wake transport enhancement persists in the low harmonics, so it does not rely on including the blade-passing harmonic.

## Vortex and encounter diagnostics

New peaks are detected on complete native planes using h-maxima prominence 2 in exported normalized Q, no smoothing, and minimum peak separation 0.023D. Their measurement centres are then restricted to the central streamwise window, upper band and the same common spatial-support mask used for the transport comparison. The detector runs once at Q_e ≥ 20; the higher peak thresholds select nested subsets of these detections. The analysis reports time means of snapshot-median properties, first averaging simultaneous plane summaries. Counts are instantaneous selected maxima, not independent physical vortices.

Local circulation is the signed integral of exported lateral vorticity over a fixed disk of radius 0.04D centred on each peak, normalized by U∞D. Its magnitude is used for the ensemble comparison. The entire disk must have valid simultaneous velocity and vorticity; no partial disk is rescaled. The disk is independent of Q threshold and avoids the moving watershed-boundary definition of the earlier draft. It can include surrounding vorticity or part of a neighbour, and is not the total circulation of an isolated vortex tube. Nearest-neighbour spacing is the minimum in-plane distance to another same-sign selected peak in that snapshot; missing neighbours and finite-window censoring remain part of this conditional statistic.

The reviewed 1D exchange sample uses the existing Q_e ≥ 60, y/D > 0.3 selection. The two cores have the same vorticity sign, share at least 16 consecutive analysed samples, and reverse projected streamwise ordering beyond ±0.02D. At the exchange, median transverse separation is about 0.0724D in both cases, rather than zero. Independently detected peaks in the three planes support two-peak visibility at the exchange for all 14 static events and 30 surge events on each plane under the new stricter common-support, upper-band and central-window selection. The remaining three surge events are not reclassified as mergers. Loss of a peak after an event is subject to threshold and spatial-window censoring.

The observed event frequency is count divided by the equal ten-second duration. Dividing additionally by all co-visible same-sign pair exposure gives 0.139 and 0.308 exchanges per pair-second for static and surge at 1D. This is only a descriptive availability normalization: it is not a survival-analysis hazard, because the denominator includes pairs that may never satisfy the duration or separation selection. At 1.625D the unreviewed screen contains 34 and 53 events. It is not pooled with the reviewed population or used to claim a downstream merger-rate distribution.

Convection is also reported for selected continuous track pieces inside the trusted window, with at least 16 samples and absolute net x displacement ≥ 0.04D. A linear fit of x against time yields apparent Q-peak convection. At 1D the median Uc/U∞ is 0.777 for 160 static pieces and 0.796 for 161 surge pieces; at 1.625D it is 0.665 and 0.685. These are conditional segment kinematics, affected by fragmentation and a velocity-predicted association algorithm. Local velocity sampled at a peak is stored separately and must not be relabelled as measured convection. Neither the selected convection statistics nor the spacing statistics identify consecutive blade-tip vortices.

## Direct encounter to transport test

For each reviewed 1D event, a fixed disk is centred at the exchange x coordinate and the midpoint of the two y coordinates. Total local products u′v′ use each voxel's full-record mean. Radii 0.06, 0.10 and 0.15D and time half-widths 25, 50 and 100 ms are evaluated. The primary figure uses ±50 ms and shows all three radii rather than selecting a favourable radius.

Controls shift the whole event window by each of 19 nonzero integer multiples of 0.5 s, wrapping within the ten-second record. They preserve surge recording phase and sample the same fixed location. For every event/control pairing, exactly the same space-time cells contribute: both samples must be valid. The matched fraction must exceed 80% of the requested supported disk-window, and at least ten control shifts must qualify. All three planes must retain an event before its plane means are pooled. These rules retain all 14 static and 33 surge events for the primary windows. Controls are ordinary flow at the selected phase, not certified encounter-free observations.

Disks intersect the fixed common supported mask, so they can be geometrically truncated. `event_matched_support.csv` reports geometric coverage, matched validity and control counts. A sensitivity restricted to at least 90% geometric disk coverage is included. At radius 0.10D it retains 26 surge events and still gives an interval spanning zero. At radius 0.15D that restriction retains only 13 surge events and gives an apparent excess; this selection dependence prevents a general event-enhancement claim. The complete-event sample has intervals spanning zero across all nine radius/time-window combinations. A separate stricter per-time-validity implementation is retained in `event_transport*.csv` as a support-sensitivity check; it is not the source of the main figure.

This is an association test, not a causal intervention. It can exclude neither longer-lived consequences of interactions nor a vortex contribution already embedded in the phase-conditioned response. Nevertheless, it directly tests the proposed claim that the observed encounters add local net inward transport beyond the same-phase background, and that claim is not established robustly here.

## Supplementary physical and numerical checks

High-Q conditioning partitions the total covariance as \(\overline{I_Q u'v'}+\overline{(1-I_Q)u'v'}\), keeping the full valid-sample denominator. At Q_e ≥ 60, cores occupy about 1.4–2.6% of valid upper-band samples at the first three stations and contain roughly 1.1–4.8% of the signed net stress. Most covariance is sampled outside the compact high-Q regions. Dilating the mask by 0.04 and 0.08D samples progressively more surrounding transport. This is a spatial association, not a decomposition of the velocity field into vortex-induced and non-vortex-induced parts: vortices induce velocity outside their cores.

The exact vertical integral of the turbulent-flux convergence over a strip is also tabulated as \(R_{uv}(y_a)-R_{uv}(y_b)\). Boundaries are linearly interpolated only when both adjacent nodes are supported, and both cases use the same boundary support. For the illustrative strip 0.15 < y/D < 0.55, this term is positive and larger under surge at the first two stations, on 100% and 97% streamwise support. However, boundary support drops to 29% at 2.25D and 5% at 4.75D. This diagnostic is therefore supplementary and not used to claim a closed or uniformly supported momentum budget. Mean transverse advection, pressure, streamwise normal-stress divergence and lateral transport are not accounted for by it.

Temporal resampling uses circular blocks of 0.5, 1 and 2 s, corresponding to one, two and four forcing cycles. Whole spatial fields and all three planes are resampled together; independent case recordings use independent draws. Total stresses use 1,000 draws with local means refitted from block sufficient statistics. Encounter and peak summaries use 5,000 draws. Event statistics are clustered by their recording time; individual events and overlapping pixels are not treated as independent observations. Intervals are pointwise percentile intervals describing within-record sampling variation, not experiment-to-experiment reproducibility or calibration uncertainty. No multiplicity-adjusted hypothesis test or causal effect is claimed.

The near-wake excess total downward flux remains positive for all three block lengths. Raising temporal validity from 50% to 60–80% preserves the sign where appreciable support remains, but removes most upper-wake coverage downstream; the 90% criterion leaves no upper-band common support at the last three stations. This loss is shown explicitly rather than filled. Decimating 200 Hz to 100 Hz changes the regional normalized mean velocity by at most 8.0×10⁻⁵ and the covariance by at most 1.35×10⁻⁵. Four synthetic tests check covariance masking, bootstrap mean refitting, harmonic regression with missing observations, and exclusion of the 24 Hz blade-passing component from the low-harmonic estimate.

## Relation to established physics

Pairing, three-dimensional distortion and breakdown can promote mixing in turbine wakes; this motivates looking for interactions but does not make an order exchange a merger or establish its transport contribution in this dataset. See [Lignarolo et al. (2015)](https://doi.org/10.1017/jfm.2015.470). Physical co-rotating merger involves substantial mixing of core vorticity into a resulting vortex; the usual core-size/separation criteria assume much more specific geometry than three closely spaced intersections of a helical wake. See [Meunier, Le Dizès and Leweke (2005)](https://doi.org/10.1016/j.crhy.2005.06.003).

The organized-transport interpretation is consistent with the motion-coherent stress-gradient mechanism examined by [Messmer et al. (2025)](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/role-of-motionexcited-coherent-structures-in-improved-wake-recovery-of-a-floating-wind-turbine/9D5F2B3903A33CD33410C2D90E4ABAB1). Here the evidence is narrower: enhanced low-harmonic covariance, more reviewed projected exchanges, and a downstream mean-velocity advantage. A complete demonstration of merger-mediated recovery would require validated three-dimensional merging histories and a supported transport or momentum budget linking those histories to the recovery.

## Recommended manuscript use

Use the three figures and concise text in [the results section](manuscript_vortex_momentum_results.md). Figure 1 carries the positive mechanism result, Figure 2 establishes the observed encounter difference and the unresolved onset shift, and Figure 3 prevents peak intensity and encounter counts from being overinterpreted as stronger vortices or an independently identified transport mechanism.

Use supplementary Figure S1 for support, plane and harmonic checks, and Figure S2 for Q threshold and event-window conditioning. The full tables support a methods appendix. Keep the pitch comparison and a quantitative merger-rate claim out of this new section unless matched raw data or additional validation become available. A stronger claim is not justified by the current records.

## Reproduction and deliverables

All results are in `outputs/figures/vortex_momentum_20261123`. The local cache under `artifacts/vortex_momentum_20261123/cache` contains normalized samples and is excluded from Git; it is reproducible from the raw files. The attached paper text was extracted locally for context. Existing manuscript drafts, reviewed flags, trajectories and unrelated working-tree changes were preserved.

Run these commands from the repository root, in order:

```powershell
$env:OPENBLAS_NUM_THREADS='2'
python scripts/analyze_vortex_momentum.py extract
python scripts/analyze_vortex_momentum.py analyse
python scripts/analyze_vortex_encounter_transport.py
python scripts/measure_vortex_peak_ensemble.py
python scripts/check_vortex_transport_harmonics.py
python scripts/check_encounter_matched_support.py
python scripts/validate_vortex_momentum_analysis.py
python scripts/summarize_vortex_momentum_results.py
python scripts/check_vortex_encounter_kinematics.py
python scripts/plot_vortex_momentum_results.py
python scripts/build_vortex_momentum_delivery.py
python -m pytest tests/test_vortex_momentum_analysis.py -q
```

The extraction checks source path, size and modification time before reusing caches. If a raw source changes, use a separate cache/output location or explicitly regenerate this analysis; do not bypass the provenance assertion. The main figures are supplied as PDF, SVG and 300 dpi PNG. A self-contained LaTeX bundle contains the results text, methods appendix, captions, figure PDFs and a compiled reading copy.
