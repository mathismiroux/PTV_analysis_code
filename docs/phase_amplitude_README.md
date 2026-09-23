# Mathematical methods for the three phase-averaging figures

This README describes the **implemented calculations**, including their limitations.
It applies to the figures in
`outputs/phase_amplitude_reliability/revised/` with the user's coordinate convention.
The methods below document the current figures; no change to the resampling
algorithm has been made as part of writing this document.

| Figure | File | Quantity being assessed |
|---|---|---|
| 1 | `amplitude_uncertainty.pdf` | Approximate uncertainty of the full-record harmonic amplitude |
| 2 | `amplitude_cycle_sensitivity.pdf` | Variation of amplitude across selections of recorded cycles |
| 3 | `harmonic_oscillations.pdf` | Observed phase-bin means, fitted waveform, and in-sample harmonic goodness of fit |

**The error bars in Figure 1 and shading in Figure 2 have different meanings.**
Figure 1 uses a block bootstrap with replacement, with a nominal 95% coefficient
region projected onto amplitude. Figure 2 shows the central 90% of amplitudes from
random subsets without replacement within each draw. Its shading is not a
confidence interval for a population amplitude. Figure 3 has no uncertainty bars.

## 1. Data and coordinate convention

The files are in:

```text
D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10\SurgeLF_3.5D
  interpolated_velocity.nc
  phase_average_2Hz.nc
```

The acquisition contains 4000 time steps at 400 Hz, corresponding to 10 seconds
and 20 complete forcing cycles at 2 Hz. It is one continuous acquisition, with
no independent repeat runs. There are 32 equal phase bins. The reference speed
is treated as fixed: $U_{\mathrm{ref}}=4$ in the source velocity units.

The plotted components are:

$$
u=u_{\mathrm{source}},\qquad
v=w_{\mathrm{source}},\qquad
w=v_{\mathrm{source}}.
$$

Thus the relatively strong response previously called source $v$ is now plotted
as $w$. The colours remain blue for plotted $u$, orange for plotted $v$, and
green for plotted $w$. Source files are not modified.

| Probe | x | y | z |
|---|---:|---:|---:|
| Core | 4205.83008 | -5.25366 | -0.86049 |
| Shear layer | 4205.83008 | 600.24500 | -0.86049 |
| Outside shear layer | 4205.83008 | 710.33502 | -0.86049 |

Coordinates are in source coordinate units. The following equations apply
separately at each probe and for each plotted velocity component.

## 2. Phase-bin averaging and harmonic amplitude

### 2.1 Assigning samples to cycles and bins

For timestamp $t_k$, forcing frequency $f=2$ Hz and stored phase offset
$\phi_0=0$:

$$
\phi_k=(2\pi f t_k+\phi_0)\bmod 2\pi,
\qquad c_k=\left\lfloor f t_k+\frac{\phi_0}{2\pi}\right\rfloor.
$$

The code numbers cycles 0 through 19; explanations in terms of cycles 1 through
20 mean the same chronological cycles. For $B=32$:

$$
\Delta\phi=\frac{2\pi}{B},\qquad
j_k=\left\lfloor\frac{\phi_k}{\Delta\phi}\right\rfloor,\qquad
\phi_j=(j+\tfrac12)\Delta\phi.
$$

The implementation matches the source production code's floating-point bin
assignment, including at boundaries.

### 2.2 Sufficient statistics for each cycle and phase bin

Let $q_k$ be the selected velocity component and $I_k=1$ if all three source
velocity components are finite at that sample, otherwise $I_k=0$. This is the
source's vector validity rule. Interpolated finite samples are included in the
main calculation; their exclusion is a separate sensitivity check.

For cycle $c$ and bin $j$, define:

$$
T_{cj}=\sum_{k:c_k=c,\,j_k=j}1,\qquad
N_{cj}=\sum_{k:c_k=c,\,j_k=j}I_k,\qquad
S_{cj}=\sum_{k:c_k=c,\,j_k=j,\,I_k=1}q_k.
$$

$T$ counts all scheduled samples, $N$ counts valid samples, and $S$ sums valid
velocities. Let $m_c$ be the number of times cycle $c$ occurs in a selection:

$$
T_j=\sum_c m_c T_{cj},\qquad
N_j=\sum_c m_c N_{cj},\qquad
S_j=\sum_c m_c S_{cj}.
$$

For the full record $m_c=1$ for every cycle. For a subset $m_c$ is 0 or 1.
For a bootstrap resample $m_c$ can exceed 1.

A bin is accepted if:

$$
N_j>0\quad\text{and}\quad N_j\geq\lceil0.30T_j\rceil.
$$

Its mean is $y_j=S_j/N_j$. Acceptance is recomputed for every selection, so
different resamples can use different phase bins. The source phase-average file
uses a **30%** valid-sample threshold; the earlier diagnostic plots displayed a
50% threshold. The current main figures use 30%.

This is a mean pooled over valid samples, not an equal-weight mean of individual
cycle means. A cycle with more valid samples can contribute more to a bin mean.

### 2.3 Least-squares fit

On the accepted bins $J$, fit the model:

$$
h(\phi)=\beta_0+a\cos\phi+b\sin\phi.
$$

The coefficients minimize the **unweighted** sum of squared errors across bins:

$$
(\hat\beta_0,\hat a,\hat b)
=\underset{\beta_0,a,b}{\operatorname{argmin}}
\sum_{j\in J}[y_j-\beta_0-a\cos\phi_j-b\sin\phi_j]^2.
$$

Equivalently, with rows $X_j=(1,\cos\phi_j,\sin\phi_j)$, the full-rank solution
is $\hat\beta=(X^TX)^{-1}X^Ty$. Numerically the code uses `numpy.linalg.lstsq`,
not an explicit matrix inverse. The resampling routine requires at least four
accepted bins and design-matrix rank three.

Each accepted bin has equal fit weight, regardless of its number of samples.
No standard-error weighting is used. The offset is estimated together with the
sine and cosine coefficients; it need not equal the raw temporal mean when
sampling is uneven or phase intervals are missing.

The **peak amplitude** and plotted dimensionless amplitude are:

$$
\hat A=\sqrt{\hat a^2+\hat b^2},\qquad
\hat A^*=\frac{\hat A}{U_{\mathrm{ref}}}.
$$

Peak-to-peak amplitude is $2\hat A$; RMS of this fitted oscillatory harmonic over
a full period is $\hat A/\sqrt2$. Neither is the plotted amplitude. No finite-bin
width correction is applied. Every resample repeats the bin averaging and fit;
the code does not average amplitudes fitted separately to individual cycles.

## 3. Figure 1: amplitude uncertainty from a block bootstrap

### 3.1 Constructing synthetic records

The full-record estimate $\hat A$ always uses the original 20 cycles. To estimate
its sampling variability, the code creates $R=3000$ bootstrap records separately
for block lengths $L=1,2,4$ cycles.

For a block length $L$, the eligible chronological blocks are:

$$
(1,\ldots,L),(2,\ldots,L+1),\ldots,(20-L+1,\ldots,20).
$$

For each replicate, draw $K=\lceil20/L\rceil$ block starts independently and
uniformly **with replacement**, concatenate their cycle lists, and retain the
first 20 entries. Here 1, 2 and 4 divide 20, so no truncation is needed.

For example, at $L=4$, one possible record is:

```text
[3,4,5,6] [12,13,14,15] [3,4,5,6] [1,2,3,4] [16,17,18,19]
```

It contains 20 cycle entries but fewer than 20 distinct cycles. Repeated cycles
are counted repeatedly in $S_j$, $N_j$ and $T_j$. Their original phase labels
remain unchanged. These lists are used to pool statistics; timestamps are not
reconstructed across the joins.

At $L=1$, dependence within a cycle is retained but between-cycle dependence is
not. Longer blocks retain the chronological neighbouring cycles within each
block. Block joins do not preserve dependence across their boundaries.

This is a **non-circular moving-block bootstrap**: blocks do not wrap from cycle
20 to cycle 1. Consequently, edge cycles have fewer opportunities for inclusion
than interior cycles when $L>1$. This finite-record effect is part of the method
actually used, not corrected by the present code.

### 3.2 From bootstrap coefficients to an amplitude interval

For replicate $r$, refitting gives the harmonic coefficient vector:

$$
\hat{\boldsymbol\theta}^{(r)}_L=(\hat a^{(r)}_L,\hat b^{(r)}_L),
\qquad \hat{\boldsymbol\theta}=(\hat a,\hat b).
$$

Compute its Euclidean displacement from the original estimate:

$$
d^{(r)}_L=\left\|\hat{\boldsymbol\theta}^{(r)}_L-
\hat{\boldsymbol\theta}\right\|_2
=\sqrt{(\hat a^{(r)}_L-\hat a)^2+(\hat b^{(r)}_L-\hat b)^2}.
$$

Set the uncertainty radius to the empirical 95th percentile:

$$
r_{95,L}=Q_{0.95}\{d^{(1)}_L,\ldots,d^{(3000)}_L\}.
$$

The coefficient disk centred at $\hat{\boldsymbol\theta}$ with this radius
projects onto the following range of nonnegative amplitudes:

$$
\boxed{
\left[A^*_{\mathrm{low},L},A^*_{\mathrm{high},L}\right]
=\frac{1}{U_{\mathrm{ref}}}
\left[\max(0,\hat A-r_{95,L}),\ \hat A+r_{95,L}\right].
}
$$

The formula follows from the triangle inequality: within a disk of radius $r$
about a vector of length $A$, vector lengths range from $\max(0,A-r)$ to $A+r$.

**These bars are not** $\pm1.96$ times a standard error, nor the 2.5th and 97.5th
percentiles of bootstrap amplitudes. They use a joint two-coefficient error
radius. This allows an interval to reach zero even though a fitted amplitude is
almost always positive. It also incorporates variation of the coefficient
direction (phase), even though phase itself is not the reported quantity.

The projection can be wider than an interval designed solely for amplitude.
Its geometric conservativeness does **not** guarantee actual 95% statistical
coverage for this short acquisition. The bootstrap disk is an approximate
confidence construction, not a calibrated test of a nonzero harmonic.

The three markers for each component have the **same central amplitude**;
their intervals differ only because of the chosen block length. They represent
alternative dependence assumptions, not three independent measurements.
NumPy's default linearly interpolated quantile is used. Nonfinite fits are
excluded from the bootstrap quantile; all 3000 fits succeeded in each of the
27 current probe/component/block-length combinations.

### 3.3 Numerical example: plotted w in the shear layer

The full-record amplitude is $\hat A=0.67756208$, hence
$\hat A^*=0.16939052$. For four-cycle blocks:

$$
\frac{r_{95,4}}{U_{\mathrm{ref}}}=0.04667268,
\qquad [A^*_{\mathrm{low},4},A^*_{\mathrm{high},4}]
=[0.12271784,\ 0.21606320].
$$

The complete block-length comparison is:

| L (cycles) | Central amplitude / Uref | Lower bound | Upper bound |
|---:|---:|---:|---:|
| 1 | 0.169391 | 0.123692 | 0.215090 |
| 2 | 0.169391 | 0.121599 | 0.217182 |
| 4 | 0.169391 | 0.122718 | 0.216063 |

### 3.4 Cross markers and scope of uncertainty

Crosses repeat the full-record amplitude fit after excluding finite samples
flagged by `filled_mask`. Bin-validity fractions still use all scheduled samples
in the denominator. The accepted bin set can therefore change. Crosses have no
uncertainty interval and are a processing-sensitivity check, not independent
validation or a comparison on guaranteed identical phase support.

The block lengths 1, 2 and 4 are a sensitivity analysis, not block lengths chosen
by an estimated correlation time. Bootstrap inference assumes sufficient
stationarity and that relevant dependence is adequately represented by the
chosen blocks. With 20 cycles, especially only five sampled blocks per replicate
at L=4, uncertainty calibration is limited. Larger blocks need not produce wider
intervals. There is no correction for multiple comparisons among the probes and
components. Systematic measurement error, model bias, missing-data bias,
uncertainty in Uref, and between-run variability are not included.

## 4. Figure 2: amplitude variation among subsets of recorded cycles

### 4.1 The 500 draws at each n

For every $n=3,4,\ldots,20$, define the set of all possible selections:

$$
\mathcal S_n=\{S\subseteq\{1,\ldots,20\}:|S|=n\},\qquad
|\mathcal S_n|=\binom{20}{n}.
$$

Draw $M=500$ subsets independently and uniformly from $\mathcal S_n$.
Within a draw, select cycles **without replacement**, so no cycle appears
twice in that subset. Across draws, the same subset may recur. For each subset
$S^{(r)}_n$, recompute bin means, validity, and the harmonic fit as in Section 2:

$$
A^{*(r)}_n=\frac{\sqrt{(\hat a^{(r)}_n)^2+(\hat b^{(r)}_n)^2}}
{U_{\mathrm{ref}}}.
$$

Example: at n=5, draw cycles {2,6,9,13,18}, fit their pooled phase-bin means,
record one amplitude, then independently draw another five-cycle subset. Repeat
500 times. These cycles need not be adjacent. This is different from the
with-replacement, fixed-total-length block bootstrap in Figure 1.

### 4.2 What each curve means

The solid curve and shading are:

$$
\text{solid}(n)=Q_{0.50}\{A^{*(r)}_n\}_{r=1}^{500},
$$

$$
\text{shading}(n)=
\left[Q_{0.05}\{A^{*(r)}_n\},\ Q_{0.95}\{A^{*(r)}_n\}\right].
$$

Quantiles use NumPy's default linear interpolation; nonfinite amplitudes, if
present, are ignored by `nanquantile`. The grey dashed curve is the amplitude
estimated from the chronological prefix $S_n=\{1,2,\ldots,n\}$. The horizontal
coloured dotted line is the original full-record estimate $\hat A^*$.

The shaded range answers: **How much does the estimate vary with the choice of
n cycles from this particular recording?** It is a central 90% subset range,
not a 95% uncertainty interval and not a confidence interval for a population
amplitude. The subsets overlap and are not new independent acquisitions.
Random subsets do not preserve consecutive-cycle dependence.

At n=20 the sole possible subset is the full recording, so all 500 estimates
are identical. The shading must collapse even if population sampling uncertainty
is substantial. This collapse is not evidence of zero uncertainty or sufficient
experimental convergence. Figure 1 deliberately permits repeated/omitted cycles
and therefore still has nonzero interval widths with 20 cycle entries.

### 4.3 Exact selection counts used in the current figure

These counts reconstruct the actual random sequence, treating order within a
subset as irrelevant:

| n | Possible unique subsets | Draws made | Unique subsets actually drawn |
|---:|---:|---:|---:|
| 3 | 1140 | 500 | 406 |
| 4 | 4845 | 500 | 468 |
| 5 | 15504 | 500 | 491 |
| 6 | 38760 | 500 | 495 |
| 7 | 77520 | 500 | 498 |
| 8 | 125970 | 500 | 498 |
| 9 | 167960 | 500 | 500 |
| 10 | 184756 | 500 | 500 |
| 11 | 167960 | 500 | 499 |
| 12 | 125970 | 500 | 500 |
| 13 | 77520 | 500 | 498 |
| 14 | 38760 | 500 | 498 |
| 15 | 15504 | 500 | 496 |
| 16 | 4845 | 500 | 472 |
| 17 | 1140 | 500 | 404 |
| 18 | 190 | 500 | 175 |
| 19 | 20 | 500 | 20 |
| 20 | 1 | 500 | 1 |

Although all 20 possibilities are encountered at n=19, they are not necessarily
drawn equally often. Its empirical quantiles need not equal exact, equally
weighted enumeration of all subsets. The suggested alternative of enumerating
small selection spaces and sampling 500 distinct subsets elsewhere has **not**
been implemented in the current figure. n=1 and n=2 are not plotted.

## 5. Figure 3: oscillations and harmonic R-squared

The points are $y_j/U_{\mathrm{ref}}$ at phase-bin centres. Dashed curves are
$\hat h(\phi)/U_{\mathrm{ref}}$, evaluated on a dense phase grid. Mean offsets
are retained; these are full phase-averaged velocities, not mean-subtracted
fluctuations. All three panels use a common velocity scale. Missing means are
not shown as points; fitted curves across gaps are model predictions.

For accepted bins $J$, define:

$$
\bar y_J=\frac{1}{|J|}\sum_{j\in J}y_j,\qquad
\mathrm{SSE}=\sum_{j\in J}[y_j-\hat h(\phi_j)]^2,
\qquad
\mathrm{SST}=\sum_{j\in J}(y_j-\bar y_J)^2.
$$

The displayed goodness of fit is:

$$
\boxed{R^2=1-\frac{\mathrm{SSE}}{\mathrm{SST}}.}
$$

If SST=0, R-squared is undefined and the code returns NaN. Normalization by a
fixed Uref does not change R-squared because both sums of squares scale equally.
This is ordinary, in-sample R-squared, not adjusted R-squared or cross-validated
predictive performance. The separate earlier `harmonic_fit_r2.pdf` displays
exactly the same numbers without the waveform.

| Probe | Accepted bins | R-squared: u | R-squared: v | R-squared: w |
|---|---:|---:|---:|---:|
| Core | 32/32 | 0.962653 | 0.742080 | 0.908337 |
| Shear layer | 32/32 | 0.409996 | 0.166632 | 0.981443 |
| Outside shear layer | 23/32 | 0.916848 | 0.283117 | 0.957132 |

The denominator describes variation of accepted **phase-bin means**, not
instantaneous turbulent fluctuations. For example, R-squared=0.981 says that the
fitted harmonic accounts for about 98.1% of the variation among those means
around their mean; it does not say that amplitude is accurate to 98.1% or that
98.1% of instantaneous turbulence is explained. Good R-squared does not by
itself demonstrate low amplitude uncertainty. A small signal can also have low
R-squared even when absolute residuals are small.

No phase-bin error bars, waveform confidence bands, or R-squared confidence
intervals are included in the current oscillation figure. In particular, the
original diagnostic's standard errors, $s_j/\sqrt{N_j}$, were not reused as
amplitude uncertainty: that expression does not account for temporal dependence.

## 6. Reproducibility and output interpretation

The scripts are:

- [`plot_phase_amplitude_reliability.py`](../scripts/plot_phase_amplitude_reliability.py): Figures 1 and 2.
- [`plot_phase_harmonic_r2.py`](../scripts/plot_phase_harmonic_r2.py): Figure 3 (default), or the R-squared-only view.

The random generator is `numpy.random.default_rng(17092026)`. It first generates
the 3000 block-bootstrap selections for L=1, then L=2, then L=4, and then the
500-subset selections for n=3 through n=20. The exact subset sequence therefore
depends on keeping the bootstrap replicate count and call order unchanged.
All probes and components share the same selection arrays. Cached probe series
remain in source component order; CSV component names use the plotted mapping.

The full-record amplitudes reconstructed from the time series are checked against
the source phase-average file. The waveform script independently refits accepted
means and checks coefficients and R-squared against the source stored values.

Useful outputs in the revised folder:

| File | Contents / units |
|---|---|
| `amplitude_summary.csv` | `amplitude` in source velocity units; `amplitude_over_Uref`, `lower95`, `upper95` dimensionless; block length and successful resample counts |
| `cycle_sensitivity.csv` | Dimensionless median, 5th/95th percentiles, and prefix amplitudes for every n |
| `harmonic_fit_r2.csv` | R-squared, accepted bin counts, normalized fit residual RMS |
| `harmonic_oscillations.csv` | Normalized means and fitted values at bin centres; acceptance flags |
| `metadata.json` | Source paths, coordinates, mapping, thresholds, seed and settings |

Additional amplitude-summary columns report fits with a 50% validity threshold,
with interpolated samples excluded, and using the first/second ten cycles. Those
amplitudes are in source velocity units. `radius95_over_amplitude` is
$r_{95,L}/\hat A$, not a standard deviation. The two halves are not independent
repeat experiments. Font settings are DejaVu Sans, 10 pt; Figures 1 and 2 share
a dimensionless amplitude scale of 0 to 0.25.

The results support conclusions about these three probes within this record,
subject to the sinusoidal model and resampling assumptions. They do not establish
accuracy throughout the volume or repeatability between acquisitions.
