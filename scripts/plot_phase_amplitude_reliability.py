"""Amplitude reliability at the three phase-quality probes; no source files modified."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COMPONENTS = ('u', 'v', 'w')
SOURCE_INDICES = (0, 2, 1)  # Plot coordinates: u=source u, v=source w, w=source v.
LOCATIONS = ('Core', 'Shear layer', 'Outside shear layer')
COLORS = ('#0072B2', '#D55E00', '#009E73')


def fit(sums, counts, totals, phase, threshold):
    """Equal-weight fit to accepted bin means, matching phase-average production."""
    accepted = (counts > 0) & (counts >= np.ceil(threshold * totals))
    if accepted.sum() < 4:
        return np.full(3, np.nan)
    design = np.column_stack((np.ones(len(phase)), np.cos(phase), np.sin(phase)))
    if np.linalg.matrix_rank(design[accepted]) < 3:
        return np.full(3, np.nan)
    return np.linalg.lstsq(design[accepted], sums[accepted] / counts[accepted], rcond=None)[0]


def block_indices(rng, n, length, repetitions):
    # Moving blocks without wrapping the acquisition end onto its beginning.
    starts = rng.integers(0, n - length + 1, (repetitions, int(np.ceil(n / length))))
    return (starts[..., None] + np.arange(length)).reshape(repetitions, -1)[:, :n]


def coefficient_interval(coeff, boot):
    """Project a bootstrap coefficient-error ball onto amplitude (allows zero)."""
    good = np.isfinite(boot).all(axis=1)
    radius = np.quantile(np.linalg.norm(boot[good, 1:] - coeff[1:], axis=1), .95)
    amplitude = np.linalg.norm(coeff[1:])
    return max(0., amplitude - radius), amplitude + radius, radius, int(good.sum())


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/phase_amplitude_reliability'))
    parser.add_argument('--replicates', type=int, default=3000)
    parser.add_argument('--u-ref', type=float, default=4.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / 'probe_series.npz'
    phase_file = args.folder / 'phase_average_2Hz.nc'
    raw_file = args.folder / 'interpolated_velocity.nc'
    with h5py.File(phase_file, 'r') as phase_data:
        freq = float(phase_data.attrs['frequency_hz'])
        offset = float(phase_data.attrs.get('phase_offset', 0.))
        threshold = float(phase_data.attrs['min_valid_fraction'])
        phase = phase_data['phase'][:]
        indices = [(int(np.argmin(abs(phase_data['z'][:] - 0))),
                    int(np.argmin(abs(phase_data['y'][:] - y))),
                    int(np.argmin(abs(phase_data['x'][:] - 4205.83)))) for y in (0, 600, 700)]
        coordinates = [[float(phase_data[k][idx]) for k, idx in zip(('z', 'y', 'x'), inds)] for inds in indices]
        stored = np.array([[phase_data[f'{c}_harmonic_amplitude'][inds] for c in COMPONENTS] for inds in indices])
    fingerprint = json.dumps([str(raw_file.resolve()), raw_file.stat().st_size, raw_file.stat().st_mtime_ns, indices])
    if cache.exists() and str(np.load(cache)['fingerprint']) == fingerprint:
        loaded = np.load(cache)
        times, values, filled = loaded['times'], loaded['values'], loaded['filled']
    else:
        with h5py.File(raw_file, 'r') as raw:
            times = raw['t'][:].astype(float)
            values = np.array([[raw[c][(slice(None), *inds)] for c in COMPONENTS] for inds in indices])
            filled = np.array([raw['filled_mask'][(slice(None), *inds)] for inds in indices], dtype=bool)
        np.savez_compressed(cache, times=times, values=values, filled=filled, fingerprint=fingerprint)
    unwrapped = freq * times + offset / (2 * np.pi)
    cycles = np.floor(unwrapped).astype(int)
    # Match production arithmetic exactly at floating-point phase-bin boundaries.
    phases = (2 * np.pi * freq * times + offset) % (2 * np.pi)
    bins = np.floor((phases % (2 * np.pi)) / (2 * np.pi / len(phase))).astype(int)
    cycle_ids = np.unique(cycles)
    n = len(cycle_ids)
    totals = np.array([np.bincount(bins[cycles == cycle], minlength=len(phase)) for cycle in cycle_ids])
    dt = np.median(np.diff(times))
    if not np.allclose([np.sum(cycles == c) * dt * freq for c in cycle_ids], 1, atol=.02):
        raise ValueError('Partial cycles present: explicitly select complete cycles before analysis.')
    rng = np.random.default_rng(17092026)
    boot_indices = {length: block_indices(rng, n, length, args.replicates) for length in (1, 2, 4)}
    subset_indices = {k: np.array([rng.choice(n, k, replace=False) for _ in range(500)]) for k in range(3, n + 1)}
    summary, convergence = [], []
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'mathtext.fontset': 'dejavusans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig1, ax1 = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, layout='constrained')
    fig2, ax2 = plt.subplots(3, 3, figsize=(10, 7.8), sharex=True, sharey=True, layout='constrained')
    for loc in range(3):
        for comp, component in enumerate(COMPONENTS):
            source_index = SOURCE_INDICES[comp]
            series = values[loc, source_index].astype(float)
            valid = np.isfinite(values[loc]).all(axis=0)
            sums = np.array([np.bincount(bins[(cycles == c) & valid], weights=series[(cycles == c) & valid], minlength=len(phase)) for c in cycle_ids])
            counts = np.array([np.bincount(bins[(cycles == c) & valid], minlength=len(phase)) for c in cycle_ids])
            def estimate(ids, cutoff=threshold):
                return fit(sums[ids].sum(axis=0), counts[ids].sum(axis=0), totals[ids].sum(axis=0), phase, cutoff)
            coeff = estimate(np.arange(n))
            amp = np.linalg.norm(coeff[1:])
            if not np.isclose(amp, stored[loc, source_index], rtol=2e-4, atol=1e-6):
                raise AssertionError(f'Cannot reproduce stored amplitude: {LOCATIONS[loc]} {component}: {amp} vs {stored[loc, source_index]}')
            observed = valid & ~filled[loc]
            original_coeff = fit(np.bincount(bins[observed], weights=series[observed], minlength=len(phase)),
                                 np.bincount(bins[observed], minlength=len(phase)), totals.sum(axis=0), phase, threshold)
            orig_amp = np.linalg.norm(original_coeff[1:])
            half_amps = [np.linalg.norm(estimate(ids)[1:]) for ids in np.array_split(np.arange(n), 2)]
            sensitivity50 = np.linalg.norm(estimate(np.arange(n), .5)[1:])
            for j, length in enumerate((1, 2, 4)):
                boot = np.array([estimate(ids) for ids in boot_indices[length]])
                lo, hi, radius, successful = coefficient_interval(coeff, boot)
                summary.append(dict(location=LOCATIONS[loc], component=component,
                    source_component=COMPONENTS[source_index], block_cycles=length,
                    amplitude=amp, amplitude_over_Uref=amp / args.u_ref, lower95=lo / args.u_ref,
                    upper95=hi / args.u_ref, radius95_over_amplitude=radius / amp,
                    successful_bootstraps=successful, original_only_amplitude=orig_amp,
                    threshold50_amplitude=sensitivity50, first_half_amplitude=half_amps[0],
                    second_half_amplitude=half_amps[1], filled_fraction_of_valid=float((filled[loc] & valid).sum() / valid.sum())))
                x = comp + (j - 1) * .19
                ax1[loc].errorbar(x, amp / args.u_ref, yerr=np.array([[amp-lo], [hi-amp]]) / args.u_ref,
                    fmt=('o', 's', '^')[j], color=COLORS[comp], capsize=3, ms=4, elinewidth=1,
                    label=f'{length}-cycle blocks' if comp == 0 else None)
            ax1[loc].plot(comp + .34, orig_amp / args.u_ref, 'x', color=COLORS[comp], ms=5,
                          label='Without filled values' if comp == 0 else None)
            ax = ax2[comp, loc]
            ns, low, high, med, prefix = [], [], [], [], []
            for k, ids_array in subset_indices.items():
                amplitudes = np.array([np.linalg.norm(estimate(ids)[1:]) for ids in ids_array]) / args.u_ref
                q = np.nanquantile(amplitudes, [.05, .5, .95])
                chronological = np.linalg.norm(estimate(np.arange(k))[1:]) / args.u_ref
                ns.append(k); low.append(q[0]); med.append(q[1]); high.append(q[2]); prefix.append(chronological)
                convergence.append(dict(location=LOCATIONS[loc], component=component,
                    source_component=COMPONENTS[source_index], cycles=k,
                    subset_p05=q[0], subset_median=q[1], subset_p95=q[2], chronological_amplitude=chronological))
            ax.fill_between(ns, low, high, color=COLORS[comp], alpha=.18, label='Random subsets: 5th–95th percentiles')
            ax.plot(ns, med, color=COLORS[comp], linewidth=1.4, label='Random subsets: median')
            ax.plot(ns, prefix, '--', color='0.25', linewidth=1, label='First n consecutive cycles')
            ax.axhline(amp / args.u_ref, color=COLORS[comp], linestyle=':', linewidth=1.5,
                       label='All 20 cycles: reference amplitude')
            ax.grid(axis='y', alpha=.15)
            ax.text(.04, .9, f'({chr(97+comp*3+loc)})', transform=ax.transAxes)
            if comp == 0: ax.set_title(LOCATIONS[loc])
            if loc == 0: ax.set_ylabel(rf'$A_{component}/U_\mathrm{{ref}}$')
            if comp == 2: ax.set_xlabel('Number of cycles')
        ax1[loc].set_title(f'({chr(97+loc)}) {LOCATIONS[loc]}')
        ax1[loc].set_xticks(range(3), [r'$u$', r'$v$', r'$w$'])
        ax1[loc].set_xlim(-.45, 2.65)
        ax1[loc].grid(axis='y', alpha=.2)
    maximum = max(max(row['subset_p95'], row['chronological_amplitude']) for row in convergence)
    common_top = np.ceil(1.05 * max(maximum, max(row['upper95'] for row in summary)) / .05) * .05
    ax1[0].set_ylim(0, common_top)
    ax2[0, 0].set_ylim(0, common_top)
    for comp, component in enumerate(COMPONENTS):
        ax2[comp, 0].set_xticks([4, 8, 12, 16, 20])
    ax1[0].set_ylabel(r'Amplitude $A_i/U_\mathrm{ref}$')
    fig1.legend(*ax1[0].get_legend_handles_labels(), loc='outside lower center', ncol=4, frameon=False)
    fig2.legend(*ax2[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=2, frameon=False)
    for fig, stem in ((fig1, 'amplitude_uncertainty'), (fig2, 'amplitude_cycle_sensitivity')):
        for extension in ('png', 'pdf'):
            fig.savefig(args.output / f'{stem}.{extension}', dpi=300)
        plt.close(fig)
    write_csv(args.output / 'amplitude_summary.csv', summary)
    write_csv(args.output / 'cycle_sensitivity.csv', convergence)
    metadata = dict(source=str(raw_file), phase_file=str(phase_file), coordinates_zyx=coordinates,
                    frequency_hz=freq, cycles=n, u_ref=args.u_ref, threshold=threshold, replicates=args.replicates,
                    plotted_to_source_component=dict(zip(COMPONENTS, (COMPONENTS[i] for i in SOURCE_INDICES))),
                    random_seed=17092026, subset_draws_per_size=500, common_ylim=[0, common_top])
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    (args.output / 'README.md').write_text('''# Phase-amplitude reliability

Full mathematical derivations for all three figures are maintained in the
repository file docs/phase_amplitude_README.md (including the oscillations,
R-squared, uncertainty construction, and exact subset selection counts).

Plot coordinate convention: plotted u = source u; plotted v = source w;
plotted w = source v. CSV component names use the plot convention and the
source_component column records the original component. Cached series remain
in source order. All panels in both figures share the same amplitude scale.
Fonts match the reference integrated-deficit plots: DejaVu Sans.

Figure 1: First-harmonic peak amplitudes normalized by Uref=4. Symbols show the
same full-record estimate with approximate pointwise 95% uncertainty intervals
from moving-block bootstrap using 1, 2, or 4 consecutive cycles. Crosses show
estimates after excluding samples flagged as interpolated; these are a sensitivity
check, not independent validation. Bin means have equal weight; bins require the
valid fraction specified in metadata.json. Every resample recomputes acceptance.

Intervals use the 95th percentile of the Euclidean bootstrap error in the two
harmonic coefficients. The coefficient-error ball is projected onto amplitude:
[max(0, A-r), A+r]. This conservative projection allows zero, unlike naive
percentile intervals on nonnegative amplitude. These are approximate marginal
intervals, not simultaneous intervals or a calibrated hypothesis test. Twenty
cycles, especially with four-cycle blocks, provide limited uncertainty calibration.
Resampling assumes the acquisition is sufficiently stationary and the selected
block length captures relevant dependence. Comparing block lengths is a sensitivity
analysis, not proof of independence or stationarity. Systematic measurement errors,
interpolation bias, and run-to-run variability are not covered by these intervals.

Figure 2: Median and central 90% range from 500 random draws of cycle subsets for each
sample size; dashed lines use the first n chronological cycles. Shading describes
subset variability, NOT a confidence interval; it must collapse at the full sample.
Random subsets do not preserve serial dependence. Figure 1 provides the separate
block-dependence sensitivity. Dotted lines mark the full-record estimates.
Within each draw, n distinct cycles are selected uniformly without replacement
from the 20 available cycles. The 500 draws are independent, so subsets may repeat
between draws: they are not 500 guaranteed unique subsets. At n=19 only 20 unique
subsets exist; at n=20 there is just one. Seed 17092026 makes the draws reproducible.
The same draws are used for all probes and components.

No conclusion about other acquisitions or the whole flow field follows from these
three probes. CSVs additionally report half-record, coverage-threshold, and
interpolation sensitivity. Input file amplitudes are numerically verified before
plotting. Units of unnormalized CSV amplitudes follow the source velocity units.
''', encoding='utf-8')
    print(json.dumps(metadata, indent=2), flush=True)
    print(f'Saved figures and diagnostics to {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
