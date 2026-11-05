"""Render support, spatial sensitivity and block uncertainty from saved tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reynolds_stress_robustness import STATIONS, REGIONS
from scripts.plot_reynolds_shear_stresses import CASES, LABELS, save_figure, _case_style

REGION_LABELS = {'upper_band': 'Upper band', 'upper_narrow': 'Upper narrow',
                'upper_lower': 'Lower shifted band', 'core': 'Core',
                'core_narrow': 'Core narrow', 'negative_z': 'Negative z', 'positive_z': 'Positive z'}
ORDER = ('upper_band', 'upper_narrow', 'upper_lower', 'core', 'core_narrow', 'negative_z', 'positive_z')


def centre_rows(frame, manifest):
    lookup = dict(zip(manifest['stations_D'], manifest['bootstrap_slab_centres_D']))
    return frame[np.isclose(frame.x_D, frame.station_D.map(lookup))]


def support_plots(coverage, manifest, output):
    centres = centre_rows(coverage, manifest)
    masks = ['individual_'+c for c in CASES]+['five_case']+['Static_'+c for c in CASES if c != 'Static']+['SurgeLF_PitchLF']
    labels = [c.replace('individual_', '').replace('five_case', 'All five').replace('Static_', 'Static +\n')
              .replace('SurgeLF_PitchLF', 'SurgeLF +\nPitchLF') for c in masks]
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), layout='constrained')
    for ax, region in zip(axes, ('upper_band', 'core')):
        table = centres[centres.region == region].pivot(index='station_D', columns='mask', values='coverage_fraction').reindex(index=STATIONS, columns=masks)
        image = ax.imshow(table, vmin=0, vmax=1, cmap='YlGnBu', aspect='auto')
        for i in range(len(STATIONS)):
            for j in range(len(masks)):
                v = table.iloc[i, j]
                ax.text(j, i, f'{100*v:.0f}%', ha='center', va='center', color='white' if v > .65 else 'black', fontsize=9)
        ax.set_xticks(range(len(masks)), labels, fontsize=9)
        ax.set_yticks(range(4), [f'{s:g}D' for s in STATIONS])
        ax.set_title(REGION_LABELS[region])
    fig.colorbar(image, ax=axes, label='Fraction of requested region represented', shrink=.85)
    fig.suptitle('Spatial coverage at predefined slabs; all masks use the same coordinate grid')
    save_figure(fig, output, 'support_coverage')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
    for ax, region in zip(axes, ('upper_band', 'core')):
        table = centres[centres.region == region].pivot(index='station_D', columns='mask', values='coverage_fraction').reindex(index=STATIONS)
        gain = np.column_stack([table['without_'+c]-table['five_case'] for c in CASES])*100
        im = ax.imshow(gain, vmin=0, vmax=50, cmap='Oranges', aspect='auto')
        for i in range(4):
            for j in range(5):
                ax.text(j, i, f'{gain[i,j]:.1f}', ha='center', va='center', fontsize=9)
        ax.set_xticks(range(5), CASES, rotation=25)
        ax.set_yticks(range(4), [f'{s:g}D' for s in STATIONS])
        ax.set_xlabel('Case removed from five-case mask')
        ax.set_title(REGION_LABELS[region])
    fig.colorbar(im, ax=axes, label='Coverage gained (percentage points)')
    fig.suptitle('Which case restricts shared support?')
    save_figure(fig, output, 'support_leave_one_out')


def mask_plots(sensitivity, output, pair):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained', sharex=True)
    for row, region in enumerate(('upper_band', 'core')):
        for col, part in enumerate(('total', 'coherent', 'residual')):
            ax = axes[row, col]
            for name, color, linestyle in [('five_case', '#303030', '-'), ('SurgeLF_PitchLF', '#d2691e', '--')]:
                for station in STATIONS:
                    sub = sensitivity[(sensitivity.region == region) & (sensitivity['mask'] == name) & (sensitivity.station_D == station)]
                    a = sub[sub.case == 'PitchLF'].set_index('x_D').sort_index()
                    b = sub[sub.case == 'SurgeLF'].set_index('x_D').sort_index()
                    good = a.coverage_fraction >= .1
                    value = (a[part+'_'+pair]-b[part+'_'+pair]).where(good)*1000
                    ax.plot(a.index, value, color=color, linestyle=linestyle, linewidth=1.6)
                    thin = good & (a.coverage_fraction < .5)
                    ax.scatter(a.index[thin], value[thin], s=18, facecolors='white', edgecolors=color, zorder=3)
            ax.axhline(0, color='.7', linewidth=.8)
            ax.grid(alpha=.18)
            ax.set_title(f'{REGION_LABELS[region]}: {part}')
            ax.set_xlabel('x/D')
            ax.set_ylabel(r'PitchLF − SurgeLF ($10^{-3} U_\infty^2$)')
    handles = [Line2D([], [], color='#303030', label='Five-case shared mask'),
               Line2D([], [], color='#d2691e', linestyle='--', label='SurgeLF + PitchLF mask'),
               Line2D([], [], color='.4', marker='o', markerfacecolor='white', linestyle='none', label='10–50% spatial coverage')]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle(f'{pair}: effect of mask choice on the direct LF contrast\nCoverage below 10% omitted; acquisitions are not connected')
    save_figure(fig, output, 'mask_sensitivity_'+pair)


def uncertainty_plots(uncertainty, output, pair):
    data = uncertainty[(uncertainty['mask'] == 'five_case') & (uncertainty.block_cycles == 2)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    for row, region in enumerate(('upper_band', 'core')):
        for col, part in enumerate(('total', 'coherent', 'residual')):
            ax = axes[row, col]
            for ci, case in enumerate(CASES):
                if case == 'Static' and part != 'total':
                    continue
                sub = data[(data.region == region) & (data.comparison == case) & (data.quantity == part+'_'+pair) & (data.coverage_fraction >= .1)]
                if case == 'Static':
                    sub = sub[sub.reference_frequency_hz == 2]
                color = _case_style(ci)['color']
                xx = sub.station_D+(ci-2)*.055
                # Draw interval and original estimate independently: percentile
                # bounds need not bracket the original biased nonlinear estimate.
                ax.vlines(xx, sub.low95*1000, sub.high95*1000, color=color, linewidth=1.3)
                for x, (_, r) in zip(xx, sub.iterrows()):
                    ax.plot(x, r.estimate*1000, 'o', ms=4, color=color,
                        markerfacecolor=color if r.coverage_fraction >= .5 else 'white')
            ax.axhline(0, color='.7', linewidth=.8)
            ax.set_xticks(STATIONS, [f'{s:g}' for s in STATIONS])
            ax.set_xlabel('Measurement station x/D (small offsets for readability)')
            ax.set_ylabel(r'$R_{'+pair+r'}/U_\infty^2\;[10^{-3}]$')
            ax.set_title(REGION_LABELS[region]+': '+part)
            ax.grid(alpha=.18)
    handles = [Line2D([], [], color=_case_style(i)['color'], marker='o', linestyle='none', label=LABELS[c]) for i, c in enumerate(CASES)]
    fig.legend(handles=handles, loc='outside lower center', ncol=5, frameon=False)
    fig.suptitle(f'{pair}: point estimates and pointwise 95% within-record intervals\n2-cycle blocks: LF 1 s, HF 0.4 s; Static shown with 1 s blocks. Open symbols: 10–50% coverage.')
    save_figure(fig, output, 'uncertainty_'+pair)


def region_plot(uncertainty, output):
    data = uncertainty[(uncertainty['mask'] == 'SurgeLF_PitchLF') &
        (uncertainty.comparison == 'PitchLF minus SurgeLF') & (uncertainty.block_cycles == 2)]
    fig, axes = plt.subplots(4, 3, figsize=(15, 14), layout='constrained')
    for row, station in enumerate(STATIONS):
        for col, part in enumerate(('total', 'coherent', 'residual')):
            ax = axes[row, col]
            sub = data[(data.station_D == station) & (data.quantity == part+'_uv')].set_index('region')
            for i, region in enumerate(ORDER):
                if region not in sub.index or sub.loc[region].coverage_fraction < .1:
                    continue
                r = sub.loc[region]
                ax.vlines(i, r.low95*1000, r.high95*1000, color='#985f19')
                ax.plot(i, r.estimate*1000, 'o', color='#985f19',
                    markerfacecolor='#985f19' if r.coverage_fraction >= .5 else 'white')
                ax.annotate(f'{r.coverage_fraction:.0%}', (i, r.high95*1000), xytext=(0, 4),
                            textcoords='offset points', ha='center', fontsize=7)
            ax.axhline(0, color='.7', linewidth=.8)
            ax.set_xticks(range(len(ORDER)), [REGION_LABELS[r] for r in ORDER], rotation=35, ha='right', fontsize=8)
            ax.set_xlim(-.6, len(ORDER)-.4)
            ax.set_title(f'{station:g}D: {part}')
            ax.set_ylabel(r'PitchLF − SurgeLF ($10^{-3} U_\infty^2$)')
            ax.grid(axis='y', alpha=.18)
            ax.margins(y=.3)
    fig.suptitle('Does the LF contrast depend on the averaging region? uv, paired LF mask\nPointwise 95% intervals, 2-cycle blocks; labels give represented area/volume fraction. Below 10% omitted.')
    save_figure(fig, output, 'region_sensitivity_uv')


def block_plot(uncertainty, output):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    contrasts = [('Static_SurgeLF', 'SurgeLF minus Static', 'total_uv'),
                 ('Static_PitchLF', 'PitchLF minus Static', 'total_uv'),
                 ('SurgeLF_PitchLF', 'PitchLF minus SurgeLF', 'coherent_uv')]
    colors = ['#356b9b', '#d17a13', '#4d8b5e']
    for row, region in enumerate(('upper_band', 'core')):
        for col, (mask, contrast, quantity) in enumerate(contrasts):
            ax = axes[row, col]
            for j, length in enumerate((1, 2, 4)):
                sub = uncertainty[(uncertainty['mask'] == mask) & (uncertainty.comparison == contrast) &
                    (uncertainty.quantity == quantity) & (uncertainty.region == region) &
                    (uncertainty.block_cycles == length) & (uncertainty.coverage_fraction >= .1)]
                xx = sub.station_D+(j-1)*.09
                ax.vlines(xx, sub.low95*1000, sub.high95*1000, color=colors[j])
                for x, (_, r) in zip(xx, sub.iterrows()):
                    ax.plot(x, r.estimate*1000, 'o', color=colors[j], ms=4,
                        markerfacecolor=colors[j] if r.coverage_fraction >= .5 else 'white')
            ax.axhline(0, color='.6', linewidth=.8)
            ax.set_xticks(STATIONS, [f'{s:g}' for s in STATIONS])
            ax.set_xlabel('Measurement station x/D')
            ax.set_title(f'{REGION_LABELS[region]}\n{contrast}: {quantity.replace("_", " ")}')
            ax.set_ylabel(r'Difference ($10^{-3} U_\infty^2$)')
            ax.grid(alpha=.18)
    fig.legend(handles=[Line2D([], [], color=c, marker='o', label=f'{n} LF cycle(s), {n/2:g} s')
                       for c, n in zip(colors, (1, 2, 4))], loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('Sensitivity of pointwise 95% intervals to temporal block length\nPaired spatial masks; cases resampled independently; open symbols: 10–50% coverage.')
    save_figure(fig, output, 'block_length_sensitivity_uv')


def contrast_summary(uncertainty, output):
    contrasts = uncertainty[uncertainty.comparison.str.contains(' minus ')]
    groups = contrasts.groupby(['station_D', 'x_D', 'region', 'mask', 'comparison', 'quantity'], sort=False)
    summary = groups.agg(estimate=('estimate', 'first'), coverage=('coverage_fraction', 'first'),
        lowest_lower_bound=('low95', 'min'), highest_upper_bound=('high95', 'max'),
        block_lengths=('block_cycles', 'nunique')).reset_index()
    summary['direction_across_tested_blocks'] = 'unresolved'
    summary.loc[summary.lowest_lower_bound > 0, 'direction_across_tested_blocks'] = 'positive'
    summary.loc[summary.highest_upper_bound < 0, 'direction_across_tested_blocks'] = 'negative'
    # The extreme endpoints summarize sensitivity, not a new confidence interval.
    summary.to_csv(output/'contrast_block_summary.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=Path('outputs/figures/reynolds_shear_stresses/robustness'))
    args = parser.parse_args()
    manifest = json.loads((args.folder/'manifest.json').read_text())
    coverage = pd.read_csv(args.folder/'support_diagnostics.csv')
    sensitivity = pd.read_csv(args.folder/'spatial_sensitivity.csv')
    support_plots(coverage, manifest, args.folder)
    for pair in ('uv', 'uw'):
        mask_plots(sensitivity, args.folder, pair)
    if (args.folder/'uncertainty.csv').exists():
        uncertainty = pd.read_csv(args.folder/'uncertainty.csv')
        if set(uncertainty.station_D) != set(STATIONS):
            raise ValueError('Wait for all stations before plotting uncertainty')
        contrast_summary(uncertainty, args.folder)
        for pair in ('uv', 'uw'):
            uncertainty_plots(uncertainty, args.folder, pair)
        region_plot(uncertainty, args.folder)
        block_plot(uncertainty, args.folder)
    print('Figures saved.', flush=True)


if __name__ == '__main__':
    main()
