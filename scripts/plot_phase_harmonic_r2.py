"""Plot first-harmonic goodness of fit at the amplitude-reliability probes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/phase_amplitude_reliability/revised'))
    parser.add_argument('--view', choices=('oscillation', 'r2'), default='oscillation')
    args = parser.parse_args()
    metadata = json.loads((args.output / 'metadata.json').read_text())
    components = ('u', 'v', 'w')
    colors = ('#0072B2', '#D55E00', '#009E73')
    locations = ('Core', 'Shear layer', 'Outside shear layer')
    rows = []
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'mathtext.fontset': 'dejavusans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True, layout='constrained')
    phase_dense = np.linspace(0, 2 * np.pi, 721)
    waveform_rows = []
    with h5py.File(metadata['phase_file'], 'r') as data:
        phase = data['phase'][:].astype(float)
        for loc, (name, coordinates, ax) in enumerate(zip(locations, metadata['coordinates_zyx'], axes)):
            indices = tuple(int(np.argmin(abs(data[k][:] - value)))
                            for k, value in zip(('z', 'y', 'x'), coordinates))
            for j, component in enumerate(components):
                source = metadata['plotted_to_source_component'][component]
                observed = data[f'{source}_phase_mean'][(slice(None), *indices)].astype(float)
                coeff = np.array([data[f'{source}_harmonic_{suffix}'][indices]
                                  for suffix in ('offset', 'a', 'b')], dtype=float)
                design = np.column_stack((np.ones(len(phase)), np.cos(phase), np.sin(phase)))
                valid = np.isfinite(observed)
                predicted = design @ coeff
                sse = float(np.sum((observed[valid] - predicted[valid]) ** 2))
                sst = float(np.sum((observed[valid] - observed[valid].mean()) ** 2))
                r2 = 1 - sse / sst if sst > 0 else float('nan')
                # Independently refit accepted means to check stored coefficients.
                refit = np.linalg.lstsq(design[valid], observed[valid], rcond=None)[0]
                np.testing.assert_allclose(refit, coeff, atol=1e-6, rtol=1e-5)
                stored_r2 = float(data[f'{source}_harmonic_r2'][indices])
                np.testing.assert_allclose(r2, stored_r2, atol=1e-5, rtol=1e-5)
                rows.append(dict(location=name, component=component, source_component=source,
                                 r2=r2, accepted_bins=int(valid.sum()), total_bins=len(phase),
                                 min_valid_fraction=float(data.attrs['min_valid_fraction']),
                                 residual_rms_over_Uref=float(np.sqrt(sse / valid.sum()) / metadata['u_ref'])))
                if args.view == 'oscillation':
                    ax.plot(np.degrees(phase), observed / metadata['u_ref'], 'o',
                            color=colors[j], markersize=3.5,
                            label=rf'${component}$: $R^2={r2:.3f}$')
                    dense_fit = coeff[0] + coeff[1] * np.cos(phase_dense) + coeff[2] * np.sin(phase_dense)
                    ax.plot(np.degrees(phase_dense), dense_fit / metadata['u_ref'], '--',
                            color=colors[j], linewidth=1.4)
                    for phi, value, model, accepted in zip(phase, observed, predicted, valid):
                        waveform_rows.append(dict(location=name, component=component,
                            source_component=source, phase_deg=float(np.degrees(phi)),
                            mean_over_Uref=float(value / metadata['u_ref']),
                            harmonic_over_Uref=float(model / metadata['u_ref']), accepted=bool(accepted)))
                else:
                    ax.plot(j, r2, 'o', color=colors[j], markersize=8)
                    ax.annotate(f'{r2:.3f}', (j, r2), xytext=(0, -18 if r2 > .85 else 10),
                                textcoords='offset points', ha='center', color=colors[j], fontsize=10)
            ax.set_title(f'({chr(97 + loc)}) {name}')
            if args.view == 'oscillation':
                ax.set_xticks([0, 90, 180, 270, 360])
                ax.set_xlim(0, 360)
                ax.axhline(0, color='.6', linewidth=.6)
                ax.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncol=1,
                          frameon=False, fontsize=9, handletextpad=.4)
            else:
                ax.set_xticks(range(3), [r'$u$', r'$v$', r'$w$'])
                ax.set_xlim(-.5, 2.5)
                ax.set_ylim(0, 1.04)
                ax.set_yticks(np.linspace(0, 1, 6))
                ax.axhline(1, color='.5', linewidth=.8, linestyle=':')
            ax.grid(axis='y', alpha=.2)
            counts = [row['accepted_bins'] for row in rows[-3:]]
            label = f'{counts[0]}/{len(phase)} phase bins' if len(set(counts)) == 1 else f'Bins (u,v,w): {counts}'
            ax.set_xlabel('Phase [deg]' if args.view == 'oscillation' else label)
    if args.view == 'oscillation':
        axes[0].set_ylabel(r'Phase-averaged velocity $\langle u_i\rangle/U_\mathrm{ref}$')
        fig.legend(handles=[Line2D([], [], marker='o', linestyle='none', color='.25', markersize=4,
                                   label='Phase-bin mean'),
                            Line2D([], [], linestyle='--', color='.25', label='First-harmonic fit')],
                   loc='outside upper center', ncol=2, frameon=False)
    else:
        axes[0].set_ylabel(r'First-harmonic fit $R^2$')
    stem = 'harmonic_oscillations' if args.view == 'oscillation' else 'harmonic_fit_r2'
    for extension in ('png', 'pdf'):
        fig.savefig(args.output / f'{stem}.{extension}', dpi=300)
    plt.close(fig)
    if waveform_rows:
        with (args.output / 'harmonic_oscillations.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(waveform_rows[0]))
            writer.writeheader()
            writer.writerows(waveform_rows)
        (args.output / 'harmonic_oscillations_caption.txt').write_text(
            'Phase-bin velocity means (points) and offset plus first-harmonic fits '
            '(dashed curves) at three probes, normalized by Uref=4. Each panel lists '
            'the R² for its three components. The common vertical scale retains the '
            'mean velocity offsets. Missing phase-bin means are left blank; fitted '
            'curves spanning these gaps are model predictions. The source file uses '
            'a 30% valid-sample threshold, retaining 32/32, 32/32 and 23/32 bins in '
            'the core, shear layer and outside, respectively. Coordinates map '
            'u=source u, v=source w, w=source v. Points have no uncertainty bars; '
            'amplitude uncertainty is reported in the separate uncertainty figure.\n', encoding='utf-8')
    with (args.output / 'harmonic_fit_r2.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'harmonic_fit_r2_caption.txt').write_text(
        'First-harmonic goodness of fit at the core, shear-layer, and outer probes. '
        'R² = 1 − Σ(y − ŷ)²/Σ(y − mean(y))², evaluated with equal weight on finite '
        'phase-bin means accepted by the source phase-average file (30% valid-sample '
        'threshold). The model includes an offset and sine/cosine terms at 2 Hz. '
        'The dotted line marks R²=1. Counts show accepted phase bins out of 32. '
        'Plot coordinates use u=source u, v=source w, w=source v. '
        'This is in-sample fit quality of the averaged waveform, not the fraction '
        'of instantaneous turbulent variance explained, amplitude uncertainty, or '
        'evidence of fit quality in unobserved phase intervals. No R² uncertainty '
        'intervals are shown.\n', encoding='utf-8')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
