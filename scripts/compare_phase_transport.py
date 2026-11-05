"""Compare phase-resolved momentum transport using existing result files.

Reuses saved means/counts; missing phase product sums are extracted once from
interpolated_velocity.nc. --coherent-only needs only saved cycle result caches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reynolds_stress_robustness import moving_block_counts, save_rows, REGIONS, STATIONS
from scripts.plot_reynolds_shear_stresses import fingerprint, save_figure, CASES, LABELS, _case_style
from ptv_flow.forcing_response import group_sums

MOVING = tuple(c for c in CASES if c != 'Static')
MASKS = ('five_case', 'SurgeLF_PitchLF')+tuple('Static_'+c for c in MOVING)


def phase_transport(counts, sums, weights, multiplicities, products=None, *, allow_empty_draws=False):
    """Refit local phase means, form products locally, then spatially average.

    counts=(cycle,phase,voxel), sums=(3,cycle,phase,voxel); values may be
    shifted by an arbitrary fixed velocity per voxel. All components share
    the same valid-vector count. No offsets are required for coherent motion.
    The occupancy-weighted contributions sum to the saved coherent stress.
    With allow_empty_draws, an empty bin invalidates the entire affected
    region/draw, without changing its spatial mask or inventing phase values.
    """
    nc, nb, nv = counts.shape
    nr, ng = len(multiplicities), len(weights)
    if sums.shape != (3, nc, nb, nv) or weights.shape[1] != nv:
        raise ValueError('Inconsistent statistics/weights')
    if not np.allclose(weights.sum(axis=1), 1) or np.any(weights < 0):
        raise ValueError('Spatial weights must be nonnegative and normalized')
    result = {k: np.zeros((nr, ng, nb, 2)) for k in ('coherent', 'contribution')}
    result['velocity'] = np.zeros((nr, ng, nb, 3))
    result['quadrants'] = np.zeros((nr, ng, 4, 2))
    invalid = np.zeros((nr, ng), dtype=bool)
    if products is not None:
        if products.shape != (2, nc, nb, nv):
            raise ValueError('Phase products must retain cycle, phase and voxel')
        for key in ('residual', 'total', 'residual_contribution', 'total_contribution'):
            result[key] = np.zeros((nr, ng, nb, 2))
    for start in range(0, nv, 64):
        sl = slice(start, min(start+64, nv))
        size = sl.stop-sl.start
        c = (multiplicities @ counts[:, :, sl].reshape(nc, -1)).reshape(nr, nb, size)
        empty = c <= 0
        if np.any(empty) and not allow_empty_draws:
            raise ValueError('A phase bin became empty on fixed support; no adaptive mask is allowed')
        invalid |= (empty.any(axis=1).astype(int) @ (weights[:, sl] > 0).T.astype(int)) > 0
        n = np.maximum(c.sum(axis=1), 1)
        occupancy = c/n[:, None]
        # Safe arithmetic only. Affected region/draw outputs become NaN below.
        c = np.maximum(c, 1)
        coherent, phase_means = [], []
        w = weights[:, sl].T
        for j in range(3):
            s = (multiplicities @ sums[j, :, :, sl].reshape(nc, -1)).reshape(nr, nb, size)
            fluct = s/c-s.sum(axis=1)[:, None]/n[:, None]
            phase_means.append(s/c)
            coherent.append(fluct)
            result['velocity'][:, :, :, j] += (fluct.reshape(-1, size) @ w).reshape(nr, nb, ng).transpose(0, 2, 1)/4
        for j in range(2):
            product = coherent[0]*coherent[j+1]/16
            contribution = occupancy*product
            for name, value in (('coherent', product), ('contribution', contribution)):
                result[name][:, :, :, j] += (value.reshape(-1, size) @ w).reshape(nr, nb, ng).transpose(0, 2, 1)
            flags = ((coherent[0] >= 0) & (coherent[j+1] >= 0),
                     (coherent[0] < 0) & (coherent[j+1] >= 0),
                     (coherent[0] < 0) & (coherent[j+1] < 0),
                     (coherent[0] >= 0) & (coherent[j+1] < 0))
            for q, flag in enumerate(flags):
                result['quadrants'][:, :, q, j] += (contribution*flag).sum(axis=1) @ w
            if products is not None:
                p = (multiplicities @ products[j, :, :, sl].reshape(nc, -1)).reshape(nr, nb, size)
                residual = (p/c-phase_means[0]*phase_means[j+1])/16
                for name, value in (('residual', residual), ('total', residual+product),
                        ('residual_contribution', occupancy*residual),
                        ('total_contribution', occupancy*(residual+product))):
                    result[name][:, :, :, j] += (value.reshape(-1, size) @ w).reshape(nr, nb, ng).transpose(0, 2, 1)
    for values in result.values():
        values[invalid] = np.nan
    np.testing.assert_allclose(result['quadrants'].sum(axis=2), result['contribution'].sum(axis=2), atol=2e-13,
                               equal_nan=True)
    return result


def load_result(folder, case, station, masks, regions):
    name = f'{case}_{station:g}D.h5'
    cycle_path, draw_path = folder/'cycles'/name, folder/'draws'/name
    with h5py.File(cycle_path) as c, h5py.File(draw_path) as d:
        provenance = json.loads(c.attrs['provenance_json'])
        design_provenance = json.loads(d.attrs['provenance_json'])
        if provenance['source'] != design_provenance['source']:
            raise ValueError(f'Inconsistent source provenance: {name}')
        meta = provenance['metadata']
        expected_frequency = 2. if case.endswith('LF') else 5.
        if meta['frequency_hz'] != expected_frequency:
            raise ValueError(f'Unexpected forcing frequency: {name}')
        designs = design_provenance['design']
        keep = [i for i, r in enumerate(designs) if r['mask'] in masks and r['region'] in regions]
        if not keep:
            return None
        weights = d['weights'][:][keep]
        native_selection = c['selected'][:]
        selected = np.flatnonzero(np.any(weights > 0, axis=0))
        weights = weights[:, selected]
        counts = c['counts'][:, :, selected]
        sums = c['sums'][:, :, :, selected]
        expected = d['point'][:][keep]
        designs = [designs[i] for i in keep]
    # Validate the native map identity too, without needing the raw drive mounted.
    with h5py.File(folder.parent/'native'/name) as native:
        native_provenance = json.loads(native.attrs['provenance_json'])
        if native_provenance['source'] != provenance['source']:
            raise ValueError(f'Native and cycle caches describe different sources: {name}')
        if json.loads(native.attrs['metadata_json']) != meta:
            raise ValueError(f'Native and cycle estimator settings differ: {name}')
        check = np.stack([weights @ native['coherent_'+pair][:].ravel()[native_selection[selected]]/16
                          for pair in ('uv', 'uw')], axis=1)
        np.testing.assert_allclose(check, expected[:, 1], rtol=1e-8, atol=2e-12)
    return counts, sums, weights, designs, expected, meta, [fingerprint(cycle_path), fingerprint(draw_path)], selected


def phase_products(folder, output, case, station, meta, cache_folder=None):
    """Extract only the missing cross-products; validate against prior summaries."""
    name = f'{case}_{station:g}D.h5'
    cycles = folder/'cycles'/name
    source = Path(meta['source'])
    cache = (cache_folder if cache_folder is not None else output/'phase_products')/name
    provenance = dict(source=fingerprint(source), cycles=fingerprint(cycles), version=1)
    if cache.exists():
        with h5py.File(cache) as f:
            if json.loads(f.attrs['provenance_json']) != provenance:
                raise ValueError(f'Stale phase-product cache {cache}')
            return f['products'][:], fingerprint(cache)
    with h5py.File(cycles) as c:
        native_selected = c['selected'][:]
        old_counts, old_sums, old_products = c['counts'][:], c['sums'][:], c['products'][:]
    nc, nb, nv = old_counts.shape
    products = np.zeros((2, nc, nb, nv))
    check_counts = np.zeros_like(old_counts)
    check_sums = np.zeros_like(old_sums)
    with h5py.File(source) as f:
        times = f['t'][:].astype(float)
        freq = meta['frequency_hz']
        units = np.floor((times-times[0])*freq+1e-5).astype(int)
        if units.max()+1 != nc:
            raise ValueError('Source cycle count differs from saved results')
        ijk = np.unravel_index(native_selected, f['u'].shape[1:])
        slices = tuple(slice(int(a.min()), int(a.max())+1) for a in ijk)
        shape = tuple(s.stop-s.start for s in slices)
        local = np.ravel_multi_index(tuple(a-s.start for a, s in zip(ijk, slices)), shape)
        offset = None
        for start in range(0, len(times), 250):
            stop = min(start+250, len(times))
            selector = (slice(start, stop),)+slices
            data = np.stack([f[k][selector].reshape(stop-start, -1)[:, local] for k in 'uvw'])
            valid = np.all(np.isfinite(data), axis=0)
            for j, key in enumerate('uvw'):
                for attr in ('_FillValue', 'missing_value'):
                    for value in np.asarray(f[key].attrs.get(attr, [])).ravel():
                        valid &= data[j] != value
            if meta['zero_invalid']:
                valid &= np.any(data != 0, axis=0)
            if meta['exclude_filled']:
                valid &= ~f['filled_mask'][selector].reshape(stop-start, -1)[:, local].astype(bool)
            if offset is None:
                offset = np.where(valid[0][None], data[:, 0], 0.)
            shifted = np.where(valid[None], data-offset[:, None], 0.)
            phase = 2*np.pi*freq*times[start:stop]+meta['phase_offset']
            bins = np.minimum(np.floor(np.mod(phase, 2*np.pi)*nb/(2*np.pi)).astype(int), nb-1)
            for c in np.unique(units[start:stop]):
                take = units[start:stop] == c
                cnt, sm = group_sums(shifted[:, take], valid[take], bins[take], nb)
                check_counts[c] += cnt
                check_sums[:, c] += sm
                prod = np.stack([shifted[0, take]*shifted[j, take] for j in (1, 2)])
                _, grouped = group_sums(prod, valid[take], bins[take], nb)
                products[:, c] += grouped
            if stop % 1000 == 0:
                print(f'  {case} {station:g}D: phase products {stop}/{len(times)}', flush=True)
    np.testing.assert_array_equal(check_counts, old_counts)
    np.testing.assert_allclose(check_sums, old_sums, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(products.sum(axis=2), old_products, rtol=1e-10, atol=1e-10)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix('.partial.h5')
    with h5py.File(temporary, 'w') as f:
        f.attrs['provenance_json'] = json.dumps(provenance)
        f.create_dataset('products', data=products, compression='gzip', compression_opts=1)
    temporary.replace(cache)
    return products, fingerprint(cache)


def write_comparison(result, bands, designs, case, meta, expected, offset, curves, summaries):
    nb = result['coherent'].shape[2]
    phase = (np.arange(nb)+.5)*360/nb
    for g, design in enumerate(designs):
        identity = {k: v for k, v in design.items() if k != 'cases'}
        identity.update(case=case, frequency_hz=meta['frequency_hz'])
        for j, pair in enumerate(('uv', 'uw')):
            curve = result['coherent'][0, g, :, j]
            contribution = result['contribution'][0, g, :, j]
            quadrant = result['quadrants'][0, g, :, j]
            coherent = float(contribution.sum())
            np.testing.assert_allclose(coherent, expected[g, 1, j], rtol=1e-8, atol=2e-12)
            gross = float(np.abs(quadrant).sum())
            negative, positive = float(quadrant[[1, 3]].sum()), float(quadrant[[0, 2]].sum())
            summary = dict(identity, pair=pair, coherent_stress=coherent,
                negative_contribution=negative, positive_contribution=positive,
                net_to_gross_ratio=abs(coherent)/gross if gross > 0 else np.nan,
                q2_fraction_of_negative=quadrant[1]/negative if negative < 0 else np.nan,
                q4_fraction_of_negative=quadrant[3]/negative if negative < 0 else np.nan,
                phase_curve_min=float(curve.min()), phase_curve_max=float(curve.max()),
                most_negative_phase_deg=float((phase[np.argmin(curve)]+offset) % 360),
                most_positive_phase_deg=float((phase[np.argmax(curve)]+offset) % 360),
                negative_phase_bin_fraction=float(np.mean(curve < 0)),
                closure_error=coherent-float(expected[g, 1, j]))
            if 'residual' in result:
                for part, index in (('total', 0), ('residual', 2)):
                    value = float(result[part+'_contribution'][0, g, :, j].sum())
                    np.testing.assert_allclose(value, expected[g, index, j], rtol=1e-8, atol=2e-12)
                    summary[part+'_stress'] = value
                    summary[part+'_closure_error'] = value-float(expected[g, index, j])
                    summary[part+'_phase_min'] = float(result[part][0, g, :, j].min())
                    summary[part+'_phase_max'] = float(result[part][0, g, :, j].max())
            for q in range(4):
                summary[f'Q{q+1}'] = float(quadrant[q])
            for length, band in bands.items():
                valid_draws = np.isfinite(band['coherent'][:, g]).all(axis=(1, 2))
                summary[f'L{length}_valid_draws'] = int(valid_draws.sum())
                summary[f'L{length}_requested_draws'] = len(valid_draws)
                summary[f'L{length}_interval_status'] = ('available' if valid_draws.all()
                    else 'unavailable_empty_phase_in_bootstrap')
                for label, sample in [('coherent_stress', band['contribution'][:, g, :, j].sum(axis=1)),
                                      ('negative_contribution', band['quadrants'][:, g, [1, 3], j].sum(axis=1)),
                                      ('positive_contribution', band['quadrants'][:, g, [0, 2], j].sum(axis=1))]:
                    # Keep intervals undefined if any draw is undefined. Dropping
                    # failed draws would condition the resampling distribution.
                    lo, hi = np.quantile(sample, [.025, .975])
                    summary[f'{label}_L{length}_low95'] = float(lo)
                    summary[f'{label}_L{length}_high95'] = float(hi)
            summaries.append(summary)
            for b in range(nb):
                row = dict(identity, pair=pair, phase_bin=b, saved_phase_deg=float(phase[b]),
                    plotted_phase_deg=float((phase[b]+offset) % 360), coherent_transport=float(curve[b]),
                    weighted_cycle_contribution=float(contribution[b]),
                    coherent_u_over_Uinf=float(result['velocity'][0, g, b, 0]),
                    coherent_transverse_over_Uinf=float(result['velocity'][0, g, b, j+1]))
                if 'residual' in result:
                    for part in ('total', 'residual'):
                        row[part+'_transport'] = float(result[part][0, g, b, j])
                        row[part+'_weighted_contribution'] = float(result[part+'_contribution'][0, g, b, j])
                for length, band in bands.items():
                    lo, hi = np.quantile(band['coherent'][:, g, b, j], [.025, .975])
                    row[f'L{length}_low95'], row[f'L{length}_high95'] = float(lo), float(hi)
                    if 'residual' in result:
                        for part in ('total', 'residual'):
                            lo, hi = np.quantile(band[part][:, g, b, j], [.025, .975])
                            row[f'{part}_L{length}_low95'], row[f'{part}_L{length}_high95'] = float(lo), float(hi)
                curves.append(row)


def circular_curve(sub, key):
    sub = sub.sort_values('plotted_phase_deg')
    x, y = sub.plotted_phase_deg.to_numpy(), sub[key].to_numpy()
    return np.r_[x[-1]-360, x, x[0]+360], np.r_[y[-1], y, y[0]]


def figures(curves, summaries, output, args):
    data, stats = pd.DataFrame(curves), pd.DataFrame(summaries)
    for mask in args.masks:
        for pair in args.pairs:
            df = data[(data['mask'] == mask) & (data.pair == pair)]
            if df.empty:
                continue
            # Upper/core overview plus any explicitly requested alternative regions.
            fig, axes = plt.subplots(len(args.regions), len(args.stations),
                figsize=(4.1*len(args.stations), 2.8*len(args.regions)+1),
                squeeze=False, layout='constrained')
            for i, region in enumerate(args.regions):
                for j, station in enumerate(args.stations):
                    ax = axes[i, j]
                    sub = df[(df.region == region) & (df.station_D == station)]
                    visible = False
                    for case in args.cases:
                        selected = sub[(sub.case == case) & (sub.coverage_fraction >= args.min_coverage)]
                        if selected.empty:
                            continue
                        visible = True
                        color = _case_style(CASES.index(case))['color']
                        x, y = circular_curve(selected, 'coherent_transport')
                        coverage = selected.coverage_fraction.iloc[0]
                        ax.plot(x, y*1000, color=color, linestyle='--' if coverage < .5 else '-')
                        if args.replicates:
                            length = args.block_cycles[0]
                            low = circular_curve(selected, f'L{length}_low95')[1]
                            high = circular_curve(selected, f'L{length}_high95')[1]
                            ax.fill_between(x, low*1000, high*1000, color=color, alpha=.12, linewidth=0)
                    if not visible:
                        ax.text(.5, .5, 'Insufficient shared coverage', transform=ax.transAxes, ha='center', fontsize=9)
                    coverage = sub.coverage_fraction.iloc[0] if len(sub) else 0
                    ax.set_title(f'{region.replace("_", " ")} · {station:g}D · {coverage:.0%} coverage', fontsize=10)
                    ax.axhline(0, color='.6', linewidth=.7)
                    ax.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], xlabel='Phase (degrees)',
                           ylabel=r'$\langle\tilde u\tilde '+pair[1]+r'\rangle_{space}/U_\infty^2$ [10⁻³]')
                    ax.grid(alpha=.15)
            handles = [plt.Line2D([], [], color=_case_style(CASES.index(c))['color'], label=LABELS[c]) for c in args.cases]
            fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False)
            interval = f'Pointwise 95% bands, {args.block_cycles[0]}-cycle blocks.' if args.replicates else 'Point estimates.'
            fig.suptitle(f'Coherent {pair} transport · {mask}\n{args.phase_reference_label}. {interval} Dashed: coverage below 50%.', fontsize=12)
            save_figure(fig, output, f'phase_{pair}_{mask}')
            # Signed quadrant contributions are phase-origin invariant.
            fig, axes = plt.subplots(len(args.regions), len(args.stations),
                figsize=(4.1*len(args.stations), 2.7*len(args.regions)+1), squeeze=False, layout='constrained')
            colors = ['#ca9d25', '#2782ad', '#e47442', '#494da3']
            for i, region in enumerate(args.regions):
                for j, station in enumerate(args.stations):
                    ax = axes[i, j]
                    panel = stats[(stats['mask'] == mask) & (stats.pair == pair) & (stats.region == region)
                                  & (stats.station_D == station)]
                    coverage = panel.coverage_fraction.iloc[0] if len(panel) else 0
                    if coverage < args.min_coverage:
                        ax.text(.5, .5, 'Insufficient shared coverage', transform=ax.transAxes, ha='center', fontsize=9)
                    for k, case in enumerate(args.cases):
                        sub = stats[(stats['mask'] == mask) & (stats.pair == pair) & (stats.region == region)
                                    & (stats.station_D == station) & (stats.case == case) & (stats.coverage_fraction >= args.min_coverage)]
                        if sub.empty:
                            continue
                        r = sub.iloc[0]
                        pos, neg = 0., 0.
                        for q, color in enumerate(colors):
                            value = r[f'Q{q+1}']*1000
                            ax.bar(k, value, bottom=pos if value >= 0 else neg, color=color, width=.65)
                            if value >= 0:
                                pos += value
                            else:
                                neg += value
                        ax.plot(k, r.coherent_stress*1000, 'k_', markersize=12, markeredgewidth=2)
                    ax.axhline(0, color='.6', linewidth=.7)
                    ax.set_xticks(range(len(args.cases)), args.cases, rotation=25, fontsize=8)
                    ax.set_title(f'{region.replace("_", " ")} · {station:g}D · {coverage:.0%} coverage', fontsize=10)
                    ax.set_ylabel('Cycle contribution / U∞² [10⁻³]')
            handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=t) for c, t in zip(colors,
                ('Q1 (+,+)', 'Q2 (−,+)', 'Q3 (−,−)', 'Q4 (+,−)'))]
            handles += [plt.Line2D([], [], color='k', marker='_', linestyle='none', label='Net coherent stress')]
            fig.legend(handles=handles, loc='outside lower center', ncol=5, frameon=False)
            fig.suptitle(f'Coherent {pair} transport by local velocity signs · {mask}\nCount-weighted cycle contributions; coherent quadrants, not instantaneous turbulent event statistics.', fontsize=12)
            save_figure(fig, output, f'quadrants_{pair}_{mask}')


def decomposition_figures(curves, output, args):
    data = pd.DataFrame(curves)
    for mask in args.masks:
        for pair in args.pairs:
            for region in args.regions:
                df = data[(data['mask'] == mask) & (data.pair == pair) & (data.region == region)]
                cases = [c for c in args.cases if c in set(df.case)]
                if not cases:
                    continue
                fig, axes = plt.subplots(len(cases), len(args.stations),
                    figsize=(4.1*len(args.stations), 2.6*len(cases)+1), squeeze=False, sharey='col', layout='constrained')
                for i, case in enumerate(cases):
                    for j, station in enumerate(args.stations):
                        ax = axes[i, j]
                        sub = df[(df.case == case) & (df.station_D == station)]
                        coverage = sub.coverage_fraction.iloc[0] if len(sub) else 0
                        if coverage >= args.min_coverage:
                            for part, color in [('total', '#222222'), ('coherent', '#2376ae'), ('residual', '#d2702e')]:
                                x, y = circular_curve(sub, part+'_transport')
                                ax.plot(x, y*1000, color=color, linestyle='--' if coverage < .5 else '-')
                                if args.replicates:
                                    prefix = '' if part == 'coherent' else part+'_'
                                    length = args.block_cycles[0]
                                    low = circular_curve(sub, prefix+f'L{length}_low95')[1]
                                    high = circular_curve(sub, prefix+f'L{length}_high95')[1]
                                    ax.fill_between(x, low*1000, high*1000, color=color, alpha=.10, linewidth=0)
                        else:
                            ax.text(.5, .5, 'Insufficient shared coverage', transform=ax.transAxes, ha='center', fontsize=9)
                        ax.axhline(0, color='.7', linewidth=.7)
                        ax.set_title(f'{case} · {station:g}D · {coverage:.0%} coverage', fontsize=10)
                        ax.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], xlabel='Phase (degrees)',
                               ylabel=f'{pair} transport / U∞² [10⁻³]')
                        ax.grid(alpha=.15)
                handles = [plt.Line2D([], [], color=color, label=part) for part, color in
                           [('Total fluctuation transport', '#222222'), ('Coherent', '#2376ae'), ('Residual', '#d2702e')]]
                fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)
                interval = f'Pointwise 95% bands: {args.block_cycles[0]}-cycle blocks.' if args.replicates else 'Point estimates.'
                fig.suptitle(f'Phase-conditioned {pair} transport · {region.replace("_", " ")} · {mask} · {interval}\n'
                    f'{args.phase_reference_label}. Total = coherent + residual.', fontsize=12)
                save_figure(fig, output, f'decomposition_{pair}_{region}_{mask}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input-folder', type=Path, default=Path('outputs/figures/reynolds_shear_stresses/robustness'))
    parser.add_argument('--output-folder', type=Path, default=Path('outputs/figures/phase_transport'))
    parser.add_argument('--products-folder', type=Path, default=Path('outputs/figures/phase_transport/phase_products'),
                        help='Shared phase-product cache; reuse it across comparison output folders')
    parser.add_argument('--plot-only', action='store_true', help='Regenerate figures using saved CSVs and manifest in output folder')
    parser.add_argument('--cases', nargs='+', choices=MOVING, default=list(MOVING))
    parser.add_argument('--stations', nargs='+', type=float, choices=STATIONS, default=list(STATIONS))
    parser.add_argument('--regions', nargs='+', choices=tuple(REGIONS), default=['upper_band', 'core'])
    parser.add_argument('--masks', nargs='+', choices=MASKS, default=['five_case', 'SurgeLF_PitchLF'])
    parser.add_argument('--pairs', nargs='+', choices=('uv', 'uw'), default=['uv', 'uw'])
    parser.add_argument('--replicates', type=int, default=1000, help='0 skips interval estimation')
    parser.add_argument('--coherent-only', action='store_true', help='Do not extract phase products from interpolated result files')
    parser.add_argument('--block-cycles', nargs='+', type=int, default=[2])
    parser.add_argument('--seed', type=int, default=20260928)
    parser.add_argument('--min-coverage', type=float, default=.1, help='Plotting threshold only; all supported estimates are exported')
    parser.add_argument('--phase-offsets-json', type=Path, help='Display offsets in degrees: case_stationD keys, falling back to case keys')
    parser.add_argument('--phase-reference-label', default='Saved recording phase; inter-case timing is not synchronized')
    args = parser.parse_args()
    if args.plot_only:
        output = args.output_folder
        settings = json.loads((output/'manifest.json').read_text())['settings']
        saved = argparse.Namespace(**settings)
        curves = pd.read_csv(output/'phase_transport.csv').to_dict('records')
        summaries = pd.read_csv(output/'cycle_summary.csv').to_dict('records')
        figures(curves, summaries, output, saved)
        if not saved.coherent_only:
            decomposition_figures(curves, output, saved)
        print(f'Regenerated figures from {output}', flush=True)
        return
    if args.replicates < 0 or any(n < 1 for n in args.block_cycles) or not 0 <= args.min_coverage <= 1:
        parser.error('Invalid replicate count, block length or coverage')
    args.output_folder.mkdir(parents=True, exist_ok=True)
    offsets = json.loads(args.phase_offsets_json.read_text()) if args.phase_offsets_json else {}
    curves, summaries, sources = [], [], []
    with threadpool_limits(limits=2):
        for station in args.stations:
            for case in args.cases:
                loaded = load_result(args.input_folder, case, station, args.masks, args.regions)
                if loaded is None:
                    continue
                counts, sums, weights, designs, expected, meta, provenance, selected = loaded
                sources.extend(provenance)
                products = None
                if not args.coherent_only:
                    products, product_provenance = phase_products(args.input_folder, args.output_folder, case, station, meta,
                                                                 args.products_folder)
                    products = products[:, :, :, selected]
                    sources.append(product_provenance)
                point = phase_transport(counts, sums, weights, np.ones((1, len(counts))), products)
                bands = {}
                print(f'{case} {station:g}D: {len(designs)} fixed-support regions/masks', flush=True)
                if args.replicates:
                    for length in args.block_cycles:
                        multiplicities = moving_block_counts(len(counts), length, args.replicates,
                            np.random.SeedSequence([args.seed, int(station*100), CASES.index(case), length]))
                        bands[length] = phase_transport(counts, sums, weights, multiplicities, products,
                                                        allow_empty_draws=True)
                        valid = np.isfinite(bands[length]['coherent']).all(axis=(2, 3))
                        if not valid.all():
                            print(f'  {length}-cycle intervals unavailable for '
                                  f'{int((~valid.all(axis=0)).sum())}/{len(designs)} regions/masks: '
                                  'empty phase bins in bootstrap draws; full-record estimates retained', flush=True)
                        print(f'  {length}-cycle phase intervals complete', flush=True)
                offset = float(offsets.get(f'{case}_{station:g}D', offsets.get(case, 0)))
                write_comparison(point, bands, designs, case, meta, expected, offset, curves, summaries)
                del counts, sums, bands, products
    if not curves:
        raise ValueError('No supported comparisons for the requested cases/masks/regions')
    curves = [r for r in curves if r['pair'] in args.pairs]
    summaries = [r for r in summaries if r['pair'] in args.pairs]
    save_rows(args.output_folder/'phase_transport.csv', curves)
    save_rows(args.output_folder/'cycle_summary.csv', summaries)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = dict(settings=settings, sources=sources, phase_offsets_degrees=offsets,
        velocity_scale_m_s=4., phase_bins=32,
        maximum_closure_error=max(abs(r['closure_error']) for r in summaries),
        phase_residual_stress_available=not args.coherent_only, reads_instantaneous_velocity=not args.coherent_only,
        limitations=['Residual phase stress requires phase product sums, extracted once from existing interpolated result files',
            'A bootstrap draw with any empty phase bin invalidates its entire affected region; fixed spatial masks are retained',
            'Intervals are unavailable if any requested draw is invalid; failed draws are not dropped or replaced',
            'Phase labels are recording-relative unless calibrated offsets are supplied',
            'Spatial average of local products, not product of spatially averaged velocities',
            'Pointwise bootstrap intervals; in-sample phase-fit bias is not corrected',
            'Temporal intervals do not represent spatial missingness or experiment repeatability'])
    (args.output_folder/'manifest.json').write_text(json.dumps(manifest, indent=2))
    figures(curves, summaries, args.output_folder, args)
    if not args.coherent_only:
        decomposition_figures(curves, args.output_folder, args)
    print(f'Wrote {len(curves)} phase rows and {len(summaries)} summaries to {args.output_folder}', flush=True)


if __name__ == '__main__':
    main()
