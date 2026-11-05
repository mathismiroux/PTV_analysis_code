"""Observed-area momentum integrals using existing five-case spatial masks.

No reconstructed outer wake, density assumption or coverage correction.
Integrands are averaged over the existing predefined 0.1D axial slabs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reynolds_stress_robustness import load_station, REGIONS, save_rows
from scripts.compare_transport_mean_shear import mean_fields
from scripts.common_mask_slab_velocity import align_axis
from scripts.plot_reynolds_shear_stresses import CASES, cell_edges, clipped_widths, fingerprint, save_figure, _case_style


def integrands(u):
    return dict(momentum_deficit=u*(1-u), velocity_deficit=1-u, mean_momentum_flux=u*u,
                mean_velocity=u, slow_flow_fraction=(u < .5).astype(float))


def collapse_slab(u, support, widths):
    take = widths > 0
    if not np.any(take) or not np.isclose(widths.sum(), .1):
        raise ValueError('Expected a complete geometric 0.1D slab')
    # A fixed transverse footprint must exist throughout the whole slab.
    footprint = np.all(support[:, :, take], axis=2)
    if np.any(footprint & ~np.all(np.isfinite(u[:, :, take]), axis=2)):
        raise ValueError('Saved supported footprint contains invalid means')
    fields = {k: np.sum(np.where(np.isfinite(v[:, :, take]), v[:, :, take], 0)*widths[take], axis=2)/.1
              for k, v in integrands(u).items()}
    return fields, footprint


def station_data(folder, station, centre):
    aligned = folder/f'aligned_{station:g}D.h5'
    with h5py.File(aligned) as f:
        coords = [f[a+'_D'][:] for a in 'zyx']
        support = f['common_support'][:].astype(bool)
    loaded = load_station(folder, station)
    means, valid, sources, checks = mean_fields(loaded, coords)
    widths = clipped_widths(cell_edges(coords[2]), (centre-.05, centre+.05))
    fields, footprint = {}, None
    for case in CASES:
        if np.any(support & ~valid[case]):
            raise ValueError('Saved comparison mask is not supported by existing mean fields')
        fields[case], mask = collapse_slab(means[case], support, widths)
        if footprint is None:
            footprint = mask
        else:
            np.testing.assert_array_equal(footprint, mask)
    return dict(coords=coords[:2], fields=fields, footprint=footprint, centre=centre,
                sources=[fingerprint(aligned)]+sources, checks=checks)


def common_footprint(stations):
    """Intersect saved footprints, conservatively aligning onto the first grid."""
    reference = next(iter(stations.values()))['coords']
    target = [c[(c >= max(s['coords'][a][0] for s in stations.values())) &
                (c <= min(s['coords'][a][-1] for s in stations.values()))] for a, c in enumerate(reference)]
    aligned, masks = {}, []
    for label, record in stations.items():
        aligned[label] = {}
        for case, fields in record['fields'].items():
            aligned[label][case] = {}
            for key, values in fields.items():
                valid = record['footprint'].copy()
                for axis, (src, dst) in enumerate(zip(record['coords'], target)):
                    values, valid = align_axis(values, valid, src, dst, axis)
                aligned[label][case][key] = values
                masks.append(valid)
    return target, aligned, np.logical_and.reduce(masks)


def integrate_fields(fields, footprint, coords, bounds):
    area = (clipped_widths(cell_edges(coords[0]), bounds['z'])[:, None]*
            clipped_widths(cell_edges(coords[1]), bounds['y'])[None, :])
    weight = area*footprint
    observed = float(weight.sum())
    requested = (bounds['y'][1]-bounds['y'][0])*(bounds['z'][1]-bounds['z'][0])
    result = dict(area_D2=observed, requested_area_D2=requested,
                  coverage_fraction=observed/requested, supported_cells=int(np.count_nonzero(weight)))
    for key, values in fields.items():
        if np.any(~np.isfinite(values[weight > 0])):
            raise ValueError('Cannot silently omit a value on the fixed footprint')
        integral = float(np.sum(values[weight > 0]*weight[weight > 0])) if observed else np.nan
        result[key+'_integral'] = integral
        result[key+'_area_mean'] = integral/observed if observed else np.nan
    return result


def figures(table, footprints, output, args):
    df = pd.DataFrame(table)
    for scope in df.scope.unique():
        sub = df[df.scope == scope]
        fig, axes = plt.subplots(len(args.regions), 3, figsize=(13, 3*len(args.regions)+1), squeeze=False, layout='constrained')
        for i, region in enumerate(args.regions):
            for j, (key, label) in enumerate([
                    ('momentum_deficit_integral', '∫ u*(1−u*) dA*'),
                    ('velocity_deficit_integral', '∫ (1−u*) dA*'),
                    ('mean_momentum_flux_integral', '∫ u*² dA*')]):
                ax = axes[i, j]
                for ci, case in enumerate(CASES):
                    data = sub[(sub.region == region) & (sub.case == case)].sort_values('station_D')
                    visible = data.coverage_fraction >= args.min_coverage
                    style = _case_style(ci).copy()
                    style.update(linestyle='none' if scope == 'within_station' else '-', markersize=4)
                    ax.plot(data.station_D, data[key].where(visible), **style)
                    partial = visible & (data.coverage_fraction < .5)
                    if partial.any():
                        hollow = dict(style, linestyle='none', markerfacecolor='white')
                        ax.plot(data.loc[partial, 'station_D'], data.loc[partial, key], **hollow)
                coverage = sub[sub.region == region].coverage_fraction
                coverage_label = f'{coverage.iloc[0]:.0%}' if coverage.nunique() == 1 else f'{coverage.min():.0%}–{coverage.max():.0%}'
                ax.set_title(region.replace('_', ' ')+f' · coverage {coverage_label}')
                if not (coverage >= args.min_coverage).any():
                    ax.text(.5, .5, 'No footprint above display threshold', transform=ax.transAxes, ha='center', fontsize=9)
                ax.set_xlabel('Nominal station x/D')
                ax.set_ylabel(label)
                ax.grid(alpha=.2)
                ax.set_xticks(sorted(sub.station_D.unique()))
        fig.legend(handles=[plt.Line2D([], [], label=c, **_case_style(i)) for i, c in enumerate(CASES)],
                   loc='outside lower center', ncol=5, frameon=False)
        note = 'Areas differ between stations: compare cases within each station only.' if scope == 'within_station' else 'Identical observed footprint at every included station; lines connect separate acquisitions.'
        fig.suptitle(f'{scope.replace("_", " ")} · observed-area integrals\n{note}\nu*=U/U∞, dA*=dA/D². No extrapolation or correction for missing area.', fontsize=12)
        save_figure(fig, output, 'integrals_'+scope)
    fig, axes = plt.subplots(1, len(footprints), figsize=(3.2*len(footprints), 4.8), squeeze=False, layout='constrained')
    for ax, (label, (coords, mask)) in zip(axes[0], footprints.items()):
        ax.pcolormesh(coords[0], coords[1], np.where(mask, 1., np.nan).T, shading='nearest', cmap='Blues', vmin=0, vmax=1)
        for region in args.regions:
            b = REGIONS[region]
            ax.add_patch(plt.Rectangle((b['z'][0], b['y'][0]), b['z'][1]-b['z'][0], b['y'][1]-b['y'][0], fill=False, edgecolor='.4', linewidth=.8))
        ax.set(xlabel='z/D', ylabel='y/D', title=label.replace('_', '\n'), xlim=(-.25, .25), ylim=(-.05, .7))
        ax.set_aspect('equal')
    fig.suptitle('Footprints inherited from saved five-case masks\nBlue: supported throughout the selected 0.1D slab; blank is not zero deficit.', fontsize=12)
    save_figure(fig, output, 'footprints')


def export_changes(rows, output):
    frame = pd.DataFrame(rows)
    frame[['scope', 'station_D', 'region', 'area_D2', 'requested_area_D2', 'coverage_fraction']].drop_duplicates().to_csv(output/'coverage.csv', index=False)
    changes = []
    for (scope, case, region), group in frame[frame.scope != 'within_station'].groupby(['scope', 'case', 'region']):
        group = group.sort_values('station_D')
        np.testing.assert_allclose(group.area_D2, group.area_D2.iloc[0], atol=1e-14)
        for (_, a), (_, b) in zip(group.iloc[:-1].iterrows(), group.iloc[1:].iterrows()):
            row = dict(scope=scope, case=case, region=region, from_station_D=a.station_D, to_station_D=b.station_D,
                       area_D2=a.area_D2, coverage_fraction=a.coverage_fraction)
            for key in ('momentum_deficit_integral', 'velocity_deficit_integral', 'mean_momentum_flux_integral', 'mean_velocity_area_mean'):
                row['change_'+key] = b[key]-a[key]
            changes.append(row)
    if changes:
        save_rows(output/'downstream_changes.csv', changes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-folder', type=Path, default=Path('outputs/figures/reynolds_shear_stresses'))
    p.add_argument('--output-folder', type=Path, default=Path('outputs/figures/observed_momentum_integrals'))
    p.add_argument('--stations', nargs='+', type=float, default=[1., 2.25, 3.5, 4.75])
    p.add_argument('--regions', nargs='+', choices=tuple(REGIONS), default=['core', 'core_narrow', 'upper_lower', 'upper_band'])
    p.add_argument('--comparison-groups', nargs='+', default=['all', '2.25,3.5'], help='all or comma-separated station labels')
    p.add_argument('--min-coverage', type=float, default=.1, help='Display only; CSV retains all estimates')
    p.add_argument('--plot-only', action='store_true')
    args = p.parse_args()
    out = args.output_folder
    if args.plot_only:
        settings = json.loads((out/'manifest.json').read_text())['settings']
        saved = argparse.Namespace(**settings)
        footprints = {}
        with h5py.File(out/'footprints.h5') as f:
            for key in f:
                footprints[key] = ([f[key][a+'_D'][:] for a in 'zy'], f[key]['support'][:])
        rows = pd.read_csv(out/'integrals.csv').to_dict('records')
        export_changes(rows, out)
        figures(rows, footprints, out, saved)
        return
    if not 0 <= args.min_coverage <= 1:
        p.error('Invalid coverage threshold')
    manifest_path = args.input_folder/'robustness/manifest.json'
    original = json.loads(manifest_path.read_text())
    centres = dict(zip(original['stations_D'], original['bootstrap_slab_centres_D']))
    if any(s not in centres for s in args.stations):
        p.error('Station lacks a saved predefined slab')
    out.mkdir(parents=True, exist_ok=True)
    records, footprints, rows = {}, {}, []
    for station in args.stations:
        r = station_data(args.input_folder, station, centres[station])
        records[station] = r
        footprints[f'within_{station:g}D'] = (r['coords'], r['footprint'])
        for case in CASES:
            for region in args.regions:
                rows.append(dict(scope='within_station', station_D=station, slab_centre_D=r['centre'], case=case, region=region,
                    **integrate_fields(r['fields'][case], r['footprint'], r['coords'], REGIONS[region])))
        print(f'{station:g}D: reused saved comparison mask and validated mean fields', flush=True)
    for selection in args.comparison_groups:
        group = args.stations if selection == 'all' else [float(s) for s in selection.split(',')]
        if any(s not in records for s in group):
            print(f'Skipping unavailable comparison group {selection}', flush=True)
            continue
        coords, aligned, mask = common_footprint({s: records[s] for s in group})
        label = 'fixed_'+'_'.join(f'{s:g}D' for s in group)
        footprints[label] = (coords, mask)
        for station in group:
            for case in CASES:
                for region in args.regions:
                    rows.append(dict(scope=label, station_D=station, slab_centre_D=centres[station], case=case, region=region,
                        **integrate_fields(aligned[station][case], mask, coords, REGIONS[region])))
    save_rows(out/'integrals.csv', rows)
    export_changes(rows, out)
    with h5py.File(out/'footprints.h5', 'w') as f:
        for name, (coords, mask) in footprints.items():
            g = f.create_group(name)
            g['support'] = mask
            for a, c in zip('zy', coords):
                g[a+'_D'] = c
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = dict(settings=settings, original_slab_manifest=fingerprint(manifest_path),
        sources=[s for r in records.values() for s in r['sources']],
        mean_checks={str(s): r['checks'] for s, r in records.items()},
        normalization='M/(rho Uinf^2 D^2), velocity deficit/(Uinf D^2), mean momentum flux/(rho Uinf^2 D^2)',
        method='Existing five-case masks; intersection over axial slab; conservative transverse alignment and intersection across stations',
        caveats=['Partial measured footprint, not full-wake momentum deficit or thrust',
                 'Mean-flow integral; Reynolds normal stress and pressure terms are not included',
                 'U*(1-U) is nonmonotonic in U; not a standalone recovery index',
                 'No reconstruction, coverage correction, density assumption or new temporal uncertainty intervals'])
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    figures(rows, footprints, out, args)
    print(f'Completed {len(rows)} integrals: {out}', flush=True)


if __name__ == '__main__':
    main()
