"""Transverse Reynolds-stress divergence on existing, fixed common support.

No velocity records, stress refits, gap filling, or volume stitching. Reuses
the central derivative, mean validation, and masks of the transport workflow.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_reynolds_shear_stresses import CASES, align_station, cell_edges, clipped_widths, fingerprint, save_figure, _case_style
from scripts.reynolds_stress_robustness import load_station, REGIONS, STATIONS, save_rows
from scripts.compare_transport_mean_shear import centred_gradient, mean_fields, spatial_mean, x_average, GROUPS, PARTS


def gradient_fields(maps, mean, coords, support, step):
    """M = D/Uinf^2 times acceleration; G = M/(U/Uinf).

    Stress inputs are dimensional; mean and coordinates are nondimensional.
    Undefined Static phase partitions remain NaN and do not restrict support.
    """
    fields, masks = {}, [support & np.isfinite(mean) & (mean > 0)]
    for part in PARTS:
        uv, uw = maps[part+'_uv']/16., maps[part+'_uw']/16.
        if part != 'total' and not np.isfinite(uv[support]).any():
            for key in ('My', 'Mz', 'M', 'Gy', 'Gz', 'G'):
                fields[part+'_'+key] = np.full(mean.shape, np.nan)
            continue
        dy, sy = centred_gradient(uv, coords[1], 1, step, support)
        dz, sz = centred_gradient(uw, coords[0], 0, step, support)
        masks.extend((sy, sz))
        for key, value in (('My', -dy), ('Mz', -dz), ('M', -dy-dz)):
            fields[part+'_'+key] = value
            fields[part+'_'+key.replace('M', 'G')] = np.divide(
                value, mean, out=np.full(mean.shape, np.nan), where=np.isfinite(mean) & (mean > 0))
    return fields, np.logical_and.reduce(masks)


def analyse(station, args):
    loaded = load_station(args.input_folder, station, args.load_cases)
    coords, aligned, _, bins = align_station(loaded, args.reference_case)
    means, supports, mean_sources, checks = mean_fields(loaded, coords)
    edges = [cell_edges(c) for c in coords]
    chosen = min(bins, key=lambda b: (round(abs((b+.5)*.1-station), 10), b))
    wx = clipped_widths(edges[2], (chosen*.1, (chosen+1)*.1))
    rows, profiles, audit = [], [], []
    path = args.output_folder/f'gradients_{station:g}D.h5'
    with h5py.File(path.with_suffix('.partial.h5'), 'w') as export:
        export.attrs['station_D'], export.attrs['x_D'] = station, (chosen+.5)*.1
        export['selected_slab_widths'] = wx
        for a, values in zip('zyx', coords):
            export[a+'_D'] = values
        for mask_name in args.masks:
            cases = GROUPS[mask_name]
            base = np.logical_and.reduce([supports[c] for c in cases])
            computed, derivative_support = {}, []
            for step in args.stencils:
                for case in cases:
                    fields, valid = gradient_fields(aligned[case], means[case], coords, base, step)
                    computed[step, case] = fields
                    derivative_support.append(valid)
            fixed = base & np.logical_and.reduce(derivative_support)
            group = export.create_group(mask_name)
            group['stress_support'], group['gradient_support'] = base, fixed
            audit.append(dict(station_D=station, mask=mask_name, stress_voxels=int(base.sum()),
                              gradient_voxels=int(fixed.sum())))
            for (step, case), fields in computed.items():
                if case != 'Static':
                    for key in ('My', 'Mz', 'M', 'Gy', 'Gz', 'G'):
                        np.testing.assert_allclose(fields['total_'+key][fixed],
                            (fields['coherent_'+key]+fields['residual_'+key])[fixed], rtol=1e-8, atol=1e-10)
                saved = group.create_group(f'step{step}/{case}')
                saved.create_dataset('U', data=np.where(fixed, means[case], np.nan), compression='gzip')
                for key, values in fields.items():
                    saved.create_dataset(key, data=np.where(fixed, values, np.nan), compression='gzip')
                for region in args.regions:
                    bounds = REGIONS[region]
                    area = clipped_widths(edges[0], bounds['z'])[:, None]*clipped_widths(edges[1], bounds['y'])[None]
                    requested = (bounds['z'][1]-bounds['z'][0])*(bounds['y'][1]-bounds['y'][0])*.1
                    for b in bins:
                        weights = area[:, :, None]*clipped_widths(edges[2], (b*.1, (b+1)*.1))[None, None]
                        row = dict(station_D=station, x_D=(b+.5)*.1, region=region, mask=mask_name,
                                   case=case, stencil_step=step,
                                   coverage_fraction=float(np.sum(weights*fixed)/requested),
                                   stress_coverage_fraction=float(np.sum(weights*base)/requested))
                        row.update({k: spatial_mean(v, weights, fixed) for k, v in fields.items()})
                        row['U'] = spatial_mean(means[case], weights, fixed)
                        rows.append(row)
                profile_weights = clipped_widths(edges[0], (-.1, .1))[:, None]*wx[None]
                for iy, y in enumerate(coords[1]):
                    row = dict(station_D=station, x_D=(chosen+.5)*.1, y_D=float(y), mask=mask_name,
                               case=case, stencil_step=step,
                               coverage_fraction=float(np.sum(profile_weights*fixed[:, iy, :])/.02))
                    row.update({k: spatial_mean(v[:, iy, :], profile_weights, fixed[:, iy, :]) for k, v in fields.items()})
                    profiles.append(row)
    path.with_suffix('.partial.h5').replace(path)
    sources = [fingerprint(args.input_folder/'native'/f'{c}_{station:g}D.h5') for c in loaded]+mean_sources
    return rows, profiles, audit, sources, checks


def render_profiles(frame, args):
    for mask_name in args.masks:
        for station in args.stations:
            sub = frame[(frame['mask']==mask_name)&(frame.station_D==station)]
            fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharey=True, layout='constrained')
            for i, part in enumerate(PARTS):
                for j, key in enumerate(('Gy', 'Gz', 'G')):
                    ax = axes[i, j]
                    for case in GROUPS[mask_name]:
                        if case == 'Static' and part != 'total':
                            continue
                        for k, step in enumerate(args.stencils):
                            data = sub[(sub.case==case)&(sub.stencil_step==step)].sort_values('y_D')
                            good = data.coverage_fraction >= args.min_coverage
                            ax.plot(data[part+'_'+key].where(good), data.y_D,
                                    color=_case_style(CASES.index(case))['color'], ls='-' if k==0 else '--',
                                    label=case if k==0 else None, lw=1.2)
                    ax.axvline(0, color='.6', lw=.7)
                    ax.set(ylim=(-.02, .65), xlabel=f'{part} {key}', ylabel='y/D')
                    ax.grid(alpha=.15)
            axes[0, 0].legend(fontsize=8)
            fig.suptitle(f'Transverse stress-gradient terms · x/D={sub.x_D.iloc[0]:g} · {mask_name}\n'
                         'G = −[D/(U∞ U)] ∂R/∂(transverse coordinate). Solid/dashed: stencil widths; no confidence bands.')
            save_figure(fig, args.output_folder, f'profiles_{mask_name}_{station:g}D')


def render_maps(args):
    for station in args.map_stations:
        for mask_name in args.masks:
            with h5py.File(args.output_folder/f'gradients_{station:g}D.h5') as f:
                group = f[mask_name]
                mask, wx = group['gradient_support'][:], f['selected_slab_widths'][:]
                z, y, x = f['z_D'][:], f['y_D'][:], f.attrs['x_D']
                cases = GROUPS[mask_name]
                maps = {(c, p): x_average(group[f'step{args.stencils[0]}/{c}/{p}_G'][:], wx, mask)
                        for c in cases for p in PARTS}
            values = np.concatenate([a[np.isfinite(a)] for a in maps.values()])
            limit = max(float(np.quantile(np.abs(values), .98)), 1e-12) if len(values) else 1.
            fig, axes = plt.subplots(len(cases), 3, figsize=(11, 2.6*len(cases)), squeeze=False, layout='constrained')
            im = None
            for i, c in enumerate(cases):
                for j, p in enumerate(PARTS):
                    ax, a = axes[i, j], maps[c, p]
                    if np.isfinite(a).any():
                        im = ax.pcolormesh(z, y, a.T, cmap='RdBu_r', shading='nearest', vmin=-limit, vmax=limit)
                    else:
                        ax.text(.5, .5, 'Undefined phase partition' if c=='Static' else 'Unsupported', transform=ax.transAxes, ha='center', fontsize=8)
                    ax.set(xlabel='z/D', ylabel=f'{c}\ny/D', ylim=(-.02, .65), title=p if i==0 else '')
            if im is not None:
                fig.colorbar(im, ax=axes, label='G = Gy + Gz', shrink=.7, extend='both')
            fig.suptitle(f'Transverse stress-gradient contribution · x/D={x:g} · {mask_name}\n'
                         'Blank: unsupported. Positive: positive mean-momentum equation contribution. Scale clips at pooled 98th percentile.')
            save_figure(fig, args.output_folder, f'maps_{mask_name}_{station:g}D')


def contrasts(frame):
    rows = []
    keys = ['station_D', 'x_D', 'region', 'mask', 'stencil_step']
    for identity, group in frame.groupby(keys):
        for a, b in [('PitchLF', 'SurgeLF')]+[(c, 'Static') for c in CASES if c!='Static']:
            if not {a, b} <= set(group.case):
                continue
            ga, gb = group.set_index('case').loc[a], group.set_index('case').loc[b]
            for part in PARTS:
                if b == 'Static' and part != 'total':
                    continue
                for key in ('My', 'Mz', 'M', 'Gy', 'Gz', 'G'):
                    rows.append(dict(zip(keys, identity), comparison=a+' minus '+b, quantity=part+'_'+key,
                                     estimate=ga[part+'_'+key]-gb[part+'_'+key], coverage_fraction=ga.coverage_fraction))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-folder', type=Path, default=Path('outputs/figures/transport_valid_gt50/reynolds_shear_stresses'))
    p.add_argument('--output-folder', type=Path, default=Path('outputs/figures/transport_valid_gt50/stress_gradients'))
    p.add_argument('--stations', type=float, nargs='+', choices=(*STATIONS, 1.625), default=list(STATIONS))
    p.add_argument('--load-cases', nargs='+', choices=CASES, default=list(CASES))
    p.add_argument('--reference-case', choices=CASES, default='Static')
    p.add_argument('--map-stations', type=float, nargs='*', default=[2.25, 3.5])
    p.add_argument('--masks', nargs='+', choices=tuple(GROUPS), default=['five_case', 'SurgeLF_PitchLF'])
    p.add_argument('--regions', nargs='+', choices=tuple(REGIONS), default=['core', 'core_narrow', 'upper_lower', 'upper_band'])
    p.add_argument('--stencils', type=int, nargs='+', default=[1, 2])
    p.add_argument('--min-coverage', type=float, default=.1)
    args = p.parse_args()
    if args.reference_case not in args.load_cases or any(not set(GROUPS[m]) <= set(args.load_cases) for m in args.masks):
        p.error('Reference and mask cases must be included in --load-cases')
    if min(args.stencils)<1 or not 0<=args.min_coverage<=1 or not set(args.map_stations)<=set(args.stations):
        p.error('Invalid stencil, coverage, or map station')
    args.output_folder.mkdir(parents=True, exist_ok=True)
    rows, profiles, audits, sources, checks = [], [], [], [], []
    for station in args.stations:
        r, v, a, s, c = analyse(station, args)
        rows.extend(r); profiles.extend(v); audits.extend(a); sources.extend(s)
        checks.extend(dict(station_D=station, **x) for x in c)
        print(f'{station:g}D: stress derivatives, fixed support and decomposition closure checked', flush=True)
    save_rows(args.output_folder/'region_summary.csv', rows)
    save_rows(args.output_folder/'vertical_profiles.csv', profiles)
    save_rows(args.output_folder/'contrasts.csv', contrasts(pd.DataFrame(rows)))
    manifest = dict(settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        sources=sources, mean_checks=checks, support=audits,
        derivative='Three-point central quadratic derivative of aligned stresses; all intermediate neighbours supported; fixed intersection across cases, partitions and stencil widths',
        units=dict(M='D/Uinf² times transverse momentum-flux convergence', G='M/(U/Uinf), contribution to D/Uinf times dU/dx'),
        velocity_scale_m_s=4.,
        limitations=['No closed recovery or momentum budget', 'Pressure, mean advection, viscosity and streamwise normal-stress divergence are not evaluated',
                     'Region averages are conditional on observed support, not whole-wake integrals',
                     'Stencil sensitivity is not statistical uncertainty; no gradient bootstrap intervals',
                     'Different volumes are not stitched; differentiation follows alignment; resolution/interpolation can affect gradients'])
    (args.output_folder/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    render_profiles(pd.DataFrame(profiles), args)
    render_maps(args)
    print(f'Completed: {args.output_folder}', flush=True)


if __name__ == '__main__':
    main()
