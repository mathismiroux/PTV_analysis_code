"""Locate coherent/residual momentum transport relative to mean wake shear.

Reads existing mean.nc and native stress results. This is a spatial diagnostic,
not a flux-divergence calculation or a closed wake-recovery budget.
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
from scripts.plot_reynolds_shear_stresses import (
    CASES, align_station, fingerprint, cell_edges, clipped_widths, save_figure)
from scripts.reynolds_stress_robustness import load_station, REGIONS, STATIONS, save_rows
from scripts.common_mask_slab_velocity import align_axis

PARTS = ('total', 'coherent', 'residual')
GROUPS = {'five_case': tuple(CASES), 'SurgeLF_PitchLF': ('SurgeLF', 'PitchLF')}
GROUPS.update({'Static_'+c: ('Static', c) for c in CASES if c != 'Static'})


def centred_gradient(values, coordinates, axis, step, valid):
    """Three-point quadratic derivative; require every intervening voxel valid.

    Coordinates and velocity are nondimensional (D and Uinf). No extrapolated,
    one-sided, filled or hole-spanning derivatives are used.
    """
    c = np.asarray(coordinates)
    if step < 1 or len(c) <= 2*step or np.any(np.diff(c) <= 0):
        raise ValueError('Invalid derivative grid or stencil')
    a = np.moveaxis(values, axis, 0)
    mask = np.moveaxis(valid & np.isfinite(values), axis, 0)
    out = np.full(a.shape, np.nan)
    okay = np.zeros(a.shape, bool)
    centres = np.arange(step, len(c)-step)
    hm, hp = c[centres]-c[centres-step], c[centres+step]-c[centres]
    shape = (len(centres),)+(1,)*(a.ndim-1)
    hm, hp = hm.reshape(shape), hp.reshape(shape)
    derivative = (-hp/(hm*(hm+hp))*a[centres-step] +
                  (hp-hm)/(hm*hp)*a[centres] + hm/(hp*(hm+hp))*a[centres+step])
    support = np.logical_and.reduce([mask[centres+k] for k in range(-step, step+1)])
    okay[centres] = support & np.isfinite(derivative)
    out[centres] = np.where(okay[centres], derivative, np.nan)
    return np.moveaxis(out, 0, axis), np.moveaxis(okay, 0, axis)


def mean_fields(loaded, target):
    result, masks, sources, checks = {}, {}, [], []
    for case, (coords, maps, meta) in loaded.items():
        path = Path(meta['source']).with_name('mean.nc')
        with h5py.File(path) as f:
            if not np.isclose(float(f.attrs.get('u_inf', 4)), 4):
                raise ValueError(f'Mean file uses a different velocity scale: {path}')
            for a, native, origin in zip('zyx', coords, (meta['rotor_z'], meta['rotor_y'], 0)):
                np.testing.assert_allclose((f[a][:].astype(float)-origin)/meta['rotor_diameter'], native, atol=1e-8)
            source_bytes = int(f.attrs.get('source_file_size_bytes', -1))
            if source_bytes != Path(meta['source']).stat().st_size:
                raise ValueError(f'Mean source size differs: {path}')
            support = maps['support'].astype(bool)
            count_error = float(np.max(np.abs(f['vector_count'][:][support]-maps['valid_fraction'][support]*meta['snapshots'])))
            if count_error > 1e-8:
                raise ValueError(f'Mean and covariance sample counts differ: {path}')
            values = f['u_mean'][:].astype(float)/4
            support &= np.logical_and.reduce([np.isfinite(f[k+'_mean'][:]) for k in 'uvw'])
        for axis, (src, dst) in enumerate(zip(coords, target)):
            values, support = align_axis(values, support, src, dst, axis)
        result[case], masks[case] = values, support
        sources.append(fingerprint(path))
        checks.append(dict(case=case, maximum_vector_count_error=count_error))
    return result, masks, sources, checks


def shear_fields(mean, maps, dy, dz):
    """Products of local stresses and local shear, never products of averages."""
    result = dict(U=mean, deficit=1-mean, dUdy=dy, dUdz=dz, shear=np.hypot(dy, dz))
    for part in PARTS:
        uv, uw = maps[part+'_uv']/16, maps[part+'_uw']/16
        result[part+'_uv'], result[part+'_uw'] = uv, uw
        result[part+'_Py'] = -uv*dy
        result[part+'_Pz'] = -uw*dz
        result[part+'_P'] = -uv*dy-uw*dz
        result[part+'_capacity'] = np.hypot(uv, uw)*result['shear']
    return result


def spatial_mean(a, weights, valid):
    selected = valid & np.isfinite(a) & (weights > 0)
    denominator = weights[selected].sum()
    return float(np.sum(a[selected]*weights[selected])/denominator) if denominator else np.nan


def x_average(a, weights, mask):
    valid = mask & np.isfinite(a)
    numerator = np.sum(np.where(valid, a, 0)*weights[None, None, :], axis=2)
    denominator = np.sum(valid*weights[None, None, :], axis=2)
    mean = np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)
    # Cross-section pixels represent at least half the slab thickness.
    return np.where(denominator >= .05, mean, np.nan)


def analyse_station(station, args):
    loaded = load_station(args.input_folder, station)
    coords, aligned, _, bins = align_station(loaded)
    means, native_masks, sources, checks = mean_fields(loaded, coords)
    edges = [cell_edges(c) for c in coords]
    chosen = min(bins, key=lambda b: (round(abs((b+.5)*.1-station), 10), b))
    rows, profiles, coverage_rows = [], [], []
    path = args.output_folder/f'context_{station:g}D.h5'
    with h5py.File(path.with_suffix('.partial.h5'), 'w') as export:
        export.attrs['station_D'] = station
        export.attrs['x_D'] = (chosen+.5)*.1
        export.attrs['source_means_json'] = json.dumps(sources)
        for a, values in zip('zyx', coords):
            export[a+'_D'] = values
        for name in args.masks:
            cases = GROUPS[name]
            base_mask = np.logical_and.reduce([native_masks[c] & np.isfinite(aligned[c]['total_uv']) &
                                               np.isfinite(aligned[c]['total_uw']) for c in cases])
            gradients, derivative_masks = {}, []
            for step in args.stencils:
                gradients[step] = {}
                for case in cases:
                    dy, my = centred_gradient(means[case], coords[1], 1, step, native_masks[case])
                    dz, mz = centred_gradient(means[case], coords[0], 0, step, native_masks[case])
                    gradients[step][case] = (dy, dz)
                    derivative_masks += [my, mz]
            # Same support for all cases AND stencil widths: differences between
            # derivative widths cannot be caused by changing available area.
            fixed = base_mask & np.logical_and.reduce(derivative_masks)
            group = export.create_group(name)
            group['stress_support'] = base_mask
            group['gradient_support'] = fixed
            wx_selected = clipped_widths(edges[2], (chosen*.1, (chosen+1)*.1))
            for step in args.stencils:
                for case in cases:
                    fields = shear_fields(means[case], aligned[case], *gradients[step][case])
                    saved = group.create_group(f'step{step}/{case}')
                    for key, values in fields.items():
                        saved.create_dataset(key, data=np.where(fixed, values, np.nan), compression='gzip')
                    for region in args.regions:
                        bounds = REGIONS[region]
                        area = clipped_widths(edges[0], bounds['z'])[:, None]*clipped_widths(edges[1], bounds['y'])[None, :]
                        requested = (bounds['z'][1]-bounds['z'][0])*(bounds['y'][1]-bounds['y'][0])*.1
                        for b in bins:
                            weights = area[:, :, None]*clipped_widths(edges[2], (b*.1, (b+1)*.1))[None, None]
                            coverage = float(np.sum(weights*fixed)/requested)
                            old_coverage = float(np.sum(weights*base_mask)/requested)
                            identity = dict(station_D=station, x_D=(b+.5)*.1, region=region, mask=name,
                                case=case, stencil_step=step, coverage_fraction=coverage,
                                stress_coverage_fraction=old_coverage)
                            row = dict(identity)
                            for key, values in fields.items():
                                row[key] = spatial_mean(values, weights, fixed)
                            for part in PARTS:
                                p = fields[part+'_P']
                                capacity = row[part+'_capacity']
                                row[part+'_alignment'] = row[part+'_P']/capacity if capacity > 0 else np.nan
                                row[part+'_down_gradient'] = spatial_mean(np.maximum(p, 0), weights, fixed)
                                row[part+'_counter_gradient'] = spatial_mean(np.minimum(p, 0), weights, fixed)
                            rows.append(row)
                            if step == args.stencils[0] and case == cases[0]:
                                coverage_rows.append({k: v for k, v in identity.items() if k not in ('case', 'stencil_step')})
                    # Central-strip vertical profiles: no hidden change of
                    # sample support between mean, gradient and stress curves.
                    wz = clipped_widths(edges[0], (-args.profile_half_width, args.profile_half_width))
                    profile_weights = wz[:, None]*wx_selected[None, :]
                    for iy, y in enumerate(coords[1]):
                        coverage = float(np.sum(profile_weights*fixed[:, iy, :])/(2*args.profile_half_width*.1))
                        row = dict(station_D=station, x_D=(chosen+.5)*.1, y_D=float(y), mask=name,
                                   case=case, stencil_step=step, coverage_fraction=coverage)
                        for key, values in fields.items():
                            row[key] = spatial_mean(values[:, iy, :], profile_weights, fixed[:, iy, :])
                        profiles.append(row)
                    if case != 'Static':
                        for key in ('uv', 'uw', 'Py', 'Pz', 'P'):
                            np.testing.assert_allclose(fields['total_'+key][fixed],
                                (fields['coherent_'+key]+fields['residual_'+key])[fixed], atol=2e-12)
            group['selected_slab_widths'] = wx_selected
    path.with_suffix('.partial.h5').replace(path)
    return rows, profiles, coverage_rows, checks, sources


def plot_maps(folder, station, mask, step, component):
    gradient = 'dUdy' if component == 'uv' else 'dUdz'
    columns = ['deficit', gradient]+[part+'_'+component for part in PARTS]
    titles = ['Mean deficit', 'Vertical shear' if component == 'uv' else 'Lateral shear']+['Total '+component, 'Coherent '+component, 'Residual '+component]
    with h5py.File(folder/f'context_{station:g}D.h5') as f:
        g = f[mask]
        cases = [c for c in CASES if c in g[f'step{step}']]
        z, y = f['z_D'][:], f['y_D'][:]
        common, wx = g['gradient_support'][:], g['selected_slab_widths'][:]
        maps = {case: {k: x_average(g[f'step{step}/{case}/{k}'][:], wx, common) for k in columns} for case in cases}
        x = f.attrs['x_D']
    all_stress = np.concatenate([a.ravel() for m in maps.values() for k, a in m.items() if k not in ('deficit', gradient)])
    finite = all_stress[np.isfinite(all_stress)]
    stress_limit = float(np.quantile(np.abs(finite), .98)) if len(finite) else 1
    vals = np.concatenate([m[gradient].ravel() for m in maps.values()])
    vals = vals[np.isfinite(vals)]
    gradient_limit = float(np.quantile(np.abs(vals), .98)) if len(vals) else 1
    fig, axes = plt.subplots(len(cases), len(columns), figsize=(16, 2.8*len(cases)+.6), squeeze=False, layout='constrained')
    images = {}
    for i, case in enumerate(cases):
        for j, key in enumerate(columns):
            ax = axes[i, j]
            a = maps[case][key]
            limit = 1 if key == 'deficit' else gradient_limit if key == gradient else stress_limit
            shown = a if j < 2 else a*1000
            limit = limit if j < 2 else limit*1000
            if np.isfinite(a).any():
                im = ax.pcolormesh(z, y, shown.T, shading='nearest', cmap='viridis' if key == 'deficit' else 'RdBu_r',
                                  vmin=0 if key == 'deficit' else -limit, vmax=limit)
                images[j] = im
                deficit = maps[case]['deficit']
                levels = [v for v in (.1, .2, .3, .4) if np.nanmin(deficit) < v < np.nanmax(deficit)]
                if levels:
                    ax.contour(z, y, deficit.T, levels=levels, colors='k', linewidths=.55, alpha=.5)
            else:
                ax.text(.5, .5, 'No phase partition' if case == 'Static' and j >= 3 else 'No supported data',
                        transform=ax.transAxes, ha='center', fontsize=9)
            ax.set(xlim=(-.25, .25), ylim=(-.05, .65), xlabel='z/D', ylabel=f'{case}\ny/D')
            ax.set_title(titles[j] if i == 0 else '')
            ax.set_aspect('equal', adjustable='box')
    for j, im in images.items():
        label = '1 − U/U∞' if j == 0 else 'd(U/U∞)/d(y/D)' if component == 'uv' and j == 1 else 'd(U/U∞)/d(z/D)' if j == 1 else 'R/U∞² [10⁻³]'
        fig.colorbar(im, ax=axes[:, j], label=label, shrink=.75, extend='both' if j else 'neither')
    fig.suptitle(f'Transport relative to mean wake and shear · x/D={x:g} · {mask}\n'
                 'Black contours: mean deficit 0.1, 0.2, 0.3, 0.4. Blank: unsupported. Symmetric scales clip at pooled 98th percentile.', fontsize=12)
    save_figure(fig, folder, f'context_{component}_{mask}_{station:g}D')


def plot_profiles(profiles, folder, station, mask, args):
    sub = profiles[(profiles.station_D == station) & (profiles['mask'] == mask) & (profiles.stencil_step == args.stencils[0])]
    cases = [c for c in CASES if c in set(sub.case)]
    fig, axes = plt.subplots(len(cases), 4, figsize=(13, 2.8*len(cases)+.8), squeeze=False, layout='constrained', sharey=True, sharex='col')
    for i, case in enumerate(cases):
        rows = sub[sub.case == case].sort_values('y_D')
        good = rows.coverage_fraction >= args.min_coverage
        for j, key in enumerate(('deficit', 'dUdy')):
            axes[i, j].plot(rows[key].where(good), rows.y_D, color='k')
        for j, key in ((2, 'uv'), (3, 'Py')):
            for part, color in zip(PARTS, ('k', '#2376ae', '#d2702e')):
                axes[i, j].plot(rows[part+'_'+key].where(good)*1000, rows.y_D, color=color)
        for ax in axes[i]:
            ax.set(ylim=(-.05, .65), ylabel=f'{case}\ny/D')
            ax.axvline(0, color='.7', linewidth=.6)
            ax.grid(alpha=.15)
        for j, label in enumerate(('Mean deficit', 'd(U/U∞)/d(y/D)', 'Ruv/U∞² [10⁻³]', '−Ruv dU/dy · D/U∞³ [10⁻³]')):
            axes[i, j].set_xlabel(label)
    handles = [plt.Line2D([], [], color=c, label=p) for c, p in zip(('k', '#2376ae', '#d2702e'), PARTS)]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle(f'Central-strip vertical profiles · {station:g}D · {mask}\n'
        f'|z/D| ≤ {args.profile_half_width:g}; one 0.1D slab; identical support for all quantities. Below {args.min_coverage:.0%} strip coverage omitted.', fontsize=12)
    save_figure(fig, folder, f'profiles_{mask}_{station:g}D')


def plot_alignment(summary, folder, args):
    for mask in args.masks:
        selected = summary[summary['mask'] == mask]
        # Centre slab only for this compact comparison.
        selected = selected[np.isclose(selected.x_D, selected.station_D.map(
            {s: min(summary[summary.station_D == s].x_D.unique(), key=lambda x: (round(abs(x-s), 10), x)) for s in args.stations}))]
        cases = [c for c in CASES if c in set(selected.case)]
        fig, axes = plt.subplots(len(args.regions), len(args.stations),
            figsize=(6*len(args.stations), 3.1*len(args.regions)+1), squeeze=False, layout='constrained')
        for i, region in enumerate(args.regions):
            for j, station in enumerate(args.stations):
                ax = axes[i, j]
                sub = selected[(selected.region == region) & (selected.station_D == station)]
                for k, case in enumerate(cases):
                    for q, (part, color) in enumerate(zip(PARTS, ('k', '#2376ae', '#d2702e'))):
                        data = sub[(sub.case == case) & (sub.coverage_fraction >= args.min_coverage)]
                        values = data[part+'_P'].dropna()*1000
                        if values.empty:
                            continue
                        x = k+(q-1)*.18
                        ax.vlines(x, values.min(), values.max(), color=color, linewidth=2)
                        ax.plot(x, values.iloc[0], 'o', color=color, markersize=4,
                                markerfacecolor=color if data.coverage_fraction.iloc[0] >= .5 else 'white')
                coverage = sub.coverage_fraction.iloc[0] if len(sub) else 0
                if coverage < args.min_coverage:
                    ax.text(.5, .5, 'Below display coverage', transform=ax.transAxes, ha='center')
                ax.set_title(f'{region.replace("_", " ")} · {station:g}D · {coverage:.0%} coverage', fontsize=10)
                ax.axhline(0, color='.5', linewidth=.8)
                ax.set_xticks(range(len(cases)), cases, rotation=20)
                ax.set_ylabel('−(Ruv ∂yU + Ruw ∂zU) D/U∞³ [10⁻³]')
                ax.grid(axis='y', alpha=.15)
        fig.legend(handles=[plt.Line2D([], [], color=c, marker='o', label=p) for p, c in zip(PARTS, ('k', '#2376ae', '#d2702e'))],
                   loc='outside lower center', ncol=3, frameon=False)
        fig.suptitle(f'Flux relative to mean cross-stream shear · {mask}\nPositive: down-gradient contribution. Negative: counter-gradient contribution. Ranges: stencil sensitivity, not confidence intervals.', fontsize=12)
        save_figure(fig, folder, 'flux_shear_'+mask)


def observed_shear_peaks(profiles):
    """Observed positive vertical-shear maximum; flag censoring by support edges."""
    rows = []
    frame = pd.DataFrame(profiles)
    for keys, group in frame.groupby(['station_D', 'mask', 'case', 'stencil_step'], sort=False):
        group = group.sort_values('y_D').reset_index(drop=True)
        usable = ((group.coverage_fraction >= .5) & group.y_D.between(0, .65) & np.isfinite(group.dUdy))
        row = dict(zip(('station_D', 'mask', 'case', 'stencil_step'), keys))
        if not usable.any():
            row.update(observed_peak_y_D=np.nan, dUdy=np.nan, status='no_profile_with_half_strip_coverage')
        else:
            index = group.dUdy.where(usable).idxmax()
            peak = group.loc[index]
            interior = index > 0 and index < len(group)-1 and usable.iloc[index-1] and usable.iloc[index+1]
            row.update(observed_peak_y_D=float(peak.y_D), dUdy=float(peak.dUdy),
                       coverage_fraction=float(peak.coverage_fraction),
                       status=('no_positive_vertical_shear' if peak.dUdy <= 0 else
                               'observed_interior_maximum' if interior else 'maximum_at_supported_profile_edge'))
        rows.append(row)
    return rows


def render(args):
    summary = pd.read_csv(args.output_folder/'region_summary.csv')
    profiles = pd.read_csv(args.output_folder/'vertical_profiles.csv')
    for station in args.stations:
        for mask in args.masks:
            for component in ('uv', 'uw'):
                plot_maps(args.output_folder, station, mask, args.stencils[0], component)
            plot_profiles(profiles, args.output_folder, station, mask, args)
    plot_alignment(summary, args.output_folder, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-folder', type=Path, default=Path('outputs/figures/reynolds_shear_stresses'))
    parser.add_argument('--output-folder', type=Path, default=Path('outputs/figures/transport_mean_shear'))
    parser.add_argument('--stations', nargs='+', type=float, choices=STATIONS, default=[2.25, 3.5])
    parser.add_argument('--masks', nargs='+', choices=tuple(GROUPS), default=['five_case', 'SurgeLF_PitchLF'])
    parser.add_argument('--regions', nargs='+', choices=tuple(REGIONS), default=['core', 'upper_lower', 'upper_band'])
    parser.add_argument('--stencils', nargs='+', type=int, default=[1, 2])
    parser.add_argument('--profile-half-width', type=float, default=.1)
    parser.add_argument('--min-coverage', type=float, default=.1)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if args.plot_only:
        output = args.output_folder
        settings = json.loads((output/'manifest.json').read_text())['settings']
        args = argparse.Namespace(**settings)
        args.output_folder = output
        render(args)
        return
    if min(args.stencils) < 1 or args.profile_half_width <= 0 or not 0 <= args.min_coverage <= 1:
        parser.error('Invalid stencil, profile width or coverage')
    args.output_folder.mkdir(parents=True, exist_ok=True)
    rows, profiles, coverage, checks, sources = [], [], [], [], []
    for station in args.stations:
        r, p, c, check, source = analyse_station(station, args)
        rows.extend(r); profiles.extend(p); coverage.extend(c)
        checks.extend([dict(station_D=station, **x) for x in check]); sources.extend(source)
        print(f'{station:g}D: means/counts validated; spatial comparisons complete', flush=True)
    save_rows(args.output_folder/'region_summary.csv', rows)
    save_rows(args.output_folder/'vertical_profiles.csv', profiles)
    save_rows(args.output_folder/'observed_shear_peaks.csv', observed_shear_peaks(profiles))
    save_rows(args.output_folder/'coverage.csv', coverage)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = dict(settings=settings, sources=sources, mean_checks=checks,
        native_stress_sources=[fingerprint(args.input_folder/'native'/f'{c}_{s:g}D.h5') for s in args.stations for c in CASES],
        derivative='Three-point quadratic central stencil, all intervening points valid; intersection across cases and stencil widths',
        velocity_scale_m_s=4., coordinates='x/u streamwise, y/v vertical, z/w lateral; normalized by D',
        diagnostic='P_cross = -Ruv*dUdy-Ruw*dUdz, normalized by Uinf^3/D',
        limitations=['Not momentum-flux convergence or a closed momentum/energy budget',
                     'Only the cross-stream-shear contribution for the streamwise component; not full TKE production',
                     'Stencil ranges are sensitivity, not statistical confidence intervals',
                     'Missing spatial support can hide the shear-layer maximum'])
    (args.output_folder/'manifest.json').write_text(json.dumps(manifest, indent=2))
    render(args)
    print(f'Completed: {args.output_folder}', flush=True)


if __name__ == '__main__':
    main()
