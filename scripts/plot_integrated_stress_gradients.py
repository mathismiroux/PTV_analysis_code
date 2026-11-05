"""Messmer-style downstream plots of stress-gradient integrals over 0<y/D<0.5.

Reads only existing gradient HDF5 exports. Integrals retain missing support;
both fixed-interval and observed-height averages are exported explicitly.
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
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common_mask_slab_velocity import align_axis
from scripts.plot_reynolds_shear_stresses import cell_edges, clipped_widths, fingerprint, save_figure
from scripts.compare_transport_mean_shear import GROUPS, PARTS
from scripts.reynolds_stress_robustness import STATIONS, save_rows

KEYS = tuple(p+'_'+k for p in PARTS for k in ('Gy', 'Gz', 'G'))


def integrate(values, mask, weights, requested):
    """Return observed integral, full-span normalization, supported mean, coverage.

    Any unexpected nonfinite supported value makes the estimate undefined;
    the common mask is never changed independently for a plotted quantity.
    """
    active = mask & (weights > 0)
    observed = float(np.sum(weights*mask))
    if observed <= 0 or np.any(active & ~np.isfinite(values)):
        return np.nan, np.nan, np.nan, observed/requested
    integral = float(np.sum(values[active]*np.broadcast_to(weights, values.shape)[active]))
    return integral, integral/requested, integral/observed, observed/requested


def read_station(path, args, slab_centres):
    rows, planes = [], []
    with h5py.File(path) as f:
        station = float(f.attrs['station_D'])
        coords = [f[a+'_D'][:] for a in 'zyx']
        z, y, x = coords
        group = f[args.mask]
        mask = group['gradient_support'][:].astype(bool)
        wy = clipped_widths(cell_edges(y), tuple(args.y_bounds))
        height = args.y_bounds[1]-args.y_bounds[0]
        if args.z_half_width is None:
            dummy = np.zeros(mask.shape)
            _, projected_mask = align_axis(dummy, mask, z, np.array([args.z_plane]), 0)
            reduction_mask = projected_mask[0]
            transverse_weights = wy[:, None]
            transverse_requested = height
        else:
            wz = clipped_widths(cell_edges(z), (-args.z_half_width, args.z_half_width))
            reduction_mask = mask
            transverse_weights = wz[:, None, None]*wy[None, :, None]
            transverse_requested = 2*args.z_half_width*height
        for step in args.stencils:
            for case in args.cases:
                saved = group[f'step{step}/{case}']
                raw = {key: saved[key][:] for key in KEYS}
                if args.z_half_width is None:
                    projected = {key: align_axis(v, mask, z, np.array([args.z_plane]), 0)[0][0]
                                 for key, v in raw.items()}
                else:
                    projected = raw
                for centre in slab_centres:
                    wx = clipped_widths(cell_edges(x), (centre-.05, centre+.05))
                    requested = transverse_requested*.1
                    weights = transverse_weights*wx
                    identity = dict(station_D=station, x_D=centre, case=case, mask=args.mask, stencil_step=step,
                                    y_lower_D=args.y_bounds[0], y_upper_D=args.y_bounds[1],
                                    z_plane_D=args.z_plane if args.z_half_width is None else np.nan,
                                    z_half_width_D=args.z_half_width)
                    row = dict(identity)
                    for key, values in projected.items():
                        observed, interval, supported, coverage = integrate(values, reduction_mask, weights, requested)
                        # Divide out x width (and lateral width for band averages):
                        # integral is a y integral averaged over the requested x/z window.
                        row[key+'_integral'] = observed/(requested/height)
                        row[key+'_interval_mean'] = interval
                        row[key+'_supported_mean'] = supported
                        row['coverage_fraction'] = coverage
                    rows.append(row)
                # True y integrals at every measured (x,z) plane, without axial averaging.
                for iz, zv in enumerate(z):
                    for ix, xv in enumerate(x):
                        row = dict(station_D=station, x_D=float(xv), z_D=float(zv), case=case,
                                   mask=args.mask, stencil_step=step)
                        for key, values in raw.items():
                            integral, interval, supported, coverage = integrate(values[iz, :, ix], mask[iz, :, ix], wy, height)
                            row[key+'_integral'], row[key+'_interval_mean'], row[key+'_supported_mean'] = integral, interval, supported
                            row['coverage_fraction'] = coverage
                        planes.append(row)
    return rows, planes


def render(frame, args, reduction):
    suffix = {'interval-mean':'interval_mean', 'supported-mean':'supported_mean', 'integral':'integral'}[reduction]
    fig, axes = plt.subplots(3, len(args.cases), figsize=(4.2*len(args.cases)+3.5, 10),
                             sharex=True, sharey='row', squeeze=False)
    specs = [
        [('total_G', 'k', 'o', '-', r'$G_y^{tot}+G_z^{tot}$'),
         ('total_Gy', 'blue', 'D', '-.', r'$G_y^{tot}$'),
         ('total_Gz', '#7878ff', 'D', '--', r'$G_z^{tot}$')],
        [('total_Gy', 'blue', 'D', '-', r'$G_y^{tot}$'),
         ('coherent_Gy', 'red', '*', '-', r'$G_y^{coh}$'),
         ('residual_Gy', '#7b8989', 'o', '-', r'$G_y^{res}$')],
        [('total_Gz', '#7878ff', 'D', '--', r'$G_z^{tot}$'),
         ('coherent_Gz', '#ff4c97', '*', '--', r'$G_z^{coh}$'),
         ('residual_Gz', '#a9b5b5', 'o', '--', r'$G_z^{res}$')]]
    labels = {'Static':'Static', 'SurgeLF':r'Surge $St=0.6$', 'PitchLF':r'Pitch $St=0.6$',
              'SurgeHF':r'Surge $St=1.5$', 'PitchHF':r'Pitch $St=1.5$'}
    for col, case in enumerate(args.cases):
        for row, curves in enumerate(specs):
            ax = axes[row, col]
            for key, color, marker, ls, label in curves:
                if case == 'Static' and not key.startswith('total_'):
                    continue
                for station, group in frame[frame.case==case].groupby('station_D'):
                    point = group[group.stencil_step==args.stencils[0]].sort_values('x_D')
                    good = point.coverage_fraction >= args.min_coverage
                    value = point[key+'_'+suffix].where(good)
                    ax.plot(point.x_D, value, color=color, ls=':' if station==1.625 else ls, lw=2.0 if station==1.625 else 1.3)
                    solid = good & (point.coverage_fraction >= .8)
                    ax.plot(point.x_D[solid], value[solid], color=color, marker=marker, ls='none', ms=4)
                    partial = good & ~solid
                    ax.plot(point.x_D[partial], value[partial], color=color, marker=marker, ls='none', ms=4, mfc='white')
                    if len(args.stencils)>1:
                        pivot = group.pivot(index='x_D', columns='stencil_step', values=key+'_'+suffix)
                        coverage = point.set_index('x_D').coverage_fraction.reindex(pivot.index)
                        lo, hi = pivot.min(axis=1), pivot.max(axis=1)
                        lo, hi = lo.where(coverage>=args.min_coverage), hi.where(coverage>=args.min_coverage)
                        ax.fill_between(pivot.index.to_numpy(), lo.to_numpy(), hi.to_numpy(), color=color, alpha=.10, lw=0)
            ax.axhline(0, color='.7', lw=.7)
            ax.grid(alpha=.14)
            ax.text(.01, 1.02, f'({chr(97+row*len(args.cases)+col)})', transform=ax.transAxes, fontsize=14)
            if row==0:
                ax.set_title(labels.get(case, case), pad=18)
            if col==0:
                ax.set_ylabel({'interval-mean':'Observed integral / requested height',
                               'supported-mean':'Mean over observed height',
                               'integral':'Observed y/D integral'}[reduction])
            if row==2:
                ax.set_xlabel(r'$x/D$')
            if col==len(args.cases)-1:
                handles = [Line2D([], [], color=c, marker=m, ls=s, label=l) for _, c, m, s, l in curves]
                ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.03,.5), frameon=True, fontsize=11)
    where = f'z/D={args.z_plane:g}' if args.z_half_width is None else f'|z/D|<{args.z_half_width:g}, lateral average'
    fig.suptitle(f'Transverse stress-gradient terms · {where} · {args.y_bounds[0]:g} < y/D < {args.y_bounds[1]:g}\n'
                 'Top: available transverse terms; middle: vertical; bottom: lateral', fontsize=13)
    fig.text(.06, .02, 'Separate acquisitions are not connected; dotted curves identify the 1.625D volume. Open markers: 50–80% coverage.\n'
             'Shading: stencil range, not confidence intervals. Missing intervals are not reconstructed.', fontsize=9)
    fig.subplots_adjust(left=.08, right=.79, top=.88, bottom=.11, hspace=.32, wspace=.16)
    save_figure(fig, args.output_folder, 'integrated_gradients_'+suffix)


def coverage_figure(frame, args):
    fig, ax = plt.subplots(figsize=(9,3.5), layout='constrained')
    sample = frame[(frame.case==args.cases[0])&(frame.stencil_step==args.stencils[0])]
    for station, group in sample.groupby('station_D'):
        group = group.sort_values('x_D')
        ax.plot(group.x_D, group.coverage_fraction, 'o-', label=f'{station:g}D volume', ms=4)
    ax.axhline(.8, color='.6', ls=':'); ax.axhline(args.min_coverage, color='.6', ls='--')
    ax.set(xlabel='x/D', ylabel='Supported / requested measure', ylim=(0,1.03),
           title='Common derivative support in the requested integration interval')
    ax.legend(ncol=4, fontsize=8)
    save_figure(fig, args.output_folder, 'integration_coverage')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-folder', type=Path, default=Path('outputs/figures/transport_valid_gt50/stress_gradients'))
    p.add_argument('--output-folder', type=Path, default=Path('outputs/figures/transport_valid_gt50/integrated_stress_gradients'))
    p.add_argument('--mask', choices=tuple(GROUPS), default='five_case')
    p.add_argument('--cases', nargs='+', default=['Static','SurgeLF','PitchLF'])
    p.add_argument('--stencils', type=int, nargs='+', default=[1,2])
    p.add_argument('--stations', type=float, nargs='+', choices=(*STATIONS, 1.625), default=list(STATIONS))
    p.add_argument('--y-bounds', type=float, nargs=2, default=[0.,.5])
    p.add_argument('--z-plane', type=float, default=0.)
    p.add_argument('--z-half-width', type=float, help='Instead of one plane, average over a symmetric lateral band')
    p.add_argument('--min-coverage', type=float, default=.5)
    args = p.parse_args()
    if not set(args.cases)<=set(GROUPS[args.mask]) or args.y_bounds[1]<=args.y_bounds[0] or not 0<=args.min_coverage<=1:
        p.error('Invalid cases, integration interval or coverage')
    if args.z_half_width is not None and args.z_half_width<=0:
        p.error('Lateral half-width must be positive')
    args.output_folder.mkdir(parents=True, exist_ok=True)
    slab_table = pd.read_csv(args.input_folder/'region_summary.csv')
    rows, planes, sources = [], [], [fingerprint(args.input_folder/'manifest.json'), fingerprint(args.input_folder/'region_summary.csv')]
    for station in args.stations:
        path = args.input_folder/f'gradients_{station:g}D.h5'
        centres = sorted(slab_table[slab_table.station_D==station].x_D.unique())
        r, v = read_station(path, args, centres)
        rows.extend(r); planes.extend(v); sources.append(fingerprint(path))
    frame = pd.DataFrame(rows)
    for case in args.cases:
        if case=='Static':
            continue
        for key in ('Gy','Gz','G'):
            for reduction in ('integral','interval_mean','supported_mean'):
                sub = frame[frame.case==case]
                np.testing.assert_allclose(sub['total_'+key+'_'+reduction],
                    sub['coherent_'+key+'_'+reduction]+sub['residual_'+key+'_'+reduction], atol=1e-10, equal_nan=True)
    save_rows(args.output_folder/'downstream_integrals.csv', rows)
    save_rows(args.output_folder/'all_lateral_planes.csv', planes)
    for reduction in ('interval-mean','supported-mean','integral'):
        render(frame, args, reduction)
    coverage_figure(frame, args)
    manifest = dict(settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, sources=sources,
        normalization='Observed integral; divided by full requested interval for interval_mean; divided by supported measure for supported_mean. Neither estimates missing contribution.',
        reduction='Clipped cell-length/volume weights; exact z-plane linear interpolation requires all contributors supported; 0.1D slabs inherited from prior analysis',
        limitations=['No complete momentum/recovery budget', 'Pressure, advection, streamwise normal-stress term and measured recovery-rate curve are not plotted',
                     'Missing intervals are not filled; spatial coverage can vary downstream', 'Stencil envelopes are not confidence intervals'])
    (args.output_folder/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Saved {len(frame)} slab comparisons and {len(planes)} lateral-plane integrations: {args.output_folder}', flush=True)


if __name__=='__main__':
    main()
