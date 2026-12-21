"""Full-volume, count-weighted Reynolds-stress decomposition and comparisons.

Reuses the support and estimator settings of saved forcing-response energy maps.
Sources are read-only. Native covariance caches allow plotting without rereading
the velocity records; cache provenance is checked on every run.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ptv_flow.forcing_response import cell_edges, clipped_widths, group_sums, write_csv
from scripts.common_mask_slab_velocity import align_axis
from scripts.plot_case_energy import CASES, discover, load_maps
from scripts.plot_integrated_wake_deficit import _case_style

PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
NAMES = ('uu', 'uv', 'uw', 'vv', 'vw', 'ww')
LABELS = {'Static': 'Static', 'SurgeLF': 'Surge St=0.6', 'SurgeHF': 'Surge St=1.5',
          'PitchLF': 'Pitch St=0.6', 'PitchHF': 'Pitch St=1.5'}
DISPLAY_MIN_COVERAGE = .1
DISPLAY_SOLID_COVERAGE = .5
REGIONS = {
    'upper_band': {'y': (.35, .65), 'z': (-.2, .2)},
    'core': {'y': (0., .25), 'z': (-.2, .2)},
    'negative_z': {'y': (0., .5), 'z': (-.23, -.1)},
    'positive_z': {'y': (0., .5), 'z': (.1, .23)},
}


def covariance_partition(counts, sums, products, periodic=True):
    """Sufficient statistics of shifted velocities on one shared vector mask.

    counts=(bin,voxel), sums=(3,bin,voxel), products=(6,voxel).
    Returns population total, between-bin and within-bin covariances.
    """
    n = counts.sum(axis=0)
    if np.any(n <= 0):
        raise ValueError('Covariances require observed vectors')
    mean = sums.sum(axis=1) / n
    phase = sums / np.maximum(counts[None], 1)
    centred = phase - mean[:, None]
    total = np.stack([products[k]/n - mean[i]*mean[j] for k, (i, j) in enumerate(PAIRS)])
    coherent = np.stack([np.sum(counts*centred[i]*centred[j], axis=0)/n for i, j in PAIRS])
    if not periodic:
        coherent[:] = np.nan
    return total, coherent, total-coherent


def fingerprint(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def native_statistics(source, reference, destination):
    coords, energy, meta = load_maps(reference)
    provenance = dict(source=fingerprint(source), reference=fingerprint(reference), version=1)
    if destination.exists():
        with h5py.File(destination) as f:
            if json.loads(f.attrs['provenance_json']) != provenance:
                raise ValueError(f'Stale cache: {destination}')
            return coords, {k: f[k][:] for k in f if isinstance(f[k], h5py.Dataset)}, meta
    selected = np.flatnonzero(energy['support'].ravel())
    shape = energy['support'].shape
    if not len(selected):
        raise ValueError(f'No supported voxels: {reference}')
    periodic = meta['frequency_hz'] is not None
    nb = meta['phase_bins'] if periodic else 1
    counts = np.zeros((nb, len(selected)))
    sums = np.zeros((3, nb, len(selected)))
    products = np.zeros((6, len(selected)))
    offset = None
    with h5py.File(source) as f:
        for axis, coord, origin in zip('zyx', coords, (meta['rotor_z'], meta['rotor_y'], 0.)):
            np.testing.assert_allclose((f[axis][:].astype(float)-origin)/meta['rotor_diameter'], coord)
        times = f['t'][:].astype(float)
        if len(times) != meta['snapshots']:
            raise ValueError('Snapshot count differs from energy reference')
        block = min(f['u'].chunks[0] if f['u'].chunks else 100, 250)
        for start in range(0, len(times), block):
            stop = min(start+block, len(times))
            data = np.stack([f[k][start:stop].reshape(stop-start, -1)[:, selected] for k in 'uvw']).astype(float)
            valid = np.all(np.isfinite(data), axis=0)
            for i, key in enumerate('uvw'):
                for attr in ('_FillValue', 'missing_value'):
                    for value in np.asarray(f[key].attrs.get(attr, [])).ravel():
                        valid &= data[i] != value
            if meta['zero_invalid']:
                valid &= np.any(data != 0, axis=0)
            if meta['exclude_filled']:
                valid &= ~f['filled_mask'][start:stop].reshape(stop-start, -1)[:, selected].astype(bool)
            if offset is None:
                offset = np.where(valid[0][None], data[:, 0], 0.)
            shifted = np.where(valid[None], data-offset[:, None], 0.)
            phase = 2*np.pi*(meta['frequency_hz'] or 0)*times[start:stop] + meta['phase_offset']
            bins = np.minimum(np.floor(np.mod(phase, 2*np.pi)*nb/(2*np.pi)).astype(int), nb-1)
            count, grouped = group_sums(shifted, valid, bins, nb)
            counts += count
            sums += grouped
            for k, (i, j) in enumerate(PAIRS):
                products[k] += np.sum(shifted[i]*shifted[j], axis=0)
            if start == 0 or stop % 1000 == 0 or stop == len(times):
                print(f'{source.parent.name}: {stop}/{len(times)}', flush=True)
    total, coherent, residual = covariance_partition(counts, sums, products, periodic)
    np.testing.assert_allclose(counts.sum(axis=0)/len(times), energy['valid_fraction'].ravel()[selected], atol=1e-12)
    if periodic and np.any(counts < meta['min_phase_samples']):
        raise ValueError('Phase support differs from reference')
    checks = {}
    for label, covariance, ref in [('total', total, 'total_energy'), ('coherent', coherent, 'phase_locked_energy'),
                                    ('residual', residual, 'residual_energy')]:
        if label != 'total' and not periodic:
            continue
        derived = .5*covariance[[0, 3, 5]].sum(axis=0)
        expected = energy[ref].ravel()[selected]
        np.testing.assert_allclose(derived, expected, rtol=1e-8, atol=2e-12)
        checks[label+'_energy_max_error'] = float(np.max(np.abs(derived-expected)))
        matrix = np.empty((len(selected), 3, 3))
        for k, (i, j) in enumerate(PAIRS):
            matrix[:, i, j] = matrix[:, j, i] = covariance[k]
        minimum = float(np.linalg.eigvalsh(matrix).min())
        if minimum < -1e-9:
            raise ValueError(f'Non-positive covariance tensor: {label} {minimum}')
        checks[label+'_minimum_eigenvalue'] = minimum
    maps = dict(support=energy['support'].astype(bool), valid_fraction=energy['valid_fraction'])
    for label, covariance in [('total', total), ('coherent', coherent), ('residual', residual)]:
        for k, name in enumerate(NAMES):
            field = np.full(shape, np.nan)
            field.ravel()[selected] = covariance[k]
            maps[label+'_'+name] = field
    with h5py.File(reference) as f:
        if periodic:
            a, b = f['harmonic_cos'][:], f['harmonic_sin'][:]
            for j, name in [(1, 'uv'), (2, 'uw')]:
                maps['harmonic_'+name] = .5*(a[0]*a[j]+b[0]*b[j])
                maps['harmonic_capacity_'+name] = .5*np.hypot(a[0], b[0])*np.hypot(a[j], b[j])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.partial.h5')
    with h5py.File(temporary, 'w') as f:
        f.attrs['provenance_json'] = json.dumps(provenance)
        f.attrs['metadata_json'] = json.dumps(meta)
        f.attrs['checks_json'] = json.dumps(checks)
        for key, values in maps.items():
            f.create_dataset(key, data=values, compression='gzip')
        for axis, values in zip('zyx', coords):
            f[axis+'_D'] = values
    temporary.replace(destination)
    return coords, maps, meta


def align_station(loaded, reference_case='Static'):
    reference = loaded[reference_case][0]
    target = [c[(c >= max(v[0][i][0] for v in loaded.values())) &
                (c <= min(v[0][i][-1] for v in loaded.values()))] for i, c in enumerate(reference)]
    for coord in target:
        cell_edges(coord)
    aligned, masks = {}, []
    for case, (coords, maps, meta) in loaded.items():
        aligned[case] = {}
        for key, data in maps.items():
            if key == 'support' or key.endswith('_D'):
                continue
            values, valid = data, maps['support'].copy()
            for axis, (src, dst) in enumerate(zip(coords, target)):
                values, valid = align_axis(values, valid, src, dst, axis)
            aligned[case][key] = values
            if key in ('total_uv', 'total_uw') or (case != 'Static' and key in ('coherent_uv', 'residual_uv', 'coherent_uw', 'residual_uw')):
                masks.append(valid & np.isfinite(values))
    common = np.logical_and.reduce(masks)
    width = .1
    bins = []
    for coords, _, _ in loaded.values():
        first = int(np.floor(np.round(coords[2][0]/width, 10)))
        last = int(np.ceil(np.round(coords[2][-1]/width, 10)))
        bins.append(set(range(first+1, last-1)))
    retained = sorted(set.intersection(*bins))
    return target, aligned, common, retained


def weighted_mean(values, weights, common):
    valid = common & np.isfinite(values) & (weights > 0)
    denominator = np.sum(np.where(valid, weights, 0.))
    return float(np.sum(np.where(valid, values, 0.)*weights)/denominator) if denominator else np.nan


def reduce_station(station, coords, fields, common, bins, u_inf):
    edges = [cell_edges(c) for c in coords]
    rows = []
    for region, bounds in REGIONS.items():
        area = clipped_widths(edges[0], bounds['z'])[:, None]*clipped_widths(edges[1], bounds['y'])[None, :]
        requested = np.prod([hi-lo for lo, hi in bounds.values()])*.1
        for index in bins:
            weights = area[:, :, None]*clipped_widths(edges[2], (index*.1, (index+1)*.1))[None, None]
            coverage = float(np.sum(weights*common)/requested)
            for case, maps in fields.items():
                row = dict(case=case, station_D=station, region=region, x_D=(index+.5)*.1,
                           coverage_fraction=coverage, supported_voxels=int(np.sum(common & (weights > 0))),
                           coverage_flag=('below_display_minimum' if coverage < DISPLAY_MIN_COVERAGE else
                                          'partial_region' if coverage < DISPLAY_SOLID_COVERAGE else 'at_least_half_region'))
                for key, values in maps.items():
                    row[key] = weighted_mean(values, weights, common)/(u_inf**2 if key != 'valid_fraction' else 1.)
                for pair in ('uv', 'uw'):
                    denominator = row.get('harmonic_capacity_'+pair, np.nan)
                    row['harmonic_alignment_'+pair] = row.get('harmonic_'+pair, np.nan)/denominator if denominator > 0 else np.nan
                rows.append(row)
    return rows


def save_figure(fig, output, name):
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(output/f'{name}.{suffix}', dpi=220)
    plt.close(fig)


def legend(fig, cases=CASES):
    handles = [Line2D([], [], label=LABELS[c], **_case_style(CASES.index(c))) for c in cases]
    fig.legend(handles=handles, loc='outside upper center', ncol=len(cases), frameon=False)


def supported_curve(ax, segment, values, case, *, linestyle='-', markersize=3, marker=None, linewidth=1.5):
    """Coverage flags affect display only; all values remain in the CSV."""
    x = np.array([r['x_D'] for r in segment])
    y = np.asarray(values, dtype=float)
    coverage = np.array([r['coverage_fraction'] for r in segment])
    y = np.where(coverage >= DISPLAY_MIN_COVERAGE, y, np.nan)
    style = dict(_case_style(CASES.index(case)), markersize=markersize, linewidth=linewidth, linestyle=linestyle)
    if marker is not None:
        style['marker'] = marker
    # Dashed connections denote incomplete support, not inferred missing data.
    ax.plot(x, y, color=style['color'], linestyle=':', linewidth=min(1, linewidth), alpha=.7)
    ax.plot(x, np.where(coverage >= DISPLAY_SOLID_COVERAGE, y, np.nan), **style)
    style.update(linestyle='none', markerfacecolor='white')
    ax.plot(x, np.where(coverage < DISPLAY_SOLID_COVERAGE, y, np.nan), **style)


def plot_profiles(rows, output, pair='uv'):
    regions = ('upper_band', 'core') if pair == 'uv' else ('negative_z', 'positive_z')
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True, layout='constrained')
    for i, region in enumerate(regions):
        for j, part in enumerate(('total', 'coherent', 'residual')):
            ax = axes[i, j]
            for case in CASES:
                if case == 'Static' and part != 'total':
                    continue
                for station in sorted({r['station_D'] for r in rows}):
                    segment = [r for r in rows if r['case']==case and r['region']==region and r['station_D']==station]
                    supported_curve(ax, segment, [r[part+'_'+pair] for r in segment], case)
            ax.axhline(0, color='.5', lw=.7)
            ax.grid(alpha=.18)
            ax.set_title(part.capitalize()+(' (Static undefined)' if part != 'total' else ''))
            ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
            if j == 0:
                ax.set_ylabel(region.replace('_', ' ')+f'\n$R_{{{pair}}}/U_\\infty^2$')
            if i == 1:
                ax.set_xlabel('$x/D$')
    legend(fig)
    fig.supxlabel('Signed covariances on shared five-case support. Open markers/dotted lines: 10-50% region coverage; <10% omitted.\nSeparate acquisitions are not connected; coverage flags are not uncertainty intervals.', fontsize=9)
    save_figure(fig, output, pair+'_profiles')


def plot_changes(rows, output):
    """Show moving total/residual covariance against the same Static total."""
    baseline = {(r['station_D'], r['region'], r['x_D']): r['total_uv'] for r in rows if r['case']=='Static'}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True, layout='constrained')
    for i, region in enumerate(('upper_band', 'core')):
        for j, part in enumerate(('total', 'residual')):
            ax = axes[i, j]
            for case in CASES[1:]:
                for station in sorted({r['station_D'] for r in rows}):
                    segment = [r for r in rows if r['case']==case and r['region']==region and r['station_D']==station]
                    differences = [r[part+'_uv']-baseline[station, region, r['x_D']] for r in segment]
                    supported_curve(ax, segment, differences, case)
            ax.axhline(0, color='.4', lw=.8)
            ax.grid(alpha=.18)
            ax.set_title('Moving '+part+' minus Static total')
            if j == 0: ax.set_ylabel(region.replace('_', ' ')+'\n$\\Delta R_{uv}/U_\\infty^2$')
            if i == 1: ax.set_xlabel('$x/D$')
    legend(fig, CASES[1:])
    fig.supxlabel('Negative difference: more downward fluctuating momentum flux. Static total includes all unforced fluctuations.\nOpen/dotted: 10-50% region coverage; <10% omitted. All values retained in CSV.', fontsize=9)
    save_figure(fig, output, 'uv_changes_from_static')


def plot_maps(stations, output, u_inf):
    images = {}
    for station, (coords, fields, common, bins) in stations.items():
        z, y, x = coords
        wz = clipped_widths(cell_edges(z), (-.05, .05))[:, None, None]
        denominator = np.sum(wz*common, axis=0)
        xvalid = (x >= min(bins)*.1) & (x <= (max(bins)+1)*.1)
        # Require at least half the requested 0.1D central slab at each pixel.
        valid = (denominator >= .05) & xvalid[None, :]
        for case, maps in fields.items():
            for part in ('total', 'coherent', 'residual'):
                values = maps[part+'_uv']
                result = np.divide(np.sum(np.where(common, values, 0.)*wz, axis=0), denominator,
                                   out=np.full(denominator.shape, np.nan), where=denominator > 0)/u_inf**2
                result[~valid] = np.nan
                images[station, case, part] = result
    maximum = max(np.nanmax(np.abs(v)) for (s, c, p), v in images.items() if c != 'Static' or p == 'total')
    fig, axes = plt.subplots(5, 3, figsize=(14, 11), sharex=True, sharey=True, layout='constrained')
    for i, case in enumerate(CASES):
        for j, part in enumerate(('total', 'coherent', 'residual')):
            ax = axes[i, j]
            if case == 'Static' and part != 'total':
                ax.text(.5, .5, 'No platform phase reference', transform=ax.transAxes, ha='center')
            else:
                for station, (coords, _, _, _) in stations.items():
                    mesh = ax.pcolormesh(coords[2], coords[1], images[station, case, part],
                                         cmap='RdBu_r', vmin=-maximum, vmax=maximum, shading='nearest', rasterized=True)
            ax.axhline(.5, color='.3', lw=.6, ls=':')
            ax.set_ylim(-.08, .68)
            if i == 0: ax.set_title(part.capitalize())
            if j == 0: ax.set_ylabel(LABELS[case]+'\n$y/D$')
            if i == 4: ax.set_xlabel('$x/D$')
    fig.colorbar(mesh, ax=axes, shrink=.7, label='$R_{uv}/U_\\infty^2$ (signed)')
    fig.suptitle('Vertical Reynolds shear stress | central slab $|z/D|<0.05$')
    fig.supxlabel('Shared five-case support; minimum 50% central-slab coverage. Dotted line: nominal upper blade tip.', fontsize=9)
    save_figure(fig, output, 'uv_maps')


def plot_diagnostics(rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout='constrained')
    specs = [('harmonic_uv', 'Uniform-cycle first-harmonic covariance', '$R^{(1)}_{uv}/U_\\infty^2$'),
             ('harmonic_alignment_uv', 'Amplitude-weighted phase alignment', '$\\langle A_u A_v\\cos\\Delta\\phi\\rangle/\\langle A_u A_v\\rangle$'),
             ('coherent_uv', 'All phase-bin waveform content', '$R^{coh}_{uv}/U_\\infty^2$'),
             ('coverage_fraction', 'Shared spatial coverage', 'Supported / requested volume')]
    for ax, (key, title, ylabel) in zip(axes.flat, specs):
        for case in CASES[1:]:
            if key == 'coverage_fraction' and case != 'SurgeLF': continue
            for station in sorted({r['station_D'] for r in rows}):
                segment = [r for r in rows if r['case']==case and r['region']=='upper_band' and r['station_D']==station]
                if key == 'coverage_fraction':
                    ax.plot([r['x_D'] for r in segment], [r[key] for r in segment], color='.3', marker='s', markersize=3)
                else:
                    supported_curve(ax, segment, [r[key] for r in segment], case)
        ax.axhline(0, color='.5', lw=.7)
        ax.set(title=title, ylabel=ylabel)
        ax.grid(alpha=.18)
    axes[0, 1].set_ylim(-1.05, 1.05)
    axes[1, 1].set_ylim(0, 1.05)
    for ax in axes[-1]: ax.set_xlabel('$x/D$')
    legend(fig, CASES[1:])
    fig.supxlabel('Upper band: $0.35<y/D<0.65$, $|z/D|<0.2$. Open/dotted: 10-50% coverage; <10% omitted.\nPhase alignment is not a significance test, especially where harmonic amplitudes are weak.', fontsize=9)
    save_figure(fig, output, 'uv_harmonic_diagnostics')
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    for region in REGIONS:
        for station in sorted({r['station_D'] for r in rows}):
            segment = [r for r in rows if r['case']=='Static' and r['region']==region and r['station_D']==station]
            ax.plot([r['x_D'] for r in segment], [r['coverage_fraction'] for r in segment],
                    color=f'C{list(REGIONS).index(region)}', label=region if station==min(r['station_D'] for r in rows) else None)
    ax.set(xlabel='$x/D$', ylabel='Supported / requested volume', ylim=(0, 1.05), title='Common spatial coverage by integration region')
    ax.legend(ncol=4); ax.grid(alpha=.2)
    save_figure(fig, output, 'coverage')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output-folder', type=Path, required=True)
    parser.add_argument('--u-inf', type=float, default=4.)
    parser.add_argument('--pod-run', default='pod_energy_valid90')
    args = parser.parse_args(argv)
    if not np.isfinite(args.u_inf) or args.u_inf <= 0: parser.error('Require positive U_inf')
    groups = discover(args.root, args.pod_run, CASES, [1.625])
    args.output_folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    rows, stations, audit = [], {}, []
    for station, group in sorted(groups.items()):
        loaded = {}
        for case in CASES:
            # References may be regenerated outside the read-only data tree.
            _, _, reference_meta = load_maps(group[case])
            source = Path(reference_meta['source'])
            cache = args.output_folder/'native'/f'{case}_{station:g}D.h5'
            loaded[case] = native_statistics(source, group[case], cache)
            with h5py.File(cache) as f:
                audit.append(dict(case=case, station_D=station, checks=json.loads(f.attrs['checks_json']),
                                  provenance=json.loads(f.attrs['provenance_json'])))
        coords, fields, common, bins = align_station(loaded)
        if not bins or not common.any(): raise ValueError('No common comparison support')
        stations[station] = coords, fields, common, bins
        rows.extend(reduce_station(station, coords, fields, common, bins, args.u_inf))
        with h5py.File(args.output_folder/f'aligned_{station:g}D.h5', 'w') as f:
            f['common_support'] = common
            for axis, values in zip('zyx', coords): f[axis+'_D'] = values
            for case, maps in fields.items():
                group_out = f.create_group(case)
                for key, values in maps.items(): group_out.create_dataset(key, data=values, compression='gzip')
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(args.output_folder/'shear_profiles.csv', [{k:r.get(k, np.nan) for k in keys} for r in rows])
    plot_profiles(rows, args.output_folder)
    plot_profiles(rows, args.output_folder, 'uw')
    plot_changes(rows, args.output_folder)
    plot_maps(stations, args.output_folder, args.u_inf)
    plot_diagnostics(rows, args.output_folder)
    manifest = dict(cases=list(CASES), excluded_stations_D=[1.625], u_inf=args.u_inf, regions_D=REGIONS,
                    display_min_coverage=DISPLAY_MIN_COVERAGE, display_solid_coverage=DISPLAY_SOLID_COVERAGE,
                    coordinate_convention='x/u streamwise, y/v vertical, z/w lateral; no component swapping',
                    method='Population covariance with shared valid-vector samples; count-weighted phase-bin decomposition. '
                    'Reference support and energies checked. Linear alignment onto cropped Static grid without extrapolation. '
                    'All five case masks intersected. Clipped volume weights; 0.1D slabs, one geometric slab trimmed per end. '
                    'Static phase decomposition undefined. Positive/negative stresses preserved.',
                    limitations='Descriptive in-sample estimates, no confidence intervals or causality claim. Residual includes '
                    'measurement noise, unresolved periodic content and unforced coherent structures. Existing interpolated '
                    'samples included as in reference analysis. Fixed upper band is not a tracked shear-layer boundary. '
                    'Lateral windows cover only the measured inner wake, not its outer lateral shear layer. '
                    'Uniform-cycle harmonic covariance differs from observed-count phase covariance. Support varies downstream.',
                    sources=audit)
    (args.output_folder/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Saved figures and {len(rows)} profile rows: {args.output_folder.resolve()}', flush=True)


if __name__ == '__main__':
    main()
