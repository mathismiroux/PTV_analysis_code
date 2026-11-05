"""Fixed-support spatial sensitivity and moving-block uncertainty for PTV stresses.

Uses native covariance caches for all-slab sensitivity. For uncertainty, rereads
one preselected slab per station and refits the phase partition in each draw.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import plot_reynolds_shear_stresses as base

REGIONS = dict(base.REGIONS,
    upper_narrow={'y': (.4, .6), 'z': (-.1, .1)},
    upper_lower={'y': (.25, .45), 'z': (-.2, .2)},
    core_narrow={'y': (0., .15), 'z': (-.1, .1)})
FIELDS = tuple(p+'_'+q for p in ('total', 'coherent', 'residual') for q in ('uv', 'uw'))
STATIONS = (1., 2.25, 3.5, 4.75)


def save_rows(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    base.write_csv(path, [{k: r.get(k, np.nan) for k in keys} for r in rows])


def interpolation_matrix(source, target):
    """Tensor-product map with exactly the weights used by align_axis."""
    matrices = []
    for src, dst in zip(source, target):
        if dst.min() < src.min() or dst.max() > src.max():
            raise ValueError('Extrapolation forbidden')
        hi = np.clip(np.searchsorted(src, dst, side='right'), 1, len(src)-1)
        lo = hi-1
        w = (dst-src[lo])/(src[hi]-src[lo])
        rows = np.repeat(np.arange(len(dst)), 2)
        matrix = sparse.csr_matrix((np.column_stack((1-w, w)).ravel(),
            (rows, np.column_stack((lo, hi)).ravel())), shape=(len(dst), len(src)))
        matrix.eliminate_zeros()
        matrices.append(matrix)
    return sparse.kron(sparse.kron(matrices[0], matrices[1]), matrices[2], format='csr')


def load_station(folder, station, cases=None):
    loaded = {}
    for case in base.CASES if cases is None else cases:
        path = folder/'native'/f'{case}_{station:g}D.h5'
        with h5py.File(path) as f:
            provenance = json.loads(f.attrs['provenance_json'])
            for key in ('source', 'reference'):
                if base.fingerprint(Path(provenance[key]['path'])) != provenance[key]:
                    raise ValueError(f'Stale native cache: {path}')
            loaded[case] = ([f[a+'_D'][:] for a in 'zyx'],
                {k: f[k][:] for k in f if not k.endswith('_D')},
                json.loads(f.attrs['metadata_json']))
    return loaded


def station_design(loaded, station):
    coords, fields, common, bins = base.align_station(loaded)
    masks = {}
    for case, (native_coords, maps, _) in loaded.items():
        values, valid = maps['total_uv'], maps['support'].copy()
        for axis, (src, dst) in enumerate(zip(native_coords, coords)):
            values, valid = base.align_axis(values, valid, src, dst, axis)
        masks[case] = valid & np.isfinite(values)
    np.testing.assert_array_equal(np.logical_and.reduce(list(masks.values())), common)
    groups = {'five_case': tuple(base.CASES)}
    groups.update({f'Static_{c}': ('Static', c) for c in base.CASES if c != 'Static'})
    groups['SurgeLF_PitchLF'] = ('SurgeLF', 'PitchLF')
    group_masks = {name: np.logical_and.reduce([masks[c] for c in cases])
                   for name, cases in groups.items()}
    edges = [base.cell_edges(c) for c in coords]
    # Choose closest retained slab centre, ties resolved upstream, before looking
    # at the stress or its uncertainty. Identical x interval for every mask/case.
    selected_bin = min(bins, key=lambda b: (round(abs((b+.5)*.1-station), 10), b))
    rows, coverage_rows, designs = [], [], []
    for region, bounds in REGIONS.items():
        area = (base.clipped_widths(edges[0], bounds['z'])[:, None] *
                base.clipped_widths(edges[1], bounds['y'])[None, :])
        requested = np.prod([hi-lo for lo, hi in bounds.values()])*.1
        for b in bins:
            volume = area[:, :, None]*base.clipped_widths(edges[2], (b*.1, (b+1)*.1))[None, None]
            identity = dict(station_D=station, x_D=(b+.5)*.1, region=region)
            support_sets = dict(group_masks)
            support_sets.update({f'individual_{c}': m for c, m in masks.items()})
            support_sets.update({f'without_{c}': np.logical_and.reduce([m for k, m in masks.items() if k != c])
                                 for c in base.CASES})
            for name, mask in support_sets.items():
                coverage_rows.append(dict(identity, mask=name,
                    coverage_fraction=float((volume*mask).sum()/requested),
                    supported_voxels=int(np.count_nonzero(mask & (volume > 0)))))
            for name, cases in groups.items():
                weights = volume*group_masks[name]
                denom = weights.sum()
                coverage = float(denom/requested)
                for case in cases:
                    row = dict(identity, mask=name, case=case, coverage_fraction=coverage)
                    for key in FIELDS:
                        row[key] = base.weighted_mean(fields[case][key], volume, group_masks[name])/16
                    rows.append(row)
                if b == selected_bin and denom > 0:
                    designs.append(dict(identity, mask=name, cases=cases,
                        coverage_fraction=coverage, weights=weights.ravel()/denom))
    return coords, fields, masks, groups, designs, rows, coverage_rows


def moving_block_counts(n, length, replicates, seed):
    """Non-circular moving blocks, truncated to original number of time units."""
    if not 1 <= length <= n:
        raise ValueError('Invalid block length')
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n-length+1, (replicates, int(np.ceil(n/length))))
    indices = (starts[..., None]+np.arange(length)).reshape(replicates, -1)[:, :n]
    counts = np.zeros((replicates, n))
    np.add.at(counts, (np.arange(replicates)[:, None], indices), 1)
    return counts


def cycle_statistics(source, meta, selected, cache):
    """Per temporal unit/phase/voxel sufficient statistics, shifted for precision.

    Motion cases use complete forcing cycles. Static uses 0.1 s time units so
    bootstrap blocks can match either LF or HF physical durations. Phase bins
    retain the original floating-point assignment used by the energy estimator.
    """
    provenance = dict(source=base.fingerprint(source), version=1, metadata=meta)
    if cache.exists():
        with h5py.File(cache) as f:
            if json.loads(f.attrs['provenance_json']) != provenance:
                raise ValueError(f'Stale cycle cache: {cache}')
            np.testing.assert_array_equal(f['selected'][:], selected)
            return tuple(f[k][:] for k in ('counts', 'sums', 'products'))
    freq = meta['frequency_hz']
    unit_frequency = freq or 10.
    nb = meta['phase_bins'] if freq else 1
    with h5py.File(source) as f:
        times = f['t'][:].astype(float)
        dt = np.median(np.diff(times))
        # Small tolerance handles float32 time encoding at exact cycle boundaries.
        unit = np.floor((times-times[0])*unit_frequency+1e-5).astype(int)
        nc = int(unit.max()+1)
        expected = 1/(unit_frequency*dt)
        if not np.all(np.abs(np.bincount(unit)-expected) < 1.01):
            raise ValueError('Partial or irregular temporal units need explicit treatment')
        if freq and abs((times[0]*freq+meta['phase_offset']/(2*np.pi)) % 1) > 1e-5:
            raise ValueError('Record must start at cycle boundary for this analysis')
        counts = np.zeros((nc, nb, len(selected)))
        sums = np.zeros((3, nc, nb, len(selected)))
        products = np.zeros((2, nc, len(selected)))
        ijk = np.unravel_index(selected, f['u'].shape[1:])
        slices = tuple(slice(int(a.min()), int(a.max())+1) for a in ijk)
        crop_shape = tuple(s.stop-s.start for s in slices)
        local = np.ravel_multi_index(tuple(a-s.start for a, s in zip(ijk, slices)), crop_shape)
        offset = None
        for start in range(0, len(times), 250):
            stop = min(start+250, len(times))
            selector = (slice(start, stop),)+slices
            data = np.stack([f[k][selector].reshape(stop-start, -1)[:, local] for k in 'uvw'])
            valid = np.all(np.isfinite(data), axis=0)
            for i, k in enumerate('uvw'):
                for attr in ('_FillValue', 'missing_value'):
                    for value in np.asarray(f[k].attrs.get(attr, [])).ravel():
                        valid &= data[i] != value
            if meta['zero_invalid']:
                valid &= np.any(data != 0, axis=0)
            if meta['exclude_filled']:
                valid &= ~f['filled_mask'][selector].reshape(stop-start, -1)[:, local].astype(bool)
            if offset is None:
                offset = np.where(valid[0][None], data[:, 0], 0.)
            shifted = np.where(valid[None], data-offset[:, None], 0.)
            phase = 2*np.pi*(freq or 0)*times[start:stop]+meta['phase_offset']
            bins = np.minimum(np.floor(np.mod(phase, 2*np.pi)*nb/(2*np.pi)).astype(int), nb-1)
            units = unit[start:stop]
            for c in np.unique(units):
                take = units == c
                cnt, sm = base.group_sums(shifted[:, take], valid[take], bins[take], nb)
                counts[c] += cnt
                sums[:, c] += sm
                for j in range(2):
                    products[j, c] += np.sum(shifted[0, take]*shifted[j+1, take], axis=0)
            if stop % 1000 == 0:
                print(f'  {source.parent.name}: slab read {stop}/{len(times)}', flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix('.partial.h5')
    with h5py.File(temporary, 'w') as f:
        f.attrs['provenance_json'] = json.dumps(provenance)
        for name, value in [('selected', selected), ('counts', counts), ('sums', sums), ('products', products)]:
            f.create_dataset(name, data=value, compression='gzip', compression_opts=1)
    temporary.replace(cache)
    return counts, sums, products


def resampled_partition(counts, sums, products, multiplicities, spatial_weights, periodic):
    """Refit per-voxel means and phase means, then integrate on fixed support.

    Result shape (draw, region/mask, partition, uv/uw). Each multiplicity row
    resamples the WHOLE spatial field together, preserving spatial dependence.
    Empty resampled phase bins have zero observed weight, as in the in-sample
    estimator; empty whole records invalidate every affected spatial average.
    """
    draws, nc = multiplicities.shape
    nb, nv = counts.shape[1:]
    if sums.shape != (3, nc, nb, nv) or products.shape != (2, nc, nv):
        raise ValueError('Inconsistent sufficient statistics')
    result = np.zeros((draws, len(spatial_weights), 3, 2))
    for start in range(0, nv, 64):
        sl = slice(start, min(start+64, nv))
        size = sl.stop-sl.start
        c = (multiplicities @ counts[:, :, sl].reshape(nc, -1)).reshape(draws, nb, size)
        n = c.sum(axis=1)
        if np.any(n <= 0):
            raise ValueError('Bootstrap emptied a voxel on fixed support')
        s = [(multiplicities @ sums[j, :, :, sl].reshape(nc, -1)).reshape(draws, nb, size)
             for j in range(3)]
        mean = [a.sum(axis=1)/n for a in s]
        weight = spatial_weights[:, sl].T
        for j in range(2):
            p = multiplicities @ products[j, :, sl]
            total = p/n-mean[0]*mean[j+1]
            result[:, :, 0, j] += total @ weight
            if periodic:
                between = np.sum(np.divide(s[0]*s[j+1], c, out=np.zeros_like(c), where=c > 0), axis=1)/n
                coherent = between-mean[0]*mean[j+1]
                result[:, :, 1, j] += coherent @ weight
                result[:, :, 2, j] += (total-coherent) @ weight
    if not periodic:
        result[:, :, 1:] = np.nan
    return result/16.


def bootstrap_station(loaded, coords, designs, station, out, replicates, seed):
    """Cache reduced bootstrap draws, retaining independent case resampling."""
    draws_by_case, point_by_case = {}, {}
    for ci, case in enumerate(base.CASES):
        native_coords, maps, meta = loaded[case]
        indices = [i for i, d in enumerate(designs) if case in d['cases']]
        interp = interpolation_matrix(native_coords, coords)
        all_weights = np.stack([interp.T @ designs[i]['weights'] for i in indices])
        selected = np.flatnonzero(np.any(all_weights > 0, axis=0))
        weights = all_weights[:, selected]
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-13)
        if not np.all(maps['support'].ravel()[selected]):
            raise ValueError('Weight transpose includes unsupported native voxel')
        path = out/'draws'/f'{case}_{station:g}D.h5'
        source = Path(meta['source'])
        provenance = dict(source=base.fingerprint(source), version=1, replicates=replicates,
                          seed=seed, regions=REGIONS, indices=indices,
                          design=[{k: v for k, v in designs[i].items() if k != 'weights'} for i in indices])
        if path.exists():
            # Reduced draws depend on the phase/validity estimator as well as
            # the velocity file. Validate the retained sufficient-statistic
            # provenance even when no raw samples need to be read again.
            with h5py.File(out/'cycles'/f'{case}_{station:g}D.h5') as cached:
                expected_provenance = dict(source=base.fingerprint(source), version=1, metadata=meta)
                if json.loads(cached.attrs['provenance_json']) != expected_provenance:
                    raise ValueError(f'Stale estimator settings for {path}')
                np.testing.assert_array_equal(cached['selected'][:], selected)
            with h5py.File(path) as f:
                if json.loads(f.attrs['provenance_json']) != json.loads(json.dumps(provenance)):
                    raise ValueError(f'Stale draw cache {path}')
                np.testing.assert_array_equal(f['weights'][:], weights)
                point = f['point'][:]
                draws = {k: f['draws/'+k][:] for k in f['draws']}
            print(f'{case} {station:g}D: reused draws', flush=True)
        else:
            print(f'{case} {station:g}D: {len(selected)} native voxels, {len(indices)} averages', flush=True)
            stats = cycle_statistics(source, meta, selected, out/'cycles'/f'{case}_{station:g}D.h5')
            nc = len(stats[0])
            point = resampled_partition(*stats, np.ones((1, nc)), weights, case != 'Static')[0]
            expected = np.stack([weights @ np.nan_to_num(maps[k].ravel()[selected]) for k in FIELDS], axis=1).reshape(len(indices), 3, 2)/16
            if case == 'Static':
                expected[:, 1:] = np.nan
            np.testing.assert_allclose(point, expected, rtol=1e-8, atol=2e-12, equal_nan=True)
            draws = {}
            for frequency in ((2., 5.) if case == 'Static' else (meta['frequency_hz'],)):
                for length in (1, 2, 4):
                    units = int(round(length*10/frequency)) if case == 'Static' else length
                    multiplicities = moving_block_counts(nc, units, replicates,
                        np.random.SeedSequence([seed, int(station*100), ci, int(frequency), length]))
                    draws[f'f{frequency:g}_L{length}'] = resampled_partition(
                        *stats, multiplicities, weights, case != 'Static')
                    print(f'  {case}: bootstrap {length} cycles ({length/frequency:g}s) done', flush=True)
            del stats
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.partial.h5')
            with h5py.File(temporary, 'w') as f:
                f.attrs['provenance_json'] = json.dumps(provenance)
                f['indices'] = indices
                f['weights'] = weights
                f['point'] = point
                for key, value in draws.items():
                    f.create_dataset('draws/'+key, data=value, compression='gzip')
            temporary.replace(path)
        point_by_case[case] = {i: point[j] for j, i in enumerate(indices)}
        draws_by_case[case] = {i: {k: v[:, j] for k, v in draws.items()} for j, i in enumerate(indices)}
    rows = []
    for i, design in enumerate(designs):
        identity = {k: v for k, v in design.items() if k not in ('weights', 'cases')}
        for case in design['cases']:
            for key, values in draws_by_case[case][i].items():
                frequency, length = float(key.split('_')[0][1:]), int(key.split('_')[1][1:])
                for part, label in enumerate(('total', 'coherent', 'residual')):
                    if case == 'Static' and part:
                        continue
                    for j, pair in enumerate(('uv', 'uw')):
                        samples = values[:, part, j]
                        lo, hi = np.quantile(samples, [.025, .975])
                        rows.append(dict(identity, comparison=case, quantity=label+'_'+pair,
                            block_cycles=length, reference_frequency_hz=frequency,
                            block_seconds=length/frequency, estimate=point_by_case[case][i][part, j],
                            low95=lo, high95=hi, bootstrap_median=float(np.median(samples)),
                            excludes_zero=bool(lo > 0 or hi < 0), replicates=replicates))
        contrasts = []
        if 'Static' in design['cases']:
            contrasts += [(c, 'Static') for c in design['cases'] if c != 'Static']
        if all(c in design['cases'] for c in ('SurgeLF', 'PitchLF')):
            contrasts += [('PitchLF', 'SurgeLF')]
        for a, b in contrasts:
            for key, values in draws_by_case[a][i].items():
                frequency, length = float(key.split('_')[0][1:]), int(key.split('_')[1][1:])
                other = draws_by_case[b][i][key]
                for part, label in enumerate(('total', 'coherent', 'residual')):
                    if b == 'Static' and part == 1:
                        continue
                    other_part = 0 if b == 'Static' else part
                    for j, pair in enumerate(('uv', 'uw')):
                        samples = values[:, part, j]-other[:, other_part, j]
                        lo, hi = np.quantile(samples, [.025, .975])
                        quantity = label+'_'+pair+('_minus_static_total' if b == 'Static' and part else '')
                        rows.append(dict(identity, comparison=a+' minus '+b, quantity=quantity,
                            block_cycles=length, reference_frequency_hz=frequency,
                            block_seconds=length/frequency,
                            estimate=point_by_case[a][i][part, j]-point_by_case[b][i][other_part, j],
                            low95=lo, high95=hi, bootstrap_median=float(np.median(samples)),
                            excludes_zero=bool(lo > 0 or hi < 0), replicates=replicates))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-folder', type=Path, default=Path('outputs/figures/reynolds_shear_stresses'))
    parser.add_argument('--output-folder', type=Path, default=Path('outputs/figures/reynolds_shear_stresses/robustness'))
    parser.add_argument('--replicates', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20260927)
    parser.add_argument('--spatial-only', action='store_true')
    args = parser.parse_args()
    args.output_folder.mkdir(parents=True, exist_ok=True)
    sensitivity, coverage, uncertainty, station_data = [], [], [], []
    for station in STATIONS:
        loaded = load_station(args.input_folder, station)
        coords, fields, masks, groups, designs, rows, coverage_rows = station_design(loaded, station)
        sensitivity.extend(rows)
        coverage.extend(coverage_rows)
        station_data.append((station, loaded, coords, designs))
        print(f'{station:g}D: spatial design complete; bootstrap x/D={designs[0]["x_D"]:g}', flush=True)
    save_rows(args.output_folder/'spatial_sensitivity.csv', sensitivity)
    save_rows(args.output_folder/'support_diagnostics.csv', coverage)
    manifest = dict(regions_D=REGIONS, stations_D=STATIONS, replicates=args.replicates, seed=args.seed,
        uncertainty_complete=False,
        normalization_Uinf_m_s=4., block_cycles=[1, 2, 4],
        bootstrap_slab_centres_D=[d[3][0]['x_D'] for d in station_data],
        spatial_grid='Same Static-grid coordinates cropped to all-case geometric overlap for every mask',
        estimator='Per-voxel count-weighted covariance and phase partition refitted in every draw',
        uncertainty='Pointwise percentile intervals of independent within-record moving-block resamples',
        limitations=['Not experiment-to-experiment reproducibility', 'Not simultaneous confidence bands',
                    'No measurement-systematic or interpolation uncertainty',
                    'Spatial coverage remains fixed; missing region is not reconstructed',
                    'In-sample phase-fit bias is not corrected by this bootstrap'])
    (args.output_folder/'manifest.json').write_text(json.dumps(manifest, indent=2))
    if not args.spatial_only:
        with threadpool_limits(limits=2):
            for station, loaded, coords, designs in station_data:
                uncertainty.extend(bootstrap_station(loaded, coords, designs, station,
                    args.output_folder, args.replicates, args.seed))
                save_rows(args.output_folder/'uncertainty.csv', uncertainty)
        manifest['uncertainty_complete'] = True
        (args.output_folder/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Completed.', flush=True)


if __name__ == '__main__':
    main()
