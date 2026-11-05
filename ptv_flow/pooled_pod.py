"""Equal-case-weight full-field POD on a prepared common spatial support."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np

from .pod import cell_widths, plot_pod
from .pod_support import axis_map, fingerprint, interpolate_axis, load_spatial_mask
from .pod_spectra import analyze_pod_file, calculate_spectra


def aligned_blocks(src, coords, exclude_filled=False, zero_invalid=False):
    """Read aligned time chunks once; retain vector validity at every corner."""
    maps = {k: axis_map(src[k][:], coords[k]) for k in 'zyx'}
    nt = src['u'].shape[0]
    chunk = src['u'].chunks[0] if src['u'].chunks else 64
    step = min(chunk, max(1, 20_000_000 // int(np.prod(src['u'].shape[1:]))))
    for start in range(0, nt, step):
        stop = min(start + step, nt)
        # Keep native float32 precision until summation. This also permits reading
        # a whole compressed time chunk without excessive working memory.
        data = np.stack([src[k][start:stop] for k in 'uvw'])
        valid = np.all(np.isfinite(data), axis=0)
        for ic, k in enumerate('uvw'):
            for attr in ('_FillValue', 'missing_value'):
                for value in np.asarray(src[k].attrs.get(attr, [])).ravel():
                    valid &= data[ic] != value
        if zero_invalid:
            valid &= np.any(data != 0, axis=0)
        if exclude_filled:
            if 'filled_mask' not in src:
                raise ValueError('exclude_filled requires filled_mask')
            valid &= src['filled_mask'][start:stop] == 0
        for axis, k in enumerate('zyx', start=2):
            if not np.array_equal(src[k][:], coords[k]):
                data, valid = interpolate_axis(data, valid, maps[k], axis)
        yield start, stop, data, valid


def spatial_pod(matrix, modes=100, oversampling=15, iterations=4, seed=0, block=256):
    """matrix=(samples, weighted spatial DOFs), including sqrt(case/sample weight).

    Stream C @ Q without forming C. Return an orthonormal Ritz basis, its
    eigenvalues, exact trace and relative residuals against the full covariance.
    """
    ns, nd = matrix.shape
    if modes < 1 or oversampling < 0 or iterations < 0:
        raise ValueError('Invalid solver settings')
    rank = min(modes + oversampling, ns, nd)
    q = np.linalg.qr(np.random.default_rng(seed).standard_normal((nd, rank)), mode='reduced')[0]

    def action(basis):
        result = np.zeros_like(basis)
        for start in range(0, ns, block):
            a = np.asarray(matrix[start:start + block], dtype=float)
            result += a.T @ (a @ basis)
        return result

    for iteration in range(iterations + 1):
        print(f'  covariance subspace pass {iteration + 1}/{iterations + 1}', flush=True)
        q = np.linalg.qr(action(q), mode='reduced')[0]
    cq = action(q)
    small = q.T @ cq
    ev, rot = np.linalg.eigh((small + small.T) / 2)
    total = sum(float(np.sum(np.asarray(matrix[s:s + block], dtype=float)**2))
                for s in range(0, ns, block))
    if not np.isfinite(total) or total <= 0:
        raise ValueError('No finite nonzero fluctuation energy')
    order = np.argsort(ev)[::-1]
    order = order[ev[order] > total * 1e-12][:modes]
    ev, rot = ev[order], rot[:, order]
    basis = q @ rot
    residuals = np.linalg.norm(cq @ rot - basis * ev, axis=0) / ev
    for k in range(len(ev)):
        if basis[np.argmax(np.abs(basis[:, k])), k] < 0:
            basis[:, k] *= -1
    return basis, ev, total, residuals


def validate_group(group, settings):
    path = Path(group['mask_file'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != group['mask_sha256']:
        raise ValueError('Prepared mask hash changed')
    if len({c['case'] for c in group['cases']}) != len(group['cases']):
        raise ValueError('Duplicate case')
    expected = {s['path']: s for s in group['sources']}
    if {c['source'] for c in group['cases']} != set(expected):
        raise ValueError('Case membership differs from mask sources')
    coords = support = None
    for case in group['cases']:
        if fingerprint(case['source']) != expected[case['source']]:
            raise ValueError(f'Source changed: {case["source"]}')
        coords, support, _ = load_spatial_mask(path, case['source'],
            settings['min_valid_fraction'], settings['exclude_filled'], settings['zero_invalid'])
        with h5py.File(case['source']) as f:
            t = f['t'][:].astype(float)
            if len(t) != case['snapshots']:
                raise ValueError('Snapshot count differs from plan')
            # Validate sampling before an expensive solve. No inter-case time alignment.
            calculate_spectra(t, np.zeros((len(t), 1)))
    return coords, support


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_group(group, settings, output, scratch_root=None, make_plots=True):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output exists: {output}')
    coords, support = validate_group(group, settings)
    cases = group['cases']
    nk, nv = len(cases), int(support.sum())
    ns = sum(c['snapshots'] for c in cases)
    scratch_root = Path(scratch_root or output.parent).resolve()
    scratch_root.mkdir(parents=True, exist_ok=True)
    required = ns * nv * 3 * 4
    if shutil.disk_usage(scratch_root).free < required * 1.2 + 1_000_000_000:
        raise ValueError(f'Insufficient scratch space for {required / 1e9:.2f} GB matrix')
    output.mkdir(parents=True)
    shutil.copyfile(group['mask_file'], output / 'common_mask.npz')
    volumes = (cell_widths(coords['z'])[:, None, None] * cell_widths(coords['y'])[None, :, None]
               * cell_widths(coords['x'])[None, None, :])
    weights = np.where(support, volumes / volumes[support].sum(), 0)
    sqrtw = np.sqrt(np.tile(weights[support], 3))
    records = []
    with tempfile.TemporaryDirectory(prefix='pooled_pod_', dir=scratch_root) as temp:
        matrix = np.memmap(Path(temp) / 'matrix.dat', dtype='float32', mode='w+', shape=(ns, 3 * nv))
        try:
            offset = 0
            for case in cases:
                nt = case['snapshots']
                print(f'{group["distance_d"]:g}D {case["case"]}: reading {nt} snapshots', flush=True)
                counts = np.zeros(nv, dtype=np.int64)
                sums = np.zeros((3, nv))
                with h5py.File(case['source']) as src:
                    t = src['t'][:].astype(float)
                    for start, stop, data, valid in aligned_blocks(src, coords,
                            settings['exclude_filled'], settings['zero_invalid']):
                        keep = valid[:, support]
                        compact = data[:, :, support]
                        counts += keep.sum(axis=0)
                        sums += np.where(keep[None], compact, 0).sum(axis=1, dtype=np.float64)
                        matrix[offset + start:offset + stop] = np.where(keep[None], compact, np.nan).transpose(1, 0, 2).reshape(stop-start, -1)
                        print(f'  read {stop}/{nt}', flush=True)
                if np.any(counts < max(2, int(np.ceil(settings['min_valid_fraction'] * nt)))):
                    raise ValueError('Prepared mask no longer meets completeness threshold')
                if fingerprint(case['source']) not in group['sources']:
                    raise ValueError('Source changed while reading')
                mean = (sums / counts[None]).ravel()
                scale = 1 / np.sqrt(nk * nt)
                total = 0.
                for start in range(offset, offset + nt, 256):
                    stop = min(start + 256, offset + nt)
                    a = np.asarray(matrix[start:stop], dtype=float) - mean
                    a = np.nan_to_num(a, nan=0.) * sqrtw
                    total += float(np.sum(a*a)) / nt
                    matrix[start:stop] = a * scale
                records.append(dict(case=case['case'], source=case['source'], t=t,
                    mean=mean.reshape(3, nv), valid_fraction=counts / nt,
                    start=offset, stop=offset + nt, scale=scale, total_variance=total))
                offset += nt
            matrix.flush()
            print(f'{group["distance_d"]:g}D: solving {matrix.shape}, equal weights for {nk} cases', flush=True)
            basis, eigenvalues, total, residuals = spatial_pod(matrix, **{
                k: settings[k] for k in ('modes', 'oversampling', 'iterations', 'seed')})
            orth_error = float(np.max(np.abs(basis.T @ basis - np.eye(len(eigenvalues)))))
            for record in records:
                nt = len(record['t'])
                coeff = np.empty((nt, len(eigenvalues)))
                residual_energy = 0.
                for start in range(record['start'], record['stop'], 256):
                    stop = min(start + 256, record['stop'])
                    a = np.asarray(matrix[start:stop], dtype=float) / record['scale']
                    projected = a @ basis
                    coeff[start-record['start']:stop-record['start']] = projected
                    residual_energy += float(np.sum((a - projected @ basis.T)**2)) / nt / 2
                record['coefficients'] = coeff
                record['modal_variance'] = np.mean(coeff**2, axis=0)
                record['residual_energy'] = residual_energy
        finally:
            matrix.flush()
            matrix._mmap.close()
    pooled_variances = np.mean([r['modal_variance'] for r in records], axis=0)
    consistency = float(np.max(np.abs(pooled_variances - eigenvalues)) / total)
    if orth_error > 1e-8 or consistency > 1e-6:
        raise ValueError('Numerical orthogonality/energy consistency check failed')
    summary = dict(distance_d=group['distance_d'], cases=[r['case'] for r in records],
        sources=group['sources'], settings=settings, retained_voxels=nv,
        target_voxels=int(support.size), spatial_coverage=float(support.mean()),
        saved_modes=len(eigenvalues), total_fluctuation_energy=total/2,
        saved_energy_fraction=float(eigenvalues.sum()/total),
        max_relative_eigen_residual=float(residuals.max()), orthogonality_max_error=orth_error,
        pooled_modal_energy_consistency_error=consistency,
        method='randomized spatial covariance subspace POD, full instantaneous fields',
        case_weighting='equal cases; equal snapshots within each case; no energy normalization',
        mean_policy='each case mean from valid aligned vectors',
        missing_policy='remaining missing vectors replaced with case voxel mean (zero fluctuation)',
        spatial_weighting='cell volume / retained common volume',
        case_coefficient_note='shared mode order; coefficients need not be uncorrelated within individual cases',
        energy_caution='energies and spectra describe mean-imputed fields on common support',
        numerical_note='eigenpairs approximate; inspect per-mode residuals, especially high-order modes')
    shape = support.shape
    with h5py.File(output / 'pod.h5', 'w') as dst:
        dst.attrs['metadata_json'] = json.dumps(summary)
        for k, v in coords.items():
            dst[k] = v
        for k, v in dict(support=support, spatial_weight=weights, eigenvalue=eigenvalues,
                energy_fraction=eigenvalues/total, cumulative_energy_fraction=np.cumsum(eigenvalues)/total,
                relative_eigen_residual=residuals).items():
            dst[k] = v
        spatial = (basis / sqrtw[:, None]).reshape(3, nv, -1)
        for ic, key in enumerate('uvw'):
            full = np.full((len(eigenvalues), *shape), np.nan)
            full[:, support] = spatial[ic].T
            dst.create_dataset('mode_' + key, data=full, compression='gzip')
        case_summary = []
        for record in records:
            label = record['case']
            g = dst.create_group('cases/' + label)
            variance, fulltotal = record['modal_variance'], record['total_variance']
            fraction = variance / fulltotal if fulltotal > 0 else np.zeros_like(variance)
            meta = dict(source=record['source'], case=label, shared_basis='../../pod.h5',
                total_fluctuation_energy=fulltotal/2, saved_energy_fraction=float(fraction.sum()),
                residual_energy=record['residual_energy'], case_weight=1/nk,
                missing_policy=summary['missing_policy'], modal_order='pooled energy order, not per-case eigenvalue order')
            g.attrs['metadata_json'] = json.dumps(meta)
            for key, value in dict(t=record['t'], temporal_coefficients=record['coefficients'],
                    modal_variance=variance, energy_fraction=fraction,
                    cumulative_energy_fraction=np.cumsum(fraction),
                    coefficient_covariance=record['coefficients'].T @ record['coefficients']/len(record['t']),
                    pooled_mode_energy_share=np.divide(variance/nk, eigenvalues)).items():
                g[key] = value
            vf = np.full(shape, np.nan)
            vf[support] = record['valid_fraction']
            g['valid_fraction'] = vf
            for ic, key in enumerate('uvw'):
                avg = np.full(shape, np.nan)
                avg[support] = record['mean'][ic]
                g.create_dataset('mean_' + key, data=avg, compression='gzip')
            folder = output / 'cases' / label
            folder.mkdir(parents=True)
            with h5py.File(folder / 'pod.h5', 'w') as view:
                view.attrs['metadata_json'] = json.dumps(meta)
                for key in (*coords, 'support', 'spatial_weight', 'mode_u', 'mode_v', 'mode_w'):
                    view[key] = h5py.ExternalLink('../../pod.h5', '/' + key)
                for key in g:
                    view[key] = h5py.ExternalLink('../../pod.h5', '/cases/' + label + '/' + key)
            rows = [dict(mode=i+1, energy=variance[i]/2, case_energy_fraction=fraction[i],
                cumulative_case_energy_fraction=fraction[:i+1].sum(),
                pooled_mode_energy_share=variance[i]/nk/eigenvalues[i]) for i in range(len(variance))]
            write_csv(folder / 'modal_energy.csv', rows)
            write_csv(folder / 'coefficients.csv', [dict(time=t, **{
                f'mode_{i+1:03d}': v for i, v in enumerate(a)}) for t, a in zip(record['t'], record['coefficients'])])
            (folder / 'summary.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
            case_summary.append(dict(case=label, snapshots=len(record['t']),
                total_energy=fulltotal/2, saved_energy_fraction=float(fraction.sum()),
                residual_energy=record['residual_energy'],
                retained_mean_completeness=float(record['valid_fraction'].mean())))
    write_csv(output / 'modal_energy.csv', [dict(mode=i+1, eigenvalue=eigenvalues[i],
        energy=eigenvalues[i]/2, energy_fraction=eigenvalues[i]/total,
        cumulative_energy_fraction=eigenvalues[:i+1].sum()/total,
        relative_eigen_residual=residuals[i]) for i in range(len(eigenvalues))])
    write_csv(output / 'case_comparison.csv', case_summary)
    summary['case_results'] = case_summary
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if make_plots:
        plot_pod(output)
        plot_comparison(output)
        for record in records:
            folder = output / 'cases' / record['case']
            print(f'{group["distance_d"]:g}D {record["case"]}: saving spectra', flush=True)
            analyze_pod_file(folder / 'pod.h5', folder / 'spectra')
    return summary


def plot_comparison(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with h5py.File(Path(output) / 'pod.h5') as f:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for label, g in f['cases'].items():
            v = g['modal_variance'][:]
            x = np.arange(1, len(v)+1)
            axes[0].semilogy(x, np.maximum(v/2, 1e-30), label=label)
            axes[1].plot(x, g['cumulative_energy_fraction'][:]*100, label=label)
        axes[0].set(xlabel='Shared mode', ylabel='Modal energy (velocity units squared)')
        axes[1].set(xlabel='Number of shared modes', ylabel='Case energy captured (%)', ylim=(0, 100))
        for ax in axes:
            ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(Path(output) / 'case_comparison.png', dpi=180)
        plt.close(fig)
