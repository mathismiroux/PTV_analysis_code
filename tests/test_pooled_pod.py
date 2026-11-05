import hashlib
import json

import h5py
import numpy as np
import pytest

from ptv_flow.pooled_pod import aligned_blocks, run_group, spatial_pod, validate_group
from ptv_flow.pod_support import fingerprint, read_aligned_plane
from ptv_flow.pod_spectra import analyze_pod_file


def fixture(tmp_path):
    coords = dict(z=np.array([0., 1.]), y=np.array([0., 1.]), x=np.array([0., 1.]))
    support = np.ones((2, 2, 2), dtype=bool)
    support[1, 1, 1] = False
    cases, sources, expected = [], [], []
    rng = np.random.default_rng(3)
    for label, nt, amplitude in [('SurgeLF', 16, 1.), ('Static', 32, 3.)]:
        path = tmp_path / (label + '_1D') / 'interpolated_velocity.nc'
        path.parent.mkdir()
        values = rng.normal(size=(nt, 3, 2, 2, 2)) * amplitude + 10 * amplitude
        values[:nt//2, :, 0, 0, 0] = np.nan
        values[:, :, 1, 1, 1] = np.nan
        compact = values[:, :, support]
        mean = np.nanmean(compact, axis=0)
        x = np.nan_to_num(compact-mean).reshape(nt, -1) / np.sqrt(support.sum())
        expected.append(x)
        with h5py.File(path, 'w') as f:
            for key, v in coords.items():
                f[key] = v
            f['t'] = np.arange(nt) / 20
            for ic, k in enumerate('uvw'):
                f[k] = values[:, ic]
        sources.append(fingerprint(path))
        cases.append(dict(case=label, source=str(path.resolve()), snapshots=nt))
    settings = dict(min_valid_fraction=.5, exclude_filled=False, zero_invalid=False,
                    modes=21, oversampling=3, iterations=2, seed=0)
    mask = tmp_path / 'mask.npz'
    metadata = dict(sources=sources, **{k: settings[k] for k in
                    ('min_valid_fraction', 'exclude_filled', 'zero_invalid')})
    np.savez(mask, **coords, support=support, metadata_json=json.dumps(metadata))
    group = dict(distance_d=1., mask_file=str(mask),
        mask_sha256=hashlib.sha256(mask.read_bytes()).hexdigest(), sources=sources, cases=cases)
    return group, settings, expected


def test_equal_case_weights_full_reconstruction_and_spectral_views(tmp_path, monkeypatch):
    group, settings, matrices = fixture(tmp_path)
    output = tmp_path / 'pooled'
    summary = run_group(group, settings, output, make_plots=False)
    exact = sum(x.T @ x / len(x) / len(matrices) for x in matrices)
    ev = np.linalg.eigvalsh(exact)[::-1]
    assert summary['total_fluctuation_energy'] == pytest.approx(np.trace(exact)/2, rel=1e-6)
    with h5py.File(output / 'pod.h5') as f:
        np.testing.assert_allclose(f['eigenvalue'][:], ev, rtol=2e-6, atol=1e-7)
        assert f['relative_eigen_residual'][:].max() < 1e-10
    for case, x in zip(group['cases'], matrices):
        with h5py.File(output / 'cases' / case['case'] / 'pod.h5') as f:
            support = f['support'][:]
            basis = np.concatenate([f['mode_'+k][:][:, support] for k in 'uvw'], axis=1).T / np.sqrt(support.sum())
            coeff = f['temporal_coefficients'][:]
            np.testing.assert_allclose(coeff @ basis.T, x, atol=3e-6)
            np.testing.assert_allclose(basis.T @ basis, np.eye(len(ev)), atol=1e-10)
            np.testing.assert_allclose(f['modal_variance'][:], np.mean(coeff**2, axis=0))
            assert f['valid_fraction'][0, 0, 0] == .5
            assert np.isnan(f['mode_u'][:, 1, 1, 1]).all()
            assert np.sum(f['energy_fraction'][:]) == pytest.approx(1., abs=1e-6)
    monkeypatch.setattr('ptv_flow.pod_spectra.plot_spectra', lambda *args: None)
    folder = output / 'cases' / 'SurgeLF'
    spectra = analyze_pod_file(folder/'pod.h5', folder/'spectra')
    assert spectra['forcing_frequency_hz'] == 2
    assert spectra['parseval_max_absolute_error'] < 1e-12
    with pytest.raises(FileExistsError):
        run_group(group, settings, output, make_plots=False)


def test_stale_source_rejected(tmp_path):
    group, settings, _ = fixture(tmp_path)
    with h5py.File(group['cases'][0]['source'], 'a') as f:
        f.attrs['changed'] = True
    with pytest.raises(ValueError, match='Source changed'):
        validate_group(group, settings)


def test_randomized_solver_low_rank():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(30, 3)) @ rng.normal(size=(3, 50))
    basis, ev, total, residuals = spatial_pod(x, modes=3, iterations=2)
    np.testing.assert_allclose(x @ basis @ basis.T, x, atol=1e-11)
    np.testing.assert_allclose(ev, np.linalg.svd(x, compute_uv=False)[:3]**2, rtol=1e-12)
    assert total == pytest.approx(np.sum(x*x))
    assert residuals.max() < 1e-12


def test_chunk_alignment_matches_existing_reader(tmp_path):
    source = tmp_path / 'velocity.nc'
    rng = np.random.default_rng(5)
    with h5py.File(source, 'w') as f:
        for k in 'zyx':
            f[k] = np.arange(3, dtype=float)
        for k in 'uvw':
            v = rng.normal(size=(8, 3, 3, 3)).astype('float32')
            v[2, 1, 1, 1] = np.nan
            f.create_dataset(k, data=v, chunks=(4, 3, 3, 3))
    with h5py.File(source) as f:
        coords = {k: np.array([0., .5, 1., 1.5, 2.]) for k in 'zyx'}
        chunks = list(aligned_blocks(f, coords))
        values = np.concatenate([r[2] for r in chunks], axis=1)
        validity = np.concatenate([r[3] for r in chunks], axis=0)
        for iz in range(5):
            reference, valid = read_aligned_plane(f, iz, coords)
            np.testing.assert_array_equal(validity[:, iz], valid)
            np.testing.assert_allclose(values[:, :, iz], reference, equal_nan=True)
