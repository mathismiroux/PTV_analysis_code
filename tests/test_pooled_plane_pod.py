import json
from argparse import Namespace

import h5py
import numpy as np
import pytest

from ptv_flow.pod_support import fingerprint
from scripts.pooled_plane_pod import run


def setup(tmp_path, missing=False):
    rng = np.random.default_rng(51)
    maskdir = tmp_path / "mask"
    maskdir.mkdir()
    planes, groups, expected = [], [], []
    for station in (1., 2.):
        xs = np.array([0., 1., 2.]) + station * 10
        positions = xs[0] + np.array([.4, .6, .8]) * 2
        planes.extend(dict(station_D=station, fraction_from_upstream=p, plane_x_D=x/1200)
                      for p, x in zip((.4, .6, .8), positions))
        cases, sources = [], []
        for case, nt, amplitude in (("Static", 12, 1), ("SurgeLF", 18, 3)):
            values = rng.normal(size=(3, nt, 2, 2, 3)) * amplitude
            if missing:
                values[:, :, 0, 0, :] = np.nan
            source = tmp_path / f"{case}_{station}.h5"
            with h5py.File(source, "w") as f:
                f["x"], f["y"], f["z"] = xs, [0., 1.], [0., 1.]
                f["t"] = np.arange(nt)/20
                for ic, key in enumerate("uvw"):
                    f[key] = values[ic]
            sources.append(fingerprint(source))
            cases.append(dict(case=case, source=str(source), snapshots=nt))
            for x in positions:
                hi = np.searchsorted(xs, x)
                alpha = (x-xs[hi-1])/(xs[hi]-xs[hi-1])
                v = ((1-alpha)*values[..., hi-1]+alpha*values[..., hi]).transpose(1, 0, 2, 3)
                if missing:
                    v = v[:, :, np.array([[False, True], [True, True]])]
                v = v.reshape(nt, -1)
                expected.append((v-v.mean(axis=0))/np.sqrt(v.shape[1]/3))
        groups.append(dict(distance_d=station, cases=cases, sources=sources))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(groups=groups, settings=dict(
        min_valid_fraction=.5, exclude_filled=False, zero_invalid=False))))
    (maskdir / "coverage.json").write_text(json.dumps(dict(planes=planes, cases=["Static", "SurgeLF"])))
    np.savez(maskdir / "plane_support.npz", z=np.array([0., 1.])/1200,
             y=np.array([0., 1.])/1200, common=np.ones((2, 2), bool),
             plane_x_D=[p["plane_x_D"] for p in planes])
    args = Namespace(plan=plan, mask_dir=maskdir, output=tmp_path/"result",
                     scratch=None, modes=12, iterations=2, oversampling=2,
                     seed=0, mask_policy="strict", check_inputs=False)
    return args, expected


def test_exact_covariance_projection_and_protection(tmp_path):
    args, expected = setup(tmp_path)
    run(args)
    exact = sum(x.T @ x/len(x) for x in expected)/len(expected)
    with h5py.File(args.output/"pod.h5") as f:
        np.testing.assert_allclose(f["eigenvalue"][:], np.linalg.eigvalsh(exact)[::-1], rtol=2e-6)
        support = f["support"][:]
        basis = np.concatenate([f["mode_"+k][:][:, support] for k in "uvw"], axis=1).T/2
        for group in f["datasets"].values():
            m = json.loads(group.attrs["metadata_json"])
            case_index = 0 if m["case"] == "Static" else 1
            plane_index = (.4, .6, .8).index(m["fraction_from_upstream"])
            index = (int(m["station_D"])-1)*6 + case_index*3 + plane_index
            np.testing.assert_allclose(group["temporal_coefficients"][:] @ basis.T,
                                       expected[index], atol=1e-6)
    with pytest.raises(FileExistsError):
        run(args)


def test_completeness_strict_and_explicit_shrink(tmp_path):
    args, expected = setup(tmp_path, missing=True)
    with pytest.raises(ValueError, match="candidate points fail"):
        run(args)
    assert json.loads((args.output/"manifest.json").read_text())["removed_points"] == 1
    args.output = tmp_path/"shrink"
    args.mask_policy = "shrink"
    run(args)
    with h5py.File(args.output/"pod.h5") as f:
        assert f["support"][:].sum() == 3
        exact = sum(x.T @ x/len(x) for x in expected)/len(expected)
        np.testing.assert_allclose(f["eigenvalue"][:], np.linalg.eigvalsh(exact)[::-1], rtol=2e-6)
