from __future__ import annotations

import subprocess
import sys

import h5py
import numpy as np

from scripts.plot_integrated_wake_deficit import integrated_wake_deficit


def test_saved_combined_run_integrates_case_deficit_without_original_volumes(tmp_path):
    import csv
    import json
    from scripts.plot_integrated_wake_deficit import load_radial_run_integrals

    data = tmp_path / "combined_data.csv"
    with data.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_key", "source_path", "x_over_d",
                                                    "r_over_d", "case_deficit", "plotted_value"])
        writer.writeheader()
        for x, samples in [(1, [0.2, 0.6]), (2, [0.2, np.nan])]:
            for r, value in zip([0.125, 0.375], samples):
                writer.writerow(dict(case_key="SurgeLF", source_path="missing/mean.nc",
                                     x_over_d=x, r_over_d=r, case_deficit=value,
                                     plotted_value="nan"))
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps({"status": "complete",
        "options": {"rotor_diameter": 4, "radial_bin_width": 1},
        "inputs": [{"path": "missing/mean.nc", "label": "SurgeLF_1D"}],
        "outputs": [{"case_key": "combined", "data_csv": "old/location/combined_data.csv"}]}))
    values, _, _ = load_radial_run_integrals(run_path)
    assert len(values) == 2
    assert np.isclose(values[0].wake_deficit, 0.5)
    assert values[0].valid_points is None
    assert np.isnan(values[1].wake_deficit)
    assert values[1].valid_radial_bins == 1


def _write_mean(path, label, x_values, y_values, z_values, u_values, vector_count=None):
    path.parent.mkdir(parents=True)
    u = np.asarray(u_values, dtype=np.float64)
    with h5py.File(path, "w") as h5:
        h5.attrs["label"] = label
        h5.attrs["u_inf"] = 4.0
        h5.attrs["input_shape_time_z_y_x"] = (4, *u.shape)
        h5.create_dataset("x", data=np.asarray(x_values, dtype=np.float32))
        h5.create_dataset("y", data=np.asarray(y_values, dtype=np.float32))
        h5.create_dataset("z", data=np.asarray(z_values, dtype=np.float32))
        h5.create_dataset("u_mean", data=u)
        h5.create_dataset("v_mean", data=np.ones_like(u))
        h5.create_dataset("w_mean", data=np.ones_like(u))
        if vector_count is not None:
            h5.create_dataset(
                "vector_count",
                data=np.asarray(vector_count, dtype=np.uint32),
            )


def test_integrated_wake_deficit_averages_valid_cross_plane(tmp_path):
    mean_file = tmp_path / "Static_1D" / "mean.nc"
    _write_mean(
        mean_file,
        "Static_1D",
        [0.0],
        [0.0, 1.0],
        [0.0, 1.0],
        [[[2.0], [4.0]], [[0.0], [3.0]]],
        vector_count=[[[4], [4]], [[4], [2]]],
    )

    result = integrated_wake_deficit(
        mean_file,
        axis_y=0.0,
        axis_z=0.0,
        integration_radius=None,
        invalid_samples="zero-or-nan",
        require_all_components=False,
        min_valid_fraction=0.75,
        u_inf=None,
    )

    assert result.valid_points == 2
    assert result.wake_deficit == 0.25


def test_plot_integrated_wake_deficit_writes_plot_and_csv(tmp_path):
    mean_root = tmp_path / "means"
    _write_mean(
        mean_root / "Static_1D" / "mean.nc",
        "Static_1D",
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        np.full((2, 2, 2), 3.0),
    )
    _write_mean(
        mean_root / "SurgeLF_1D" / "mean.nc",
        "SurgeLF_1D",
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        np.full((2, 2, 2), 2.0),
    )
    _write_mean(
        mean_root / "SurgeLF_1D_z0" / "mean.nc",
        "SurgeLF_1D_z0",
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        np.full((2, 2, 2), 1.0),
    )
    output = tmp_path / "figures"

    subprocess.run(
        [
            sys.executable,
            "scripts/plot_integrated_wake_deficit.py",
            "--crop-fraction", "0",
            str(mean_root),
            "--output-folder",
            str(output),
            "--rotor-y",
            "0",
            "--rotor-z",
            "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert (output / "integrated_wake_deficit.png").exists()
    csv_path = output / "integrated_wake_deficit.csv"
    text = csv_path.read_text(encoding="utf-8")
    assert "Static_1D" in text
    assert "SurgeLF_1D" in text
    assert "SurgeLF_1D_z0" not in text


def test_annular_weighting_matches_paper_and_checks_coverage():
    from scripts.plot_integrated_wake_deficit import reduce_cross_plane
    # Outer samples r=1 and r=2 have annular weights pi and 3*pi.
    deficit = np.array([[0.9, 0.2, 0.6]])
    kwargs = dict(y=np.array([0., 1., 2.]), z=np.array([0.]), axis_y=0., axis_z=0.,
                  integration_radius=2., z_plane=None, averaging="rotor-profile",
                  rotor_side="upper", min_rotor_area_fraction=1.)
    result = reduce_cross_plane(deficit, np.ones_like(deficit, dtype=bool), **kwargs)
    assert np.isclose(result[0], 0.5)
    assert result[4] == 1
    valid = np.array([[True, True, False]])
    assert np.isnan(reduce_cross_plane(deficit, valid, **kwargs)[0])
    kwargs["min_rotor_area_fraction"] = 0.25
    partial = reduce_cross_plane(deficit, valid, **kwargs)
    assert np.isclose(partial[0], 0.2)
    assert partial[4] == 0.25


def test_integrated_crop_before_reduction(tmp_path):
    from scripts.plot_integrated_wake_deficit import integrated_wake_deficit_slices
    path = tmp_path / "Static_1D" / "mean.nc"
    u = np.zeros((11, 11, 11))
    u[1:-1, 1:-1, 1:-1] = 3.
    _write_mean(path, "Static_1D", np.arange(11), np.arange(11), np.arange(11), u)
    values = integrated_wake_deficit_slices(
        path, axis_y=5, axis_z=5, integration_radius=None, invalid_samples="nan",
        require_all_components=False, min_valid_fraction=0, u_inf=None,
        rotor_diameter=10, min_plane_valid_fraction=0, edge_slices_to_drop=0,
        z_plane=None, crop_fraction=0.1)
    assert len(values) == 9
    assert [v.x_used for v in values] == list(range(1, 10))
    assert all(v.wake_deficit == 0.25 and v.valid_points == 81 for v in values)


def test_rotor_cli_writes_manifest_and_velocity(tmp_path):
    import json, csv
    path = tmp_path / "Static_1D" / "mean.nc"
    _write_mean(path, "Static_1D", np.arange(11), np.arange(11), np.arange(11),
                np.full((11, 11, 11), 3.))
    output = tmp_path / "figures"
    subprocess.run([sys.executable, "scripts/plot_integrated_wake_deficit.py", str(path),
                    "--output-folder", str(output), "--rotor-y", "5", "--rotor-z", "5",
                    "--rotor-diameter", "8", "--all-x-slices", "--averaging", "rotor-annular",
                    "--radial-bin-width", "1", "--quantity", "velocity"], check=True, capture_output=True, text=True)
    manifest = json.loads((output / "integrated_wake_deficit_run.json").read_text())
    assert manifest["options"]["crop_fraction"] == 0.1
    assert manifest["options"]["averaging"] == "rotor-annular"
    with (output / "integrated_wake_deficit.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    assert all(float(row["normalized_velocity"]) == 0.75 for row in rows)
    assert all(float(row["rotor_area_fraction"]) == 1 for row in rows)


def test_rotor_lower_profile_interpolates_tip_without_extrapolating():
    from scripts.plot_integrated_wake_deficit import reduce_cross_plane
    kwargs = dict(y=np.array([-3., -1., 0., 1.]), z=np.array([0.]), axis_y=0., axis_z=0.,
                  integration_radius=2., z_plane=None, averaging="rotor-profile",
                  rotor_side="lower", min_rotor_area_fraction=1.)
    deficit = np.array([[0.8, 0.2, 0.1, 0.9]])
    result = reduce_cross_plane(deficit, np.ones_like(deficit, dtype=bool), **kwargs)
    # Interpolated tip is 0.5; weights for r=1,2 are 1:3.
    assert np.isclose(result[0], (0.2 + 3 * 0.5) / 4)
    kwargs["integration_radius"] = 4.
    result = reduce_cross_plane(deficit, np.ones_like(deficit, dtype=bool), **kwargs)
    assert np.isnan(result[0])
    assert np.isclose(result[4], 9 / 16)


def test_radial_bin_integration_requires_every_bin():
    from scripts.plot_radial_wake_deficit import RadialWakeVolume
    from scripts.plot_integrated_wake_deficit import integrate_radial_bins
    from pathlib import Path
    volume = RadialWakeVolume("Static", "1D", 1, "Static_1D", Path("mean.nc"),
                              np.array([1., 2., 3.]), np.array([0.5, 1.5]),
                              np.array([[0.2, np.nan, 0.2], [0.6, 0.6, 0.6]]),
                              np.array([[1, 0, 1], [1, 1, 0]]))
    means, fractions, bins, counts, required = integrate_radial_bins(volume, 2., 1.)
    np.testing.assert_allclose(means, [0.5, np.nan, np.nan], equal_nan=True)
    assert required == 2
    np.testing.assert_array_equal(bins, [2, 1, 1])
    # A radial extent shorter than the rotor radius rejects all x positions.
    assert np.isnan(integrate_radial_bins(volume, 3., 1.)[0]).all()
    # Partial last annulus uses its clipped area, not the squared centre radius.
    assert np.isclose(integrate_radial_bins(volume, 1.5, 1.)[0][0],
                      (0.2 + 1.25 * 0.6) / 2.25)


def test_rotor_annular_uses_volume_even_when_central_profile_is_missing(tmp_path):
    from scripts.plot_integrated_wake_deficit import integrated_wake_deficit_slices
    path = tmp_path / "Static_1D" / "mean.nc"
    u = np.full((11, 11, 11), 3.)
    u[5, :, :] = np.nan
    _write_mean(path, "Static_1D", np.arange(11), np.arange(-5, 6), np.arange(-5, 6), u)
    values = integrated_wake_deficit_slices(
        path, axis_y=0, axis_z=0, integration_radius=4.5, invalid_samples="nan",
        require_all_components=False, min_valid_fraction=0, u_inf=None,
        rotor_diameter=9, min_plane_valid_fraction=1, edge_slices_to_drop=0,
        z_plane=None, crop_fraction=0.1, averaging="rotor-annular", radial_bin_width=1.5)
    assert len(values) == 9
    assert all(np.isclose(v.wake_deficit, 0.25) for v in values)
    assert all(v.valid_radial_bins == v.required_radial_bins == 3 for v in values)
