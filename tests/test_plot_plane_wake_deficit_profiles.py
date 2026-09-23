from __future__ import annotations

import subprocess
import sys

import h5py
import numpy as np

from scripts.plot_plane_wake_deficit_profiles import load_plane_wake_profile


def _write_mean(path, label, x_values, y_values, z_values, u_values):
    path.parent.mkdir(parents=True)
    u = np.asarray(u_values, dtype=np.float64)
    with h5py.File(path, "w") as h5:
        h5.attrs["label"] = label
        h5.attrs["u_inf"] = 4.0
        h5.create_dataset("x", data=np.asarray(x_values, dtype=np.float32))
        h5.create_dataset("y", data=np.asarray(y_values, dtype=np.float32))
        h5.create_dataset("z", data=np.asarray(z_values, dtype=np.float32))
        h5.create_dataset("u_mean", data=u)


def test_plane_profile_excludes_zero_values(tmp_path):
    mean_file = tmp_path / "Static_1D__b64" / "mean.nc"
    _write_mean(
        mean_file,
        "Static_1D__b64",
        [0.0],
        [0.0, 1.0],
        [0.0],
        [[[0.0], [2.0]]],
    )

    profile = load_plane_wake_profile(
        mean_file,
        plane_axis="z",
        plane_value=0.0,
        axis_coordinate=0.0,
        rotor_diameter=1.0,
        invalid_samples="zero-or-nan",
        u_inf=None,
    )

    assert np.isnan(profile.wake_deficit[0])
    assert profile.wake_deficit[1] == 0.5
    assert profile.valid.tolist() == [False, True]


def test_plot_plane_wake_deficit_profiles_writes_outputs(tmp_path):
    mean_root = tmp_path / "means"
    _write_mean(
        mean_root / "Static_1D__b64" / "mean.nc",
        "Static_1D__b64",
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        np.full((2, 2, 2), 3.0),
    )
    _write_mean(
        mean_root / "Surge_1D__b64" / "mean.nc",
        "Surge_1D__b64",
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        np.full((2, 2, 2), 2.0),
    )
    output = tmp_path / "figures" / "plane_profiles_001"

    subprocess.run(
        [
            sys.executable,
            "scripts/plot_plane_wake_deficit_profiles.py",
            str(mean_root),
            "--output-folder",
            str(output),
            "--plane-axis",
            "z",
            "--plane-value",
            "0",
            "--rotor-y",
            "0",
            "--rotor-diameter",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert (output / "plane_z0_wake_deficit_profiles.png").exists()
    manifest = output / "plane_z0_wake_deficit_profiles.csv"
    data_csv = output / "plane_z0_wake_deficit_profiles_data.csv"
    assert manifest.exists()
    assert data_csv.exists()
    assert "Surge_1D__b64" in manifest.read_text(encoding="utf-8")
    assert "coordinate_over_d" in data_csv.read_text(encoding="utf-8")


def test_plot_plane_wake_deficit_profiles_refuses_existing_output_folder(tmp_path):
    mean_root = tmp_path / "means"
    _write_mean(
        mean_root / "Static_1D__b64" / "mean.nc",
        "Static_1D__b64",
        [0.0],
        [0.0],
        [0.0],
        [[[3.0]]],
    )
    output = tmp_path / "figures" / "plane_profiles_001"
    output.mkdir(parents=True)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/plot_plane_wake_deficit_profiles.py",
            str(mean_root),
            "--output-folder",
            str(output),
            "--rotor-y",
            "0",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "Refusing to use existing output folder" in (result.stdout + result.stderr)


def test_two_planes_excludes_distance_and_records_sampling(tmp_path):
    import csv, json
    root = tmp_path / "means"
    for case in ("Static", "SurgeLF"):
        for distance in (1, 1.625, 2.25, 3.5, 4.75):
            u = np.broadcast_to(np.array([1., 2., 3., 4.]), (2, 2, 4))
            _write_mean(root / f"{case}_{distance:g}D" / "mean.nc", f"{case}_{distance:g}D",
                        [10., 13., 16., 19.], [0., 1.], [0., 1.], u)
    output = tmp_path / "plots"
    subprocess.run([sys.executable, "scripts/plot_plane_wake_deficit_profiles.py", str(root),
                    "--output-folder", str(output), "--rotor-y", "0", "--two-planes",
                    "--exclude-1-625d"], check=True, capture_output=True, text=True)
    with (output / "plane_z0_wake_deficit_profiles.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16
    assert {row["distance_label"] for row in rows} == {"1D", "2.25D", "3.5D", "4.75D"}
    for row in rows:
        expected = 13 if float(row["x_fraction"]) < 0.5 else 16
        assert float(row["x_used"]) == float(row["x_requested"]) == expected
    with (output / "plane_z0_wake_deficit_profiles_data.csv").open() as stream:
        data = list(csv.DictReader(stream))
    for row in data:
        assert float(row["wake_deficit"]) == (0.5 if float(row["x_fraction"]) < 0.5 else 0.25)
    run = json.loads((output / "plane_z0_wake_deficit_profiles_run.json").read_text())
    assert run["options"]["two_planes"] is True
