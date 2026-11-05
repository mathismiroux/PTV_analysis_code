from __future__ import annotations

import subprocess
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from scripts.plot_radial_wake_deficit import (
    discover_radial_mean_files,
    radial_average_wake_deficit,
)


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


def test_radial_wake_deficit_excludes_zero_values(tmp_path):
    mean_file = tmp_path / "Static_1D__b64" / "mean.nc"
    _write_mean(
        mean_file,
        "Static_1D__b64",
        [0.0],
        [0.0, 1.0],
        [0.0],
        [[[0.0], [2.0]]],
    )

    volume = radial_average_wake_deficit(
        mean_file,
        axis_y=0.0,
        axis_z=0.0,
        radial_bin_width=2.0,
        invalid_samples="zero-or-nan",
        require_all_components=False,
        min_valid_fraction=0.0,
        u_inf=None,
        crop_fraction=0,
    )

    assert volume.counts[0, 0] == 1
    assert volume.wake_deficit[0, 0] == 0.5


def test_magnitude_deficit_uses_all_mean_components(tmp_path):
    path = tmp_path / "Static_1D" / "mean.nc"
    _write_mean(path, "Static_1D", [0], [0, 1, 2], [0], [[[2], [2], [2]]])
    with h5py.File(path, "r+") as h5:
        h5["v_mean"][:] = [[[2], [np.nan], [2]]]
        h5["w_mean"][:] = [[[1], [1], [1]]]
        h5.create_dataset("u_count", data=[[[4], [4], [4]]])
        h5.create_dataset("v_count", data=[[[4], [4], [1]]])
        h5.create_dataset("w_count", data=[[[4], [4], [4]]])
    volume = radial_average_wake_deficit(
        path, axis_y=0, axis_z=0, radial_bin_width=5,
        invalid_samples="nan", require_all_components=False,
        min_valid_fraction=0.5, u_inf=None, crop_fraction=0,
        velocity_mode="magnitude")
    assert volume.counts[0, 0] == 1
    assert volume.wake_deficit[0, 0] == 0.25


def test_radial_wake_deficit_applies_min_valid_fraction(tmp_path):
    mean_file = tmp_path / "Static_1D" / "mean.nc"
    _write_mean(
        mean_file,
        "Static_1D",
        [0.0],
        [0.0, 1.0],
        [0.0],
        [[[2.0], [4.0]]],
        vector_count=[[[2], [4]]],
    )

    volume = radial_average_wake_deficit(
        mean_file,
        axis_y=0.0,
        axis_z=0.0,
        radial_bin_width=2.0,
        invalid_samples="nan",
        require_all_components=False,
        min_valid_fraction=0.75,
        u_inf=None,
        crop_fraction=0,
    )

    assert volume.counts[0, 0] == 1
    assert volume.wake_deficit[0, 0] == 0.0


def test_plot_radial_wake_deficit_writes_plot_and_manifest(tmp_path):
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
        mean_root / "Static_1.625D__b64" / "mean.nc",
        "Static_1.625D__b64",
        [0.5, 1.5],
        [0.0, 1.0],
        [0.0, 1.0],
        np.full((2, 2, 2), 2.0),
    )
    output = tmp_path / "figures" / "radial_001"

    subprocess.run(
        [
            sys.executable,
            "scripts/plot_radial_wake_deficit.py",
            "--crop-fraction",
            "0",
            str(mean_root),
            "--output-folder",
            str(output),
            "--rotor-y",
            "0",
            "--rotor-z",
            "0",
            "--radial-bin-width",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    run = json.loads((output / "radial_wake_deficit_run.json").read_text())
    assert run["status"] == "complete"
    assert run["options"]["crop_fraction"] == 0
    assert run["options"]["rotor_diameter"] == 1200
    assert run["inputs"][0]["u_inf"] == 4
    assert run["inputs"][0]["u_inf_source"] == "mean.nc attribute"
    assert Path(run["outputs"][0]["plot"]).exists()
    assert "--crop-fraction" in run["argv"]
    assert len(run["script_sha256"]) == 64
    assert (output / "Static_radial_wake_deficit.png").exists()
    manifest = output / "Static_radial_wake_deficit.csv"
    assert manifest.exists()
    text = manifest.read_text(encoding="utf-8")
    assert "nan" in text
    assert "contour_step" in text
    assert "contour_label_step" in text
    assert "Static_1D__b64" in text
    assert "Static_1.625D__b64" in text
    data_csv = output / "Static_radial_wake_deficit_data.csv"
    assert data_csv.exists()
    assert "radial_distance" in data_csv.read_text(encoding="utf-8")


def test_discover_radial_mean_files_adds_same_case_sibling_distances(tmp_path):
    mean_root = tmp_path / "means"
    static_1d = mean_root / "Static_1D" / "mean.nc"
    static_2d = mean_root / "Static_2D" / "mean.nc"
    surge_1d = mean_root / "SurgeLF_1D" / "mean.nc"
    static_z0 = mean_root / "Static_2D_z0" / "mean.nc"
    _write_mean(
        static_1d,
        "Static_1D",
        [0.0],
        [0.0, 1.0],
        [0.0],
        [[[3.0], [3.0]]],
    )
    _write_mean(
        static_2d,
        "Static_2D",
        [0.0],
        [0.0, 1.0],
        [0.0],
        [[[2.0], [2.0]]],
    )
    _write_mean(
        surge_1d,
        "SurgeLF_1D",
        [0.0],
        [0.0, 1.0],
        [0.0],
        [[[1.0], [1.0]]],
    )
    _write_mean(
        static_z0,
        "Static_2D_z0",
        [0.0],
        [0.0, 1.0],
        [0.0],
        [[[4.0], [4.0]]],
    )

    paths = discover_radial_mean_files(
        [mean_root / "Static_1D"],
        include_sibling_distances=True,
    )

    assert paths == [static_1d, static_2d]


def test_discover_radial_mean_files_can_include_z0_distances(tmp_path):
    mean_root = tmp_path / "means"
    surge_475d = mean_root / "SurgeLF_4.75D" / "mean.nc"
    surge_475d_z0 = mean_root / "SurgeLF_4.75D_z0" / "mean.nc"
    for path in (surge_475d, surge_475d_z0):
        _write_mean(
            path,
            path.parent.name,
            [0.0],
            [0.0, 1.0],
            [0.0],
            [[[3.0], [3.0]]],
        )

    default_paths = discover_radial_mean_files(
        [mean_root],
        include_sibling_distances=True,
    )
    included_paths = discover_radial_mean_files(
        [mean_root],
        include_sibling_distances=True,
        exclude_patterns=(),
    )

    assert default_paths == [surge_475d]
    assert included_paths == [surge_475d, surge_475d_z0]


def test_plot_radial_wake_deficit_uses_suffix_in_existing_output_folder(tmp_path):
    mean_root = tmp_path / "means"
    _write_mean(
        mean_root / "Static_1D__b64" / "mean.nc",
        "Static_1D__b64",
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        np.full((2, 2, 2), 3.0),
    )
    output = tmp_path / "figures" / "radial_001"
    output.mkdir(parents=True)
    (output / "Static_radial_wake_deficit.png").write_text(
        "existing plot", encoding="utf-8"
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/plot_radial_wake_deficit.py",
            "--crop-fraction",
            "0",
            str(mean_root),
            "--output-folder",
            str(output),
            "--rotor-y",
            "0",
            "--rotor-z",
            "0",
            "--radial-bin-width",
            "0.5",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert (output / "Static_radial_wake_deficit.png").read_text(
        encoding="utf-8"
    ) == "existing plot"
    assert (output / "Static_radial_wake_deficit_001.png").exists()
    assert (output / "Static_radial_wake_deficit_001.csv").exists()
    assert (output / "Static_radial_wake_deficit_001_data.csv").exists()


def test_crop_discards_edges_before_averaging(tmp_path):
    path = tmp_path / "Static_1D" / "mean.nc"
    u = np.zeros((11, 11, 11))
    u[1:-1, 1:-1, 1:-1] = 3.0
    _write_mean(path, "Static_1D", np.arange(11), np.arange(11), np.arange(11), u)
    volume = radial_average_wake_deficit(
        path, axis_y=5, axis_z=5, radial_bin_width=20,
        invalid_samples="nan", require_all_components=False,
        min_valid_fraction=0, u_inf=None,
    )
    np.testing.assert_array_equal(volume.x, np.arange(1, 10))
    np.testing.assert_allclose(volume.wake_deficit, 0.25)
    np.testing.assert_array_equal(volume.counts, np.full((1, 9), 45))


def test_radial_average_excludes_below_nacelle_before_averaging(tmp_path):
    path = tmp_path / "Static_1D" / "mean.nc"
    # Deliberately unequal y/z coordinates ensure the vertical axis is used.
    _write_mean(path, "Static_1D", [0], [9, 10, 11], [-2, 2],
                [[[1], [2], [4]], [[1], [2], [4]]])
    options = dict(axis_y=10, axis_z=0, radial_bin_width=5,
                   invalid_samples="nan", require_all_components=False,
                   min_valid_fraction=0, u_inf=None, crop_fraction=0)
    upper = radial_average_wake_deficit(path, **options)
    assert upper.counts[0, 0] == 4
    assert upper.wake_deficit[0, 0] == 0.25
    full = radial_average_wake_deficit(path, **options, include_below_nacelle=True)
    assert full.counts[0, 0] == 6
    np.testing.assert_allclose(full.wake_deficit[0, 0], 5 / 12)


def test_exclude_distance_and_nondimensional_csv(tmp_path):
    import csv

    for distance in ("1", "1.625"):
        _write_mean(tmp_path / f"Static_{distance}D" / "mean.nc",
                    f"Static_{distance}D", np.arange(11) * 120,
                    np.arange(11) * 120, np.arange(11) * 120,
                    np.full((11, 11, 11), 3.0))
    output = tmp_path / "plots"
    subprocess.run([
        sys.executable, "scripts/plot_radial_wake_deficit.py", str(tmp_path),
        "--output-folder", str(output), "--rotor-y", "0", "--rotor-z", "0",
        "--exclude-1-625d", "--rotor-diameter", "1200", "--contour-step", "0",
    ], check=True, capture_output=True, text=True)
    with (output / "Static_radial_wake_deficit_data.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    run = json.loads((output / "radial_wake_deficit_run.json").read_text())
    assert len(run["inputs"]) == 1
    assert run["options"]["exclude_1_625d"] is True
    assert run["inputs"][0]["coordinates"]["x"]["retained_range"] == [120, 1080]
    assert {row["distance_label"] for row in rows} == {"1D"}
    assert min(float(row["x_over_d"]) for row in rows) == 0.1
    assert max(float(row["x_over_d"]) for row in rows) == 0.9
    for row in rows:
        assert float(row["r_over_d"]) == float(row["radial_distance"]) / 1200


def test_run_manifest_preserves_previous_runs(tmp_path):
    from scripts.plot_radial_wake_deficit import build_parser, start_run_manifest

    args = build_parser().parse_args([
        str(tmp_path), "--output-folder", str(tmp_path),
        "--rotor-y", "0", "--rotor-z", "0",
    ])
    first, _ = start_run_manifest(args, [])
    original = first.read_bytes()
    second, _ = start_run_manifest(args, [])
    assert first != second
    assert first.read_bytes() == original
    assert second.exists()


def test_static_interpolation_preserves_holes_and_extent():
    from scripts.plot_radial_wake_deficit import RadialWakeVolume, static_on_moving_grid

    def volume(x, values):
        return RadialWakeVolume("Static", "1D", 1, "Static_1D", Path("mean.nc"),
                                np.array(x), np.array([0.5]), np.array([values]),
                                np.ones((1, len(x))))
    static = volume([0, 1, 2, 3], [0.0, 0.2, np.nan, 0.6])
    moving = volume([-1, 0, 0.5, 1, 1.5, 2.5, 3, 4], [0.] * 8)
    result = static_on_moving_grid(moving, static)[0]
    np.testing.assert_allclose(result, [np.nan, 0, 0.1, 0.2, np.nan, np.nan, 0.6, np.nan], equal_nan=True)


def test_combined_plot_and_difference_values(tmp_path):
    import csv

    for case, velocity in (("Static", 3), ("SurgeLF", 3.4), ("SurgeHF", 2.6),
                           ("PitchLF", 3.2), ("PitchHF", 2.8)):
        for distance, offset in (("1", 0), ("3", 2400)):
            _write_mean(tmp_path / f"{case}_{distance}D" / "mean.nc",
                        f"{case}_{distance}D", np.arange(11) * 120 + offset,
                        np.arange(11) * 60, np.arange(11) * 60,
                        np.full((11, 11, 11), velocity))
    output = tmp_path / "plots"
    subprocess.run([
        sys.executable, "scripts/plot_radial_wake_deficit.py", str(tmp_path),
        "--output-folder", str(output), "--rotor-y", "300", "--rotor-z", "300",
        "--combined", "--radial-bin-width", "60",
    ], check=True, capture_output=True, text=True)
    run = json.loads((output / "radial_wake_deficit_run.json").read_text())
    assert run["status"] == "complete"
    assert run["combined"]["case_order"] == ["Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF"]
    np.testing.assert_allclose(run["combined"]["difference_color_limits"], [-0.1, 0.1])
    assert Path(run["outputs"][0]["plot"]).exists()
    with Path(run["outputs"][0]["data_csv"]).open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {"Static": 0.25, "SurgeLF": -0.1, "SurgeHF": 0.1, "PitchLF": -0.05, "PitchHF": 0.05}
    for row in rows:
        value = float(row["plotted_value"])
        if np.isfinite(value):
            assert np.isclose(value, expected[row["case_key"]])
    assert not any(0.9 < float(row["x_over_d"]) < 2.1 for row in rows)
