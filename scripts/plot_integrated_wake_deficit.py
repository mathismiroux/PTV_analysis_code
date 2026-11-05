from __future__ import annotations

import argparse
import csv
import json
import hashlib
import subprocess
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ptv_flow.validity import INVALID_SAMPLE_MODES
from scripts.plot_mean_wake_z0 import nearest_index, parse_case_distance
from scripts.plot_radial_wake_deficit import (
    DEFAULT_EXCLUDE_PATTERNS,
    _infer_u_inf,
    _valid_volume_mask,
    discover_radial_mean_files,
    radial_average_wake_deficit,
    combined_case_label,
)


@dataclass(frozen=True)
class IntegratedWakeDeficit:
    case_key: str
    distance_label: str
    distance_value: float | None
    plot_distance_d: float | None
    source_label: str
    path: Path
    x_used: float
    z_used: float | None
    wake_deficit: float
    valid_points: int | None
    integration_radius: float | None
    reduction: str
    rotor_area_fraction: float | None = None
    required_radial_bins: int | None = None
    valid_radial_bins: int | None = None


def _plane_valid_mask(
    y: np.ndarray,
    z: np.ndarray,
    axis_y: float,
    axis_z: float,
    integration_radius: float | None,
    z_plane: float | None,
) -> tuple[np.ndarray, float | None, str]:
    if z_plane is not None:
        z_index = nearest_index(z, z_plane)
        mask = np.zeros((z.size, y.size), dtype=bool)
        mask[z_index, :] = True
        if integration_radius is not None:
            mask[z_index, :] &= np.abs(y - axis_y) <= integration_radius
        return mask, float(z[z_index]), "z-plane"

    yy, zz = np.meshgrid(y, z)
    mask = np.ones((z.size, y.size), dtype=bool)
    if integration_radius is not None:
        radius = np.sqrt((yy - axis_y) ** 2 + (zz - axis_z) ** 2)
        mask &= radius <= integration_radius
    return mask, None, "area"


def _center_x_index(x: np.ndarray) -> int:
    return nearest_index(x, 0.5 * (float(np.nanmin(x)) + float(np.nanmax(x))))


def crop_volume(x, y, z, u, valid, fraction):
    if not np.isfinite(fraction) or not 0 <= fraction < 0.5:
        raise ValueError("--crop-fraction must be in [0, 0.5)")
    indices = []
    for coordinate in (z, y, x):
        lower, upper = float(coordinate.min()), float(coordinate.max())
        margin = fraction * (upper - lower)
        selected = np.flatnonzero((coordinate >= lower + margin) & (coordinate <= upper - margin))
        if not selected.size:
            raise ValueError("Crop leaves an empty coordinate axis; reduce --crop-fraction")
        indices.append(selected)
    return (x[indices[2]], y[indices[1]], z[indices[0]],
            u[np.ix_(*indices)], valid[np.ix_(*indices)])


def reduce_cross_plane(deficit, valid, y, z, axis_y, axis_z, integration_radius,
                       z_plane, averaging, rotor_side, min_rotor_area_fraction):
    if averaging == "plane":
        mask, z_used, reduction = _plane_valid_mask(y, z, axis_y, axis_z, integration_radius, z_plane)
        values = deficit[valid & mask & np.isfinite(deficit)]
        return (float(np.mean(values)) if values.size else np.nan,
                int(values.size), z_used, reduction, None)
    if integration_radius is None or integration_radius <= 0:
        raise ValueError("Rotor-annular averaging requires a positive --rotor-diameter or --integration-radius")
    if z_plane is not None:
        raise ValueError("Rotor-annular averaging samples the hub plane --rotor-z; omit --z-plane")
    zi = nearest_index(z, axis_z)
    radii = (y - axis_y) * (1 if rotor_side == "upper" else -1)
    order = np.argsort(radii[radii >= 0])
    selected = np.flatnonzero(radii >= 0)[order]
    radii = radii[selected]
    profile = np.where(valid[zi, selected], deficit[zi, selected], np.nan)
    if np.any(np.diff(radii) <= 0):
        raise ValueError("Rotor-annular averaging requires unique vertical coordinates")
    # Use each outer-radius sample for its annulus, exactly as in the paper.
    # If R is bracketed by measured samples, interpolate the tip without extrapolation.
    inside = (radii > 0) & (radii <= integration_radius)
    edges, samples = radii[inside], profile[inside]
    if radii.size and radii[0] <= integration_radius <= radii[-1] and not np.any(radii == integration_radius):
        edges = np.r_[edges, integration_radius]
        samples = np.r_[samples, np.interp(integration_radius, radii, profile)]
    weights = np.pi * np.diff(np.r_[0., edges ** 2])
    finite = np.isfinite(samples)
    area = float(weights[finite].sum())
    fraction = area / (np.pi * integration_radius ** 2)
    value = float(np.sum(samples[finite] * weights[finite]) / area) if area else np.nan
    if fraction + 1e-12 < min_rotor_area_fraction:
        value = np.nan
    return value, int(finite.sum()), float(z[zi]), "rotor-profile-" + rotor_side, fraction


def integrate_radial_bins(volume, radius, bin_width):
    """Integrate existing annular means; every bin intersecting [0, R) is required."""
    if radius is None or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Rotor-annular averaging requires a positive rotor radius")
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("--radial-bin-width must be finite and positive")
    required = int(np.ceil(radius / bin_width))
    edges = np.minimum(np.arange(required + 1) * bin_width, radius)
    weights = np.diff((edges / radius) ** 2)
    deficits = np.full((required, volume.x.size), np.nan)
    counts = np.zeros((required, volume.x.size), dtype=int)
    available = min(required, volume.radial_centres.size)
    deficits[:available] = volume.wake_deficit[:available]
    counts[:available] = volume.counts[:available]
    valid = np.isfinite(deficits) & (counts > 0)
    complete = np.all(valid, axis=0)
    means = np.full(volume.x.size, np.nan)
    means[complete] = weights @ deficits[:, complete]
    return means, (weights[:, None] * valid).sum(axis=0), valid.sum(axis=0), counts.sum(axis=0), required


def rotor_bin_slices(path, axis_y, axis_z, integration_radius, invalid_samples,
                     require_all_components, min_valid_fraction, u_inf, crop_fraction,
                     radial_bin_width, rotor_diameter, edge_slices_to_drop, z_plane):
    if z_plane is not None:
        raise ValueError("Rotor-annular averaging uses the full volume; omit --z-plane")
    volume = radial_average_wake_deficit(
        path, axis_y, axis_z, radial_bin_width, invalid_samples,
        require_all_components, min_valid_fraction, u_inf, crop_fraction)
    means, fractions, valid_bins, counts, required = integrate_radial_bins(
        volume, integration_radius, radial_bin_width)
    results = []
    for index, x in enumerate(volume.x):
        value = means[index]
        if index < edge_slices_to_drop or index >= volume.x.size - edge_slices_to_drop:
            value = np.nan
        results.append(IntegratedWakeDeficit(
            case_key=volume.case_key, distance_label=volume.distance_label,
            distance_value=volume.distance_value,
            plot_distance_d=float(x) / rotor_diameter if rotor_diameter else volume.distance_value,
            source_label=volume.source_label, path=path, x_used=float(x), z_used=None,
            wake_deficit=float(value), valid_points=int(counts[index]),
            integration_radius=integration_radius, reduction="rotor-annular",
            rotor_area_fraction=float(fractions[index]), required_radial_bins=required,
            valid_radial_bins=int(valid_bins[index])))
    return results


def integrated_wake_deficit(
    path: Path,
    axis_y: float,
    axis_z: float,
    integration_radius: float | None,
    invalid_samples: str,
    require_all_components: bool,
    min_valid_fraction: float,
    u_inf: float | None,
    x_value: float | None = None,
    z_plane: float | None = None,
    crop_fraction: float = 0.0,
    averaging: str = "plane",
    rotor_side: str = "upper",
    min_rotor_area_fraction: float = 1.0,
    radial_bin_width: float = 25.0,
) -> IntegratedWakeDeficit:
    if averaging == "rotor-annular":
        results = rotor_bin_slices(path, axis_y, axis_z, integration_radius, invalid_samples,
                                   require_all_components, min_valid_fraction, u_inf, crop_fraction,
                                   radial_bin_width, None, 0, z_plane)
        x = np.array([item.x_used for item in results])
        index = _center_x_index(x) if x_value is None else nearest_index(x, x_value)
        return results[index]
    with h5py.File(path, "r") as h5:
        label = str(h5.attrs.get("label", path.parent.name))
        case_key, distance_label, distance_value = parse_case_distance(label)
        free_stream = _infer_u_inf(h5, u_inf)
        x = h5["x"][:].astype(np.float64)
        y = h5["y"][:].astype(np.float64)
        z = h5["z"][:].astype(np.float64)
        u = h5["u_mean"][:].astype(np.float64)
        valid = _valid_volume_mask(
            h5,
            invalid_samples,
            require_all_components,
            min_valid_fraction,
        )

    x, y, z, u, valid = crop_volume(x, y, z, u, valid, crop_fraction)
    x_index = _center_x_index(x) if x_value is None else nearest_index(x, x_value)
    wake_deficit = (free_stream - u[:, :, x_index]) / free_stream
    integrated_value, count, z_used, reduction, area_fraction = reduce_cross_plane(
        wake_deficit, valid[:, :, x_index], y, z, axis_y, axis_z, integration_radius,
        z_plane, averaging, rotor_side, min_rotor_area_fraction)
    return IntegratedWakeDeficit(
        case_key=case_key,
        distance_label=distance_label,
        distance_value=distance_value,
        plot_distance_d=distance_value,
        source_label=label,
        path=path,
        x_used=float(x[x_index]),
        z_used=z_used,
        wake_deficit=integrated_value,
        valid_points=count,
        integration_radius=integration_radius,
        reduction=reduction,
        rotor_area_fraction=area_fraction,
    )


def integrated_wake_deficit_slices(
    path: Path,
    axis_y: float,
    axis_z: float,
    integration_radius: float | None,
    invalid_samples: str,
    require_all_components: bool,
    min_valid_fraction: float,
    u_inf: float | None,
    rotor_diameter: float,
    min_plane_valid_fraction: float,
    edge_slices_to_drop: int,
    z_plane: float | None,
    crop_fraction: float = 0.0,
    averaging: str = "plane",
    rotor_side: str = "upper",
    min_rotor_area_fraction: float = 1.0,
    radial_bin_width: float = 25.0,
) -> list[IntegratedWakeDeficit]:
    if averaging == "rotor-annular":
        return rotor_bin_slices(path, axis_y, axis_z, integration_radius, invalid_samples,
                                require_all_components, min_valid_fraction, u_inf, crop_fraction,
                                radial_bin_width, rotor_diameter, edge_slices_to_drop, z_plane)
    with h5py.File(path, "r") as h5:
        label = str(h5.attrs.get("label", path.parent.name))
        case_key, distance_label, distance_value = parse_case_distance(label)
        free_stream = _infer_u_inf(h5, u_inf)
        x = h5["x"][:].astype(np.float64)
        y = h5["y"][:].astype(np.float64)
        z = h5["z"][:].astype(np.float64)
        u = h5["u_mean"][:].astype(np.float64)
        valid = _valid_volume_mask(
            h5,
            invalid_samples,
            require_all_components,
            min_valid_fraction,
        )

    x, y, z, u, valid = crop_volume(x, y, z, u, valid, crop_fraction)
    slice_values, slice_counts, area_fractions = [], [], []
    for x_index in range(x.size):
        deficit = (free_stream - u[:, :, x_index]) / free_stream
        value, count, z_used, reduction, area_fraction = reduce_cross_plane(
            deficit, valid[:, :, x_index], y, z, axis_y, axis_z, integration_radius,
            z_plane, averaging, rotor_side, min_rotor_area_fraction)
        if x_index < edge_slices_to_drop or x_index >= x.size - edge_slices_to_drop:
            value, count = np.nan, 0
        slice_values.append(value)
        slice_counts.append(count)
        area_fractions.append(area_fraction)

    max_count = max(slice_counts, default=0)
    min_count = int(np.ceil(min_plane_valid_fraction * max_count))

    results = []
    for x_used, integrated_value, valid_points, area_fraction in zip(x, slice_values, slice_counts, area_fractions):
        if valid_points < min_count:
            integrated_value = np.nan
        results.append(
            IntegratedWakeDeficit(
                case_key=case_key,
                distance_label=distance_label,
                distance_value=distance_value,
                plot_distance_d=float(x_used) / rotor_diameter,
                source_label=label,
                path=path,
                x_used=float(x_used),
                z_used=z_used,
                wake_deficit=integrated_value,
                valid_points=valid_points,
                integration_radius=integration_radius,
                reduction=reduction,
                rotor_area_fraction=area_fraction,
            )
        )
    return results


def case_order(case_key: str) -> tuple[int, str]:
    preferred = ["Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF"]
    return (preferred.index(case_key) if case_key in preferred else len(preferred), case_key)


def group_by_case(
    values: list[IntegratedWakeDeficit],
) -> dict[str, list[IntegratedWakeDeficit]]:
    groups: dict[str, list[IntegratedWakeDeficit]] = {}
    for value in values:
        groups.setdefault(value.case_key, []).append(value)
    return {
        case_key: sorted(
            items,
            key=lambda item: (
                float("inf")
                if item.plot_distance_d is None
                else item.plot_distance_d,
                float("inf") if item.distance_value is None else item.distance_value,
                item.source_label,
            ),
        )
        for case_key, items in sorted(groups.items(), key=lambda pair: case_order(pair[0]))
    }


def _case_style(index: int) -> dict[str, object]:
    colors = ["black", "#2f6bff", "#ff2f6b", "#00a676", "#f28e2b"]
    markers = ["o", "s", "^", "D", "v"]
    return {
        "color": colors[index % len(colors)],
        "marker": markers[index % len(markers)],
        "linewidth": 1.8,
        "markersize": 5,
    }


def _finite_xy(items: list[IntegratedWakeDeficit]) -> tuple[np.ndarray, np.ndarray]:
    xy = [
        (item.plot_distance_d, item.wake_deficit)
        for item in items
        if item.plot_distance_d is not None and np.isfinite(item.wake_deficit)
    ]
    if not xy:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    xy = sorted(xy)
    x_values = np.asarray([x for x, _ in xy], dtype=np.float64)
    y_values = np.asarray([y for _, y in xy], dtype=np.float64)
    return x_values, y_values


def missing_distances_by_case(
    values: list[IntegratedWakeDeficit],
) -> dict[str, list[float]]:
    groups = group_by_case(values)
    all_distances = sorted(
        {
            item.distance_value
            for item in values
            if item.distance_value is not None
        }
    )
    missing: dict[str, list[float]] = {}
    for case_key, items in groups.items():
        present = {
            item.distance_value
            for item in items
            if item.distance_value is not None
        }
        case_missing = [
            distance
            for distance in all_distances
            if distance not in present
        ]
        if case_missing:
            missing[case_key] = case_missing
    return missing


def available_output_paths(output_folder: Path) -> tuple[Path, Path]:
    stem = "integrated_wake_deficit"
    for index in range(1000):
        suffix = "" if index == 0 else f"_{index:03d}"
        output = output_folder / f"{stem}{suffix}.png"
        data = output_folder / f"{stem}{suffix}.csv"
        if not output.exists() and not data.exists() and not output.with_name(output.stem + "_run.json").exists():
            return output, data
    raise FileExistsError(
        f"Could not find an available output name for {stem} in {output_folder}"
    )


def plot_integrated_wake_deficit(
    values: list[IntegratedWakeDeficit],
    output_folder: Path,
    min_valid_fraction: float,
    min_plane_valid_fraction: float,
    edge_slices_to_drop: int,
    z_plane: float | None,
    invalid_samples: str,
    require_all_components: bool,
    crop_fraction: float = 0.0,
    quantity: str = "deficit",
    st_lf: float = 0.6,
    st_hf: float = 1.5,
) -> Path:
    groups = group_by_case(values)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    rows = []
    for case_key, items in groups.items():
        style = _case_style(case_order(case_key)[0])
        volumes: dict[Path, list[IntegratedWakeDeficit]] = {}
        for item in items:
            volumes.setdefault(item.path, []).append(item)
        for volume_index, volume_items in enumerate(volumes.values()):
            # Items are already sorted by x/D. Keep NaNs to break lines at
            # rejected slices, and plot each volume separately.
            plotted = [item for item in volume_items if item.plot_distance_d is not None]
            x_values = np.asarray([item.plot_distance_d for item in plotted])
            y_values = np.asarray([item.wake_deficit for item in plotted])
            if quantity == "velocity":
                y_values = 1 - y_values
            ax.plot(
                x_values, y_values,
                label=(combined_case_label(case_key, st_lf, st_hf).replace("\n", ", ")
                       if volume_index == 0 else "_nolegend_"),
                color=style["color"], linewidth=style["linewidth"],
                linestyle="-",
                marker=style["marker"] if np.isfinite(y_values).sum() == 1 else None,
                markersize=style["markersize"],
            )
        for item in items:
            rows.append(
                {
                    "case_key": item.case_key,
                    "source_label": item.source_label,
                    "distance_label": item.distance_label,
                    "distance_d": item.distance_value,
                    "plot_distance_d": item.plot_distance_d,
                    "x_used": item.x_used,
                    "z_used": item.z_used,
                    "wake_deficit": item.wake_deficit,
                    "normalized_velocity": 1 - item.wake_deficit,
                    "rotor_area_fraction": item.rotor_area_fraction,
                    "required_radial_bins": item.required_radial_bins,
                    "valid_radial_bins": item.valid_radial_bins,
                    "crop_fraction": crop_fraction,
                    "valid_points": item.valid_points,
                    "integration_radius": item.integration_radius,
                    "reduction": item.reduction,
                    "z_plane": z_plane,
                    "min_valid_fraction": min_valid_fraction,
                    "min_plane_valid_fraction": min_plane_valid_fraction,
                    "edge_slices_to_drop": edge_slices_to_drop,
                    "invalid_samples": invalid_samples,
                    "require_all_components": require_all_components,
                    "path": str(item.path),
                }
            )

    ax.axhline(0.0, color="0.45", linestyle=":", linewidth=0.8)
    ax.grid(True, color="0.78", linewidth=0.6)
    ax.set_xlabel(r"$x/D$")
    if z_plane is None:
        ax.set_ylabel(r"area-averaged $(U_\infty-\overline{u})/U_\infty$")
    else:
        ax.set_ylabel(
            rf"$z={z_plane:g}$ plane-averaged "
            r"$(U_\infty-\overline{u})/U_\infty$"
        )
    rotor_averaged = any(item.reduction.startswith("rotor-") for item in values)
    if rotor_averaged:
        ax.set_ylabel(r"$\langle\delta\rangle_{\mathrm{rotor}}$")
    if quantity == "velocity":
        ax.set_ylabel(r"$\overline{U}/U_\infty$")
    ax.legend(frameon=True)
    output, data = available_output_paths(output_folder)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    with data.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot one area-averaged wake-deficit value per downstream distance."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "mean_inputs",
        nargs="*",
        type=Path,
        help=(
            "one or more mean-product roots, distance folders containing "
            "mean.nc, or explicit mean.nc files"
        ),
    )
    parser.add_argument(
        "--output-folder",
        type=Path,
        required=True,
        help=(
            "folder where the plot PNG and CSV are written; existing files are "
            "not overwritten"
        ),
    )
    parser.add_argument(
        "--axis-y",
        "--rotor-y",
        dest="axis_y",
        type=float,
        help="rotor-axis y coordinate, i.e. vertical coordinate",
    )
    parser.add_argument(
        "--axis-z",
        "--rotor-z",
        dest="axis_z",
        type=float,
        help="rotor-axis z coordinate, i.e. lateral/right-hand-rule coordinate",
    )
    parser.add_argument(
        "--integration-radius",
        type=float,
        default=None,
        help=(
            "maximum radius around the rotor axis included in the cross-plane "
            "average; omit to use the full measured plane"
        ),
    )
    parser.add_argument(
        "--rotor-diameter",
        type=float,
        default=None,
        help="shortcut for --integration-radius equal to half this diameter",
    )
    parser.add_argument(
        "--x-value",
        type=float,
        default=None,
        help="streamwise coordinate to sample; default uses each volume centre",
    )
    parser.add_argument(
        "--z-plane",
        type=float,
        default=None,
        help=(
            "use only the nearest z plane to this coordinate before averaging; "
            "pass 0 for the centre plane instead of full cross-plane averaging"
        ),
    )
    parser.add_argument(
        "--all-x-slices",
        action="store_true",
        help=(
            "integrate every streamwise x slice in each volume and plot it at "
            "x / rotor_diameter; requires --rotor-diameter"
        ),
    )
    parser.add_argument(
        "--invalid-samples",
        choices=INVALID_SAMPLE_MODES,
        default="nan",
        help="mean velocity samples excluded before averaging",
    )
    parser.add_argument(
        "--require-all-components",
        action="store_true",
        help="require u_mean, v_mean, and w_mean to be valid at a voxel",
    )
    parser.add_argument(
        "--min-valid-fraction",
        type=float,
        default=0.0,
        help=(
            "minimum fraction of raw time samples required at each voxel before "
            "it contributes to the cross-plane average"
        ),
    )
    parser.add_argument(
        "--min-plane-valid-fraction",
        type=float,
        default=0.0,
        help=(
            "with --all-x-slices, drop slice averages whose valid cross-plane "
            "point count is below this fraction of the best-covered slice in "
            "the same volume"
        ),
    )
    parser.add_argument(
        "--edge-slices-to-drop",
        type=int,
        default=0,
        help=(
            "with --all-x-slices, drop this many streamwise slices from both "
            "the start and end of each volume"
        ),
    )
    parser.add_argument(
        "--u-inf",
        type=float,
        default=None,
        help="free-stream velocity; default reads u_inf from each mean.nc",
    )
    parser.add_argument(
        "--no-sibling-distances",
        action="store_true",
        help=(
            "when an input is one distance folder or mean.nc file, use only "
            "that file instead of the same-case sibling distance folders"
        ),
    )
    parser.add_argument(
        "--exclude-pattern",
        action="append",
        default=list(DEFAULT_EXCLUDE_PATTERNS),
        help=(
            "folder/file glob pattern to exclude from discovered mean files; "
            "use more than once for multiple patterns"
        ),
    )
    parser.add_argument(
        "--include-z0",
        action="store_true",
        help="include folders such as *_z0 that are excluded by default",
    )
    parser.add_argument("--crop-fraction", type=float, default=0.1,
                        help="fraction discarded at both ends of x, y and z before averaging")
    parser.add_argument("--averaging", choices=("plane", "rotor-annular", "rotor-profile"), default="plane",
                        help="plane mean, area-weighted radial-map bins (rotor-annular), or hub-to-tip profile (rotor-profile)")
    parser.add_argument("--radial-bin-width", type=float, default=25.0,
                        help="radial-map bin width in coordinate units for rotor-annular averaging")
    parser.add_argument("--rotor-side", choices=("upper", "lower"), default="upper",
                        help="vertical hub-to-tip side used only by rotor-profile averaging")
    parser.add_argument("--min-rotor-area-fraction", type=float, default=1.0,
                        help="rotor-profile only: minimum valid annular area / rotor area")
    parser.add_argument("--st-lf", type=float, default=0.6, help="St label for LF cases")
    parser.add_argument("--st-hf", type=float, default=1.5, help="St label for HF cases")
    parser.add_argument("--quantity", choices=("deficit", "velocity"), default="deficit",
                        help="plot normalized deficit or normalized mean velocity")
    parser.add_argument("--exclude-1-625d", action="store_true", help="exclude the 1.625D volumes")
    parser.add_argument("--radial-run", type=Path,
                        help="integrate all x slices from a saved radial run JSON and its CSV files")
    return parser


def write_run_manifest(output, args, mean_files, integration_radius):
    inputs = []
    for path in mean_files:
        stat = path.stat()
        with h5py.File(path, "r") as h5:
            coordinates = {}
            for axis in ("x", "y", "z"):
                coord = h5[axis][:]
                lower, upper = float(coord.min()), float(coord.max())
                margin = args.crop_fraction * (upper - lower)
                retained = coord[(coord >= lower + margin) & (coord <= upper - margin)]
                coordinates[axis] = {"original_range": [lower, upper],
                                     "crop_bounds": [lower + margin, upper - margin],
                                     "retained_range": [float(retained.min()), float(retained.max())],
                                     "retained_count": int(retained.size)}
            inputs.append({"path": str(path.resolve()), "size_bytes": stat.st_size,
                           "mtime_ns": stat.st_mtime_ns, "u_inf": _infer_u_inf(h5, args.u_inf),
                           "coordinates": coordinates})
    data = {
        "status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "argv": [sys.executable, *sys.argv],
        "command_line": subprocess.list2cmdline([sys.executable, *sys.argv]),
        "working_directory": str(Path.cwd()), "options": vars(args),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "integration_radius": integration_radius, "inputs": inputs,
        "versions": {"python": sys.version, "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__, "h5py": h5py.__version__},
        "assumptions": {
            "coordinates": "File coordinates: x streamwise, y vertical, z lateral; no origin shift; all lengths in file units",
            "crop": "Remove crop_fraction of each x/y/z span from both ends before reduction; edge-slices-to-drop removes additional retained x slices",
            "plane": "Arithmetic mean of valid points in the selected cross-plane or disk; equal voxel areas assumed",
            "rotor_profile": "Nearest retained z to rotor-z, upper/lower y hub-to-tip profile; sample U(r_i) weighted by pi*(r_i^2-r_previous^2), starting r_previous=0; tip interpolated only if bracketed; assumes azimuthal symmetry",
            "missing_profile_area": "Do not bridge invalid radial samples; divide by valid annular area; require min-rotor-area-fraction of pi*R^2, default full coverage",
            "rotor_annular": "Reuse radial_average_wake_deficit from the radial map, with identical crop, hub, bin width and validity settings; integrate annular means with (outer/R)^2-(inner/R)^2 weights; last area boundary clipped at R (bin mean unchanged)",
            "radial_bin_coverage": "Every bin intersecting 0 <= r < R must have a finite mean and positive voxel count; otherwise reject the entire x point. No partial-area normalization. min-plane-valid-fraction and min-rotor-area-fraction apply only to plane/profile modes, not radial-bin mode",
            "normalization": "Per-file u_inf unless overridden; deficit=(u_inf-u)/u_inf; normalized velocity=1-deficit",
            "presentation": "Lines within each source volume, broken at invalid slices; markers only for volumes with one valid point; no title; Static first in black, then SurgeLF, SurgeHF, PitchLF, PitchHF; labels use math-mode St; rotor deficit label is <delta>_rotor with delta=(u_inf-u_mean)/u_inf",
        },
        "outputs": {"plot": str(output.resolve()), "csv": str(output.with_suffix('.csv').resolve())},
    }
    path = output.with_name(output.stem + "_run.json")
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def load_radial_run_integrals(run_path: Path, exclude_1_625d: bool = False):
    """Integrate saved case deficits, including those in combined comparison CSVs."""
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise ValueError("The radial run must have status 'complete'")
    options = run["options"]
    diameter = float(options["rotor_diameter"])
    width = float(options["radial_bin_width"])
    if not np.isfinite(diameter) or diameter <= 0 or not np.isfinite(width) or width <= 0:
        raise ValueError("Saved diameter and radial bin width must be finite and positive")
    radius = diameter / 2
    required = int(np.ceil(radius / width))
    edges = np.minimum(np.arange(required + 1) * width, radius)
    weights = np.diff((edges / radius) ** 2)
    inputs = {item["path"]: item["label"] for item in run["inputs"]}
    paths_by_label = {label: path for path, label in inputs.items()}
    # Combined outputs contain raw case_deficit as well as moving-minus-static
    # plotted_value. Only case_deficit is appropriate for this integral.
    outputs = [item for item in run["outputs"] if item["case_key"] == "combined"]
    if not outputs:
        outputs = run["outputs"]
    grouped = {}
    csv_paths = []
    for output in outputs:
        stored = Path(output["data_csv"])
        csv_path = run_path.parent / stored.name
        if not csv_path.exists():
            csv_path = stored
        csv_paths.append(str(csv_path.resolve()))
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                label = row.get("source_label") or inputs[row["source_path"]]
                source = row.get("source_path") or paths_by_label[label]
                grouped.setdefault((row["case_key"], label, source), []).append(row)
    values = []
    for (case_key, label, source), records in grouped.items():
        _, distance_label, distance = parse_case_distance(label)
        if exclude_1_625d and distance is not None and np.isclose(distance, 1.625):
            continue
        slices = {}
        for row in records:
            slices.setdefault(float(row["x_over_d"]), []).append(row)
        for x_d, rows in sorted(slices.items()):
            deficits = np.full(required, np.nan)
            counts = 0
            has_counts = all("count" in row for row in rows)
            for row in rows:
                centre = float(row["r_over_d"]) * diameter
                index = int(round(centre / width - 0.5))
                if index < 0 or not np.isclose(centre, (index + 0.5) * width):
                    raise ValueError("Saved radial centres do not match the saved bin width")
                if index >= required:
                    continue
                value = float(row.get("case_deficit", row.get("wake_deficit")))
                if has_counts:
                    count = int(row["count"])
                    counts += count
                    if count <= 0:
                        value = np.nan
                deficits[index] = value
            valid = np.isfinite(deficits)
            average = float(weights @ deficits) if valid.all() else np.nan
            values.append(IntegratedWakeDeficit(
                case_key, distance_label, distance, x_d, label, Path(source),
                x_d * diameter, None, average, counts if has_counts else None,
                radius, "rotor-annular", float(weights[valid].sum()), required, int(valid.sum())))
    return values, run, csv_paths


def plot_saved_radial_run(args):
    allowed = {"--radial-run", "--output-folder", "--exclude-1-625d", "--quantity",
               "--st-lf", "--st-hf", "--all-x-slices"}
    supplied = {arg.split("=", 1)[0] for arg in sys.argv[1:] if arg.startswith("--")}
    if args.mean_inputs or supplied - allowed:
        raise ValueError("--radial-run inherits saved filtering, geometry and radial bins; "
                         "omit mean inputs and processing options: " + ", ".join(sorted(supplied - allowed)))
    values, run, csv_paths = load_radial_run_integrals(args.radial_run, args.exclude_1_625d)
    if not any(np.isfinite(item.wake_deficit) for item in values):
        raise ValueError("No valid rotor integrals remain; every radial bin inside the rotor is required")
    options = run["options"]
    args.output_folder.mkdir(parents=True, exist_ok=True)
    output = plot_integrated_wake_deficit(
        values, args.output_folder, options.get("min_valid_fraction", 0), 0, 0, None,
        options.get("invalid_samples", "nan"), options.get("require_all_components", False),
        options.get("crop_fraction", 0), args.quantity, args.st_lf, args.st_hf)
    manifest = {"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "options": vars(args), "source_run": str(args.radial_run.resolve()),
                "source_options": options, "source_data_csv": csv_paths,
                "source_assumptions": run.get("assumptions", {}),
                "integration": "Area-weight saved case deficits to R=D/2; require every intersecting bin; "
                               "use all saved x slices, including plot-hidden overlaps; do not apply static subtraction; "
                               "combined CSVs do not store voxel counts, so valid_points is blank",
                "outputs": {"plot": str(output.resolve()), "csv": str(output.with_suffix('.csv').resolve())}}
    manifest_path = output.with_name(output.stem + "_run.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved plot: {output.resolve()}")
    print(f"Saved data: {output.with_suffix('.csv').resolve()}")
    print(f"Saved manifest: {manifest_path.resolve()}")


def main() -> None:
    args = build_parser().parse_args()
    if args.radial_run is not None:
        try:
            plot_saved_radial_run(args)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        return
    if not args.mean_inputs or args.axis_y is None or args.axis_z is None:
        raise SystemExit("Pass mean inputs, --rotor-y and --rotor-z, or use --radial-run")
    if not 0.0 <= args.min_valid_fraction <= 1.0:
        raise SystemExit("--min-valid-fraction must be between 0 and 1.")
    if args.integration_radius is not None and args.rotor_diameter is not None:
        raise SystemExit("Use either --integration-radius or --rotor-diameter.")
    if args.all_x_slices and args.rotor_diameter is None:
        raise SystemExit("--all-x-slices requires --rotor-diameter.")
    if not 0.0 <= args.min_plane_valid_fraction <= 1.0:
        raise SystemExit("--min-plane-valid-fraction must be between 0 and 1.")
    if args.edge_slices_to_drop < 0:
        raise SystemExit("--edge-slices-to-drop must be non-negative.")
    if not np.isfinite(args.radial_bin_width) or args.radial_bin_width <= 0:
        raise SystemExit("--radial-bin-width must be finite and positive.")
    if not 0 <= args.crop_fraction < 0.5:
        raise SystemExit("--crop-fraction must be in [0, 0.5).")
    if not 0 <= args.min_rotor_area_fraction <= 1:
        raise SystemExit("--min-rotor-area-fraction must be in [0, 1].")
    for radius in (args.integration_radius, args.rotor_diameter):
        if radius is not None and (not np.isfinite(radius) or radius <= 0):
            raise SystemExit("Rotor diameter and integration radius must be finite and positive.")
    integration_radius = args.integration_radius
    if args.rotor_diameter is not None:
        integration_radius = 0.5 * args.rotor_diameter

    output_folder = args.output_folder.resolve()
    output_folder.mkdir(parents=True, exist_ok=True)
    mean_files = discover_radial_mean_files(
        args.mean_inputs,
        include_sibling_distances=not args.no_sibling_distances,
        exclude_patterns=()
        if args.include_z0
        else tuple(args.exclude_pattern or ()),
    )
    if args.exclude_1_625d:
        selected = []
        for path in mean_files:
            with h5py.File(path, "r") as h5:
                distance = parse_case_distance(str(h5.attrs.get("label", path.parent.name)))[2]
            if distance is None or not np.isclose(distance, 1.625):
                selected.append(path)
        mean_files = selected
    if not mean_files:
        inputs = ", ".join(str(path) for path in args.mean_inputs)
        raise SystemExit(f"No mean.nc files found for input(s): {inputs}")

    try:
        if args.all_x_slices:
            values = [
                value
                for path in mean_files
                for value in integrated_wake_deficit_slices(
                    path,
                    axis_y=args.axis_y,
                    axis_z=args.axis_z,
                    integration_radius=integration_radius,
                    invalid_samples=args.invalid_samples,
                    require_all_components=args.require_all_components,
                    min_valid_fraction=args.min_valid_fraction,
                    u_inf=args.u_inf,
                    rotor_diameter=args.rotor_diameter,
                    min_plane_valid_fraction=args.min_plane_valid_fraction,
                    edge_slices_to_drop=args.edge_slices_to_drop,
                    z_plane=args.z_plane,
                    crop_fraction=args.crop_fraction,
                    averaging=args.averaging,
                    rotor_side=args.rotor_side,
                    min_rotor_area_fraction=args.min_rotor_area_fraction,
                    radial_bin_width=args.radial_bin_width,
                )
            ]
        else:
            values = [
                integrated_wake_deficit(
                    path,
                    axis_y=args.axis_y,
                    axis_z=args.axis_z,
                    integration_radius=integration_radius,
                    invalid_samples=args.invalid_samples,
                    require_all_components=args.require_all_components,
                    min_valid_fraction=args.min_valid_fraction,
                    u_inf=args.u_inf,
                    x_value=args.x_value,
                    z_plane=args.z_plane,
                    crop_fraction=args.crop_fraction,
                    averaging=args.averaging,
                    rotor_side=args.rotor_side,
                    min_rotor_area_fraction=args.min_rotor_area_fraction,
                    radial_bin_width=args.radial_bin_width,
                )
                for path in mean_files
            ]
        if not any(np.isfinite(value.wake_deficit) for value in values):
            raise ValueError("No valid averages remain. Check crop, validity and rotor-area coverage settings.")
        output = plot_integrated_wake_deficit(
            values,
            output_folder=output_folder,
            min_valid_fraction=args.min_valid_fraction,
            min_plane_valid_fraction=args.min_plane_valid_fraction,
            edge_slices_to_drop=(
                args.edge_slices_to_drop if args.all_x_slices else 0
            ),
            z_plane=args.z_plane,
            invalid_samples=args.invalid_samples,
            require_all_components=args.require_all_components,
            crop_fraction=args.crop_fraction,
            quantity=args.quantity,
            st_lf=args.st_lf,
            st_hf=args.st_hf,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    manifest = write_run_manifest(output, args, mean_files, integration_radius)
    print(f"Saved manifest: {manifest}", flush=True)
    print(f"Found {len(mean_files)} mean files.", flush=True)
    for case_key, items in group_by_case(values).items():
        finite_count = sum(np.isfinite(item.wake_deficit) for item in items)
        print(f"{case_key}: {finite_count}/{len(items)} valid retained slices", flush=True)
    for case_key, distances in missing_distances_by_case(values).items():
        labels = ", ".join(f"{distance:g}D" for distance in distances)
        print(f"Missing distances for {case_key}: {labels}", flush=True)
    print(f"Saved plot: {output.resolve()}", flush=True)
    print(f"Saved data: {output.with_suffix('.csv').resolve()}", flush=True)


if __name__ == "__main__":
    main()
