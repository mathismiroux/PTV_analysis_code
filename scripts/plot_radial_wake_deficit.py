from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
from datetime import datetime, timezone
import platform
import subprocess
from pathlib import Path
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ptv_flow.validity import INVALID_SAMPLE_MODES, valid_component_samples
from scripts.plot_mean_wake_z0 import parse_case_distance


REQUIRED_MEAN_DATASETS = frozenset(
    ("x", "y", "z", "u_mean", "v_mean", "w_mean")
)
DEFAULT_EXCLUDE_PATTERNS = ("*_z0",)


class RadialWakeVolume:
    def __init__(
        self,
        case_key: str,
        distance_label: str,
        distance_value: float | None,
        source_label: str,
        path: Path,
        x: np.ndarray,
        radial_centres: np.ndarray,
        wake_deficit: np.ndarray,
        counts: np.ndarray,
    ) -> None:
        self.case_key = case_key
        self.distance_label = distance_label
        self.distance_value = distance_value
        self.source_label = source_label
        self.path = path
        self.x = x
        self.radial_centres = radial_centres
        self.wake_deficit = wake_deficit
        self.counts = counts

    @property
    def x_range(self) -> tuple[float, float]:
        return float(np.nanmin(self.x)), float(np.nanmax(self.x))


def _radial_edges(max_radius: float, radial_bin_width: float) -> np.ndarray:
    if radial_bin_width <= 0:
        raise ValueError("radial_bin_width must be positive")
    return np.arange(0.0, max_radius + radial_bin_width, radial_bin_width)


def _infer_u_inf(h5: h5py.File, explicit_u_inf: float | None) -> float:
    if explicit_u_inf is not None:
        return explicit_u_inf
    if "u_inf" not in h5.attrs:
        raise ValueError("Missing u_inf metadata; pass --u-inf explicitly")
    return float(h5.attrs["u_inf"])


def _is_radial_mean_file(path: Path) -> bool:
    if not path.exists() or path.name != "mean.nc":
        return False
    try:
        with h5py.File(path, "r") as h5:
            return REQUIRED_MEAN_DATASETS.issubset(h5.keys())
    except OSError:
        return False


def _mean_case_key(path: Path) -> str:
    with h5py.File(path, "r") as h5:
        label = str(h5.attrs.get("label", path.parent.name))
    case_key, _, _ = parse_case_distance(label)
    return case_key


def _is_excluded(path: Path, exclude_patterns: tuple[str, ...]) -> bool:
    if not exclude_patterns:
        return False
    return any(
        fnmatch.fnmatch(part, pattern)
        for part in path.parts
        for pattern in exclude_patterns
    )


def _sibling_distance_mean_files(
    path: Path,
    exclude_patterns: tuple[str, ...],
) -> list[Path]:
    mean_file = path if path.is_file() else path / "mean.nc"
    if not _is_radial_mean_file(mean_file) or _is_excluded(
        mean_file,
        exclude_patterns,
    ):
        return []
    case_key = _mean_case_key(mean_file)
    parent = mean_file.parent.parent
    siblings = []
    for candidate in parent.glob("*/mean.nc"):
        if (
            _is_radial_mean_file(candidate)
            and not _is_excluded(candidate, exclude_patterns)
            and _mean_case_key(candidate) == case_key
        ):
            siblings.append(candidate)
    return sorted(siblings)


def _discover_mean_files_under(
    path: Path,
    exclude_patterns: tuple[str, ...],
) -> list[Path]:
    if not path.exists():
        return []
    return sorted(
        candidate
        for candidate in path.rglob("mean.nc")
        if _is_radial_mean_file(candidate)
        and not _is_excluded(candidate, exclude_patterns)
    )


def discover_radial_mean_files(
    inputs: list[Path],
    include_sibling_distances: bool,
    exclude_patterns: tuple[str, ...] = DEFAULT_EXCLUDE_PATTERNS,
) -> list[Path]:
    paths: list[Path] = []
    for input_path in inputs:
        if input_path.is_file():
            if input_path.name != "mean.nc":
                continue
            if _is_excluded(input_path, exclude_patterns):
                continue
            if include_sibling_distances:
                paths.extend(
                    _sibling_distance_mean_files(input_path, exclude_patterns)
                )
            else:
                paths.append(input_path)
            continue

        direct_mean = input_path / "mean.nc"
        if _is_radial_mean_file(direct_mean):
            if _is_excluded(direct_mean, exclude_patterns):
                continue
            if include_sibling_distances:
                paths.extend(
                    _sibling_distance_mean_files(input_path, exclude_patterns)
                )
            else:
                paths.append(direct_mean)
            continue

        paths.extend(_discover_mean_files_under(input_path, exclude_patterns))

    unique: dict[str, Path] = {}
    for path in paths:
        if path.exists():
            unique[str(path.resolve())] = path
    return sorted(unique.values())


def _valid_volume_mask(
    h5: h5py.File,
    invalid_samples: str,
    require_all_components: bool,
    min_valid_fraction: float,
) -> np.ndarray:
    component_masks = [
        valid_component_samples(h5[f"{component}_mean"][:], invalid_samples)
        for component in ("u", "v", "w")
    ]
    finite_masks = [
        np.isfinite(h5[f"{component}_mean"][:]) for component in ("u", "v", "w")
    ]
    masks = [valid & finite for valid, finite in zip(component_masks, finite_masks)]
    if min_valid_fraction > 0.0:
        masks = [
            mask
            & _valid_count_mask(
                h5,
                component,
                min_valid_fraction,
            )
            for mask, component in zip(masks, ("u", "v", "w"))
        ]
    if require_all_components:
        return np.logical_and.reduce(masks)
    return masks[0]


def _n_times_from_mean_file(h5: h5py.File) -> int:
    if "input_shape_time_z_y_x" in h5.attrs:
        return int(h5.attrs["input_shape_time_z_y_x"][0])
    if "t" in h5:
        return len(h5["t"])
    raise ValueError(
        "Missing input_shape_time_z_y_x metadata or t coordinate; cannot apply "
        "a valid-fraction threshold to this mean file."
    )


def _valid_count_mask(
    h5: h5py.File,
    component: str,
    min_valid_fraction: float,
) -> np.ndarray:
    n_times = _n_times_from_mean_file(h5)
    min_valid_count = int(np.ceil(min_valid_fraction * n_times))
    if "vector_count" in h5:
        count = h5["vector_count"][:]
    else:
        count_name = f"{component}_count"
        if count_name not in h5:
            raise ValueError(
                f"Missing {count_name!r} or shared 'vector_count'; cannot "
                "apply a valid-fraction threshold to this mean file."
            )
        count = h5[count_name][:]
    return count >= min_valid_count


def radial_average_wake_deficit(
    path: Path,
    axis_y: float,
    axis_z: float,
    radial_bin_width: float,
    invalid_samples: str,
    require_all_components: bool,
    min_valid_fraction: float,
    u_inf: float | None,
    crop_fraction: float = 0.1,
    include_below_nacelle: bool = False,
    velocity_mode: str = "streamwise",
) -> RadialWakeVolume:
    if velocity_mode not in ("streamwise", "magnitude", "mean-speed"):
        raise ValueError("velocity_mode must be streamwise, magnitude or mean-speed")
    if not 0.0 <= min_valid_fraction <= 1.0:
        raise ValueError("min_valid_fraction must be between 0 and 1")
    if not np.isfinite(crop_fraction) or not 0 <= crop_fraction < 0.5:
        raise ValueError("crop_fraction must be between 0 (inclusive) and 0.5 (exclusive)")
    with h5py.File(path, "r") as h5:
        label = str(h5.attrs.get("label", path.parent.name))
        case_key, distance_label, distance_value = parse_case_distance(label)
        x = h5["x"][:].astype(np.float64)
        y = h5["y"][:].astype(np.float64)
        z = h5["z"][:].astype(np.float64)
        u = h5["u_mean"][:].astype(np.float64)
        free_stream = _infer_u_inf(h5, u_inf)
        if velocity_mode == "mean-speed":
            if "mean_instantaneous_speed" not in h5:
                raise ValueError(f"Missing mean_instantaneous_speed in {path}; run scripts/add_mean_instantaneous_speed.py first")
            u = h5["mean_instantaneous_speed"][:].astype(np.float64)
            valid = valid_component_samples(u, invalid_samples) & np.isfinite(u)
            if min_valid_fraction > 0:
                if "mean_instantaneous_speed_count" not in h5:
                    raise ValueError(f"Missing mean_instantaneous_speed_count in {path}")
                valid &= h5["mean_instantaneous_speed_count"][:] >= np.ceil(min_valid_fraction * _n_times_from_mean_file(h5))
        else:
            valid = _valid_volume_mask(
                h5, invalid_samples,
                require_all_components or velocity_mode == "magnitude", min_valid_fraction)
        if velocity_mode == "magnitude":
            v = h5["v_mean"][:].astype(np.float64)
            w = h5["w_mean"][:].astype(np.float64)
            u = np.sqrt(u ** 2 + v ** 2 + w ** 2)
        wake_deficit = (free_stream - u) / free_stream
        wake_deficit[~valid] = np.nan

    # Crop by physical coordinate span before any radial averaging.
    selections = []
    for coordinate in (z, y, x):
        lower, upper = float(np.min(coordinate)), float(np.max(coordinate))
        margin = crop_fraction * (upper - lower)
        selection = np.flatnonzero(
            (coordinate >= lower + margin) & (coordinate <= upper - margin)
        )
        if not selection.size:
            raise ValueError(f"Crop leaves an empty coordinate axis in {path}; reduce --crop-fraction")
        selections.append(selection)
    wake_deficit = wake_deficit[np.ix_(*selections)]
    z, y, x = (coordinate[selection] for coordinate, selection in zip((z, y, x), selections))

    # y is vertical: retain the rotor-axis plane and the upper half of the wake.
    if not include_below_nacelle:
        wake_deficit[:, y < axis_y, :] = np.nan

    yy, zz = np.meshgrid(y, z)
    radius = np.sqrt((yy - axis_y) ** 2 + (zz - axis_z) ** 2)
    edges = _radial_edges(float(np.nanmax(radius)), radial_bin_width)
    radial_centres = 0.5 * (edges[:-1] + edges[1:])
    radial_values = np.full((radial_centres.size, x.size), np.nan, dtype=np.float64)
    counts = np.zeros((radial_centres.size, x.size), dtype=np.uint32)

    for radial_index in range(radial_centres.size):
        annulus = (radius >= edges[radial_index]) & (radius < edges[radial_index + 1])
        if not annulus.any():
            continue
        for x_index in range(x.size):
            values = wake_deficit[:, :, x_index][annulus]
            values = values[np.isfinite(values)]
            counts[radial_index, x_index] = values.size
            if values.size:
                radial_values[radial_index, x_index] = float(np.mean(values))

    return RadialWakeVolume(
        case_key=case_key,
        distance_label=distance_label,
        distance_value=distance_value,
        source_label=label,
        path=path,
        x=x,
        radial_centres=radial_centres,
        wake_deficit=radial_values,
        counts=counts,
    )


def group_radial_volumes(
    volumes: list[RadialWakeVolume],
) -> dict[str, list[RadialWakeVolume]]:
    grouped_indices: dict[str, list[int]] = {}
    for index, volume in enumerate(volumes):
        grouped_indices.setdefault(volume.case_key, []).append(index)
    return {
        case_key: sorted(
            [volumes[index] for index in indices],
            key=lambda item: (
                float("inf") if item.distance_value is None else item.distance_value,
                item.x_range[0],
                item.source_label,
            ),
        )
        for case_key, indices in grouped_indices.items()
    }


def _x_covered(x: np.ndarray, covered_ranges: list[tuple[float, float]]) -> np.ndarray:
    covered = np.zeros(x.shape, dtype=bool)
    for xmin, xmax in covered_ranges:
        covered |= (x >= xmin) & (x <= xmax)
    return covered


def available_radial_output_paths(
    output_folder: Path,
    case_key: str,
) -> tuple[Path, Path, Path]:
    stem = f"{case_key}_radial_wake_deficit"
    for index in range(1000):
        suffix = "" if index == 0 else f"_{index:03d}"
        candidate_stem = f"{stem}{suffix}"
        output = output_folder / f"{candidate_stem}.png"
        manifest = output_folder / f"{candidate_stem}.csv"
        data = output_folder / f"{candidate_stem}_data.csv"
        if not output.exists() and not manifest.exists() and not data.exists():
            return output, manifest, data
    raise FileExistsError(
        f"Could not find an available output name for {stem} in {output_folder}"
    )


def plot_radial_group(
    case_key: str,
    volumes: list[RadialWakeVolume],
    output_folder: Path,
    axis_y: float,
    axis_z: float,
    radial_bin_width: float,
    invalid_samples: str,
    require_all_components: bool,
    min_valid_fraction: float,
    cmap_name: str,
    contour_step: float,
    contour_label_step: float,
    rotor_diameter: float = 1200.0,
    crop_fraction: float = 0.1,
    include_below_nacelle: bool = False,
    velocity_mode: str = "streamwise",
) -> Path:
    if not np.isfinite(rotor_diameter) or rotor_diameter <= 0:
        raise ValueError("rotor_diameter must be finite and positive")
    finite_arrays = [
        volume.wake_deficit[np.isfinite(volume.wake_deficit)] for volume in volumes
    ]
    finite_arrays = [values for values in finite_arrays if values.size]
    if not finite_arrays:
        raise ValueError(f"No finite radial wake-deficit values for {case_key}")
    finite_values = np.concatenate(finite_arrays)
    if finite_values.size == 0:
        raise ValueError(f"No finite radial wake-deficit values for {case_key}")
    vmin = float(np.nanpercentile(finite_values, 1.0))
    vmax = float(np.nanpercentile(finite_values, 99.0))
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad((1, 1, 1, 0))
    fig, ax = plt.subplots(figsize=(12, 6.2), constrained_layout=True)
    ax.set_facecolor("#f0f0f0")
    covered_ranges: list[tuple[float, float]] = []
    last_image = None
    manifest_rows = []
    data_rows = []
    for volume in volumes:
        overlap = _x_covered(volume.x, covered_ranges)
        visible = volume.wake_deficit.copy()
        visible[:, overlap] = np.nan
        radial_min = 0.0
        radial_max = float(volume.radial_centres[-1] + 0.5 * radial_bin_width)
        extent = (
            float(np.nanmin(volume.x)) / rotor_diameter,
            float(np.nanmax(volume.x)) / rotor_diameter,
            radial_min / rotor_diameter,
            radial_max / rotor_diameter,
        )
        last_image = ax.imshow(
            np.ma.masked_invalid(visible),
            origin="lower",
            extent=extent,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            zorder=2,
        )
        if contour_step > 0 and min(visible.shape) >= 2:
            contour_min = np.floor(vmin / contour_step) * contour_step
            contour_max = np.ceil(vmax / contour_step) * contour_step
            levels = np.arange(
                contour_min,
                contour_max + 0.5 * contour_step,
                contour_step,
            )
            if levels.size:
                xx, rr = np.meshgrid(volume.x / rotor_diameter, volume.radial_centres / rotor_diameter)
                contours = ax.contour(
                    xx,
                    rr,
                    visible,
                    levels=levels,
                    colors="black",
                    linewidths=0.45,
                    alpha=0.55,
                    zorder=4,
                )
                if contour_label_step > 0:
                    label_levels = [
                        level
                        for level in contours.levels
                        if np.isclose(
                            level / contour_label_step,
                            np.round(level / contour_label_step),
                            atol=1e-9,
                        )
                    ]
                    if label_levels:
                        ax.clabel(
                            contours,
                            levels=label_levels,
                            inline=True,
                            fmt="%.1f",
                            fontsize=7,
                            colors="black",
                        )
        ax.plot(
            [
                volume.x_range[0] / rotor_diameter,
                volume.x_range[1] / rotor_diameter,
                volume.x_range[1] / rotor_diameter,
                volume.x_range[0] / rotor_diameter,
                volume.x_range[0] / rotor_diameter,
            ],
            [extent[2], extent[2], extent[3], extent[3], extent[2]],
            color="black",
            linewidth=0.8,
            alpha=0.7,
            zorder=5,
        )
        covered_ranges.append(volume.x_range)
        manifest_rows.append(
            {
                "case_key": case_key,
                "source_label": volume.source_label,
                "distance_label": volume.distance_label,
                "rotor_diameter": rotor_diameter,
                "crop_fraction": crop_fraction,
                "include_below_nacelle": include_below_nacelle,
                "velocity_mode": velocity_mode,
                "axis_y": axis_y,
                "axis_z": axis_z,
                "radial_bin_width": radial_bin_width,
                "invalid_samples": invalid_samples,
                "require_all_components": require_all_components,
                "min_valid_fraction": min_valid_fraction,
                "contour_step": contour_step,
                "contour_label_step": contour_label_step,
                "overlap_x_columns_masked": int(overlap.sum()),
                "visible_cells": int(np.isfinite(visible).sum()),
                "path": str(volume.path),
            }
        )
        for radial_index, radius in enumerate(volume.radial_centres):
            for x_index, x_value in enumerate(volume.x):
                data_rows.append(
                    {
                        "case_key": case_key,
                        "source_label": volume.source_label,
                        "distance_label": volume.distance_label,
                        "x": float(x_value),
                        "x_over_d": float(x_value / rotor_diameter),
                        "r_over_d": float(radius / rotor_diameter),
                        "radial_distance": float(radius),
                        "wake_deficit": volume.wake_deficit[radial_index, x_index],
                        "count": int(volume.counts[radial_index, x_index]),
                        "masked_as_downstream_overlap": bool(overlap[x_index]),
                    }
                )

    assert last_image is not None
    cbar = fig.colorbar(last_image, ax=ax)
    cbar.set_label(r"$(U_\infty-\overline{|\mathbf{u}|})/U_\infty$" if velocity_mode == "mean-speed"
                   else r"$(U_\infty-|\overline{\mathbf{u}}|)/U_\infty$" if velocity_mode == "magnitude"
                   else r"$(U_\infty-\overline{u})/U_\infty$")
    ax.set_title(f"{case_key}: radial mean wake deficit", pad=12)
    ax.set_xlabel(r"$x/D$")
    ax.set_ylabel(r"$r/D$")
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.0, zorder=6)
    output, manifest, data_output = available_radial_output_paths(
        output_folder,
        case_key,
    )
    fig.savefig(output, dpi=220)
    plt.close(fig)
    write_manifest(manifest, manifest_rows)
    write_manifest(data_output, data_rows)
    return output


def static_on_moving_grid(moving: RadialWakeVolume, static: RadialWakeVolume) -> np.ndarray:
    """Interpolate within one volume only, preserving NaN holes and radial bins."""
    result = np.full_like(moving.wake_deficit, np.nan)
    order = np.argsort(static.x)
    x = static.x[order]
    if np.any(np.diff(x) <= 0):
        raise ValueError(f"Static x coordinates must be unique: {static.path}")
    for row, radius in enumerate(moving.radial_centres):
        matches = np.flatnonzero(np.isclose(static.radial_centres, radius))
        if matches.size:
            # Do not drop NaNs: interpolation across a missing sample stays missing.
            result[row] = np.interp(moving.x, x, static.wake_deficit[matches[0], order],
                                    left=np.nan, right=np.nan)
    return result


def combined_case_label(case_key: str, st_lf: float, st_hf: float) -> str:
    for suffix, st in (("LF", st_lf), ("HF", st_hf)):
        if case_key.endswith(suffix):
            return case_key[:-len(suffix)] + "\n" + rf"$St={st:g}$"
    return case_key


def plot_combined_radial(groups: dict[str, list[RadialWakeVolume]], args: argparse.Namespace,
                         run_manifest: dict) -> Path:
    static_key = args.static_case
    if static_key not in groups:
        raise ValueError(f"Combined plot requires static case {static_key!r}; pass a common parent folder or --static-case")
    preferred = ["SurgeLF", "SurgeHF", "PitchLF", "PitchHF"]
    moving_keys = sorted((key for key in groups if key != static_key),
                         key=lambda key: (preferred.index(key) if key in preferred else len(preferred), key))
    if not moving_keys:
        raise ValueError("Combined plot requires at least one moving case")
    static_by_distance = {}
    static_covered = []
    for volume in groups[static_key]:
        if volume.distance_value is None or volume.distance_value in static_by_distance:
            raise ValueError("Combined plot requires unique, known downstream distances in the static case")
        visible = volume.wake_deficit.copy()
        visible[:, _x_covered(volume.x, static_covered)] = np.nan
        static_covered.append(volume.x_range)
        static_by_distance[volume.distance_value] = RadialWakeVolume(
            volume.case_key, volume.distance_label, volume.distance_value, volume.source_label,
            volume.path, volume.x, volume.radial_centres, visible, volume.counts)
    rows = []
    records = []
    for key in [static_key, *moving_keys]:
        panels = []
        covered = []
        for volume in groups[key]:
            overlap = _x_covered(volume.x, covered)
            covered.append(volume.x_range)
            reference = static_by_distance.get(volume.distance_value)
            baseline = (static_on_moving_grid(volume, reference) if reference is not None
                        else np.full_like(volume.wake_deficit, np.nan))
            values = volume.wake_deficit.copy() if key == static_key else volume.wake_deficit - baseline
            values[:, overlap] = np.nan
            panels.append((volume, values))
            for ri, radius in enumerate(volume.radial_centres):
                for xi, x in enumerate(volume.x):
                    records.append({"case_key": key, "source_path": str(volume.path.resolve()),
                                    "static_path": str(reference.path.resolve()) if reference else "",
                                    "x_over_d": float(x / args.rotor_diameter),
                                    "r_over_d": float(radius / args.rotor_diameter),
                                    "case_deficit": float(volume.wake_deficit[ri, xi]),
                                    "static_deficit": float(baseline[ri, xi]),
                                    "plotted_value": float(values[ri, xi])})
        if not any(np.isfinite(values).any() for _, values in panels):
            raise ValueError(f"No valid {'static data' if key == static_key else 'moving/static overlap'} for {key}")
        rows.append((key, panels))
    static_values = np.concatenate([v[np.isfinite(v)] for _, v in rows[0][1]])
    differences = np.concatenate([v[np.isfinite(v)] for _, panels in rows[1:] for _, v in panels])
    lo, hi = float(static_values.min()), float(static_values.max())
    if lo == hi:
        lo, hi = lo - 0.01, hi + 0.01
    limit = args.difference_limit or max(float(np.max(np.abs(differences))), 1e-6)
    fig = plt.figure(figsize=(11, 1.75 * len(rows) + 0.8), layout="constrained")
    grid = fig.add_gridspec(len(rows), 2, width_ratios=[1, 0.025])
    axes = []
    images = []
    for index, (key, panels) in enumerate(rows):
        ax = fig.add_subplot(grid[index, 0], sharex=axes[0] if axes else None,
                             sharey=axes[0] if axes else None)
        axes.append(ax)
        cmap = plt.get_cmap(args.cmap if index == 0 else args.difference_cmap).copy()
        cmap.set_bad("white")
        for volume, values in panels:
            order = np.argsort(volume.x)
            x = volume.x[order]
            # Cell boundaries terminate at the cropped volume extent.
            if x.size < 2:
                raise ValueError("Combined plot needs at least two retained x samples per volume")
            x_edges = np.r_[x[0], (x[:-1] + x[1:]) / 2, x[-1]] / args.rotor_diameter
            r_edges = np.r_[0, volume.radial_centres + args.radial_bin_width / 2] / args.rotor_diameter
            image = ax.pcolormesh(x_edges, r_edges, np.ma.masked_invalid(values[:, order]),
                                 cmap=cmap, vmin=lo if index == 0 else -limit,
                                 vmax=hi if index == 0 else limit, shading="flat", rasterized=True)
        images.append(image)
        ax.set_ylabel(r"$r/D$")
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1.0, zorder=6)
        ax.text(-0.12, 0.5, combined_case_label(key, args.st_lf, args.st_hf),
                transform=ax.transAxes, ha="right", va="center", fontsize=11)
        ax.tick_params(axis="x", labelbottom=index == len(rows) - 1)
    axes[-1].set_xlabel(r"$x/D$")
    axes[0].set_xlim(min(v.x_range[0] for vs in groups.values() for v in vs) / args.rotor_diameter,
                     max(v.x_range[1] for vs in groups.values() for v in vs) / args.rotor_diameter)
    axes[0].set_ylim(0, max(v.radial_centres[-1] + args.radial_bin_width / 2
                           for vs in groups.values() for v in vs) / args.rotor_diameter)
    fig.colorbar(images[0], cax=fig.add_subplot(grid[0, 1]), label=r"$\delta_{\mathrm{static}}$")
    fig.colorbar(images[1], cax=fig.add_subplot(grid[1:, 1]),
                 label=r"$\delta_{\mathrm{moving}}-\delta_{\mathrm{static}}$")
    output, manifest_csv, data_csv = available_radial_output_paths(args.output_folder.resolve(), "combined")
    fig.savefig(output, dpi=220)
    plt.close(fig)
    write_manifest(data_csv, records)
    write_manifest(manifest_csv, [{"case_key": key, "label": combined_case_label(key, args.st_lf, args.st_hf),
                                  "static_case": static_key, "vmin": lo if i == 0 else -limit,
                                  "vmax": hi if i == 0 else limit,
                                  "cmap": args.cmap if i == 0 else args.difference_cmap}
                                 for i, (key, _) in enumerate(rows)])
    run_manifest["combined"] = {
        "case_order": [key for key, _ in rows], "static_color_limits": [lo, hi],
        "difference_color_limits": [-limit, limit],
        "comparison": "Subtract separately normalized radial deficits, moving minus static, at matching downstream distance; linearly interpolate static in x onto moving grid; same radial bins; no extrapolation or bridging NaN holes or volume gaps",
        "color_limits": "Static finite min/max; shared symmetric maximum absolute difference unless overridden; no contours in combined plot",
        "st_mapping": {"LF": args.st_lf, "HF": args.st_hf},
    }
    run_manifest["outputs"].append({"case_key": "combined", "plot": str(output),
                                    "manifest_csv": str(manifest_csv), "data_csv": str(data_csv)})
    return output


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot radial wake-deficit profiles from prepared 3D mean wake products."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "mean_inputs",
        nargs="+",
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
            "folder where plot PNGs and plot manifests are written; existing "
            "files are not overwritten"
        ),
    )
    parser.add_argument(
        "--axis-y",
        "--rotor-y",
        dest="axis_y",
        type=float,
        required=True,
        help="rotor-axis y coordinate, i.e. vertical coordinate",
    )
    parser.add_argument(
        "--axis-z",
        "--rotor-z",
        dest="axis_z",
        type=float,
        required=True,
        help="rotor-axis z coordinate, i.e. lateral/right-hand-rule coordinate",
    )
    parser.add_argument(
        "--include-below-nacelle",
        action="store_true",
        help="include y < rotor-y; by default discard data below rotor-axis height",
    )
    parser.add_argument(
        "--velocity-mode",
        choices=("streamwise", "magnitude", "mean-speed"), default="streamwise",
        help="magnitude uses the magnitude of the mean vector; mean-speed uses the saved temporal mean of instantaneous speed",
    )
    parser.add_argument(
        "--radial-bin-width",
        type=float,
        default=25.0,
        help="radial averaging bin width, in the same units as y/z",
    )
    parser.add_argument(
        "--invalid-samples",
        choices=INVALID_SAMPLE_MODES,
        default="nan",
        help="mean velocity samples excluded before radial averaging",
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
            "it contributes to the radial average"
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
                        help="fraction of each coordinate span discarded at both ends of x, y and z")
    parser.add_argument("--exclude-1-625d", action="store_true",
                        help="discard all volumes with distance label 1.625D")
    parser.add_argument("--rotor-diameter", type=float, default=1200.0,
                        help="rotor diameter in coordinate units, used for x/D and r/D")
    parser.add_argument("--combined", action="store_true", help="plot static deficit and moving-minus-static rows in one figure")
    parser.add_argument("--static-case", default="Static", help="case key used as the static reference")
    parser.add_argument("--difference-cmap", default="RdBu_r", help="diverging colormap for moving-minus-static")
    parser.add_argument("--difference-limit", type=float, help="positive symmetric difference color limit; default uses maximum absolute difference")
    parser.add_argument("--st-lf", type=float, default=0.6, help="St label for LF cases")
    parser.add_argument("--st-hf", type=float, default=1.5, help="St label for HF cases")
    parser.add_argument("--cmap", default="magma", help="Matplotlib colormap")
    parser.add_argument(
        "--contour-step",
        type=float,
        default=0.05,
        help="wake-deficit contour spacing; use 0 to disable contours",
    )
    parser.add_argument(
        "--contour-label-step",
        type=float,
        default=0.1,
        help="spacing for numeric contour labels; use 0 to disable labels",
    )
    return parser


def start_run_manifest(args: argparse.Namespace, mean_files: list[Path]) -> tuple[Path, dict]:
    """Reserve a distinct manifest for this invocation, including resolved metadata."""
    inputs = []
    for path in mean_files:
        stat = path.stat()
        with h5py.File(path, "r") as h5:
            coordinates = {}
            for axis in ("x", "y", "z"):
                values = h5[axis][:]
                lower, upper = float(np.min(values)), float(np.max(values))
                margin = args.crop_fraction * (upper - lower)
                retained = values[(values >= lower + margin) & (values <= upper - margin)]
                coordinates[axis] = {
                    "units_metadata": str(h5[axis].attrs.get("units", "unspecified")),
                    "original_range": [lower, upper],
                    "crop_bounds": [lower + margin, upper - margin],
                    "retained_range": [float(retained.min()), float(retained.max())] if retained.size else None,
                    "retained_count": int(retained.size),
                }
            inputs.append({
                "path": str(path.resolve()), "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "label": str(h5.attrs.get("label", path.parent.name)),
                "u_inf": _infer_u_inf(h5, args.u_inf),
                "u_inf_source": "cli" if args.u_inf is not None else "mean.nc attribute",
                "coordinates": coordinates,
            })
    script = Path(__file__).resolve()
    manifest = {
        "schema_version": 1,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "argv": [sys.executable, *sys.argv],
        "command_line": subprocess.list2cmdline([sys.executable, *sys.argv]),
        "working_directory": str(Path.cwd()),
        "script": str(script),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__, "h5py": h5py.__version__},
        "options": vars(args),
        "effective_exclude_patterns": [] if args.include_z0 else args.exclude_pattern,
        "assumptions": {
            "coordinates": "x streamwise, y vertical, z lateral; rotor coordinates, diameter and bin width share input coordinate units; no unit conversion",
            "crop": "Discard crop_fraction of each coordinate span at both ends of x, y and z before averaging; retain samples on crop bounds",
            "deficit": ("(u_inf - mean_instantaneous_speed) / u_inf; temporal mean of instantaneous vector magnitude"
                        if args.velocity_mode == "mean-speed" else "(u_inf - sqrt(u_mean^2 + v_mean^2 + w_mean^2)) / u_inf; magnitude of mean vector, not mean instantaneous speed"
                        if args.velocity_mode == "magnitude" else "(u_inf - u_mean) / u_inf; u_inf resolved separately for each input"),
            "effective_require_all_components": args.require_all_components or args.velocity_mode == "magnitude",
            "radial_average": "Unweighted mean of finite valid voxels in y-z annuli about (axis_y, axis_z); empty bins are NaN",
            "nacelle_filter": "Include all heights" if args.include_below_nacelle else "Exclude y < axis_y before averaging; retain rotor-axis height and above",
            "axes": "x / rotor_diameter and radius / rotor_diameter; no streamwise origin shift",
            "overlap": "Sort by distance then x range; mask downstream x columns covered by earlier cropped volumes",
            "color_limits": "Per-case 1st and 99th percentiles of finite cropped radial means, before overlap masking",
            "volume_labels": "Omitted; numeric contour labels controlled separately",
        },
        "inputs": inputs,
        "outputs": [],
    }
    for index in range(10000):
        suffix = "" if index == 0 else f"_{index:03d}"
        path = args.output_folder.resolve() / f"radial_wake_deficit_run{suffix}.json"
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(manifest, stream, indent=2, default=str)
                stream.write("\n")
            return path, manifest
        except FileExistsError:
            continue
    raise FileExistsError("No available run manifest filename")


def main() -> None:
    args = build_parser().parse_args()
    if not 0.0 <= args.min_valid_fraction <= 1.0:
        raise SystemExit("--min-valid-fraction must be between 0 and 1.")
    if not np.isfinite(args.rotor_diameter) or args.rotor_diameter <= 0:
        raise SystemExit("--rotor-diameter must be finite and positive.")
    if not np.isfinite(args.crop_fraction) or not 0 <= args.crop_fraction < 0.5:
        raise SystemExit("--crop-fraction must be in [0, 0.5).")
    if args.difference_limit is not None and (not np.isfinite(args.difference_limit) or args.difference_limit <= 0):
        raise SystemExit("--difference-limit must be finite and positive.")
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
        selected_files = []
        for path in mean_files:
            with h5py.File(path, "r") as h5:
                label = str(h5.attrs.get("label", path.parent.name))
            distance = parse_case_distance(label)[2]
            if distance is None or not np.isclose(distance, 1.625):
                selected_files.append(path)
        mean_files = selected_files
    if not mean_files:
        inputs = ", ".join(str(path) for path in args.mean_inputs)
        raise SystemExit(f"No mean.nc files found for input(s): {inputs}")
    manifest_path, run_manifest = start_run_manifest(args, mean_files)
    print(f"Run manifest: {manifest_path}", flush=True)
    try:
        try:
            volumes = [
                radial_average_wake_deficit(
                    path,
                    axis_y=args.axis_y,
                    axis_z=args.axis_z,
                    radial_bin_width=args.radial_bin_width,
                    invalid_samples=args.invalid_samples,
                    require_all_components=args.require_all_components,
                    min_valid_fraction=args.min_valid_fraction,
                    u_inf=args.u_inf,
                    crop_fraction=args.crop_fraction,
                    include_below_nacelle=args.include_below_nacelle,
                    velocity_mode=args.velocity_mode,
                )
                for path in mean_files
            ]
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        groups = group_radial_volumes(volumes)
        print(f"Found {len(mean_files)} mean files in {len(groups)} group(s).", flush=True)
        if args.combined:
            output = plot_combined_radial(groups, args, run_manifest)
            print(f"Saved combined plot: {output.resolve()}", flush=True)
        for case_key, items in ([] if args.combined else groups.items()):
            output = plot_radial_group(
                case_key,
                items,
                output_folder=output_folder,
                axis_y=args.axis_y,
                axis_z=args.axis_z,
                radial_bin_width=args.radial_bin_width,
                invalid_samples=args.invalid_samples,
                require_all_components=args.require_all_components,
                min_valid_fraction=args.min_valid_fraction,
                cmap_name=args.cmap,
                contour_step=args.contour_step,
                contour_label_step=args.contour_label_step,
                rotor_diameter=args.rotor_diameter,
                crop_fraction=args.crop_fraction,
                include_below_nacelle=args.include_below_nacelle,
                velocity_mode=args.velocity_mode,
            )
            run_manifest["outputs"].append({
                "case_key": case_key, "plot": str(output.resolve()),
                "manifest_csv": str(output.with_suffix(".csv").resolve()),
                "data_csv": str(output.with_name(output.stem + "_data.csv").resolve()),
            })
            print(f"Saved plot: {output.resolve()}", flush=True)
        run_manifest["status"] = "complete"
    except BaseException as exc:
        run_manifest["status"] = "failed"
        run_manifest["error"] = str(exc)
        raise
    finally:
        run_manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(run_manifest, indent=2, default=str) + "\n", encoding="utf-8")



if __name__ == "__main__":
    main()
