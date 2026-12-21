"""Plot y-z wake deficit or turbulence intensity slices and motion-minus-static rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Circle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_radial_wake_deficit import (
    _infer_u_inf, _valid_volume_mask, combined_case_label,
    discover_radial_mean_files,
)
from scripts.plot_mean_wake_z0 import parse_case_distance

CASES = ("Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF")


def ti_statistics_file(path, output_folder):
    source = path.with_name("tke.nc")
    if source.exists():
        return source
    from scripts.plot_turbulence_intensity import statistics_from_mean
    source = path.with_name("interpolated_velocity.nc")
    cache = output_folder / "ti_statistics" / (path.parent.name + ".nc")
    signature = np.array([path.stat().st_mtime_ns, path.stat().st_size,
                          source.stat().st_mtime_ns, source.stat().st_size])
    if cache.exists():
        with h5py.File(cache) as saved:
            if np.array_equal(saved.attrs.get("signature"), signature):
                return cache
    print(f"Computing TI statistics: {path.parent.name}", flush=True)
    with h5py.File(source) as flow, h5py.File(path) as mean:
        chunk_size = flow["u"].chunks[0] if flow["u"].chunks else 32
        _, rms, count = statistics_from_mean(flow, mean, chunk_size=chunk_size)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(cache, "w") as saved:
            saved.attrs["signature"] = signature
            saved.attrs["input_shape_time_z_y_x"] = flow["u"].shape
            saved.attrs["source"] = str(source.resolve())
            saved.attrs["mean_file"] = str(path.resolve())
            for name in ("x", "y", "z"):
                saved.create_dataset(name, data=mean[name][:])
            saved.create_dataset("u_prime2_mean", data=rms ** 2)
            saved.create_dataset("u_prime2_count", data=count)
    return cache


def interpolate_axis(values, coordinates, targets, axis):
    """Linear interpolation without extrapolation or bridging missing samples."""
    moved = np.moveaxis(values, axis, -1)
    flat = moved.reshape(-1, coordinates.size)
    result = np.array([np.interp(targets, coordinates, row, left=np.nan, right=np.nan)
                       for row in flat])
    return np.moveaxis(result.reshape(*moved.shape[:-1], len(targets)), -1, axis)


def load_volume(path, args):
    with h5py.File(path) as h5:
        coords = [h5[name][:].astype(float) for name in ("z", "y", "x")]
        speed = _infer_u_inf(h5, args.u_inf)
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError(f"Expected positive finite u_inf: {path}")
        mean_u = h5["u_mean"][:].astype(float)
        values = (speed - mean_u) / speed
        if args.quantity == "turbulence-intensity":
            with h5py.File(ti_statistics_file(path, args.output_folder)) as tke:
                for name, coord in zip(("z", "y", "x"), coords):
                    if not np.array_equal(tke[name][:], coord):
                        raise ValueError(f"TKE and mean coordinates differ: {path}")
                variance = tke["u_prime2_mean"][:].astype(float)
                count = tke["u_prime2_count"][:]
                n_times = int(tke.attrs["input_shape_time_z_y_x"][0])
                if variance.shape != mean_u.shape:
                    raise ValueError(f"TKE and mean shapes differ: {path}")
                valid = ((count >= max(2, np.ceil(args.min_valid_fraction * n_times)))
                         & np.isfinite(variance) & (variance >= 0)
                         & np.isfinite(mean_u) & (abs(mean_u) > 0.01))
                values = np.divide(np.sqrt(np.maximum(variance, 0)), abs(mean_u),
                                   out=np.full_like(mean_u, np.nan), where=valid)
        values[~_valid_volume_mask(h5, args.invalid_samples, False,
                                   args.min_valid_fraction)] = np.nan
    for axis, coord in enumerate(coords):
        if not np.all(np.isfinite(coord)) or np.any(np.diff(coord) <= 0):
            raise ValueError(f"Coordinates must be finite and increasing: {path}")
        margin = args.crop_fraction * (coord[-1] - coord[0])
        indices = np.flatnonzero((coord >= coord[0] + margin) & (coord <= coord[-1] - margin))
        if indices.size < 2:
            raise ValueError(f"Need at least two retained coordinates per axis: {path}")
        coords[axis] = coord[indices]
        values = np.take(values, indices, axis=axis)
    return coords, values, speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--quantity", choices=("wake-deficit", "turbulence-intensity"),
                        default="wake-deficit", help="TI = sqrt(mean(u_prime^2)) / abs(u_mean), in fraction units")
    parser.add_argument("--rotor-diameter", type=float, default=1200)
    parser.add_argument("--rotor-y", type=float, default=0)
    parser.add_argument("--rotor-z", type=float, default=0)
    parser.add_argument("--crop-fraction", type=float, default=0.1)
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument("--invalid-samples", choices=("zero-or-nan", "nan"), default="zero-or-nan")
    parser.add_argument("--u-inf", type=float)
    parser.add_argument("--slice-fraction", type=float, default=0.5,
                        help="Position within each cropped static volume's x span")
    parser.add_argument("--slices-per-volume", type=int, choices=(1, 2), default=1,
                        help="Two uses one-third and two-thirds of the cropped x span, overriding --slice-fraction")
    parser.add_argument("--cmap", default="magma")
    parser.add_argument("--difference-cmap", default="RdBu_r")
    parser.add_argument("--difference-limit", type=float)
    parser.add_argument("--binned", action="store_true",
                        help="Use discrete color bins (static 0.1, difference 0.025 by default)")
    parser.add_argument("--static-bin-step", type=float, default=0.1)
    parser.add_argument("--difference-bin-step", type=float, default=0.025)
    parser.add_argument("--st-lf", type=float, default=0.6)
    parser.add_argument("--st-hf", type=float, default=1.5)
    args = parser.parse_args()
    if any(not np.isfinite(step) or step <= 0
           for step in (args.static_bin_step, args.difference_bin_step)):
        parser.error("Color bin steps must be positive and finite")
    if not (0 <= args.crop_fraction < 0.5 and 0 <= args.min_valid_fraction <= 1
            and 0 <= args.slice_fraction <= 1 and np.isfinite(args.rotor_diameter)
            and args.rotor_diameter > 0):
        parser.error("Invalid crop, validity, slice fraction, or rotor diameter")
    if args.difference_limit is not None and not (np.isfinite(args.difference_limit) and args.difference_limit > 0):
        parser.error("--difference-limit must be positive and finite")
    paths = {}
    for path in discover_radial_mean_files([args.input], False):
        with h5py.File(path) as h5:
            case, _, distance = parse_case_distance(str(h5.attrs.get("label", path.parent.name)))
        if case not in CASES or distance == 1.625:
            continue
        if distance is None or (case, distance) in paths:
            raise ValueError(f"Unknown or duplicate case/volume: {path}")
        paths[case, distance] = path
    distances = sorted(d for c, d in paths if c == "Static")
    if len(distances) != 4 or any((c, d) not in paths for c in CASES for d in distances):
        raise ValueError("Need four static volumes and matching SurgeLF/HF and PitchLF/HF volumes (excluding 1.625D)")
    panels, records, arrays = {}, [], {}
    fractions = [args.slice_fraction] if args.slices_per_volume == 1 else [1 / 3, 2 / 3]
    selections = [(distance, fraction) for distance in distances for fraction in fractions]
    ncols = len(selections)
    selected_indices = set()
    for col, (distance, fraction) in enumerate(selections):
        coords, static, static_speed = load_volume(paths["Static", distance], args)
        z, y, x = coords
        above_axis = y > args.rotor_y
        if not np.any(above_axis):
            raise ValueError(f"No retained samples above y/D = 0: {distance}D")
        y = y[above_axis]
        static = static[:, above_axis, :]
        target = x[0] + fraction * (x[-1] - x[0])
        index = int(np.argmin(abs(x - target)))
        if (distance, index) in selected_indices:
            raise ValueError(f"Requested slices resolve to the same x sample: {distance}D")
        selected_indices.add((distance, index))
        used_x = float(x[index])
        baseline = static[:, :, index]
        for row, case in enumerate(CASES):
            speed = static_speed
            if row == 0:
                deficit = baseline
            else:
                moving_coords, moving, speed = load_volume(paths[case, distance], args)
                # Reduce x first, then sample the reference y-z grid. Keep NaN holes.
                moving = interpolate_axis(moving, moving_coords[2], [used_x], 2)[:, :, 0]
                moving = interpolate_axis(moving, moving_coords[0], z, 0)
                deficit = interpolate_axis(moving, moving_coords[1], y, 1)
            values = deficit if row == 0 else deficit - baseline
            if not np.isfinite(values).any():
                raise ValueError(f"No valid slice/overlap: {case}, {distance}D")
            panels[row, col] = (z, y, values, used_x)
            key = f"{case}_{distance:g}D"
            if args.slices_per_volume > 1:
                key += f"_slice{col % args.slices_per_volume + 1}"
            arrays[key + ("_ti" if args.quantity == "turbulence-intensity" else "_deficit")] = deficit
            arrays[key + "_plotted"] = values
            arrays[key + "_z"] = z
            arrays[key + "_y"] = y
            records.append(dict(case=case, volume_distance=distance, x=used_x,
                                slice_fraction=fraction, column=col, x_index=index,
                                x_over_d=used_x / args.rotor_diameter, u_inf=speed,
                                source=str(paths[case, distance].resolve()),
                                statistics_source=str(ti_statistics_file(paths[case, distance], args.output_folder).resolve())
                                if args.quantity == "turbulence-intensity" else None,
                                valid_pixels=int(np.isfinite(values).sum())))
    render_slices(args, panels, records, arrays)


def render_slices(args, panels, records, arrays):
    """Render extracted slices, also usable without rereading time series."""
    ncols = len({column for _, column in panels})
    static_values = np.concatenate([p[2][np.isfinite(p[2])] for (r, c), p in panels.items() if r == 0])
    lo, hi = float(static_values.min()), float(static_values.max())
    if lo == hi:
        lo, hi = lo - 0.01, hi + 0.01
    limit = args.difference_limit or max(max(float(np.nanmax(abs(p[2])))
                                            for (r, c), p in panels.items() if r > 0), 1e-6)
    static_bounds = difference_bounds = None
    if args.binned:
        step = args.static_bin_step
        static_bounds = np.arange(np.floor(lo / step), np.ceil(hi / step) + 1) * step
        step = args.difference_bin_step
        n = int(np.ceil(limit / step))
        difference_bounds = np.arange(-n, n + 1) * step
        lo, hi = float(static_bounds[0]), float(static_bounds[-1])
        limit = float(difference_bounds[-1])
    fig = plt.figure(figsize=(2.25 * ncols + 2, 12), layout="constrained")
    grid = fig.add_gridspec(5, ncols + 1, width_ratios=[1] * ncols + [0.06])
    axes, images = [], []
    for row, case in enumerate(CASES):
        cmap = plt.get_cmap(args.cmap if row == 0 else args.difference_cmap).copy()
        bounds = static_bounds if row == 0 else difference_bounds
        if args.binned:
            cmap = cmap.resampled(len(bounds) - 1)
            color_options = dict(norm=BoundaryNorm(bounds, cmap.N, clip=True))
        else:
            color_options = dict(vmin=lo if row == 0 else -limit,
                                 vmax=hi if row == 0 else limit)
        cmap.set_bad("white")
        for col in range(ncols):
            ax = fig.add_subplot(grid[row, col], sharex=axes[0] if axes else None,
                                 sharey=axes[0] if axes else None)
            axes.append(ax)
            z, y, values, used_x = panels[row, col]
            image = ax.pcolormesh((z - args.rotor_z) / args.rotor_diameter,
                                 (y - args.rotor_y) / args.rotor_diameter,
                                 np.ma.masked_invalid(values.T), cmap=cmap,
                                 **color_options,
                                 shading="nearest", rasterized=True)
            ax.set_aspect("equal", adjustable="box")
            # Nominal rotor edge in hub-centred transverse coordinates.
            limits = ax.get_xlim(), ax.get_ylim()
            ax.add_patch(Circle((0, 0), 0.5, fill=False, edgecolor="black",
                                linestyle="--", linewidth=1.0, zorder=6))
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
            ax.tick_params(labelbottom=row == 4, labelleft=col == 0)
            if row == 0:
                ax.set_title(rf"$x/D={used_x / args.rotor_diameter:.2f}$", fontsize=11)
            if col == 0:
                ax.set_ylabel(r"$y/D$")
                ax.text(-0.55, 0.5, combined_case_label(case, args.st_lf, args.st_hf),
                        transform=ax.transAxes, ha="right", va="center", fontsize=11)
            if row == 4:
                ax.set_xlabel(r"$z/D$")
        images.append(image)
    axes[0].set_ylim(bottom=0)
    symbol = r"\mathrm{TI}" if args.quantity == "turbulence-intensity" else r"\delta"
    fig.colorbar(images[0], cax=fig.add_subplot(grid[0, ncols]),
                 ticks=static_bounds, label=rf"${symbol}_{{\mathrm{{static}}}}$")
    fig.colorbar(images[1], cax=fig.add_subplot(grid[1:, ncols]),
                 ticks=difference_bounds,
                 label=rf"${symbol}_{{\mathrm{{moving}}}}-{symbol}_{{\mathrm{{static}}}}$")
    args.output_folder.mkdir(parents=True, exist_ok=True)
    stem = args.output_folder / ("turbulence_intensity_yz_combined" if args.quantity == "turbulence-intensity"
                                 else "wake_deficit_yz_combined")
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix("." + ext), dpi=220)
    plt.close(fig)
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    manifest = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    method="Nearest measured static x slices to requested fractions of cropped x span; motion linearly interpolated to the same physical x,y,z; no extrapolation or bridging NaN holes. Only samples above rotor-relative y/D=0 retained after cropping. Deficit=(u_inf-u_mean)/u_inf, normalized per case. 1.625D excluded.",
                    static_color_limits=[lo, hi], difference_color_limits=[-limit, limit], planes=records)
    if args.quantity == "turbulence-intensity":
        manifest["method"] = manifest["method"].replace(
            "Deficit=(u_inf-u_mean)/u_inf, normalized per case.",
            "TI=sqrt(u_prime2_mean)/abs(u_mean), in fraction units, using saved tke.nc variance or cached variance calculated about the saved temporal mean. Includes coherent unsteadiness. At least two samples and abs(u_mean)>0.01 required. Differences are moving TI minus static TI.")
    if args.binned:
        manifest["static_bin_edges"] = static_bounds.tolist()
        manifest["difference_bin_edges"] = difference_bounds.tolist()
    stem.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
