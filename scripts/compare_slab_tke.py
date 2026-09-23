"""Compare saved Flow and Static TKE volumes in fixed-width downstream slabs."""
import argparse
import csv
import json
from pathlib import Path
import re

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from common_mask_slab_velocity import align_axis


def discover(root, case):
    found = {}
    for path in root.glob(f"{case}*/tke.nc"):
        match = re.fullmatch(rf"{case}_(\d+(?:\.\d+)?)D", path.parent.name)
        if match:
            station = float(match[1])
            if station in found:
                raise ValueError(f"Duplicate station: {path}")
            found[station] = path
    return found


def read_volume(path, threshold):
    with h5py.File(path) as f:
        coords = [f[a][:].astype(float) for a in "zyx"]
        if any(not len(c) or not np.isfinite(c).all() or np.any(np.diff(c) <= 0) for c in coords):
            raise ValueError(f"Expected finite increasing coordinates: {path}")
        n = int(f.attrs["input_shape_time_z_y_x"][0])
        if n <= 0:
            raise ValueError(f"Invalid time count: {path}")
        shape = tuple(map(len, coords))
        energy, masks = [], []
        for component in "uvw":
            values = f[f"{component}_prime2_mean"][:].astype(float) / 2
            counts = f[f"{component}_prime2_count"][:]
            if values.shape != shape or counts.shape != shape:
                raise ValueError(f"Incompatible arrays: {path}")
            energy.append(values)
            masks.append(np.isfinite(values) & (values >= 0) & (counts / n > threshold))
        policy = {k: str(f.attrs.get(k, "unknown")) for k in ("invalid_samples", "zero_mask")}
    return coords, energy, np.logical_and.reduce(masks), policy


def slab_rows(station, coords, energies, common, diameter, width):
    xd = coords[2] / diameter
    # Half-open bins anchored at x/D=0; rounding avoids floating-point edge drift.
    bins = np.floor(np.round(xd / width, 10)).astype(int)
    rows = []
    for index in range(bins.min(), bins.max() + 1):
        selected = bins == index
        mask = common[:, :, selected]
        count = int(mask.sum())
        row = dict(station_D=station, slab_start_D=index * width,
                   slab_end_D=(index + 1) * width, x_over_d=(index + .5) * width,
                   retained_voxels=count, available_voxels=int(mask.size),
                   sampled_x_min_D=float(xd[selected].min()) if selected.any() else float("nan"),
                   sampled_x_max_D=float(xd[selected].max()) if selected.any() else float("nan"))
        for case, components in energies.items():
            means = [float(v[:, :, selected][mask].mean()) if count else float("nan") for v in components]
            for key, value in zip(("u", "v", "w", "total"), means + [sum(means)]):
                row[f"{case}_{key}"] = value
        for key in ("u", "v", "w", "total"):
            row[f"difference_{key}"] = row[f"Static_{key}"] - row[f"Flow_{key}"]
            denominator = row[f"Static_{key}"]
            row[f"flow_percent_of_static_{key}"] = (
                100 * row[f"Flow_{key}"] / denominator
                if np.isfinite(denominator) and denominator > 0 else float("nan"))
        rows.append(row)
    return rows


def trim_edge_slabs(rows, count=1):
    """Remove geometric edge bins, before considering their valid-voxel counts."""
    if count < 0:
        raise ValueError("Edge slab count must be nonnegative")
    ordered = sorted(rows, key=lambda row: row["x_over_d"])
    return ordered[count:-count] if count else ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-root", type=Path, required=True)
    parser.add_argument("--static-root", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--rotor-diameter", type=float, default=1200, help="In input coordinate units")
    parser.add_argument("--slab-width-d", type=float, default=.1)
    parser.add_argument("--min-valid-fraction", type=float, default=.8)
    parser.add_argument("--exclude-stations", type=float, nargs="*", default=[1.625],
                        help="Station labels in D to omit (default: 1.625)")
    parser.add_argument("--edge-slabs", type=int, default=1,
                        help="Bins removed from each end of each volume (default: 1)")
    args = parser.parse_args()
    if not (np.isfinite(args.rotor_diameter) and args.rotor_diameter > 0 and
            np.isfinite(args.slab_width_d) and args.slab_width_d > 0 and 0 <= args.min_valid_fraction < 1):
        parser.error("Require positive finite diameter/width and coverage in [0,1)")
    if args.edge_slabs < 0 or not all(np.isfinite(args.exclude_stations)):
        parser.error("Require nonnegative edge count and finite excluded stations")
    if args.output_folder.exists():
        parser.error("Use a new output folder")
    sources = {"Flow": discover(args.flow_root, "Flow"), "Static": discover(args.static_root, "Static")}
    sources = {case: {station: path for station, path in paths.items()
                      if not any(np.isclose(station, excluded) for excluded in args.exclude_stations)}
               for case, paths in sources.items()}
    if not sources["Flow"] or sources["Flow"].keys() != sources["Static"].keys():
        parser.error("Require matching Flow_<station>D/tke.nc and Static_<station>D/tke.nc files")
    rows, audits = [], []
    for station in sorted(sources["Flow"]):
        loaded = {case: read_volume(paths[station], args.min_valid_fraction) for case, paths in sources.items()}
        if loaded["Flow"][3] != loaded["Static"][3]:
            raise ValueError(f"Different missing-sample policies at {station}D")
        target = []
        for axis, ref in enumerate(loaded["Flow"][0]):
            low = max(v[0][axis].min() for v in loaded.values())
            high = min(v[0][axis].max() for v in loaded.values())
            target.append(ref[(ref >= low) & (ref <= high)])
            if not target[-1].size:
                raise ValueError(f"No shared spatial extent at {station}D")
        energies, masks = {}, []
        for case, (coords, components, valid, _) in loaded.items():
            energies[case] = []
            for values in components:
                mask = valid.copy()
                for axis, (source, dest) in enumerate(zip(coords, target)):
                    values, mask = align_axis(values, mask, source, dest, axis)
                energies[case].append(values)
                masks.append(mask)
        common = np.logical_and.reduce(masks)
        all_slabs = slab_rows(station, target, energies, common, args.rotor_diameter, args.slab_width_d)
        selected_slabs = trim_edge_slabs(all_slabs, args.edge_slabs)
        if not selected_slabs:
            raise ValueError(f"No slabs left after edge exclusion at {station}D")
        rows.extend(selected_slabs)
        audits.append(dict(station_D=station, retained_voxels=int(common.sum()), total_voxels=int(common.size),
                           slabs_before_trimming=len(all_slabs), plotted_slabs=len(selected_slabs),
                           plotted_x_range_D=[selected_slabs[0]["x_over_d"], selected_slabs[-1]["x_over_d"]],
                           sources={c: str(p[station].resolve()) for c, p in sources.items()}))
    if not any(r["retained_voxels"] for r in rows):
        raise ValueError("No common valid voxels")
    args.output_folder.mkdir(parents=True, exist_ok=False)
    with (args.output_folder / "slab_tke.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    percent_ax = ax.twinx()
    # Okabe–Ito colors; distinct marker shapes also identify components in grayscale.
    components = (("u", "#0072B2", "o", r"$u$ (streamwise)"),
                  ("v", "#D55E00", "s", r"$v$ (vertical)"),
                  ("w", "#009E73", "^", r"$w$ (lateral)"))
    for key, color, marker, label in components:
        for station in sorted(sources["Flow"]):
            segment = [r for r in rows if r["station_D"] == station]
            x = [r["x_over_d"] for r in segment]
            ax.plot(x, [r[f"Static_{key}"] for r in segment], color=color,
                    linestyle="-", marker=marker, markersize=3.5, linewidth=1.6)
            percent_ax.plot(x, [r[f"flow_percent_of_static_{key}"] for r in segment],
                            color=color, linestyle="--", marker=marker, markersize=3.5,
                            markerfacecolor="white", markeredgewidth=.9, linewidth=1.3)
    ax.set(xlabel=r"Downstream $x/D$",
           ylabel=r"Static component TKE, $\frac{1}{2}\langle u_i'^2\rangle$ [m$^2$ s$^{-2}$]")
    percent_ax.set_ylabel(r"Flow / Static component TKE [%]")
    ax.set_ylim(bottom=0)
    percent_ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=.18, linewidth=.6)
    ax.spines["top"].set_visible(False)
    percent_ax.spines["top"].set_visible(False)
    handles = [Line2D([], [], color=color, marker=marker, linewidth=1.6, markersize=4,
                      label=label) for _, color, marker, label in components]
    handles += [Line2D([], [], color="0.25", linestyle="-", label="Static (left axis)"),
                Line2D([], [], color="0.25", linestyle="--", label="Flow / Static (right axis)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False,
               fontsize=9, columnspacing=1.5)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(args.output_folder / f"slab_tke.{ext}", dpi=300)
    plt.close(fig)
    (args.output_folder / "manifest.json").write_text(json.dumps(dict(
        rotor_diameter=args.rotor_diameter, slab_width_d=args.slab_width_d,
        min_valid_fraction=args.min_valid_fraction, volumes=audits,
        excluded_stations_D=args.exclude_stations, edge_slabs_per_end=args.edge_slabs,
        plotted_components=["u", "v", "w"], percentage="100 * Flow_component / Static_component; NaN if Static <= 0",
        colors={key: color for key, color, _, _ in components},
        method="Equal-voxel mean of 0.5*component variance; total is their sum. Strict coverage cutoff. "
        "All components/cases share support on cropped Flow grid, linear alignment without extrapolation. "
        "Slabs are half-open, anchored at zero; geometric edge bins removed per settings. Separate station segments. "
        "Measured common region, no wake-deficit mask. Difference is Static minus Flow; not a production budget."
    ), indent=2))
    print(f"Saved plots and data to {args.output_folder.resolve()}")


if __name__ == "__main__":
    main()
