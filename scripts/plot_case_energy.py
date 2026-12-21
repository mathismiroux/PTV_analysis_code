"""Compare saved forcing-response energies on shared spatial support across cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptv_flow.forcing_response import ENERGY_FIELDS, cell_edges, clipped_widths, reduce_energy, write_csv
from scripts.common_mask_slab_velocity import align_axis
from scripts.compare_slab_tke import trim_edge_slabs
from scripts.plot_integrated_wake_deficit import _case_style, case_order


CASES = ("Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF")


def discover(root, run, cases, excluded):
    groups = {}
    for path in sorted(root.glob(f"*/{run}/forcing_response/energy_maps.h5")):
        match = re.fullmatch(r"(.+)_(\d+(?:\.\d+)?)D", path.parents[2].name)
        if not match or match[1] not in cases:
            continue
        case, station = match[1], float(match[2])
        if any(np.isclose(station, value) for value in excluded):
            continue
        groups.setdefault(station, {})[case] = path
    if not groups:
        raise ValueError("No saved energy maps found for the selected run/cases")
    for station, group in groups.items():
        if set(group) != set(cases):
            raise ValueError(f"Missing cases at {station:g}D: {sorted(set(cases) - set(group))}")
    return groups


def load_maps(path):
    with h5py.File(path) as f:
        metadata = json.loads(f.attrs["metadata_json"])
        coordinates = [f[a + "_D"][:].astype(float) for a in "zyx"]
        for c in coordinates:
            cell_edges(c)
        maps = {key: f[key][:] for key in (*ENERGY_FIELDS, "valid_fraction", "support")}
    shape = tuple(map(len, coordinates))
    if any(v.shape != shape for v in maps.values()):
        raise ValueError(f"Inconsistent energy-map dimensions: {path}")
    return coordinates, maps, metadata


def rotor_disk_cell_areas(z_edges, y_edges, bounds):
    """Area of each transverse cell inside the requested window and rotor disk."""
    radius = .5
    z_edges = np.clip(z_edges, *bounds["z"])
    y_edges = np.clip(y_edges, *bounds["y"])
    areas = np.zeros((len(z_edges) - 1, len(y_edges) - 1))
    for iz, (z0, z1) in enumerate(zip(z_edges[:-1], z_edges[1:])):
        for iy, (y0, y1) in enumerate(zip(y_edges[:-1], y_edges[1:])):
            if z0 == z1 or y0 == y1:
                continue
            nearest_z, nearest_y = np.clip(0, z0, z1), np.clip(0, y0, y1)
            if np.hypot(nearest_z, nearest_y) >= radius:
                continue
            if np.hypot(max(abs(z0), abs(z1)), max(abs(y0), abs(y1))) <= radius:
                areas[iz, iy] = (z1 - z0) * (y1 - y0)
                continue

            def disk_width(y):
                half_width = np.sqrt(max(0, radius**2 - y**2))
                return max(0, min(z1, half_width) - max(z0, -half_width))

            low, high = max(y0, -radius), min(y1, radius)
            breaks = [sign * np.sqrt(radius**2 - z**2) for z in (z0, z1)
                      if abs(z) < radius for sign in (-1, 1)]
            areas[iz, iy] = quad(disk_width, low, high,
                                 points=sorted({y for y in breaks if low < y < high}))[0]
    return areas


def compare_station(station, loaded, bounds, edge_slabs, rotor_disk=False):
    """Align saved maps without extrapolation, then intersect all case masks."""
    cases = sorted(loaded, key=case_order)
    metadata = loaded[cases[0]][2]
    keys = ("rotor_diameter", "rotor_y", "rotor_z", "min_valid_fraction", "phase_bins",
            "min_phase_samples", "exclude_filled", "zero_invalid", "slab_width_D", "slab_origin_D")
    for case in cases:
        if any(loaded[case][2][key] != metadata[key] for key in keys):
            raise ValueError(f"Incompatible analysis settings at {station:g}D: {case}")
    width, origin = metadata["slab_width_D"], metadata["slab_origin_D"]
    reference = loaded[cases[0]][0]
    target = []
    for axis, coord in enumerate(reference):
        low = max(v[0][axis][0] for v in loaded.values())
        high = min(v[0][axis][-1] for v in loaded.values())
        selected = coord[(coord >= low) & (coord <= high)]
        cell_edges(selected)
        target.append(selected)
    edges = [cell_edges(c) for c in target]
    area = clipped_widths(edges[0], bounds["z"])[:, None] * clipped_widths(edges[1], bounds["y"])[None, :]
    requested_area = np.prod([hi - lo for lo, hi in bounds.values()])
    if rotor_disk:
        area = rotor_disk_cell_areas(edges[0], edges[1], bounds)
        requested_area = rotor_disk_cell_areas(bounds["z"], bounds["y"], bounds).item()
        if requested_area <= 0:
            raise ValueError("The requested window does not intersect the rotor disk")
    aligned, masks, retained_bins = {}, [], []
    for case in cases:
        coords, maps, meta = loaded[case]
        aligned[case] = {}
        required = {"total_energy"}
        if meta["frequency_hz"] is not None:
            required.update(("forcing_energy", "phase_locked_energy", "residual_energy"))
        for key in (*ENERGY_FIELDS, "valid_fraction"):
            values, valid = maps[key], maps["support"].copy()
            for axis, (source, dest) in enumerate(zip(coords, target)):
                values, valid = align_axis(values, valid, source, dest, axis)
            aligned[case][key] = values
            if key in required:
                masks.append(valid & np.isfinite(values))
        # Trim the geometric ends of EACH original volume, before mask filtering.
        first = int(np.floor(np.round((coords[2][0] - origin) / width, 10)))
        last = int(np.ceil(np.round((coords[2][-1] - origin) / width, 10)))
        bins = [dict(x_over_d=origin + (i + .5) * width, index=i) for i in range(first, last)]
        retained_bins.append({r["index"] for r in trim_edge_slabs(bins, edge_slabs)})
    common = np.logical_and.reduce(masks)
    if rotor_disk:
        common &= area[:, :, None] > 0
    bins = sorted(set.intersection(*retained_bins))
    if not bins:
        raise ValueError(f"No shared slabs after edge trimming at {station:g}D")
    rows = []
    for case in cases:
        aligned[case]["support"] = common
        for index in bins:
            lo, hi = origin + index * width, origin + (index + 1) * width
            weights = area[:, :, None] * clipped_widths(edges[2], (lo, hi))[None, None, :]
            row = reduce_energy(aligned[case], weights, requested_area * width)
            rows.append(dict(case=case, station_D=station, x_D=(lo + hi) / 2,
                             x_lower_D=lo, x_upper_D=hi, **row))
    if not any(r["supported_voxels"] for r in rows):
        raise ValueError(f"No shared valid support at {station:g}D")
    return rows, dict(station_D=station, reference_case=cases[0],
                      grid_shape=list(common.shape), shared_voxels=int(common.sum()),
                      retained_slab_centres_D=[origin + (i + .5) * width for i in bins])


def plot_comparison(rows, cases, output, u_inf=None):
    from scripts.plot_upper_band_uv_profiles import FONT_SIZE, LEGEND_LABELS, WIDTH_INCHES

    with plt.rc_context({"font.size": FONT_SIZE, "text.usetex": True,
                         "font.family": "serif", "font.serif": ["Times"]}):
        plot_manuscript_profiles(rows, cases, output, FONT_SIZE, LEGEND_LABELS, WIDTH_INCHES, u_inf)


def plot_manuscript_profiles(rows, cases, output, font_size, labels, width, u_inf=None):
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.45), sharex=True, sharey=True,
                             layout="constrained")
    scale = 1 if u_inf is None else 1 / u_inf**2
    panels = (("total_energy", "K"), ("phase_locked_energy", r"\tilde{K}"),
              ("residual_energy", "K''"))
    static_phase_reference = any(
        row["case"] == "Static" and np.isfinite(row["phase_locked_energy"]) for row in rows
    )
    static_reference_color = "0.55"
    for ax, letter, (key, symbol) in zip(axes, "abc", panels):
        ylabel = (rf"${symbol}$ $[\mathrm{{m}}^2\,\mathrm{{s}}^{{-2}}]$" if u_inf is None
                  else rf"${symbol}/U_\infty^2$")
        for case in cases:
            style = _case_style(CASES.index(case))
            style.update(marker="o", markersize=1.5, linewidth=.8)
            if case == "Static" and letter != "a":
                style["color"] = static_reference_color
            for station in sorted({r["station_D"] for r in rows}):
                segment = sorted((r for r in rows if r["case"] == case and r["station_D"] == station),
                                 key=lambda r: r["x_D"])
                ax.plot([r["x_D"] for r in segment], [scale * r[key] for r in segment], **style)
        ax.set_title(f"({letter})", loc="left", fontsize=font_size, fontweight="normal", pad=4)
        ax.set(xlabel=r"$x/D$", ylabel=ylabel,
               xlim=(.5, 5.3), xticks=range(1, 6))
        ax.tick_params(axis="y", labelleft=letter == "a")
        ax.set_box_aspect(.75)
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_ylim(bottom=0)
    handles = [Line2D([], [], label=labels[c], **{
        **_case_style(CASES.index(c)), "marker": "o", "markersize": 2.5, "linewidth": .8,
    }) for c in cases]
    if static_phase_reference:
        handles.insert(1, Line2D([], [], label=r"Static, phase averaged at $St=0.6$",
                                 color=static_reference_color, marker="o", markersize=2.5,
                                 linewidth=.8))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
               columnspacing=.9, handlelength=1.5, handletextpad=.45)
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(output / f"case_energy.{suffix}", dpi=300)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Root containing case/station folders")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--pod-run", default="pod_energy_valid90")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--exclude-stations", type=float, nargs="*", default=[1.625])
    parser.add_argument("--edge-slabs", type=int, default=1,
                        help="Remove this many geometric slabs per volume end (default: 1)")
    parser.add_argument("--u-inf", type=float, help="Inflow velocity in m/s for normalizing the plotted energies")
    parser.add_argument("--static-2hz-maps", type=Path,
                        help="Directory containing Static_<station>D/forcing_response/energy_maps.h5 references")
    parser.add_argument("--rotor-disk", action="store_true",
                        help="Restrict common-support averaging to the disk r/D <= 0.5")
    args = parser.parse_args(argv)
    if args.u_inf is not None and (not np.isfinite(args.u_inf) or args.u_inf <= 0):
        parser.error("--u-inf must be finite and positive")
    if args.edge_slabs < 0 or not np.isfinite(args.exclude_stations).all():
        parser.error("Require nonnegative edge count and finite excluded stations")
    if args.output_folder.exists():
        parser.error("Choose a new output folder")
    cases = sorted(set(args.cases), key=case_order)
    groups = discover(args.root, args.pod_run, cases, args.exclude_stations)
    if args.static_2hz_maps is not None:
        if "Static" not in cases:
            parser.error("--static-2hz-maps requires Static in --cases")
        for station, group in groups.items():
            path = args.static_2hz_maps / f"Static_{station:g}D" / "forcing_response" / "energy_maps.h5"
            with h5py.File(path) as f:
                metadata = json.loads(f.attrs["metadata_json"])
            if metadata["case"] != "Static" or metadata["frequency_hz"] != 2:
                raise ValueError(f"Expected a stationary energy map folded at 2 Hz: {path}")
            group["Static"] = path
    loaded = {station: {c: load_maps(p) for c, p in group.items()} for station, group in groups.items()}
    bounds = {axis: (max(v[2][axis + "_bounds_D"][0] for g in loaded.values() for v in g.values()),
                     min(v[2][axis + "_bounds_D"][1] for g in loaded.values() for v in g.values()))
              for axis in "yz"}
    if any(lo >= hi for lo, hi in bounds.values()):
        raise ValueError("No common requested y-z window")
    rows, audits = [], []
    for station, group in sorted(loaded.items()):
        result, audit = compare_station(station, group, bounds, args.edge_slabs, args.rotor_disk)
        rows.extend(result)
        audit["sources"] = {c: str(p.resolve()) for c, p in groups[station].items()}
        audit["source_settings"] = {c: v[2] for c, v in group.items()}
        audits.append(audit)
    args.output_folder.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_folder / "case_energy.csv", rows)
    plot_comparison(rows, cases, args.output_folder, args.u_inf)
    static_method = ("Static is folded at the 2 Hz LF reference period. " if args.static_2hz_maps
                     else "Static decomposition is undefined. ")
    manifest = dict(cases=cases, pod_run=args.pod_run, excluded_stations_D=args.exclude_stations,
                    edge_slabs_per_end=args.edge_slabs, common_requested_bounds_D=bounds,
                    plot_u_inf_m_per_s=args.u_inf,
                    rotor_disk_radius_D=.5 if args.rotor_disk else None,
                    case_colors={c: _case_style(CASES.index(c))["color"] for c in cases}, volumes=audits,
                    method="Saved voxel energies; linear alignment to cropped Static grid (or first selected case), "
                    "no extrapolation; intersection of case support; clipped cell-volume weights. "
                    "Geometric edge slabs removed per original volume; separate station segments. "
                    "Coherent means in-sample phase-locked energy. "
                    f"{static_method}"
                    "Coverage is shared across cases within each station; support can vary downstream. "
                    "Component-resolved u/v/w shares are not present in the saved maps.")
    (args.output_folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} slab/case rows from {len(groups)} stations: {args.output_folder.resolve()}")


if __name__ == "__main__":
    main()
