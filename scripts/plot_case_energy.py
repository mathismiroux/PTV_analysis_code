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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptv_flow.forcing_response import ENERGY_FIELDS, cell_edges, clipped_widths, reduce_energy, write_csv
from scripts.common_mask_slab_velocity import align_axis
from scripts.compare_slab_tke import trim_edge_slabs
from scripts.plot_integrated_wake_deficit import _case_style, case_order
from scripts.plot_radial_wake_deficit import combined_case_label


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


def compare_station(station, loaded, bounds, edge_slabs):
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


def plot_comparison(rows, cases, output):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    panels = (("phase_locked_energy", "Coherent (phase-locked) energy", r"Energy [$(m/s)^2$]", 1),
              ("total_energy", "Total fluctuation energy", r"Energy [$(m/s)^2$]", 1),
              ("phase_locked_fraction", "Coherent / total", "Energy fraction [%]", 100),
              ("residual_fraction", "Residual / total", "Energy fraction [%]", 100))
    # Read down the left column, then down the right column.
    for ax, (key, title, ylabel, scale) in zip(axes.T.flat, panels):
        for case in cases:
            style = _case_style(CASES.index(case))
            style.update(markersize=3, linewidth=1.5)
            for station in sorted({r["station_D"] for r in rows}):
                segment = [r for r in rows if r["case"] == case and r["station_D"] == station]
                ax.plot([r["x_D"] for r in segment], [scale * r[key] for r in segment], **style)
        ax.set(title=title, ylabel=ylabel, ylim=(0, 100) if scale == 100 else (0, None))
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(r"Downstream $x/D$")
    handles = [Line2D([], [], label=combined_case_label(c, .6, 1.5).replace("\n", " "),
                      **_case_style(CASES.index(c))) for c in cases]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(cases), frameon=False)
    fig.supxlabel("Energies sum u, v, w contributions. Static has no phase reference; only total energy is shown.", fontsize=9)
    for suffix in ("png", "pdf", "svg"):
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
    args = parser.parse_args(argv)
    if args.edge_slabs < 0 or not np.isfinite(args.exclude_stations).all():
        parser.error("Require nonnegative edge count and finite excluded stations")
    if args.output_folder.exists():
        parser.error("Choose a new output folder")
    cases = sorted(set(args.cases), key=case_order)
    groups = discover(args.root, args.pod_run, cases, args.exclude_stations)
    loaded = {station: {c: load_maps(p) for c, p in group.items()} for station, group in groups.items()}
    bounds = {axis: (max(v[2][axis + "_bounds_D"][0] for g in loaded.values() for v in g.values()),
                     min(v[2][axis + "_bounds_D"][1] for g in loaded.values() for v in g.values()))
              for axis in "yz"}
    if any(lo >= hi for lo, hi in bounds.values()):
        raise ValueError("No common requested y-z window")
    rows, audits = [], []
    for station, group in sorted(loaded.items()):
        result, audit = compare_station(station, group, bounds, args.edge_slabs)
        rows.extend(result)
        audit["sources"] = {c: str(p.resolve()) for c, p in groups[station].items()}
        audit["source_settings"] = {c: v[2] for c, v in group.items()}
        audits.append(audit)
    args.output_folder.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_folder / "case_energy.csv", rows)
    plot_comparison(rows, cases, args.output_folder)
    manifest = dict(cases=cases, pod_run=args.pod_run, excluded_stations_D=args.exclude_stations,
                    edge_slabs_per_end=args.edge_slabs, common_requested_bounds_D=bounds,
                    case_colors={c: _case_style(CASES.index(c))["color"] for c in cases}, volumes=audits,
                    method="Saved voxel energies; linear alignment to cropped Static grid (or first selected case), "
                    "no extrapolation; intersection of case support; clipped cell-volume weights. "
                    "Geometric edge slabs removed per original volume; separate station segments. "
                    "Coherent means in-sample phase-locked energy. Static decomposition is undefined. "
                    "Coverage is shared across cases within each station; support can vary downstream. "
                    "Component-resolved u/v/w shares are not present in the saved maps.")
    (args.output_folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} slab/case rows from {len(groups)} stations: {args.output_folder.resolve()}")


if __name__ == "__main__":
    main()
