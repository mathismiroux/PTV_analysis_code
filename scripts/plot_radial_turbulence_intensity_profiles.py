"""Radially average saved TI y-z slices and plot case line profiles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_plane_wake_deficit_profiles import _case_style, write_csv
from scripts.plot_radial_wake_deficit import combined_case_label
from scripts.plot_wake_deficit_yz import CASES


def radial_profile(values, y, z, edges, rotor_y=0, rotor_z=0):
    radius = np.hypot(z[:, None] - rotor_z, y[None, :] - rotor_y)
    valid = np.isfinite(values) & (y[None, :] > rotor_y)
    means = np.full(len(edges) - 1, np.nan)
    counts = np.zeros(len(means), dtype=int)
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        selected = valid & (radius >= lower) & (radius < upper)
        counts[index] = selected.sum()
        if counts[index]:
            means[index] = values[selected].mean()
    return means, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="TI slice NPZ file, with adjacent JSON manifest")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--radial-bin-width", type=float, default=25)
    args = parser.parse_args()
    if not np.isfinite(args.radial_bin_width) or args.radial_bin_width <= 0:
        parser.error("--radial-bin-width must be positive and finite")
    manifest = json.loads(args.input.with_suffix(".json").read_text(encoding="utf-8"))
    options = manifest["arguments"]
    if options.get("quantity") != "turbulence-intensity":
        parser.error("Input must contain turbulence-intensity slices")
    diameter = options["rotor_diameter"]
    rotor_y, rotor_z = options["rotor_y"], options["rotor_z"]
    records = manifest["planes"]
    columns = sorted({p["column"] for p in records})
    profiles, data_rows = {}, []
    with np.load(args.input) as arrays:
        max_radius = max(float(np.hypot(arrays[k][None, :] - rotor_y,
                                       arrays[k[:-2] + "_z"][:, None] - rotor_z).max())
                         for k in arrays.files if k.endswith("_y"))
        edges = np.arange(0, max_radius + args.radial_bin_width, args.radial_bin_width)
        centres = (edges[:-1] + edges[1:]) / 2 / diameter
        for record in records:
            col, case = record["column"], record["case"]
            key = f"{case}_{record['volume_distance']:g}D"
            if options["slices_per_volume"] > 1:
                key += f"_slice{col % options['slices_per_volume'] + 1}"
            means, counts = radial_profile(arrays[key + "_ti"], arrays[key + "_y"],
                                            arrays[key + "_z"], edges, rotor_y, rotor_z)
            profiles[col, case] = means
            for radius, value, count in zip(centres, means, counts):
                data_rows.append(dict(column=col, case=case, x_over_d=record["x_over_d"],
                                      r_over_d=float(radius), ti=float(value), count=int(count)))
    ncols = min(4, len(columns))
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.2 * nrows),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    finite = np.concatenate([v[np.isfinite(v)] for v in profiles.values()])
    if not finite.size:
        raise ValueError("No valid TI profile values")
    margin = 0.08 * max(float(np.ptp(finite)), 1e-6)
    for ax, col in zip(axes.flat, columns):
        for index, case in enumerate(CASES):
            ax.plot(profiles[col, case], centres,
                    label=combined_case_label(case, options["st_lf"], options["st_hf"]).replace("\n", ", "),
                    **_case_style(case, index))
        record = next(p for p in records if p["column"] == col and p["case"] == "Static")
        ax.set_title(rf"$x/D={record['x_over_d']:.2f}$")
        ax.set_xlabel(r"$\mathrm{TI}$")
        ax.axhline(0, color="0.45", linestyle="--", linewidth=0.8, zorder=0)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1.0, zorder=6)
        ax.axvline(0, color="0.45", linestyle=":", linewidth=0.8, zorder=0)
        ax.grid(True, color="0.75", linewidth=0.55, alpha=0.75)
        ax.set_xlim(max(0, float(finite.min()) - margin), float(finite.max()) + margin)
        ax.set_ylim(bottom=0)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$r/D$")
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=True,
               bbox_to_anchor=(0.5, -0.08))
    args.output_folder.mkdir(parents=True, exist_ok=True)
    stem = args.output_folder / "radial_turbulence_intensity_profiles"
    for extension in ("png", "pdf"):
        fig.savefig(stem.with_suffix("." + extension), dpi=220, bbox_inches="tight")
    plt.close(fig)
    write_csv(stem.with_suffix(".csv"), data_rows)
    provenance = dict(source=str(args.input.resolve()), source_manifest=manifest,
                      radial_bin_width=args.radial_bin_width, radial_edges=edges.tolist(),
                      method="Equal-voxel mean of finite local TI values in [r_lower,r_upper) annuli, y>rotor_y. Uses the same saved aligned slices and validity masks as the TI maps. Average of local RMS/abs(mean), not RMS of an averaged velocity. Each case uses its own finite coverage; incomplete annuli are not extrapolated. Lines show absolute case TI, not differences. TI is a fraction.")
    stem.with_suffix(".json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
