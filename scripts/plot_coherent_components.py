"""Compare component coherent/total energy for Surge and Pitch at St=0.6."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ptv_flow.forcing_response import group_sums, write_csv
from scripts.plot_case_energy import compare_station, discover, load_maps


COMPONENTS = (("u", "#0072B2", "o", r"$u$ (streamwise)"),
              ("v", "#D55E00", "s", r"$v$ (vertical)"),
              ("w", "#009E73", "^", r"$w$ (lateral)"))
CASES = ("SurgeLF", "PitchLF")


def component_energies(data, valid, times, metadata):
    """Observed-count phase ANOVA, using the reference analysis's group sums."""
    n = np.maximum(valid.sum(axis=0), 1)
    mean = np.where(valid[None], data, 0.).sum(axis=1) / n[None]
    centered = np.where(valid[None], data - mean[:, None], 0.)
    phase = 2 * np.pi * metadata["frequency_hz"] * times + metadata["phase_offset"]
    number = metadata["phase_bins"]
    bins = np.minimum(np.floor(np.mod(phase, 2*np.pi) * number / (2*np.pi)).astype(int), number-1)
    count, sums = group_sums(centered, valid, bins, number)
    coherent = .5 * np.sum(sums*sums / np.maximum(count[None], 1), axis=1) / n[None]
    total = .5 * np.sum(centered**2, axis=1) / n[None]
    return coherent, total


def calculate_components(source, loaded):
    coords, maps, meta = loaded
    shape = maps["support"].shape
    coherent = np.full((3, *shape), np.nan)
    with h5py.File(source) as f:
        origins = (meta["rotor_z"], meta["rotor_y"], 0.)
        for axis, expected, origin in zip("zyx", coords, origins):
            np.testing.assert_allclose((f[axis][:].astype(float)-origin)/meta["rotor_diameter"],
                                       expected, rtol=0, atol=1e-12)
        times = f["t"][:].astype(float)
        if len(times) != meta["snapshots"]:
            raise ValueError(f"Snapshot count differs from reference: {source}")
        selected = np.flatnonzero(maps["support"].ravel())
        number = meta["phase_bins"]
        counts = np.zeros((number, len(selected)))
        sums = np.zeros((3, number, len(selected)))
        squares = np.zeros((3, len(selected)))
        offset = None
        # Match the on-disk time chunks; avoid repeatedly seeking through the
        # entire recording for each spatial plane. Only supported voxels remain
        # in memory, and no full time series is retained.
        block = f["u"].chunks[0] if f["u"].chunks else 100
        block = min(block, 250)
        for start in range(0, len(times), block):
            stop = min(start + block, len(times))
            data = np.stack([f[key][start:stop].reshape(stop-start, -1)[:, selected]
                             for key in "uvw"]).astype(float)
            valid = np.all(np.isfinite(data), axis=0)
            for ic, key in enumerate("uvw"):
                for attr in ("_FillValue", "missing_value"):
                    if attr in f[key].attrs:
                        for value in np.asarray(f[key].attrs[attr]).ravel():
                            valid &= data[ic] != value
            if meta["zero_invalid"]:
                valid &= np.any(data != 0, axis=0)
            if meta["exclude_filled"]:
                valid &= f["filled_mask"][start:stop].reshape(stop-start, -1)[:, selected] == 0
            if offset is None:
                offset = np.where(valid[0][None], data[:, 0], 0.)
            shifted = np.where(valid[None], data-offset[:, None], 0.)
            phase = 2*np.pi*meta["frequency_hz"]*times[start:stop] + meta["phase_offset"]
            bins = np.minimum(np.floor(np.mod(phase, 2*np.pi)*number/(2*np.pi)).astype(int), number-1)
            count, phase_sum = group_sums(shifted, valid, bins, number)
            counts += count
            sums += phase_sum
            squares += np.sum(shifted**2, axis=1)
            if stop % 1000 == 0 or stop == len(times):
                print(f"  {source.parent.name}: {stop}/{len(times)} snapshots", flush=True)
        n = np.maximum(counts.sum(axis=0), 1)
        mean = sums.sum(axis=1) / n[None]
        phase_mean = sums / np.maximum(counts[None], 1)
        energy = .5 * np.sum(counts[None]*(phase_mean-mean[:, None])**2, axis=1) / n[None]
        total = .5 * (squares/n[None] - mean**2)
        # Prevent silently mixing source records or estimator settings.
        np.testing.assert_allclose(energy.sum(axis=0), maps["phase_locked_energy"].ravel()[selected],
                                   rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(total.sum(axis=0), maps["total_energy"].ravel()[selected],
                                   rtol=1e-9, atol=1e-12)
        for ic in range(3):
            coherent[ic].ravel()[selected] = energy[ic]
    return coherent


def load_components(path, volume):
    coords, maps, reference = volume
    with h5py.File(path) as f:
        metadata = json.loads(f.attrs["metadata_json"])
        keys = ("frequency_hz", "phase_bins", "phase_offset", "snapshots",
                "min_valid_fraction", "min_phase_samples", "exclude_filled", "zero_invalid")
        if any(metadata[key] != reference[key] for key in keys):
            raise ValueError(f"Component cache uses different analysis settings: {path}")
        for axis, expected in zip("zyx", coords):
            np.testing.assert_array_equal(f[axis + "_D"][:], expected)
        components = f["coherent_energy_uvw"][:]
    np.testing.assert_allclose(components.sum(axis=0)[maps["support"]],
                               maps["phase_locked_energy"][maps["support"]],
                               rtol=1e-9, atol=1e-12)
    return components


def plot_case_panels(rows, output, u_inf):
    from scripts.plot_upper_band_uv_profiles import FONT_SIZE, WIDTH_INCHES

    # Match the physical axes dimensions of the three-panel case-energy figure.
    panel_width, panel_height = 1.904, 1.428
    width = 2 * WIDTH_INCHES / 3
    left, right, bottom, top = .64, .06, .69, .25
    gap = width - left - right - 2 * panel_width
    row_gap = .30
    height = bottom + 2 * panel_height + row_gap + top
    with plt.rc_context({
        "font.size": FONT_SIZE,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.usetex": True,
        "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}",
    }):
        fig = plt.figure(figsize=(width, height))
        quantities = (("coherent_energy", u_inf**2, r"$\tilde{K}_i/U_\infty^2$"),
                      ("coherent_percent_of_total", 100, r"$\tilde{K}_i/K$"))
        for row, (quantity, divisor, ylabel) in enumerate(quantities):
            first = None
            for column, case in enumerate(CASES):
                x = left + column * (panel_width + gap)
                y = bottom + (1 - row) * (panel_height + row_gap)
                ax = fig.add_axes([x / width, y / height, panel_width / width, panel_height / height],
                                  sharey=first)
                if first is None:
                    first = ax
                case_rows = [r for r in rows if r["case"] == case]
                for component, color, _, _ in COMPONENTS:
                    for station in sorted({r["station_D"] for r in case_rows}):
                        segment = sorted((r for r in case_rows if r["station_D"] == station),
                                         key=lambda r: r["x_D"])
                        ax.plot([r["x_D"] for r in segment],
                                [r[f"{component}_{quantity}"] / divisor for r in segment],
                                color=color, marker="o", markersize=1.5, linewidth=.8)
                letter = "abcd"[row * len(CASES) + column]
                ax.set_title(f"({letter})", loc="left", fontsize=FONT_SIZE, pad=4)
                if row == 0:
                    fig.text((x + panel_width / 2) / width, (y + panel_height + .07) / height,
                             rf"{case[:-2]}, $St=0.6$", ha="center", va="bottom")
                else:
                    ax.set_xlabel(r"$x/D$")
                ax.set(xlim=(.5, 5.3), xticks=range(1, 6))
                ax.tick_params(axis="x", labelbottom=row == 1)
                ax.tick_params(axis="y", labelleft=column == 0)
                ax.grid(alpha=.18)
                ax.set_axisbelow(True)
            first.set(ylim=(0, None), ylabel=ylabel)
        handles = [Line2D([], [], color=color, marker="o", markersize=2.5,
                          linewidth=.8, label=label) for _, color, _, label in COMPONENTS]
        fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False,
                   columnspacing=.9, handlelength=1.5, handletextpad=.45)
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(output / f"coherent_components_side_by_side.{suffix}", dpi=300)
        plt.close(fig)


def plot_profiles(rows, output, absolute=False, side_by_side=False, u_inf=4.0):
    if side_by_side:
        plot_case_panels(rows, output, u_inf)
        return
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42, "svg.fonttype": "none"})
    modes = [absolute]
    fig, axes = plt.subplots(1, len(modes), figsize=(10, 5.8),
                             squeeze=False, sharex=True, layout="constrained")
    for ax, panel_absolute in zip(axes.flat, modes):
        for case in CASES:
            for component, color, marker, _ in COMPONENTS:
                for station in sorted({r["station_D"] for r in rows}):
                    segment = [r for r in rows if r["case"] == case and r["station_D"] == station]
                    key = f"{component}_coherent_energy" if panel_absolute else f"{component}_coherent_percent_of_total"
                    ax.plot([r["x_D"] for r in segment], [r[key] for r in segment],
                            color=color, marker=marker, markersize=4, linewidth=1.6,
                            linestyle="-" if case == "SurgeLF" else "--",
                            markerfacecolor=color if case == "SurgeLF" else "white")
        ylabel = (r"Component coherent energy [m$^2$ s$^{-2}$]" if panel_absolute
                  else "Component coherent energy / total energy [%]")
        ax.set(xlabel=r"Downstream $x/D$", ylabel=ylabel, ylim=(0, None))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=color, marker=marker, label=label)
               for _, color, marker, label in COMPONENTS]
    handles += [Line2D([], [], color="0.3", linestyle=line, label=label)
                for line, label in (("-", r"Surge, $St=0.6$"), ("--", r"Pitch, $St=0.6$"))]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    for suffix in ("png", "pdf", "svg"):
        name = "coherent_components_absolute" if absolute else "coherent_components"
        fig.savefig(output / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--from-csv", type=Path, help="Replot saved component energies without reading velocity records")
    parser.add_argument("--component-cache", type=Path, help="Read saved voxel-level component maps")
    parser.add_argument("--rotor-disk", action="store_true", help="Limit averaging to common support within r/D <= 0.5")
    parser.add_argument("--side-by-side", action="store_true", help="Plot normalized energies and coherent fractions in surge and pitch columns")
    parser.add_argument("--u-inf", type=float, default=4.0, help="Inflow velocity in m/s for the side-by-side panels")
    parser.add_argument("--absolute", action="store_true", help="Plot absolute component coherent energies")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--pod-run", default="pod_energy_valid90")
    parser.add_argument("--exclude-stations", type=float, nargs="*", default=[1.625])
    parser.add_argument("--edge-slabs", type=int, default=1)
    args = parser.parse_args(argv)
    if not np.isfinite(args.u_inf) or args.u_inf <= 0:
        parser.error("--u-inf must be finite and positive")
    if args.from_csv is not None:
        if args.component_cache is not None or args.rotor_disk:
            parser.error("Spatial masks require voxel maps; use root and optionally --component-cache")
        with args.from_csv.open(newline="", encoding="utf-8") as stream:
            rows = [{key: value if key == "case" else float(value)
                     for key, value in row.items()} for row in csv.DictReader(stream)]
        if not rows:
            parser.error("Component CSV is empty")
        for row in rows:
            np.testing.assert_allclose(sum(row[f"{c}_coherent_energy"] for c in "uvw"),
                                       row["phase_locked_energy"], rtol=1e-9, atol=1e-12)
        args.output_folder.mkdir(parents=True, exist_ok=True)
        plot_profiles(rows, args.output_folder, args.absolute, args.side_by_side, args.u_inf)
        print(f"Saved plot from {args.from_csv} to {args.output_folder.resolve()}")
        return
    if args.root is None:
        parser.error("Supply root or --from-csv")
    if args.edge_slabs < 0 or not np.isfinite(args.exclude_stations).all():
        parser.error("Require nonnegative edge count and finite station exclusions")
    if args.output_folder.exists():
        parser.error("Choose a new output folder")
    groups = discover(args.root, args.pod_run, CASES, args.exclude_stations)
    loaded = {s: {c: load_maps(p) for c, p in g.items()} for s, g in groups.items()}
    bounds = {axis: (max(v[2][axis + "_bounds_D"][0] for g in loaded.values() for v in g.values()),
                     min(v[2][axis + "_bounds_D"][1] for g in loaded.values() for v in g.values())) for axis in "yz"}
    if any(lo >= hi for lo, hi in bounds.values()):
        raise ValueError("No common requested window")
    for group in loaded.values():
        for _, _, meta in group.values():
            if not np.isclose(meta["frequency_hz"], 2.):
                raise ValueError("Expected 2 Hz for LF cases (St=0.6)")
    args.output_folder.mkdir(parents=True)
    rows, audits = [], []
    for station, group in sorted(loaded.items()):
        baseline, audit = compare_station(station, group, bounds, args.edge_slabs, args.rotor_disk)
        components = {}
        for case, volume in group.items():
            filename = f"{case}_{station:g}D_components.h5"
            if args.component_cache is not None:
                components[case] = load_components(args.component_cache / filename, volume)
                continue
            source = groups[station][case].parents[2] / "interpolated_velocity.nc"
            print(f"Computing coherent components: {case} {station:g}D", flush=True)
            components[case] = calculate_components(source, volume)
            with h5py.File(args.output_folder / filename, "w") as f:
                f.attrs["source"] = str(source.resolve())
                f.attrs["reference_energy_maps"] = str(groups[station][case].resolve())
                f.attrs["metadata_json"] = json.dumps(volume[2])
                for axis, values in zip("zyx", volume[0]):
                    f[axis + "_D"] = values
                f.create_dataset("coherent_energy_uvw", data=components[case], compression="gzip")
        keyed = {(r["case"], r["x_D"]): r for r in baseline}
        for ic, component in enumerate("uvw"):
            selected = {}
            for case, (coords, maps, meta) in group.items():
                adjusted = dict(maps, phase_locked_energy=components[case][ic],
                                residual_energy=maps["total_energy"] - components[case][ic])
                selected[case] = coords, adjusted, meta
            reduced, _ = compare_station(station, selected, bounds, args.edge_slabs, args.rotor_disk)
            for row in reduced:
                original = keyed[row["case"], row["x_D"]]
                if row["supported_voxels"] != original["supported_voxels"]:
                    raise ValueError("Component support differs from total energy support")
                original[f"{component}_coherent_energy"] = row["phase_locked_energy"]
                original[f"{component}_coherent_percent_of_total"] = 100 * row["phase_locked_fraction"]
        for row in baseline:
            np.testing.assert_allclose(sum(row[f"{c}_coherent_energy"] for c in "uvw"),
                                       row["phase_locked_energy"], rtol=1e-9, atol=1e-12)
        rows.extend(baseline)
        audit["sources"] = {c: str(p.resolve()) for c, p in groups[station].items()}
        audits.append(audit)
    write_csv(args.output_folder / "coherent_components.csv", rows)
    plot_profiles(rows, args.output_folder, args.absolute, args.side_by_side, args.u_inf)
    manifest = dict(cases=list(CASES), strouhal=.6, frequency_hz=2.,
                    excluded_stations_D=args.exclude_stations, edge_slabs_per_end=args.edge_slabs,
                    rotor_disk_radius_D=.5 if args.rotor_disk else None,
                    component_cache=str(args.component_cache.resolve()) if args.component_cache else None,
                    requested_bounds_D=bounds, volumes=audits,
                    colors={c: color for c, color, _, _ in COMPONENTS},
                    definition="100 * spatial mean(component phase-locked energy) / spatial mean(total u+v+w fluctuation energy)",
                    method="Observed-count phase ANOVA from reference velocity records and settings; "
                    "component sums verified against saved coherent and total maps. "
                    "Shared Surge/Pitch support, clipped volume weighting and linear alignment without extrapolation. "
                    "Solid filled markers: Surge; dashed open markers: Pitch. Station segments remain separate.")
    (args.output_folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved plot and component data: {args.output_folder.resolve()}", flush=True)


if __name__ == "__main__":
    main()
