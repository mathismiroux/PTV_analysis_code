"""Five centre-plane maps: temporal mean and four coherent phase fluctuations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_harmonic_amplitude_z0 import discover_phase_average_files, parse_case_distance
from scripts.plot_wake_pulsing import DEFAULT_INPUT, select_case_frequency_files
from scripts.plot_radial_wake_deficit import _n_times_from_mean_file


def phase_interpolate(phase, values, degrees):
    """Periodic linear interpolation of saved bin centres, including across zero."""
    phase = np.mod(np.asarray(phase), 2*np.pi)
    order = np.argsort(phase)
    phase, values = phase[order], values[order]
    if len(phase) < 2 or np.any(np.diff(phase) <= 0):
        raise ValueError("Need at least two distinct phase centres")
    target = np.radians(degrees) % (2*np.pi)
    extended = np.r_[phase[-1]-2*np.pi, phase, phase[0]+2*np.pi]
    stack = np.concatenate([values[-1:], values, values[:1]])
    hi = np.searchsorted(extended, target, side="right")
    lo = hi-1
    weight = (target-extended[lo])/(extended[hi]-extended[lo])
    if np.isclose(weight, 0):
        return stack[lo].copy()
    return (1-weight)*stack[lo] + weight*stack[hi]


def load_plane(path, args):
    with h5py.File(path) as f:
        axis = f[args.plane_axis][:]
        if not axis.min() <= args.plane_value <= axis.max():
            raise ValueError(f"{path}: requested plane outside measured extent")
        index = int(np.argmin(abs(axis-args.plane_value)))
        spatial = (slice(None), index, slice(None)) if args.plane_axis == "y" else (index, slice(None), slice(None))
        transverse = "z" if args.plane_axis == "y" else "y"
        x, vertical = f["x"][:], f[transverse][:]
        u_inf = args.u_inf if args.u_inf is not None else float(f.attrs["u_inf"])
        if not np.isfinite(u_inf) or u_inf <= 0:
            raise ValueError("U_inf must be finite and positive")
        coherent = f[args.component+"_coherent"][(slice(None), *spatial)].astype(float)
        counts = f[args.component+"_phase_count"][(slice(None), *spatial)]
        samples = f["phase_sample_count"][:]
        valid = (counts > 0) & (counts >= args.min_valid_fraction*samples[:, None, None])
        # A shared footprint prevents missing samples from resembling wake motion.
        support = np.all(valid & np.isfinite(coherent), axis=0)
        coherent[:, ~support] = np.nan
        phase = f["phase"][:]
        maps = [phase_interpolate(phase, coherent, d)/u_inf for d in (0, 90, 180, 270)]
        mean_component = args.mean_component or args.component
        mean_path = path
        mean_support = support
        if mean_component == "mean-speed" or args.mean_mask == "temporal":
            mean_path = path.parent / "mean.nc"
            with h5py.File(mean_path) as mf:
                for coord in "xyz":
                    if not np.array_equal(mf[coord][:], f[coord][:]):
                        raise ValueError(f"Coordinate mismatch: {mean_path}")
                if mean_component == "mean-speed" and "mean_instantaneous_speed" not in mf:
                    raise ValueError(f"{mean_path}: run scripts/add_mean_instantaneous_speed.py first")
                field = "mean_instantaneous_speed" if mean_component == "mean-speed" else mean_component+"_mean"
                mean = mf[field][spatial].astype(float)
                if args.mean_mask == "temporal":
                    count_field = "mean_instantaneous_speed_count" if mean_component == "mean-speed" else (
                        "vector_count" if "vector_count" in mf else mean_component+"_count")
                    mean_counts = mf[count_field][spatial]
                    mean_support = (mean_counts > 0) & (mean_counts >= np.ceil(
                        args.min_valid_fraction*_n_times_from_mean_file(mf))) & np.isfinite(mean)
        else:
            mean = f[mean_component+"_mean"][spatial].astype(float)
        mean = np.where(mean_support, mean/u_inf, np.nan)
        selections = []
        for coord in (vertical, x):
            margin = args.crop_fraction*np.ptp(coord)
            selections.append(np.flatnonzero((coord >= coord.min()+margin) & (coord <= coord.max()-margin)))
        vi, xi = selections
        if min(len(vi), len(xi)) < 2:
            raise ValueError(f"{path}: fewer than two retained coordinates")
        data = np.stack([mean, *maps])[:, vi][:, :, xi]
        return dict(x=x[xi]/args.rotor_diameter, vertical=vertical[vi]/args.rotor_diameter,
                    data=data, metadata=dict(source=str(path), mean_source=str(mean_path),
                    actual_plane=float(axis[index]), u_inf=u_inf,
                    phase_source=str(f.attrs.get("phase_source", "unknown")),
                    phase_offset_rad=float(f.attrs.get("phase_offset", 0)),
                    frequency_hz=float(f.attrs.get("frequency_hz", np.nan))))


def radial_reduce(values, support, radius, edges, minimum):
    """Average spatial cells, requiring minimum contributors at each radius and x."""
    result = np.full((*values.shape[:-3], len(edges)-1, values.shape[-1]), np.nan)
    counts = np.zeros((len(edges)-1, values.shape[-1]), dtype=int)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        accepted = support & ((radius >= lo) & (radius < hi))[..., None]
        counts[i] = accepted.sum(axis=(0, 1))
        total = np.where(accepted, values, 0).sum(axis=(-3, -2))
        np.divide(total, counts[i], out=result[..., i, :], where=counts[i] >= minimum)
    return result, counts


def load_radial(path, args):
    with h5py.File(path) as f, h5py.File(path.parent / "mean.nc") as mf:
        coords = [f[k][:].astype(float) for k in "zyx"]
        for k, coord in zip("zyx", coords):
            if not np.array_equal(coord, mf[k][:]):
                raise ValueError(f"Coordinate mismatch in {path.parent}")
        selections = [np.flatnonzero((c >= c.min()+args.crop_fraction*np.ptp(c)) &
                                    (c <= c.max()-args.crop_fraction*np.ptp(c))) for c in coords]
        if any(len(s) == 0 for s in selections):
            raise ValueError("Crop leaves an empty coordinate")
        z, y, x = [c[s] for c, s in zip(coords, selections)]
        ix = np.ix_(*selections)
        def read_phase(key):
            return f[key][:][:, selections[0]][:, :, selections[1]][:, :, :, selections[2]]
        coherent = read_phase(args.component+"_coherent").astype(float)
        counts = read_phase(args.component+"_phase_count")
        samples = f["phase_sample_count"][:]
        support = np.all(np.isfinite(coherent) & (counts > args.min_valid_fraction*samples[:, None, None, None]), axis=0)
        yy, zz = np.meshgrid(y-args.rotor_y, z-args.rotor_z)
        radius = np.hypot(yy, zz)
        support &= (yy >= 0)[..., None]
        edges = np.arange(0, radius.max()+args.radial_bin_width, args.radial_bin_width)
        radial, contributors = radial_reduce(coherent, support, radius, edges, args.min_radial_cells)
        u_inf = args.u_inf if args.u_inf is not None else float(f.attrs["u_inf"])
        if not np.isfinite(u_inf) or u_inf <= 0:
            raise ValueError("U_inf must be finite and positive")
        maps = [phase_interpolate(f["phase"][:], radial, d)/u_inf for d in (0, 90, 180, 270)]
        component = args.mean_component or args.component
        field = "mean_instantaneous_speed" if component == "mean-speed" else component+"_mean"
        mean = mf[field][:][ix].astype(float)
        count_field = "mean_instantaneous_speed_count" if component == "mean-speed" else (
            "vector_count" if "vector_count" in mf else component+"_count")
        mean_counts = mf[count_field][:][ix]
        mean_support = np.isfinite(mean) & (mean_counts > args.min_valid_fraction*_n_times_from_mean_file(mf)) & (yy >= 0)[..., None]
        if args.mean_mask == "shared-phase":
            mean_support &= support
        mean_radial, mean_contributors = radial_reduce(mean, mean_support, radius, edges, args.min_radial_cells)
        return dict(x=x/args.rotor_diameter, vertical=(edges[:-1]+edges[1:])/2/args.rotor_diameter,
                    data=np.stack([mean_radial/u_inf, *maps]),
                    metadata=dict(source=str(path), mean_source=str(path.parent/"mean.nc"), u_inf=u_inf,
                                  phase_source=str(f.attrs.get("phase_source", "unknown")),
                                  phase_offset_rad=float(f.attrs.get("phase_offset", 0)),
                                  frequency_hz=float(f.attrs.get("frequency_hz", np.nan)),
                                  phase_contributors=contributors.tolist(), mean_contributors=mean_contributors.tolist()))


def manuscript_radial_figure(columns, args, lo, hi, limit, mean_label, phase_label):
    from scripts.plot_manuscript_radial_deficit import (
        COLORBAR_LABEL_SIZE, COLORBAR_TICK_SIZE, FONT_SIZE, PANEL_HEIGHT_PT, WIDTH_INCHES,
    )

    top, bottom, hspace = .947, .105, .25
    height = PANEL_HEIGHT_PT * (5 + 4 * hspace) / (72 * (top - bottom))
    ncols = len(columns)
    panel_width = .56 * WIDTH_INCHES
    gap = .55 if ncols > 1 else 0
    width = WIDTH_INCHES + (ncols - 1) * (panel_width + gap)
    fig, axes = plt.subplots(5, ncols, figsize=(width, height), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.24 * WIDTH_INCHES / width, right=1 - .20 * WIDTH_INCHES / width,
                        top=top, bottom=bottom, hspace=hspace, wspace=gap / panel_width)
    images = []
    for row in range(5):
        for col, (title, planes) in enumerate(columns):
            ax = axes[row, col]
            for plane in planes:
                mesh = ax.pcolormesh(plane["x"], plane["vertical"], plane["data"][row],
                                     shading="nearest", rasterized=True,
                                     cmap=args.mean_cmap if row == 0 else args.phase_cmap,
                                     vmin=lo if row == 0 else -limit, vmax=hi if row == 0 else limit)
            if col == 0:
                images.append(mesh)
                ax.set_ylabel(r"$r/D$")
                label = "Temporal\nmean" if row == 0 else rf"$\phi = {(row-1)*90}^\circ$"
                ax.text(-.31, .5, label, transform=ax.transAxes, ha="center", va="center", fontsize=FONT_SIZE)
            if row == 0 and title:
                ax.set_title(title, fontsize=FONT_SIZE, fontweight="normal", pad=10)
            ax.set_yticks([0., .25, .5])
            ax.tick_params(labelbottom=row == 4, labelleft=col == 0, length=3)
            ax.annotate(f"({chr(97 + row * ncols + col)})", (0, 1), xycoords="axes fraction",
                        xytext=(0, 1), textcoords="offset points", va="bottom")
    for ax in axes[-1]:
        ax.set_xlabel(r"$x/D$")
    axes[-1, 0].set_xticks(range(1, 6))
    if args.transverse_limits is not None:
        axes[-1, 0].set_ylim(*args.transverse_limits)
    bars = ((images[0], axes[0, 0].get_position(), axes[0, 0].get_position(), mean_label),
            (images[-1], axes[-1, 0].get_position(), axes[1, 0].get_position(), phase_label))
    for image, lower, upper, label in bars:
        bar_x = 1 - (1 - .828) * WIDTH_INCHES / width
        bar = fig.colorbar(image, cax=fig.add_axes(
            [bar_x, lower.y0, .019 * WIDTH_INCHES / width, upper.y1 - lower.y0]))
        bar.locator = plt.MaxNLocator(nbins=5)
        bar.update_ticks()
        bar.set_label(label, fontsize=COLORBAR_LABEL_SIZE)
        bar.ax.tick_params(length=3, labelsize=COLORBAR_TICK_SIZE)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, nargs="?", default=DEFAULT_INPUT)
    p.add_argument("--output-folder", type=Path)
    p.add_argument("--case", default="SurgeLF")
    p.add_argument("--title", help="Override the figure title")
    p.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=["png", "pdf"])
    p.add_argument("--radial", action="store_true", help="Average the measured upper half-wake in radial bins")
    p.add_argument("--manuscript-layout", action="store_true",
                   help="Match the radial deficit figure's page and panel dimensions")
    p.add_argument("--compare-hf", action="store_true",
                   help="Show 2 Hz surge on the left and 5 Hz surge on the right")
    p.add_argument("--radial-bin-width", type=float, default=25)
    p.add_argument("--min-radial-cells", type=int, default=3)
    p.add_argument("--rotor-y", type=float, default=0)
    p.add_argument("--rotor-z", type=float, default=0)
    p.add_argument("--component", choices=list("uvw"), default="u")
    p.add_argument("--mean-component", choices=["u", "v", "w", "mean-speed"], help="Defaults to --component; mean-speed is mean instantaneous magnitude")
    p.add_argument("--plane-axis", choices=["y", "z"], default="y")
    p.add_argument("--plane-value", type=float, default=0)
    p.add_argument("--rotor-diameter", type=float, default=1200)
    p.add_argument("--u-inf", type=float)
    p.add_argument("--crop-fraction", type=float, default=.1)
    p.add_argument("--min-valid-fraction", type=float, default=.5)
    p.add_argument("--mean-mask", choices=["temporal", "shared-phase"], default="temporal",
                   help="Mean uses overall-time validity by default; shared-phase reproduces the original footprint")
    p.add_argument("--exclude-1-625d", action="store_true")
    p.add_argument("--mean-cmap", default="magma")
    p.add_argument("--phase-cmap", default="RdBu_r")
    p.add_argument("--mean-limits", type=float, nargs=2)
    p.add_argument("--transverse-limits", type=float, nargs=2, metavar=("MIN", "MAX"),
                   help="Displayed transverse coordinate / D range (y/D for a z plane)")
    p.add_argument("--phase-limit", type=float, help="Symmetric coherent colour limit, in units of U_inf")
    args = p.parse_args(argv)
    if args.manuscript_layout and (not args.radial or args.title):
        p.error("--manuscript-layout requires --radial and omits the figure title")
    if args.compare_hf and (not args.manuscript_layout or args.case != "SurgeLF"):
        p.error("--compare-hf requires --manuscript-layout and --case SurgeLF")
    if not np.isfinite([args.radial_bin_width, args.rotor_y, args.rotor_z]).all() or args.radial_bin_width <= 0 or args.min_radial_cells < 1:
        p.error("Require positive radial width, at least one radial cell, and finite rotor coordinates")
    if not np.isfinite(args.rotor_diameter) or args.rotor_diameter <= 0 or not 0 <= args.crop_fraction < .5 or not 0 <= args.min_valid_fraction <= 1:
        p.error("Require positive diameter, crop in [0,.5), valid fraction in [0,1]")
    if args.phase_limit is not None and (not np.isfinite(args.phase_limit) or args.phase_limit <= 0):
        p.error("--phase-limit must be finite and positive")
    if args.mean_limits is not None and (not np.isfinite(args.mean_limits).all() or args.mean_limits[0] >= args.mean_limits[1]):
        p.error("--mean-limits must be finite and increasing")
    if args.transverse_limits is not None and (not np.isfinite(args.transverse_limits).all() or args.transverse_limits[0] >= args.transverse_limits[1]):
        p.error("--transverse-limits must be finite and increasing")
    cases = ("SurgeLF", "SurgeHF") if args.compare_hf else (args.case,)
    files = {case: [] for case in cases}
    for path in discover_phase_average_files(args.input):
        if args.input.is_dir() and not path.is_relative_to(args.input.resolve()):
            continue
        with h5py.File(path) as f:
            case, _, distance = parse_case_distance(str(f.attrs.get("label", path.parent.name)))
        if case in files and not (args.exclude_1_625d and distance is not None and np.isclose(distance, 1.625)):
            files[case].append(path)
    loader = load_radial if args.radial else load_plane
    by_case = {}
    for case in cases:
        if not files[case]:
            p.error(f"No phase averages found for {case}")
        group = [loader(path, args) for path in select_case_frequency_files(files[case])]
        group.sort(key=lambda plane: plane["x"][0])
        for plane in group:
            plane["metadata"]["case"] = case
        if args.compare_hf:
            expected = 5 if case == "SurgeHF" else 2
            if not all(np.isclose(plane["metadata"]["frequency_hz"], expected) for plane in group):
                p.error(f"Expected {expected} Hz phase averages for {case}")
        by_case[case] = group
    planes = [plane for group in by_case.values() for plane in group]
    mean_values = np.concatenate([r["data"][0].ravel() for r in planes])
    fluctuations = np.concatenate([r["data"][1:].ravel() for r in planes])
    if not np.isfinite(mean_values).any() or not np.isfinite(fluctuations).any():
        p.error("No finite values survive the selected validity and crop settings")
    lo, hi = args.mean_limits or [float(np.nanmin(mean_values)), float(np.nanmax(mean_values))]
    if lo == hi:
        lo, hi = lo-.01, hi+.01
    limit = args.phase_limit or max(float(np.nanmax(abs(fluctuations))), 1e-6)
    mean_component = args.mean_component or args.component
    mean_label = r"$\overline{|\mathbf{u}(t)|}/U_\infty$" if mean_component == "mean-speed" else rf"$\overline{{{mean_component}}}/U_\infty$"
    phase_label = rf"$\widetilde{{{args.component}}}/U_\infty$"
    if args.manuscript_layout:
        from scripts.plot_manuscript_radial_deficit import FONT_SIZE

        with plt.rc_context({"font.size": FONT_SIZE, "text.usetex": True, "font.family": "serif",
                             "font.serif": ["Computer Modern Roman"],
                             "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}"}):
            columns = ([(r"Surge, $St=0.6$ (2 Hz)", by_case["SurgeLF"]),
                        (r"Surge, $St=1.5$ (5 Hz)", by_case["SurgeHF"])]
                       if args.compare_hf else [("", planes)])
            fig = manuscript_radial_figure(columns, args, lo, hi, limit, mean_label, phase_label)
            return save_phase_figure(fig, args, mean_component, planes, lo, hi, limit)
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True, sharey=True, layout="constrained")
    for row, ax in enumerate(axes):
        for plane in planes:
            mesh = ax.pcolormesh(plane["x"], plane["vertical"], plane["data"][row], shading="nearest",
                                 cmap=args.mean_cmap if row == 0 else args.phase_cmap,
                                 vmin=lo if row == 0 else -limit, vmax=hi if row == 0 else limit, rasterized=True)
        title = "Temporal mean" if row == 0 else rf"$\phi = {(row-1)*90}^\circ$"
        ax.set_title(f"({chr(97+row)}) {title}", loc="left", fontsize=11)
        ax.set_ylabel("r/D" if args.radial else ("z/D" if args.plane_axis == "y" else "y/D"))
        ax.set_aspect("equal", adjustable="box")
        if row == 0:
            fig.colorbar(mesh, ax=ax, label=mean_label, pad=.015)
    fig.colorbar(mesh, ax=list(axes[1:]), label=phase_label, pad=.015)
    axes[-1].set_xlabel(r"Downstream distance $x/D$")
    if args.transverse_limits is not None:
        axes[-1].set_ylim(*args.transverse_limits)
    geometry = "radial average, upper half-wake" if args.radial else f"{args.plane_axis} ≈ {args.plane_value:g}"
    fig.suptitle(args.title or f"{args.case} — {geometry}; coherent wake response")
    return save_phase_figure(fig, args, mean_component, planes, lo, hi, limit)


def save_phase_figure(fig, args, mean_component, planes, lo, hi, limit):
    output = args.output_folder or (args.input if args.input.is_dir() else args.input.parent)/"figures"/"wake_phase_maps"
    output.mkdir(parents=True, exist_ok=True)
    name = f"{args.case}_{args.component}_mean-{mean_component}_{args.plane_axis}{args.plane_value:g}"
    if args.radial:
        name = f"{args.case}_{args.component}_mean-{mean_component}_radial"
    if args.compare_hf:
        name = f"SurgeLF_SurgeHF_{args.component}_mean-{mean_component}_radial"
    if args.manuscript_layout and "pdf" in args.formats and "png" in args.formats:
        import pymupdf

        pdf = output / f"{name}.pdf"
        fig.savefig(pdf, dpi=300)
        with pymupdf.open(pdf) as doc:
            doc[0].get_pixmap(dpi=300, alpha=False).save(pdf.with_suffix(".png"))
    else:
        for suffix in args.formats:
            fig.savefig(output / f"{name}.{suffix}", dpi=300 if args.manuscript_layout else 250)
    plt.close(fig)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(volumes=[r["metadata"] for r in planes], mean_limits=[lo, hi], phase_limit=limit,
                    phase_method="Periodic linear interpolation of stored coherent bin centres at 0,90,180,270 degrees; no harmonic reconstruction or additional mean subtraction. Saved phase reference retained.",
                    support="Fluctuations: finite coherent values and minimum valid fraction at every saved phase, shared across four panels. Mean: overall-time validity from mean.nc when mean_mask=temporal, otherwise shared phase support. Each volume cropped separately; gaps are unfilled.")
    if args.radial:
        settings["radial_rule"] = "Each contributing fluctuation cell must strictly exceed min_valid_fraction in every saved phase bin. At least min_radial_cells such cells per radial bin and x, fixed across phases. Equal spatial-cell weighting, measured y>=rotor_y only. Mean uses strictly greater overall-time fraction with its own minimum cell count unless shared-phase requested. Counts saved per radial bin and x; no full-annulus coverage implied."
    (output/f"{name}.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Saved {output / name}")


if __name__ == "__main__":
    main()
