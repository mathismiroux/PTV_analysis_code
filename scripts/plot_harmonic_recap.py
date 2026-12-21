"""Compare LF/HF harmonic amplitudes using one shared color scale."""
from __future__ import annotations

import argparse
from copy import copy
import csv
from dataclasses import replace
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import plot_harmonic_amplitude_z0 as harmonic
from scripts.harmonic_radial_average import load_radial_harmonic

np = harmonic.np
plt = harmonic.plt
CASES = (("SurgeLF", "Surge LF", 2), ("PitchLF", "Pitch LF", 2),
         ("SurgeHF", "Surge HF", 5), ("PitchHF", "Pitch HF", 5))


def load_cases(args):
    groups = {case: [] for case, _, _ in CASES}
    expected = {case.casefold(): (case, frequency) for case, _, frequency in CASES}
    for path in harmonic.discover_phase_average_files(args.root):
        frequency = harmonic.filename_frequency(path)
        if frequency not in (2, 5):
            continue
        with harmonic.PhaseAverageVolume(path) as volume:
            label = harmonic.label_for_path(path, volume)
            case, _, distance = harmonic.parse_case_distance(label)
            key = re.sub(r"[\s_-]", "", case).casefold()
            if key not in expected:
                case, _, distance = harmonic.parse_case_distance(path.parent.name)
                key = re.sub(r"[\s_-]", "", case).casefold()
            if key not in expected or frequency != expected[key][1]:
                continue
            if distance is not None and any(
                np.isclose(distance, value, rtol=0, atol=1e-9)
                for value in args.exclude_distance
            ):
                continue
            stored = volume._file.attrs.get("frequency_hz")
            if stored is not None and not np.isclose(float(stored), frequency):
                raise SystemExit(f"Frequency metadata disagrees with filename: {path} ({stored} Hz)")
            if args.normalize_by_inflow:
                u_inf = float(volume._file.attrs.get("u_inf", np.nan))
                if not np.isfinite(u_inf) or u_inf <= 0:
                    raise SystemExit(f"Expected a positive inflow velocity in {path}")
        if getattr(args, "radial_average", None):
            plane = load_radial_harmonic(path, args)
        else:
            plane = harmonic.load_harmonic_plane(
                path, "z", args.plane_value, args.component, "amplitude", args.min_valid_fraction,
            )
            if args.min_r2 is not None:
                plane = harmonic.apply_r2_mask(plane, args.component, args.min_r2)
        if args.normalize_by_inflow:
            plane = replace(plane, values=plane.values / u_inf)
        groups[expected[key][0]].append(plane)
    for case, _, frequency in CASES:
        if not groups[case]:
            raise SystemExit(f"No selected {case} phase_average_{frequency}Hz.nc files found in {args.root}")
        distances = [plane.distance_value for plane in groups[case]]
        if len(set(distances)) != len(distances):
            raise SystemExit(f"Duplicate distances for {case}; use a root with one volume per distance")
    return groups


def plot_recap(args, groups, component_groups=None):
    component_groups = component_groups or {args.component: groups}
    planes = [plane for groups in component_groups.values() for group in groups.values() for plane in group]
    finite = [plane.values[np.isfinite(plane.values)] for plane in planes]
    maximum = max((float(values.max()) for values in finite if values.size), default=0.0)
    vmin, vmax = (0.0, maximum if maximum > 0 else 1.0) if args.vmin is None else (args.vmin, args.vmax)
    ncols = len(component_groups)
    manuscript = getattr(args, "manuscript_layout", False)
    colorbar_label = args.colorbar_label or (
        r"$A_q/U_\infty$" if args.normalize_by_inflow else None
    )
    if manuscript:
        from scripts.plot_manuscript_radial_deficit import PANEL_HEIGHT_PT, WIDTH_INCHES

        panel_w, panel_h = .56 * WIDTH_INCHES * 72, PANEL_HEIGHT_PT
        left, right, bottom, top, gap_x, gap_y = 120, 83, 53, 47, 42, .25 * panel_h
        width = left + ncols * panel_w + (ncols - 1) * gap_x + right
        height = bottom + 4 * panel_h + 3 * gap_y + top
        fig = plt.figure(figsize=(width / 72, height / 72))
        grid = np.empty((4, ncols), dtype=object)
        for row in range(4):
            for col in range(ncols):
                share = grid[0, 0] if row or col else None
                grid[row, col] = fig.add_axes(
                    [(left + col * (panel_w + gap_x)) / width,
                     (bottom + (3 - row) * (panel_h + gap_y)) / height,
                     panel_w / width, panel_h / height], sharex=share, sharey=share)
    else:
        fig, grid = plt.subplots(4, ncols, figsize=(12 * ncols, 9), sharex=True, sharey=True,
                                 squeeze=False, constrained_layout=True)
    axes = grid.ravel()
    rows = []
    for column, (component, groups) in enumerate(component_groups.items()):
        for ax, (case, label, frequency) in zip(grid[:, column], CASES):
            case_rows = harmonic.plot_harmonic_composite(
                groups[case], component, "amplitude", args.plane_value,
                args.output, args.cmap, vmin, vmax, f"{label} ({frequency} Hz)", args.dpi,
                rotor_diameter=args.rotor_diameter, ax=ax, add_colorbar=False,
            )
            if getattr(args, "radial_average", None):
                # imshow expects bin edges, whereas the plane stores radial centres.
                for image, plane in zip(ax.images, harmonic.ordered_planes(groups[case])):
                    extent = list(image.get_extent())
                    extent[2] = (plane.vertical[0] - args.radial_bin_width / 2) / args.rotor_diameter
                    extent[3] = (plane.vertical[-1] + args.radial_bin_width / 2) / args.rotor_diameter
                    image.set_extent(extent)
            for row in case_rows:
                row.update(recap_case=case, frequency_hz=frequency,
                           min_valid_fraction=args.min_valid_fraction, rotor_diameter=args.rotor_diameter,
                           amplitude_normalized_by_inflow=args.normalize_by_inflow)
                if getattr(args, "radial_average", None):
                    row.update(radial_average=args.radial_average, radial_bin_width=args.radial_bin_width,
                               axis_y=args.axis_y, axis_z=args.axis_z, radial_min_cells=args.radial_min_cells,
                               plane_value_requested="", plane_value_used="",
                               angular_support=getattr(args, "angular_support", "voxel"),
                               angular_sectors=getattr(args, "angular_sectors", 12),
                               radial_x_crop=getattr(args, "radial_x_crop", 0.0),
                               include_below_nacelle=getattr(args, "include_below_nacelle", False))
            rows.extend(case_rows)
            ax.set_title("")
            st = args.st_lf if case.endswith("LF") else args.st_hf
            case_label = case[:-2] + "\n" + rf"$St={st:g}$"
            if manuscript:
                ax.set_aspect("auto")
                ax.set_facecolor("white")
                ax.set_ylabel(r"$r/D$" if column == 0 else "")
                ax.tick_params(labelbottom=ax is grid[-1, column], labelleft=column == 0)
                case_label = case_label.replace("\n", ",\n")
            if column == 0:
                ax.text(-0.26 if manuscript else -0.16, 0.5, case_label, transform=ax.transAxes,
                        ha="center", va="center", fontsize=12 if manuscript else 11)
            ax.set_xlabel("")
        grid[-1, column].set_xlabel("$x/D$")
    for index, ax in enumerate(axes):
        ax.annotate(f"({chr(ord('a') + index)})", xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 1 if manuscript else 5), textcoords="offset points",
                    ha="left", va="bottom", fontsize=12, annotation_clip=False)
    axes[-1].set_xlim(min(p.horizontal.min() for p in planes) / args.rotor_diameter,
                      max(p.horizontal.max() for p in planes) / args.rotor_diameter)
    axes[-1].set_ylim(0.0, 0.6)
    if manuscript:
        for column, component in enumerate(component_groups):
            grid[0, column].set_title(r"$A_{%s}$" % component, pad=15)
    elif getattr(args, "column_titles", False):
        for column, component in enumerate(component_groups):
            grid[0, column].set_title({"u": "Streamwise", "v": "Vertical", "w": "Lateral"}[component] + rf" ($A_{component}$)", pad=24)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if manuscript:
        import pymupdf
        from scripts.plot_manuscript_radial_deficit import COLORBAR_LABEL_SIZE, COLORBAR_TICK_SIZE

        bar_x = (width - right + 12) / width
        bar = fig.colorbar(axes[0].images[0], cax=fig.add_axes(
            [bar_x, bottom / height, 9 / width, (height - top - bottom) / height]))
        bar.set_label(colorbar_label or r"Harmonic amplitude $[\mathrm{m\,s^{-1}}]$",
                      fontsize=COLORBAR_LABEL_SIZE)
        bar.ax.tick_params(labelsize=COLORBAR_TICK_SIZE)
        pdf = args.output.with_suffix(".pdf")
        fig.savefig(pdf, dpi=300)
        with pymupdf.open(pdf) as doc:
            doc[0].get_pixmap(dpi=300, alpha=False).save(pdf.with_suffix(".png"))
    else:
        fig.colorbar(axes[0].images[0], ax=list(axes), label=colorbar_label or (harmonic.colorbar_label(args.component, "amplitude") if ncols == 1 else "Harmonic amplitude (" + ", ".join(component_groups) + ")"))
        fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if getattr(args, "radial_average", None):
        with args.output.with_suffix(".radial.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["case", "component", "source_file", "x_over_D", "r_over_D",
                             "amplitude_over_u_inf" if args.normalize_by_inflow else "amplitude",
                             "contributing_voxels", "contributing_sectors"])
            for component, groups in component_groups.items():
                for case, planes in groups.items():
                    for plane in planes:
                        for ri, radius in enumerate(plane.vertical):
                            for xi, x in enumerate(plane.horizontal):
                                writer.writerow([case, component, str(plane.path), x / args.rotor_diameter,
                                                 radius / args.rotor_diameter, plane.values[ri, xi],
                                                 plane.counts[ri, xi], "" if plane.angular_counts is None else plane.angular_counts[ri, xi]])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--harmonic-component", "--component", dest="component", choices=("u", "v", "w"), default="u")
    parser.add_argument("--components", nargs="+", choices=("u", "v", "w"),
                        help="Components to compare side by side on a shared color scale")
    parser.add_argument("--radial-average", nargs="?", const="amplitude", choices=("coherent", "amplitude"),
                        help="Average full-volume y-z annuli: local amplitudes (default) or coherent coefficients")
    parser.add_argument("--radial-bin-width", type=float, default=25.0, help="Annulus width in coordinate units")
    parser.add_argument("--radial-min-cells", type=int, default=1, help="Minimum accepted voxels per x/r bin")
    parser.add_argument("--angular-support", choices=("voxel", "available", "common"), default="voxel",
                        help="Voxel mean, equal-sector mean, or equal-sector mean restricted to sectors valid at every retained x")
    parser.add_argument("--angular-sectors", type=int, default=12, help="Equal sectors over the selected domain: 180 degrees by default, 360 with --include-below-nacelle")
    parser.add_argument("--radial-x-crop", type=float, default=0.0,
                        help="Fraction of each volume x span excluded at each end before averaging/support selection")
    parser.add_argument("--include-below-nacelle", action="store_true",
                        help="Include y below axis-y in radial averaging; default uses only the upper half")
    parser.add_argument("--axis-y", type=float, default=0.0, help="Radial centre y in coordinate units")
    parser.add_argument("--axis-z", type=float, default=0.0, help="Radial centre z in coordinate units")
    parser.add_argument("--plane-value", type=float, default=0.0)
    parser.add_argument("--rotor-diameter", type=float, default=1200.0)
    parser.add_argument("--st-lf", type=float, default=0.6, help="Strouhal number for LF labels")
    parser.add_argument("--st-hf", type=float, default=1.5, help="Strouhal number for HF labels")
    parser.add_argument("--min-r2", type=float, default=0.90)
    parser.add_argument("--no-r2-filter", action="store_true")
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument("--exclude-distance", type=float, nargs="+", default=[1.625])
    parser.add_argument("--include-all-distances", action="store_true")
    parser.add_argument("--cmap", default="magma")
    parser.add_argument("--colorbar-label", help="Explicit units or normalisation for the colour bar")
    parser.add_argument("--normalize-by-inflow", action="store_true",
                        help="Divide amplitudes by the saved inflow velocity; color limits are dimensionless")
    parser.add_argument("--column-titles", action="store_true")
    parser.add_argument("--manuscript-layout", action="store_true",
                        help="Match the preceding radial phase map's physical panel dimensions")
    parser.add_argument("--vmin", type=float)
    parser.add_argument("--vmax", type=float)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--output", type=Path, default=Path("outputs/figures/harmonic_recap.png"))
    args = parser.parse_args()
    if args.manuscript_layout and (not args.radial_average or len(set(args.components or (args.component,))) != 2):
        parser.error("--manuscript-layout requires radial averaging and two components")
    if not np.isfinite(args.rotor_diameter) or args.rotor_diameter <= 0:
        parser.error("--rotor-diameter must be finite and positive")
    for name in ("min_r2", "min_valid_fraction"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    if not np.isfinite(args.radial_bin_width) or args.radial_bin_width <= 0:
        parser.error("--radial-bin-width must be finite and positive")
    if args.angular_sectors < 1:
        parser.error("--angular-sectors must be positive")
    if not np.isfinite(args.radial_x_crop) or not 0 <= args.radial_x_crop < 0.5:
        parser.error("--radial-x-crop must be between 0 (inclusive) and 0.5 (exclusive)")
    if not args.radial_average and (args.angular_support != "voxel" or args.radial_x_crop != 0):
        parser.error("Angular support and radial x cropping require --radial-average")
    if args.radial_min_cells < 1:
        parser.error("--radial-min-cells must be at least 1")
    if not np.isfinite([args.axis_y, args.axis_z]).all():
        parser.error("--axis-y and --axis-z must be finite")
    if args.radial_average and args.plane_value != 0:
        parser.error("--plane-value does not apply to full-volume radial averaging")
    harmonic.color_limits_for_values([], "amplitude", args.vmin, args.vmax)
    if args.no_r2_filter:
        args.min_r2 = None
    if args.include_all_distances:
        args.exclude_distance = []
    component_groups = {}
    for component in dict.fromkeys(args.components or [args.component]):
        component_args = copy(args)
        component_args.component = component
        component_groups[component] = load_cases(component_args)
    args.component = next(iter(component_groups))
    style = ({"font.size": 12, "text.usetex": True, "font.family": "serif",
              "font.serif": ["Computer Modern Roman"],
              "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}"} if args.manuscript_layout else {})
    with plt.rc_context(style):
        plot_recap(args, component_groups[args.component], component_groups)
    print(f"Saved recap: {args.output.resolve()}")
    print(f"Saved manifest: {args.output.with_suffix('.csv').resolve()}")


if __name__ == "__main__":
    main()
