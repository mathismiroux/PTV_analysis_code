"""Plot transverse deficit or TI maps at the nominal acquisition centres."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pymupdf

from scripts.plot_upper_band_uv_profiles import LEGEND_LABELS, WIDTH_INCHES
from scripts.plot_wake_deficit_yz import interpolate_axis, load_volume


ROOT = Path("outputs/paper_section31/figures/deficit_maps")
SOURCE = ROOT / "wake_deficit_yz_combined"
OUTPUT = ROOT / "wake_deficit_yz_one_plane"
TI_SOURCE = ROOT.parent / "ti_maps/turbulence_intensity_yz_combined"
TI_OUTPUT = TI_SOURCE.with_name("turbulence_intensity_yz_one_plane")
MEAN_ROOT = Path("E:/binning64voxel50overlap/outputs/interpolation_x5_t2_t-x-y-z_N10")
FONT_SIZE = 12
COLORBAR_LABEL_SIZE = 14
COLORBAR_TICK_SIZE = 13


def load_planes(mean_root=MEAN_ROOT, source=SOURCE):
    metadata = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    options = argparse.Namespace(**metadata["arguments"])
    if options.quantity == "turbulence-intensity":
        saved = Path(options.saved_slices)
        options.output_folder = mean_root / "figures" / saved.parent.parent.name / saved.parent.name
    stations = (1., 2.25, 3.5, 4.75)
    chosen = [{"x_over_d": station} for station in stations]
    panels = {}
    for col, station in enumerate(stations):
        x_target = np.array([station * options.rotor_diameter])
        z, y, baseline = centre_plane(mean_root, "Static", station, x_target, options)
        above = y > options.rotor_y
        y, baseline = y[above], baseline[:, above]
        z_D = (z - options.rotor_z) / options.rotor_diameter
        y_D = (y - options.rotor_y) / options.rotor_diameter
        for case in LEGEND_LABELS:
            if case == "Static":
                values = baseline
            else:
                mz, my, moving = centre_plane(mean_root, case, station, x_target, options)
                moving = interpolate_axis(moving, mz, z, 0)
                values = interpolate_axis(moving, my, y, 1) - baseline
            if not np.isfinite(values).any():
                raise ValueError(f"No supported plane at x/D={station:g} for {case}")
            panels[case, col] = z_D, y_D, values
    return chosen, panels, metadata


def centre_plane(root, case, station, target, options):
    (z, y, x), values, _ = load_volume(root / f"{case}_{station:g}D" / "mean.nc", options)
    return z, y, interpolate_axis(values, x, target, 2)[:, :, 0]


def render(mean_root, source=SOURCE, output=OUTPUT):
    chosen, panels, metadata = load_planes(mean_root, source)
    left, right, gap = 1.52, 1.17, .11  # Inches.
    ncols = len(chosen)
    panel_width = (WIDTH_INCHES - left - right - (ncols - 1) * gap) / ncols
    z_limit = max(np.max(np.abs(z)) + np.max(np.diff(z)) / 2 for z, _, _ in panels.values())
    y_max = max(y[-1] + np.max(np.diff(y)) / 2 for _, y, _ in panels.values())
    panel_height = panel_width * y_max / (2 * z_limit)
    row_gap, bottom, top = .10, .58, .54
    nrows = len(LEGEND_LABELS)
    height = bottom + top + nrows * panel_height + (nrows - 1) * row_gap
    fig = plt.figure(figsize=(WIDTH_INCHES, height))
    bars = []
    for row, (case, label) in enumerate(LEGEND_LABELS.items()):
        offset_y = bottom + (nrows - 1 - row) * (panel_height + row_gap)
        limits = metadata["static_color_limits" if row == 0 else "difference_color_limits"]
        cmap = metadata["arguments"]["cmap" if row == 0 else "difference_cmap"]
        for col, record in enumerate(chosen):
            offset_x = left + col * (panel_width + gap)
            ax = fig.add_axes([offset_x / WIDTH_INCHES, offset_y / height,
                               panel_width / WIDTH_INCHES, panel_height / height])
            z, y, values = panels[case, col]
            image = ax.pcolormesh(z, y, np.ma.masked_invalid(values.T), cmap=cmap,
                                  vmin=limits[0], vmax=limits[1], shading="nearest", rasterized=True)
            ax.add_patch(Circle((0, 0), .5, fill=False, edgecolor=".25", ls="--", lw=.8))
            ax.set(xlim=(-z_limit, z_limit), ylim=(0, y_max), xticks=[-.2, 0., .2],
                   yticks=[0., .25, .5])
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.set_aspect("equal")
            ax.tick_params(labelbottom=row == nrows - 1, labelleft=col == 0, length=2.5)
            if row == 0:
                ax.set_title("$%.2f$" % record["x_over_d"], pad=8, fontweight="normal")
            if col == 0:
                ax.set_ylabel(r"$y/D$", labelpad=2)
                fig.text(.068, (offset_y + panel_height / 2) / height, label.replace(", ", ",\n"),
                         ha="center", va="center")
        if row in (0, 1):
            bars.append(image)
    fig.text(.079, (height - top + .17) / height, "Downstream\nposition [$x/D$]",
             ha="center", va="center")
    fig.supxlabel(r"$z/D$", x=(left + WIDTH_INCHES - right) / (2 * WIDTH_INCHES), y=.015)
    bar_x = (WIDTH_INCHES - right + .08) / WIDTH_INCHES
    ti = metadata["arguments"]["quantity"] == "turbulence-intensity"
    labels = ((r"$\mathrm{TI}_{\mathrm{stat}}$", r"$\mathrm{TI}_{\mathrm{moving}}-\mathrm{TI}_{\mathrm{stat}}$")
              if ti else (r"$\delta_{\mathrm{stat}}$", r"$\delta_{\mathrm{moving}}-\delta_{\mathrm{stat}}$"))
    for index, (image, label) in enumerate(zip(bars, labels)):
        y = height - top - panel_height if index == 0 else bottom
        span = panel_height if index == 0 else height - top - panel_height - row_gap - bottom
        bar = fig.colorbar(image, cax=fig.add_axes([bar_x, y / height, .016, span / height]),
                           label=label,
                           ticks=([.05, .15, .25] if ti else [0, .3, .6]) if index == 0
                           else [-.15, -.1, -.05, 0, .05, .1, .15],
                           format=FormatStrFormatter("%.2f" if ti or index else "%.1f"))
        bar.set_label(label, fontsize=COLORBAR_LABEL_SIZE)
        bar.ax.tick_params(length=2.5, labelsize=COLORBAR_TICK_SIZE)
    pdf = output.with_suffix(".pdf")
    fig.savefig(pdf, dpi=300)
    plt.close(fig)
    with pymupdf.open(pdf) as doc:
        doc[0].get_pixmap(dpi=300, alpha=False).save(output.with_suffix(".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mean-root", type=Path, default=MEAN_ROOT)
    parser.add_argument("--quantity", choices=("wake-deficit", "turbulence-intensity"), default="wake-deficit")
    args = parser.parse_args()
    with plt.rc_context({"font.size": FONT_SIZE, "text.usetex": True, "font.family": "serif",
                         "font.serif": ["Computer Modern Roman"],
                         "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}"}):
        if args.quantity == "turbulence-intensity":
            render(args.mean_root, TI_SOURCE, TI_OUTPUT)
        else:
            render(args.mean_root)
