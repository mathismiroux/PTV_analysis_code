"""Replot the combined radial wake-deficit figure from its original exports."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd
import pymupdf

from scripts.plot_upper_band_uv_profiles import LEGEND_LABELS, WIDTH_INCHES
from scripts.plot_manuscript_deficit_maps import COLORBAR_LABEL_SIZE, COLORBAR_TICK_SIZE, FONT_SIZE


SOURCE = Path("outputs/paper_section31/figures/radial_streamwise")
OUTPUT = Path("artifacts/paper_section31/figures/radial_streamwise")
STEM = "combined_radial_wake_deficit"
PANEL_HEIGHT_PT = 73.861  # Figure 2's rendered transverse-panel height.
TOP, BOTTOM, ROW_GAP = .947, .105, .25
DEFICIT_TYPOGRAPHY = {
    "font.size": FONT_SIZE,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.usetex": True,
    "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}",
}


def deficit_colorbars(fig, images, rows):
    top, moving_top, bottom = (ax.get_position() for ax in (rows[0], rows[1], rows[-1]))
    bar_specs = (
        (images[0], top.y0, top.y1, [0, .3, .6], r"$\delta_{\mathrm{stat}}$"),
        (images[1], bottom.y0, moving_top.y1, [-.15, -.10, -.05, 0, .05, .10, .15],
         r"$\delta_{\mathrm{moving}}-\delta_{\mathrm{stat}}$"),
    )
    for image, start, end, ticks, label in bar_specs:
        bar = fig.colorbar(image, cax=fig.add_axes([.828, start, .019, end - start]),
                           ticks=FixedLocator(ticks))
        bar.set_label(label, fontsize=COLORBAR_LABEL_SIZE)
        bar.ax.tick_params(length=3, labelsize=COLORBAR_TICK_SIZE)


def render(source, output):
    styles = pd.read_csv(source / f"{STEM}.csv")
    data = pd.read_csv(source / f"{STEM}_data.csv")
    top, bottom, hspace = TOP, BOTTOM, ROW_GAP
    panel_slots = len(styles) + (len(styles) - 1) * hspace
    height = PANEL_HEIGHT_PT * panel_slots / (72 * (top - bottom))
    fig, axes = plt.subplots(len(styles), 1, figsize=(WIDTH_INCHES, height), sharex=True, sharey=True)
    fig.subplots_adjust(left=.24, right=.80, top=top, bottom=bottom, hspace=hspace)
    images = []
    for row, (ax, style) in enumerate(zip(axes, styles.itertuples(index=False))):
        case = data[data.case_key.eq(style.case_key)]
        for _, volume in case.groupby("source_path", sort=False):
            grid = volume.pivot(index="r_over_d", columns="x_over_d", values="plotted_value")
            x = grid.columns.to_numpy()
            r = grid.index.to_numpy()
            x_edges = np.r_[x[0], (x[:-1] + x[1:]) / 2, x[-1]]
            r_edges = np.r_[0, r + r[0]]
            image = ax.pcolormesh(x_edges, r_edges, grid.to_numpy(), cmap=style.cmap,
                                  vmin=style.vmin, vmax=style.vmax, shading="flat", rasterized=True)
        images.append(image)
        ax.axhline(.5, color=".3", ls="--", lw=.8)
        ax.set_ylabel(r"$r/D$")
        ax.set_yticks([0., .25, .5])
        ax.tick_params(labelbottom=row == len(styles) - 1, length=3)
        label = LEGEND_LABELS[style.case_key].replace(", ", ",\n")
        ax.text(-.31, .5, label, transform=ax.transAxes, ha="center", va="center")
        ax.annotate(f"({chr(97 + row)})", (0, 1), xycoords="axes fraction",
                    xytext=(0, 1), textcoords="offset points", va="bottom")
    axes[-1].set_xlabel(r"$x/D$")
    axes[-1].set_xticks(range(1, 6))
    axes[0].set_xlim(data.x_over_d.min(), data.x_over_d.max())
    positive_r = np.sort(data.r_over_d.unique())
    axes[0].set_ylim(0, positive_r[-1] + positive_r[0])

    deficit_colorbars(fig, images, axes)
    output.mkdir(parents=True, exist_ok=True)
    pdf = output / f"{STEM}.pdf"
    fig.savefig(pdf, dpi=300)
    plt.close(fig)
    with pymupdf.open(pdf) as doc:
        doc[0].get_pixmap(dpi=300, alpha=False).save(pdf.with_suffix(".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with plt.rc_context(DEFICIT_TYPOGRAPHY):
        render(args.source, args.output)


if __name__ == "__main__":
    main()
