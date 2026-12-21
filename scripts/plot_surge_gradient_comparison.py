"""Replot saved transverse stress-gradient profiles for LF and HF surge."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd

from scripts.plot_upper_band_uv_profiles import FONT_SIZE, WIDTH_INCHES


ROOT = Path("outputs/figures/transport_20261202")
CASES = ("SurgeLF", "SurgeHF")
TERMS = {
    "total_Gperp": ("black", r"G_\perp"),
    "total_Gy": ("blue", r"G_y"),
    "total_Gz": ("#7878ff", r"G_z"),
    "coherent_Gy": ("red", r"\tilde{G}_y"),
    "residual_Gy": ("#738288", r"G_y''"),
    "coherent_Gz": ("#fb4597", r"\tilde{G}_z"),
    "residual_Gz": ("#969fa6", r"G_z''"),
}
PANELS = (
    ("total_Gperp", "total_Gy", "total_Gz"),
    ("total_Gy", "coherent_Gy", "residual_Gy"),
    ("total_Gz", "coherent_Gz", "residual_Gz"),
)
BOX_ASPECT = .80124  # Panel height / width measured in the Reynolds-stress PDF.


def plot_segment(ax, group, color, static=False):
    primary = group.sort_values("x_D")
    ax.plot(primary.x_D, primary.estimate, "--" if static else "-", color=color,
            lw=1.15 if static else .8, zorder=4 if static else 2)
    for filled in (True, False):
        marked = primary[primary.coverage.ge(.8).eq(filled)]
        ax.plot(marked.x_D, marked.estimate, "o", color=color, ms=1.8 if static else 1.5,
                markerfacecolor=color if filled and not static else "white", markeredgewidth=.55,
                zorder=4 if static else 2)


def render(points, output):
    selected = points[points.region.eq("centre") & points.series.isin((*CASES, "Static")) &
                      points.quantity.isin(TERMS) & points.step.eq(1)].copy()
    selected.loc[selected.coverage.lt(.5), "estimate"] = np.nan
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_INCHES, 4.0), sharex=True, sharey=True,
                             layout="constrained")
    limits = selected["estimate"].to_numpy()
    lo, hi = min(0., np.nanmin(limits)), max(0., np.nanmax(limits))
    pad = .07 * (hi - lo)
    for col, terms in enumerate(PANELS):
        ref = terms[0]
        static = selected[selected.series.eq("Static") & selected.quantity.eq(ref)]
        for row, case in enumerate(CASES):
            ax = axes[row, col]
            local = selected[selected.series.eq(case) & selected.quantity.isin(terms)]
            for (term, _), group in local.groupby(["quantity", "station_D"]):
                plot_segment(ax, group, TERMS[term][0])
            for _, group in static.groupby("station_D"):
                plot_segment(ax, group, ".25", static=True)
            ax.set_box_aspect(BOX_ASPECT)
            ax.set(xlim=(.5, 5.3), ylim=(lo - pad, hi + pad), xticks=range(1, 6),
                   ylabel=r"$\langle %s\rangle_H$" % TERMS[ref][1])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.tick_params(axis="y", left=True, labelleft=col == 0)
            ax.tick_params(axis="x", labelbottom=row == 1)
            panel_label = f"({chr(97 + row * 3 + col)})"
            ax.annotate(panel_label, (0, 1), xycoords="axes fraction",
                        xytext=(0, 4), textcoords="offset points", va="bottom")
            if row == 1:
                ax.set_xlabel(r"$x/D$")
            ax.axhline(0, color=".5", lw=.65)
            ax.grid(alpha=.18)
            ax.set_axisbelow(True)
    handles = [Line2D([], [], color=color, lw=.8, marker="o", markersize=2.5,
                      label=r"$\langle %s\rangle_H$" % symbol) for color, symbol in TERMS.values()]
    handles.append(Line2D([], [], color=".25", ls="--", lw=1.15, marker="o",
                          markersize=2.5, markerfacecolor="white",
                          label=r"$\langle G_\ell^{\mathrm{stat}}\rangle_H$"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
               columnspacing=.9, handlelength=1.5, handletextpad=.45)
    for suffix in (".pdf", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimates", type=Path, default=ROOT / "estimates.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "surge_gradient_LF_HF")
    args = parser.parse_args()
    with plt.rc_context({"font.size": FONT_SIZE, "text.usetex": True,
                         "font.family": "serif", "font.serif": ["Times"]}):
        render(pd.read_csv(args.estimates), args.output)


if __name__ == "__main__":
    main()
