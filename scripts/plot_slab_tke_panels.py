"""Render the appendix panels from the slab_tke.csv written by compare_slab_tke.py."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--u-inf", type=float, default=4.0, help="Inflow speed in m/s (default: 4.0)")
    args = parser.parse_args()
    if not math.isfinite(args.u_inf) or args.u_inf <= 0:
        parser.error("--u-inf must be finite and positive")
    with args.csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    segments = {}
    for row in rows:
        segments.setdefault(float(row["station_D"]), []).append(row)
    for segment in segments.values():
        segment.sort(key=lambda row: float(row["x_over_d"]))

    plt.rcParams.update({
        "font.size": 9, "font.family": "serif", "text.usetex": True,
        "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}",
    })
    fig, axes = plt.subplots(1, 2, figsize=(5.18, 2.45), sharex=True)
    fig.subplots_adjust(left=.145, right=.985, bottom=.31, top=.895, wspace=.36)
    panels = (
        ("Static", r"\textbf{(a)}", r"$K_{i,\mathrm{Static}}/U_\infty^2$", args.u_inf**2),
        ("flow_percent_of_static", r"\textbf{(b)}", r"$K_{i,\mathrm{Flow}}/K_{i,\mathrm{Static}}$ [\%]", 1),
    )
    components = (("u", "#0072B2", "streamwise"), ("v", "#D55E00", "vertical"),
                  ("w", "#009E73", "lateral"))
    for ax, (prefix, title, ylabel, divisor) in zip(axes, panels):
        for component, color, direction in components:
            for index, segment in enumerate(segments.values()):
                ax.plot([float(row["x_over_d"]) for row in segment],
                        [float(row[f"{prefix}_{component}"]) / divisor for row in segment],
                        color=color, marker="o", markersize=1.5, linewidth=.8,
                        label=rf"${component}$ ({direction})" if index == 0 else None)
        ax.set_title(title, loc="left", fontsize=9, pad=4)
        ax.set(xlabel=r"$x/D$", ylabel=ylabel, xticks=range(1, 6), xlim=(.5, 5.3),
               ylim=(0, None))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False,
               columnspacing=.9, handlelength=1.5, handletextpad=.45)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(args.csv_path.with_name(f"slab_tke_side_by_side.{suffix}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
