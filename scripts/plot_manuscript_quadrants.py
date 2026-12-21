"""Render the 2.25D upper-band quadrant figure from the saved analysis."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from scripts.plot_reynolds_shear_stresses import CASES, _case_style
from scripts.plot_upper_band_uv_profiles import LEGEND_LABELS, WIDTH_INCHES


ROOT = Path("outputs/figures/transport_valid_gt50/upper_band_quadrants")
FONT_SIZE = 10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    args = parser.parse_args()
    contrasts = pd.read_csv(args.folder / "slab_contrasts.csv").query(
        "station == 2.25 and reference == 'Static' and method == 'instantaneous'"
    )
    estimates = pd.read_csv(args.folder / "quadrant_estimates.csv").query(
        "station == 2.25 and region == 'central_slab' and method == 'instantaneous' and quadrant == 'Q2+Q4'"
    ).set_index("case")
    cases = [case for case in CASES if case in estimates.index]
    with plt.rc_context({"font.size": FONT_SIZE, "text.usetex": True,
                         "font.family": "serif", "font.serif": ["Times"]}):
        render(args.folder, contrasts, estimates.loc[cases], cases)


def render(folder, contrasts, estimates, cases):
    colors = {case: _case_style(CASES.index(case))["color"] for case in cases}
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH_INCHES, 3.05), layout="constrained")
    quadrants = ["Q1", "Q2", "Q3", "Q4", "Net"]
    x = np.arange(len(quadrants))
    moving = cases[1:]
    offsets = .16 * (np.arange(len(moving)) - (len(moving) - 1) / 2)
    for offset, case in zip(offsets, moving):
        data = contrasts[contrasts.case.eq(case)].set_index("quadrant").loc[quadrants]
        estimate, low, high = (data[key].to_numpy() * 1e3 for key in ("estimate", "low", "high"))
        loc = x + offset
        left.vlines(loc, low, high, color=colors[case], lw=.8)
        for bound in (low, high):
            left.hlines(bound, loc - .04, loc + .04, color=colors[case], lw=.8)
        left.plot(loc, estimate, "o", color=colors[case], ms=2.5)
    left.axhline(0, color=".5", lw=.65)
    left.axvline(3.5, color=".8", lw=.7)
    left.set(xticks=x, xticklabels=quadrants,
             ylabel=r"$\Delta R_{uv}/U_\infty^2$ ($10^{-3}$)")

    strength = -1e3 * estimates.conditional_product
    right.bar(np.arange(len(cases)), strength, color=[colors[case] for case in cases], width=.63)
    right.set(xticks=[], ylim=(0, max(20.5, 1.19 * strength.max())),
              ylabel=r"Mean $-u'v'/U_\infty^2$ in Q2 or Q4 ($10^{-3}$)")
    for ax, letter in zip((left, right), "ab"):
        ax.set_title(f"({letter})", loc="left", fontweight="normal", pad=4)
        ax.set_box_aspect(.75)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    handles = [Line2D([], [], label=LEGEND_LABELS[case], marker="o", linestyle="none",
                      markersize=3, color=colors[case]) for case in cases]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
               columnspacing=.9, handlelength=1.5, handletextpad=.45)
    stem = folder / "manuscript_upper_band_quadrants_2p25D"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
