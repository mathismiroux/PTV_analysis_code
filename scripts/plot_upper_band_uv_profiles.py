"""Replot the manuscript's upper-band Ruv from the two saved profile exports."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np
import pandas as pd

from scripts import plot_reynolds_shear_stresses as stress


FIGURES = Path("outputs/figures")
STRESS_FOLDER = FIGURES / "transport_valid_gt50/reynolds_shear_stresses"
EXTRA = FIGURES / "transport_20261202/points_1.625.csv"
PARTS = ("total_uv", "coherent_uv", "residual_uv")
EXTRA_STATION = 1.625
LEGEND_LABELS = {
    "Static": "Static",
    "SurgeLF": r"Surge, $St=0.6$",
    "SurgeHF": r"Surge, $St=1.5$",
    "PitchLF": r"Pitch, $St=0.6$",
    "PitchHF": r"Pitch, $St=1.5$",
}
WIDTH_INCHES = 6.97  # Width of the original figure at its placement in the manuscript.
FONT_SIZE = 9
STRESS_SCALE = 1000


def extra_profiles(path):
    quantities = dict(zip(("total_Ruv", "coherent_Ruv", "residual_Ruv"), PARTS))
    data = pd.read_csv(path)
    keep = (data.station_D.eq(EXTRA_STATION) & data.region.eq("upper_band") &
            data.step.eq(0) & data.quantity.isin(quantities))
    selected = data.loc[keep].rename(columns={"coverage": "coverage_fraction"})
    extra = selected.pivot(index=["case", "station_D", "x_D", "coverage_fraction"],
                           columns="quantity", values="estimate").rename(columns=quantities).reset_index()
    if set(extra.case) != set(stress.CASES) or not set(PARTS).issubset(extra.columns):
        raise ValueError(f"Incomplete 1.625D stress profiles in {path}")
    return extra


def render(rows, folder, ylim, include_extra, transverse=False):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_INCHES, 5.2 if transverse else 2.45),
                             sharex=True, sharey=True, layout=None if transverse else "constrained")
    if transverse:
        fig.subplots_adjust(left=.10, right=.95, bottom=.53, top=.94, wspace=.34)
    symbols = (r"R_{uv}", r"\tilde{R}_{uv}", r"R_{uv}''")
    for ax, part, letter, symbol in zip(axes, PARTS, "abc", symbols):
        for (case, _station), group in rows.groupby(["case", "station_D"]):
            if case == "Static" and part != "total_uv":
                continue
            group = group.sort_values("x_D")
            stress.supported_curve(ax, group.to_dict("records"), STRESS_SCALE * group[part], case,
                                   markersize=1.5, marker="o", linewidth=.8)
        ax.axhline(0, color=".5", lw=.65)
        if transverse:
            ax.axvline(2.25, color=".5", lw=.65, ls=":")
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
        ax.set_title(f"({letter})", loc="left", fontsize=FONT_SIZE, fontweight="normal", pad=4)
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
        ax.set(xlabel=r"$x/D$", ylabel=r"$%s/U_\infty^2$ ($10^{-3}$)" % symbol,
               xlim=(.5, 5.3), ylim=ylim, xticks=range(1, 6))
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    handles = [
        Line2D([], [], label=LEGEND_LABELS[case], **{
            **stress._case_style(i), "marker": "o", "markersize": 2.5, "linewidth": .8,
        })
        for i, case in enumerate(stress.CASES)
    ]
    fig.legend(handles=handles, loc="lower center" if transverse else "outside lower center",
               ncol=len(handles), frameon=False,
               columnspacing=.9, handlelength=1.5, handletextpad=.45)
    variant = "with_1p625D" if include_extra else "without_1p625D"
    stem = folder / f"uv_profiles_upper_band_{variant}"
    if transverse:
        import h5py
        from scripts.plot_pod_manuscript_restructured import stress_panels

        with h5py.File(STRESS_FOLDER / "aligned_2.25D.h5") as source:
            coords = {axis: source[f"{axis}_D"][:] for axis in "xyz"}
        stress_panels(fig, STRESS_FOLDER, "SurgeLF", {"coords": coords}, first_letter="d")
        stem = stem.with_name(stem.name + "_transverse")
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=STRESS_FOLDER / "shear_profiles.csv")
    parser.add_argument("--extra-profiles", type=Path, default=EXTRA)
    parser.add_argument("--output", type=Path, default=STRESS_FOLDER)
    parser.add_argument("--transverse", action="store_true", help="Add LF surge transverse stress maps")
    args = parser.parse_args()
    base = pd.read_csv(args.profiles)
    base = base[base.region.eq("upper_band") & ~base.station_D.eq(EXTRA_STATION)]
    if base.empty:
        raise ValueError(f"No original upper-band stress profiles in {args.profiles}")
    combined = pd.concat([base, extra_profiles(args.extra_profiles)], ignore_index=True)
    displayed = combined.loc[combined.coverage_fraction.ge(stress.DISPLAY_MIN_COVERAGE), list(PARTS)]
    lo, hi = np.nanmin(displayed.to_numpy()) * STRESS_SCALE, np.nanmax(displayed.to_numpy()) * STRESS_SCALE
    ylim = (min(lo - .6, -15), max(hi + 1.6, 4.3))
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.size": FONT_SIZE,
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Times"],  # PSNFSS Times uses the manuscript's Nimbus Roman face.
    }):
        if not args.transverse:
            render(base, args.output, ylim, include_extra=False)
        render(combined, args.output, ylim, include_extra=True, transverse=args.transverse)


if __name__ == "__main__":
    main()
