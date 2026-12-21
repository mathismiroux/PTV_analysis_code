"""Plot peak-to-peak phase-mean deficit from plot_wake_pulsing CSV exports.

Retains exported coverage/edge filtering, but does not require a sinusoidal
waveform (no harmonic R-squared filter). Peak-to-peak is max(D_m)-min(D_m).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output-folder", type=Path, help="Optional destination for plots and CSV")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=["png", "pdf"])
    args = parser.parse_args()
    settings = json.loads((args.folder / "calculation_settings.json").read_text())
    summary = pd.read_csv(args.folder / "wake_pulsing_summary.csv")
    phases = pd.read_csv(args.folder / "wake_pulsing_phase.csv")
    keys = ["case", "source_file", "x_over_D"]
    grouped = phases.groupby(keys).D_m
    ranges = grouped.agg(["min", "max", "count", "size"])
    ranges["peak_to_peak"] = (ranges["max"] - ranges["min"]).where(
        (ranges["count"] == ranges["size"]) & (ranges["count"] > 1))
    summary = summary.merge(ranges[["peak_to_peak"]].reset_index(), on=keys,
                            validate="one_to_one")
    summary["half_peak_to_peak"] = summary.peak_to_peak / 2
    output = args.output_folder or args.folder / "peak_to_peak"
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "wake_pulsing_peak_to_peak.csv", index=False)
    colors = {"PitchHF": "#ff891f", "PitchLF": "#00ae86",
              "SurgeHF": "#ff3479", "SurgeLF": "#386bff"}
    labels = {case: case[:-2] + (r", $St=0.6$" if case.endswith("LF") else r", $St=1.5$") for case in colors}
    if ((summary.case == "Static") & np.isclose(summary.frequency_hz, 2)).any():
        colors = {"Static": "0.55", **colors}
        labels["Static"] = r"Static, phase averaged at $St=0.6$"
        summary = summary[(summary.case != "Static") | np.isclose(summary.frequency_hz, 2)]
    locations = list(dict.fromkeys([*settings["locations"], 4.75]))
    with plt.rc_context({
        "font.size": 12,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.usetex": True,
        "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}",
    }):
        plot_peak_to_peak(summary, phases, locations, colors, labels, output, args.formats)

    comparison, comp = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for case, color in colors.items():
        groups = list(summary[summary.case == case].groupby("source_file"))
        first_source = min(groups, key=lambda pair: pair[1].x_over_D.min())[0]
        for source, group in groups:
            group = group.sort_values("x_over_D")
            for ax in ([comp[0], comp[1]] if source == first_source else [comp[1]]):
                ax.plot(group.x_over_D, group.half_peak_to_peak, color=color)
                ax.plot(group.x_over_D, group.A_D, color=color, ls="--")
    handles = [Line2D([], [], color=color, label=labels[case]) for case, color in colors.items()]
    handles += [Line2D([], [], color="black", label="Half peak-to-peak"),
                Line2D([], [], color="black", ls="--", label="First-harmonic semi-amplitude")]
    for ax, title in zip(comp, ["First volume", "All volumes"]):
        ax.set(xlabel=r"$x/D$", ylabel="Deficit semi-amplitude", title=title, ylim=(0, None))
        ax.grid(alpha=.2)
    comp[1].legend(handles=handles, fontsize=8)
    comparison.suptitle("Equal-scale comparison: half peak-to-peak versus first harmonic (no R² filter)")
    for ext in args.formats:
        comparison.savefig(output / f"peak_to_peak_vs_harmonic.{ext}", dpi=200)
    plt.close(comparison)
    print(f"Saved plots and CSV to {output.resolve()}")


def plot_peak_to_peak(summary, phases, locations, colors, labels, output, formats):
    fig = plt.figure(figsize=(9.37, 5.8), layout="constrained")
    grid = fig.add_gridspec(len(locations), 2, width_ratios=[1.25, 2])
    right = fig.add_subplot(grid[:, 1])
    for row, target in enumerate(locations):
        ax = fig.add_subplot(grid[row, 0])
        for case, color in colors.items():
            candidates = []
            for source, group in summary[summary.case == case].groupby("source_file"):
                if group.x_over_D.min() <= target <= group.x_over_D.max():
                    record = group.loc[(group.x_over_D-target).abs().idxmin()]
                    if np.isfinite(record.peak_to_peak):
                        candidates.append(record)
            if not candidates:
                continue
            record = min(candidates, key=lambda r: abs(r.x_over_D-target))
            curve = phases[(phases.case == case) &
                           (phases.source_file == record.source_file) &
                           (phases.x_over_D == record.x_over_D)].sort_values("phase_degrees")
            degrees, values = curve.phase_degrees.to_numpy(), curve.D_m.to_numpy()
            ax.plot(np.r_[degrees[-1]-360, degrees, degrees[0]+360],
                    np.r_[values[-1], values, values[0]], color=color, linewidth=1)
        ax.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360],
               ylabel=r"$\delta_m(x,\phi)$")
        ax.set_title(f"({chr(ord('a') + row)})", loc="left", pad=3)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
        if row == len(locations)-1:
            ax.set_xlabel("Phase [degrees]" if "Static" in colors else "Imposed-motion phase [degrees]")
        else:
            ax.tick_params(labelbottom=False)
    for case, color in colors.items():
        for _, group in summary[summary.case == case].groupby("source_file"):
            group = group.sort_values("x_over_D")
            right.plot(group.x_over_D, group.peak_to_peak, color=color, linewidth=1)
    right.set(xlabel=r"$x/D$", ylabel=r"$A_{\mathrm{pp}}=\max_\phi\delta_m-\min_\phi\delta_m$",
              ylim=(0, None), xticks=range(1, 6))
    right.set_title(f"({chr(ord('a') + len(locations))})", loc="left", pad=3)
    right.grid(alpha=.18)
    right.set_axisbelow(True)
    handles = [Line2D([], [], color=colors[case], label=labels[case], linewidth=1)
               for case in ("Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF") if case in colors]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False,
               columnspacing=.9, handlelength=1.5, handletextpad=.45)
    for ext in formats:
        fig.savefig(output / f"wake_deficit_peak_to_peak.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
