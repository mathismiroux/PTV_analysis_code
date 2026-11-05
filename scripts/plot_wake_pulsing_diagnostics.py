"""Inspect first-volume phase curves and filtering from exported pulsing CSVs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--locations", nargs="+", type=float, default=[1, 1.2])
    args = parser.parse_args()
    settings = json.loads((args.folder / "calculation_settings.json").read_text())
    summary = pd.read_csv(args.folder / "wake_pulsing_summary.csv")
    phases = pd.read_csv(args.folder / "wake_pulsing_phase.csv")
    output = args.folder / "first_volume_diagnostics"
    output.mkdir(exist_ok=True)
    colors = {"PitchHF": "#ff891f", "PitchLF": "#00ae86",
              "SurgeHF": "#ff3479", "SurgeLF": "#386bff"}
    fig, axes = plt.subplots(4, len(args.locations), figsize=(12, 11),
                             squeeze=False, layout="constrained")
    diagnostic, da = plt.subplots(3, 1, figsize=(10, 9), sharex=True,
                                  layout="constrained")
    selected = []
    for row, (case, color) in enumerate(colors.items()):
        group = summary[summary.case == case]
        source = group.groupby("source_file").x_over_D.min().idxmin()
        group = group[group.source_file == source].sort_values("x_over_D")
        for ax, key in zip(da, ["A_D", "harmonic_r2", "coverage"]):
            ax.plot(group.x_over_D, group[key], color=color, label=case)
        for col, target in enumerate(args.locations):
            record = group.loc[(group.x_over_D - target).abs().idxmin()]
            curve = phases[(phases.source_file == source) &
                           np.isclose(phases.x_over_D, record.x_over_D)].sort_values("phase_degrees")
            degrees = curve.phase_degrees.to_numpy()
            values = curve.D_m.to_numpy()
            dense = np.linspace(0, 360, 721)
            fit = (record.mean_deficit + record.harmonic_a * np.cos(np.deg2rad(dense))
                   + record.harmonic_b * np.sin(np.deg2rad(dense)))
            ax = axes[row, col]
            ax.plot(np.r_[degrees[-1]-360, degrees, degrees[0]+360],
                    np.r_[values[-1], values, values[0]], "o-", color=color,
                    markersize=3, label="Phase-mean deficit")
            ax.plot(dense, fit, "--", color="black", label="First-harmonic fit")
            ax.set(title=f"{case}: requested x/D={target:g}, actual {record.x_over_D:.4f}",
                   xlim=(0, 360), xticks=[0, 90, 180, 270, 360], ylabel=r"$D_m$")
            ax.text(.03, .04, f"A_D={record.A_D:.5f}   R²={record.harmonic_r2:.3f}   "
                    f"coverage={record.coverage:.1%}", transform=ax.transAxes, fontsize=9)
            ax.grid(alpha=.2)
            if row == 3:
                ax.set_xlabel("Wake phase [degrees]")
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
            selected.append(dict(case=case, requested_x_over_D=target,
                                 **record.drop(labels="case").to_dict(),
                                 phase_peak_to_peak=np.ptp(values)))
        # Keep the same vertical scale for each case at both locations.
        limits = [ax.get_ylim() for ax in axes[row]]
        for ax in axes[row]:
            ax.set_ylim(min(lim[0] for lim in limits), max(lim[1] for lim in limits))
    fig.suptitle("First volume: phase-mean wake deficit and first-harmonic fit\n"
                 "All available curves shown, including fits below plotting thresholds")
    da[0].set(ylabel=r"$A_D$", title="First volume: unfiltered amplitude and quality diagnostics")
    da[0].legend(ncol=4)
    da[1].axhline(settings["min_harmonic_r2"], color="black", ls="--",
                  label=f'Saved threshold: {settings["min_harmonic_r2"]:g}')
    da[1].axhline(.95, color="gray", ls=":", label="R² = 0.95 for comparison")
    da[1].set(ylabel="First-harmonic R²")
    da[1].legend()
    da[2].set(ylabel="Represented annular weight" if settings.get("annular") else "Sector coverage", xlabel=r"$x/D$")
    for ax in da:
        ax.grid(alpha=.2)
        for target in args.locations:
            ax.axvline(target, color="gray", alpha=.3)
    for figure, name in [(fig, "phase_curves_with_harmonic_fit"),
                         (diagnostic, "amplitude_quality_coverage")]:
        for extension in ["png", "pdf"]:
            figure.savefig(output / f"{name}.{extension}", dpi=180)
        plt.close(figure)
    table = pd.DataFrame(selected)
    table.to_csv(output / "selected_planes.csv", index=False)
    print(table[["case", "requested_x_over_D", "x_over_D", "A_D",
                 "harmonic_r2", "coverage", "phase_peak_to_peak"]].to_string(index=False))
    print(f"Saved diagnostics to {output.resolve()}")


if __name__ == "__main__":
    main()
