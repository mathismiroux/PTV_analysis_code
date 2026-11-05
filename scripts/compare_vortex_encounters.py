"""Compare reviewed and screened vortex encounters across independent windows."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.apply_peak_review import recompute_crossings


def relative_path(rows, event):
    a = rows[rows.track == event.track_a]
    b = rows[rows.track == event.track_b]
    g = a.merge(b, on="frame", suffixes=("_a", "_b")).sort_values("frame")
    g = g[(g.time_star_a * .3 >= event.overlap_start_s - 1e-7) &
          (g.time_star_a * .3 <= event.overlap_end_s + 1e-7)].copy()
    g["relative_time_s"] = g.time_star_a * .3 - event.crossing_time_s
    # Orient B as the initially trailing vortex, independently of numeric IDs.
    orientation = 1 if g.x_b.iloc[0] <= g.x_a.iloc[0] else -1
    g["dx_D"] = orientation * (g.x_b - g.x_a)
    g["dy_D"] = orientation * (g.y_b - g.y_a)
    g["piece"] = g.frame.diff().ne(1).cumsum()
    return g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frequency", type=float, default=2.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(args.sources), 3, figsize=(17, 5.3 * len(args.sources)),
                             squeeze=False, layout="constrained")
    colors = {"Static": "#0072B2", "SurgeLF": "#D55E00"}
    tables, summaries, examples = [], [], []
    for row, source in enumerate(args.sources):
        manifest = json.loads((source / "manifest.json").read_text())
        station = manifest["station"]
        events, detections = {}, {}
        for case in colors:
            detections[case] = pd.read_csv(source / f"{case}_detections.csv")
            accepted = source / f"{case}_accepted_crossings.csv"
            if accepted.exists():
                e = pd.read_csv(accepted)
                status = "review accepted"
            else:
                d = detections[case].copy()
                d["original_track"] = d.track
                e = recompute_crossings(d).query("selected").copy()
                status = "unreviewed screen"
            e["station"], e["case"], e["selection"] = station, case, status
            e["recording_phase_deg"] = ((e.crossing_time_s * args.frequency) % 1) * 360 if case == "SurgeLF" else np.nan
            e["source"] = str(source.resolve())
            events[case] = e
            tables.append(e)
            summaries.append(dict(station=station, case=case, selection=status, crossings=len(e),
                                  unique_pairs=len(e[["track_a", "track_b"]].drop_duplicates()),
                                  median_x_D=e.crossing_x_D.median(), q25_x_D=e.crossing_x_D.quantile(.25),
                                  q75_x_D=e.crossing_x_D.quantile(.75)))
            ax = axes[row, 0]
            if not e.empty:
                # Deterministic illustrative example: longest shared history, earliest tie.
                event = e.sort_values(["overlap_frames", "crossing_time_s"], ascending=[False, True]).iloc[0]
                g = relative_path(detections[case], event)
                label = f"{case}: {int(event.track_a)}/{int(event.track_b)}"
                for i, (_, piece) in enumerate(g.groupby("piece")):
                    ax.plot(piece.dx_D, piece.dy_D, color=colors[case], label=label if i == 0 else None)
                ax.scatter(g.dx_D.iloc[0], g.dy_D.iloc[0], marker="s", color=colors[case], s=45)
                ax.scatter(g.dx_D.iloc[-1], g.dy_D.iloc[-1], marker=">", color=colors[case], s=65)
                span = max(abs(g.relative_time_s.min()), abs(g.relative_time_s.max()), 1e-9)
                ax.scatter(g.dx_D, g.dy_D, c=g.relative_time_s, cmap="coolwarm",
                           norm=TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span), s=12, zorder=3)
                g.to_csv(args.output / f"{station}_{case}_example_relative_path.csv", index=False)
                examples.append(dict(station=station, case=case, track_a=int(event.track_a),
                                     track_b=int(event.track_b), crossing_time_s=event.crossing_time_s,
                                     selection=status, rule="longest shared history; earliest tie"))
        ax = axes[row, 0]
        ax.axvline(0, color=".5", ls="--", lw=1)
        ax.set(xlabel="Δx/D (initially trailing − leading)", ylabel="Δy/D",
               title=f"{station}: example relative trajectories\nSquares = start; triangles = end; blue/red dots = before/after")
        ax.legend(fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax = axes[row, 1]
        surge, static = events["SurgeLF"], events["Static"]
        if not static.empty:
            lo, hi = static.crossing_x_D.quantile([.25, .75])
            ax.axhspan(lo, hi, color=colors["Static"], alpha=.14, label="Static middle 50%")
            ax.axhline(static.crossing_x_D.median(), color=colors["Static"], label="Static median")
        ax.scatter(surge.recording_phase_deg, surge.crossing_x_D, color=colors["SurgeLF"],
                   marker="o" if "review accepted" in surge.selection.values else "x", label=f"SurgeLF (n={len(surge)})")
        ax.set(xlim=(0, 360), xticks=np.arange(0, 361, 90), xlabel=f"Recording-relative phase (degrees), f = {args.frequency:g} Hz",
               ylabel="Crossing position x/D", title=f"{station}: crossing location vs phase\nPhase zero = recording start; physical motion phase unknown")
        ax.legend(fontsize=9)
        ax = axes[row, 2]
        for case, e in events.items():
            x = np.sort(e.crossing_x_D)
            if len(x):
                ax.step(x, np.arange(1, len(x)+1)/len(x), where="post", color=colors[case],
                        label=f"{case}: n={len(x)} ({e.selection.iloc[0]})")
                ax.scatter(x, np.arange(1, len(x)+1)/len(x), color=colors[case], s=12)
        ax.set(xlabel="Crossing position x/D", ylabel="Fraction of selected crossings ≤ x",
               ylim=(0, 1.04), title=f"{station}: crossing-location distributions\nConditional on observed window and selection")
        ax.legend(fontsize=8)
        for ax in axes[row]:
            ax.grid(alpha=.2)
    fig.suptitle("Static–SurgeLF vortex encounters · 10 s per recording · Q* ≥ 60 · y/D > 0.3\n"
                 "1D: accepted tracking; 1.625D: unreviewed candidates. Separate recordings; no cross-volume trajectory joining.", fontsize=14)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(args.output / f"vortex_encounter_comparison.{ext}", dpi=180)
    plt.close(fig)
    pd.concat(tables, ignore_index=True).to_csv(args.output / "crossings_with_phase.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(args.output / "summary.csv", index=False)
    (args.output / "examples.json").write_text(json.dumps(examples, indent=2))
    (args.output / "README.md").write_text(
        "# Vortex encounter comparison\n\n"
        "Each row is an independent measurement window; columns show example relative paths, recording-relative phase, and empirical crossing-location distributions.\n\n"
        "1D uses accepted crossing tables and corrected identities. 1.625D has no saved review flags; crossings are recomputed on continuous histories and remain unreviewed. No detections or annotations are modified.\n\n"
        "The example rule is longest shared history, with earliest crossing breaking ties; examples are illustrative, not ensemble-average paths. Relative B is initially behind A; gaps are never bridged. Blue/red dots distinguish before/after crossing, with colour intensity scaled independently for each example.\n\n"
        f"Phase is ({args.frequency:g} Hz × recording time) modulo one cycle. No synchronized physical motion phase has been established; offsets between recordings are unknown. Static has no forcing phase. No sinusoidal fit or phase-locking significance is claimed.\n\n"
        "The ECDF counts crossing events, which may be dependent or repeated for a pair. It describes the selected observations, not a population onset distribution or encounter rate. Separate windows have different spatial coverage and review completeness. Boundary-touching tracks remain included. Peak identity acceptance does not by itself identify consecutive blade-tip vortices.\n\n"
        "Selection: same vorticity sign, at least 16 shared frames, Δx reaches both sides of ±0.02D; Q* ≥60 and y/D >0.3. Crossings are interpolated between opposite-order samples, potentially separated by equal-x samples. D/U∞=0.3 s converts saved nondimensional time.\n\n"
        "Inspect summary.csv for medians and quartiles, crossings_with_phase.csv for provenance and review status, and the example CSVs for each plotted relative trajectory.\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
