"""Plot saved filtered peak trajectories and screen projected order exchanges."""
from pathlib import Path
from itertools import combinations
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


SOURCE = Path("outputs/figures/q_peak_1D_Q60_y030")
OUTPUT = SOURCE / "order_exchanges"
CASE_LABELS = {"Static": "Static", "SurgeLF": "Low-frequency surge", "SurgeHF": "High-frequency surge",
               "PitchLF": "Low-frequency pitch", "PitchHF": "High-frequency pitch"}


def exchanges(rows):
    groups = dict(tuple(rows.groupby("track")))
    extents = {identity: (g.frame.min(), g.frame.max()) for identity, g in groups.items()}
    events = []
    for a, b in combinations(groups, 2):
        ga, gb = groups[a], groups[b]
        if max(extents[a][0], extents[b][0]) > min(extents[a][1], extents[b][1]):
            continue
        g = ga.merge(gb, on="frame", suffixes=("_a", "_b")).sort_values("frame").reset_index(drop=True)
        dx = (g.x_a - g.x_b).to_numpy()
        nonzero = np.flatnonzero(dx != 0)
        changes = [(i, j) for i, j in zip(nonzero[:-1], nonzero[1:]) if dx[i]*dx[j] < 0]
        if not changes:
            continue
        resolved = dx[np.abs(dx) > .02]
        resolved_changes = int(np.count_nonzero(np.diff(np.sign(resolved))))
        same_sign = bool(g.sign_a.iloc[0] == g.sign_b.iloc[0])
        selected = same_sign and len(g) >= 16 and resolved_changes > 0
        for i, j in changes:
            fraction = -dx[i] / (dx[j] - dx[i])
            interpolate = lambda col: float(g[col].iloc[i] + fraction * (g[col].iloc[j] - g[col].iloc[i]))
            events.append(dict(track_a=int(a), track_b=int(b), overlap_frames=len(g),
                               same_sign=same_sign, selected=selected,
                               resolved_order_changes=resolved_changes,
                               crossing_time_s=interpolate("time_star_a")*.3,
                               crossing_x_D=interpolate("x_a"),
                               crossing_y_a_D=interpolate("y_a"),
                               crossing_y_b_D=interpolate("y_b"),
                               crossing_abs_dy_D=abs(interpolate("y_a")-interpolate("y_b")),
                               time_bracket_start_s=float(g.time_star_a.iloc[i]*.3),
                               time_bracket_end_s=float(g.time_star_a.iloc[j]*.3),
                               overlap_start_s=float(g.time_star_a.iloc[0]*.3),
                               overlap_end_s=float(g.time_star_a.iloc[-1]*.3),
                               min_dx_D=float(dx.min()), max_dx_D=float(dx.max()),
                               boundary_any=bool(g.boundary_a.any() or g.boundary_b.any())))
    columns = ["track_a", "track_b", "overlap_frames", "same_sign", "selected", "resolved_order_changes",
               "crossing_time_s", "crossing_x_D", "crossing_y_a_D", "crossing_y_b_D", "crossing_abs_dy_D",
               "time_bracket_start_s", "time_bracket_end_s", "overlap_start_s", "overlap_end_s",
               "min_dx_D", "max_dx_D", "boundary_any"]
    result = pd.DataFrame(events, columns=columns)
    result["selected"] = result.selected.astype(bool)
    return result


def save(fig, name):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def main():
    global SOURCE, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--cases", nargs=2, metavar=("LEFT", "RIGHT"), help="Two cases from the source manifest, in panel order.")
    parser.add_argument("--output", type=Path, help="Comparison output directory.")
    args = parser.parse_args()
    SOURCE = args.source
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    available = {item["case"]: item for item in manifest["cases"]}
    cases = args.cases or list(available)
    if len(cases) != 2 or len(set(cases)) != 2:
        parser.error("Select two distinct cases with --cases LEFT RIGHT")
    missing = set(cases) - set(available)
    if missing:
        parser.error(f"Cases missing from source manifest: {sorted(missing)}; available: {list(available)}")
    durations = [float(available[case]["source_provenance"]["duration"]) for case in cases]
    if not np.isclose(*durations):
        parser.error("Cases must use the same duration for this comparison")
    duration = durations[0]
    OUTPUT = args.output or SOURCE / ("order_exchanges" if args.cases is None else "order_exchanges_" + "_".join(cases))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    titles = [CASE_LABELS.get(case, case) for case in cases]
    station = manifest.get("station", "1D")
    threshold, min_y = manifest["threshold"], manifest["min_y_exclusive"]
    q_label = "-Q*" if manifest.get("q_sign") == "negative" else "Q*"
    data, events = {}, {}
    for case in cases:
        data[case] = pd.read_csv(SOURCE / f"{case}_detections.csv")
        events[case] = exchanges(data[case])
        events[case].to_csv(OUTPUT / f"{case}_crossings.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharex=True, sharey=True, layout="constrained")
    for ax, case, title in zip(axes, data, titles):
        d, e = data[case], events[case]
        selected = e[e.selected]
        for identity, g in d.groupby("track"):
            g = g.sort_values("frame")
            long = len(g) >= 16
            ax.plot(g.time_star*.3, g.x, color=plt.cm.tab20(int(identity)%20) if long else ".8",
                    lw=1.5 if long else .7, alpha=.9 if long else .65)
        ax.scatter(selected.crossing_time_s, selected.crossing_x_D,
                   s=110, facecolors="none", edgecolors="black", linewidths=1.7, zorder=5)
        for index, (_, event) in enumerate(selected.iterrows()):
            ax.annotate(f"{int(event.track_a)}/{int(event.track_b)}",
                        (event.crossing_time_s, event.crossing_x_D),
                        xytext=(4, 12 if index%2 else -18), textcoords="offset points",
                        fontsize=8, bbox=dict(facecolor="white", alpha=.85, edgecolor="none"))
        ax.set(title=f"{title} — {len(selected)} screened crossings",
               xlabel="Time within recording (s)", xlim=(0, duration))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Streamwise peak position x/D")
    axes[0].legend(handles=[
        Line2D([], [], color="tab:blue", label="Tracks ≥16 frames (colours reused)"),
        Line2D([], [], color=".8", label="Shorter tracks"),
        Line2D([], [], marker="o", markerfacecolor="none", color="black",
               linestyle="none", label="Screened order exchange; label = track IDs")],
        fontsize=8, loc="upper left")
    fig.suptitle(f"{station} · {q_label} ≥ {threshold:g} · y/D > {min_y:g} — projected streamwise order exchanges\n"
                 "Screen: same vorticity sign, ≥16 shared frames, Δx reaches both <−0.02D and >+0.02D",
                 fontsize=13)
    save(fig, "position_time_comparison")

    if duration > 2:
        count = int(np.ceil(duration/2))
        fig, axes = plt.subplots(count, 2, figsize=(16, 4*count), sharey=True, layout="constrained")
        for row in range(count):
            start, stop = row*2, min((row+1)*2, duration)
            for col, (case, title) in enumerate(zip(data, titles)):
                ax = axes[row, col]
                d, e = data[case], events[case]
                for identity, g in d.groupby("track"):
                    g = g.sort_values("frame")
                    if g.time_star.max()*.3 < start or g.time_star.min()*.3 > stop:
                        continue
                    long = len(g) >= 16
                    ax.plot(g.time_star*.3, g.x, color=plt.cm.tab20(int(identity)%20) if long else ".8",
                            lw=1.5 if long else .7, alpha=.9 if long else .65)
                selected = e[e.selected & (e.crossing_time_s >= start) & (e.crossing_time_s < stop)]
                ax.scatter(selected.crossing_time_s, selected.crossing_x_D,
                           s=85, facecolors="none", edgecolors="black", linewidths=1.5)
                for index, (_, event) in enumerate(selected.iterrows()):
                    ax.annotate(f"{int(event.track_a)}/{int(event.track_b)}",
                                (event.crossing_time_s, event.crossing_x_D),
                                xytext=(3, 9 if index%2 else -15), textcoords="offset points",
                                fontsize=7, bbox=dict(facecolor="white", alpha=.8, edgecolor="none"),
                                clip_on=True)
                ax.set(xlim=(start, stop), xlabel="Time (s)", ylabel="x/D",
                       title=f"{title} · {start:g}–{stop:g} s · {len(selected)} screened crossings")
                ax.grid(alpha=.2)
        fig.suptitle(f"{station} · {q_label} ≥ {threshold:g} · y/D > {min_y:g}\n"
                     "Two-second windows; circles = screened projected order exchanges; labels = track IDs")
        save(fig, "position_time_windows")

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), layout="constrained")
    examples = {}
    for col, (case, title) in enumerate(zip(data, titles)):
        candidates = events[case][events[case].selected].sort_values("overlap_frames", ascending=False)
        if candidates.empty:
            examples[case] = None
            for ax in axes[:, col]:
                ax.set_axis_off()
            axes[0, col].text(.5, .5, f"{title}\nNo crossings pass the screen", ha="center", transform=axes[0, col].transAxes)
            continue
        event = candidates.iloc[0]
        examples[case] = event.to_dict()
        for identity, color in zip((int(event.track_a), int(event.track_b)), ("#0072B2", "#D55E00")):
            g = data[case][data[case].track == identity].sort_values("frame")
            g = g[(g.time_star*.3 >= event.overlap_start_s-.04) &
                  (g.time_star*.3 <= event.overlap_end_s+.04)]
            for row, position in enumerate(("x", "y")):
                axes[row, col].plot(g.time_star*.3, g[position], ".-", ms=3, lw=1.8,
                                    color=color, label=f"Track {identity}")
                axes[row, col].axvline(event.crossing_time_s, color=".5", ls="--", lw=1)
                axes[row, col].set(xlabel="Time (s)", ylabel=f"{position}/D")
                axes[row, col].grid(alpha=.2)
            axes[2, col].plot(g.x, g.y, ".-", ms=3, color=color, label=f"Track {identity}")
            axes[2, col].scatter(g.x.iloc[0], g.y.iloc[0], marker="s", color=color, s=45)
            axes[2, col].scatter(g.x.iloc[-1], g.y.iloc[-1], marker=">", color=color, s=65)
        axes[0, col].set_title(f"{title}: IDs {int(event.track_a)} / {int(event.track_b)}\n"
                               f"x-order exchange at ≈{event.crossing_time_s:.3f} s")
        axes[0, col].legend()
        axes[1, col].set_title(f"Vertical separation at crossing: {event.crossing_abs_dy_D:.3f}D")
        axes[2, col].set(xlabel="x/D", ylabel="y/D", title="Planar paths: square = start, triangle = end")
        axes[2, col].grid(alpha=.2)
    fig.suptitle("Example pair with longest shared history in each case\n"
                 "A projected order exchange is a candidate interaction, not confirmation of leapfrogging",
                 fontsize=13)
    save(fig, "example_pair_details")
    (OUTPUT / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    lines = [f"# Projected order exchanges at {station}",
             "", f"Source: {q_label} ≥{threshold:g}, y/D >{min_y:g}, first {duration:g} seconds; separate {cases[0]} and {cases[1]} recordings.",
             "All saved segments appear in the overview; segments under 16 frames are grey. No smoothing or gap bridging.",
             "Circles flag same-sign pairs with ≥16 shared frames and streamwise separation reaching both sides of ±0.02D.",
             "This is an exploratory screen, not a validated physical-resolution or leapfrogging criterion.",
             "Crossing times/positions are linearly interpolated between samples of opposite order (possibly through equal-x samples).",
             "Boundary contact is reported but not excluded. No cross-Q persistence test was performed for this selection.",
             "", "| Case | All pairs exchanging x-order | Screened pairs |", "|---|---:|---:|"]
    for case, e in events.items():
        lines.append(f"| {case} | {len(e[['track_a','track_b']].drop_duplicates())} | "
                     f"{len(e[e.selected][['track_a','track_b']].drop_duplicates())} |")
    lines += ["", "Counts describe this selected set, not independent physical events or comparative leapfrogging rates.",
              "Q-peak identity can change as maxima evolve. Planar projected crossings cannot establish three-dimensional vortex leapfrogging.",
              "", "[Position–time comparison](position_time_comparison.png)",
              "", "[Example x(t), y(t), and planar paths](example_pair_details.png)"]
    if duration > 2:
        lines += ["", "[Readable two-second windows across the full recording](position_time_windows.png)"]
    (OUTPUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print({case: int(e.selected.sum()) for case, e in events.items()})
    print(json.dumps(examples, indent=2))


if __name__ == "__main__":
    main()
