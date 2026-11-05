"""Apply explicit reviewed identity links and audit crossings against saved user flags."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_peak_order_exchanges import exchanges, CASE_LABELS


def apply_links(rows, links, flags):
    result = rows.copy()
    result["original_track"] = result.track
    mapping, audit = {}, []
    flag_ids = {int(flag["id"]) for flag in flags}
    for link in links:
        ids = [int(i) for i in link["segments"]]
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError("Identity links require distinct segment IDs")
        if int(link["flag_id"]) not in flag_ids:
            raise ValueError("Identity link does not reference a saved flag")
        if set(ids) & set(mapping):
            raise ValueError("Segment appears in multiple identity links")
        pieces = []
        for identity in ids:
            g = rows[rows.track == identity].sort_values("frame")
            if g.empty:
                raise ValueError(f"Missing segment {identity}")
            pieces.append(g)
        if len(set(pd.concat(pieces).sign)) != 1:
            raise ValueError("Cannot join segments with different vorticity signs")
        pieces.sort(key=lambda g: g.frame.min())
        canonical = int(pieces[0].track.iloc[0])
        for previous, current in zip(pieces[:-1], pieces[1:]):
            if previous.frame.max() >= current.frame.min():
                raise ValueError("Cannot join simultaneous/overlapping segments")
            a, b = previous.iloc[-1], current.iloc[0]
            audit.append(dict(flag_id=link["flag_id"], reviewed_track=canonical,
                              previous_segment=int(a.track), next_segment=int(b.track),
                              last_frame=int(a.frame), next_frame=int(b.frame),
                              missing_frames=int(b.frame-a.frame-1), elapsed_s=float((b.time_star-a.time_star)*.3),
                              jump_distance_D=float(np.hypot(b.x-a.x, b.y-a.y)),
                              basis=link["basis"]))
        mapping.update({identity: canonical for identity in ids})
    result["track"] = result.original_track.map(lambda identity: mapping.get(int(identity), int(identity)))
    if result.duplicated(["track", "frame"]).any():
        raise ValueError("Corrected core has more than one detection in a frame")
    # Only identities change. No detection, position, field value or timestamp is invented.
    pd.testing.assert_frame_equal(result[rows.columns].assign(track=result.original_track), rows)
    return result, mapping, audit


def continuous_pieces(rows):
    for identity, g in rows.groupby("track"):
        g = g.sort_values("frame")
        for _, part in g.groupby(g.frame.diff().ne(1).cumsum()):
            yield int(identity), part


def recompute_crossings(rows):
    """Screen each continuous shared history; never infer a crossing through a gap."""
    pieces, identity_map, segments = [], {}, {}
    for index, (identity, g) in enumerate(continuous_pieces(rows), 1):
        identity_map[index] = identity
        segments[index] = sorted(int(i) for i in g.original_track.unique())
        pieces.append(g.assign(track=index))
    result = exchanges(pd.concat(pieces, ignore_index=True))
    result["source_segments_a"] = result.track_a.map(lambda i: json.dumps(segments[int(i)]))
    result["source_segments_b"] = result.track_b.map(lambda i: json.dumps(segments[int(i)]))
    result["track_a"] = result.track_a.map(identity_map)
    result["track_b"] = result.track_b.map(identity_map)
    return result


def attach_review(events, flags, mapping):
    statuses = {"Tracking looks correct": "accepted", "False peak": "excluded_by_reviewer",
                "Uncertain": "uncertain", "Possible ID swap": "needs_identity_correction"}
    output = events.copy()
    review, evidence, notes = [], [], []
    for _, event in events.iterrows():
        pair = {int(event.track_a), int(event.track_b)}
        matches = []
        for flag in flags:
            mapped = {mapping.get(int(i), int(i)) for i in json.loads(flag["track_ids"])}
            # Acceptance pertains to the selected encounter, not every future encounter of a core.
            if (mapped == pair and flag["category"] in statuses and
                    event.overlap_start_s-.05 <= flag["time_s"] <= event.overlap_end_s+.05):
                matches.append(flag)
        labels = {statuses[f["category"]] for f in matches}
        status = "unreviewed" if not labels else (next(iter(labels)) if len(labels) == 1 else "conflicting_review")
        review.append(status)
        evidence.append(json.dumps([f["id"] for f in matches]))
        notes.append(" | ".join(f["note"] for f in matches if f["note"]))
    output["review_status"], output["review_flag_ids"], output["review_notes"] = review, evidence, notes
    return output


def plot_review(data, events, manifest, output):
    duration = float(manifest["cases"][0]["source_provenance"]["duration"])
    cases = list(data)
    count = int(np.ceil(duration/2))
    fig, axes = plt.subplots(count, len(cases), figsize=(8*len(cases), 3.7*count), squeeze=False,
                             sharey=True, layout="constrained")
    styles = {"accepted": ("o", "#13823b"), "excluded_by_reviewer": ("x", "#c52b2b"),
              "uncertain": ("D", "#d48900"), "unreviewed": ("s", "#555555"),
              "conflicting_review": ("D", "#a000a0"), "needs_identity_correction": ("x", "#a000a0")}
    for col, case in enumerate(cases):
        e = events[case]
        e = e[e.selected]
        accepted_ids = set(e[e.review_status == "accepted"].track_a) | set(e[e.review_status == "accepted"].track_b)
        for row in range(count):
            start, stop = row*2, min(row*2+2, duration)
            ax = axes[row, col]
            for identity, g in continuous_pieces(data[case]):
                if g.time_star.max()*.3 < start or g.time_star.min()*.3 > stop:
                    continue
                colour = plt.cm.tab20(identity%20) if identity in accepted_ids else ".82"
                ax.plot(g.time_star*.3, g.x, color=colour, lw=1.3 if identity in accepted_ids else .6)
            here = e[(e.crossing_time_s >= start) & (e.crossing_time_s < stop)]
            for i, (_, event) in enumerate(here.iterrows()):
                marker, colour = styles[event.review_status]
                options = dict(color=colour) if marker == "x" else dict(facecolors="none", edgecolors=colour)
                ax.scatter(event.crossing_time_s, event.crossing_x_D, marker=marker, s=85, linewidths=1.8, zorder=5, **options)
                ax.annotate(f"{int(event.track_a)}/{int(event.track_b)}", (event.crossing_time_s, event.crossing_x_D),
                            xytext=(3, 9 if i%2 else -15), textcoords="offset points", fontsize=7,
                            color=colour, bbox=dict(facecolor="white", alpha=.8, edgecolor="none"), clip_on=True)
            accepted = int((here.review_status == "accepted").sum())
            ax.set(title=f"{CASE_LABELS.get(case, case)} · {start:g}–{stop:g} s · {accepted}/{len(here)} accepted",
                   xlabel="Time (s)", ylabel="x/D", xlim=(start, stop))
            ax.grid(alpha=.2)
    labels = {"accepted": "Tracking accepted", "excluded_by_reviewer": "Excluded by reviewer",
              "uncertain": "Uncertain", "unreviewed": "Unreviewed"}
    axes[0, 0].legend(handles=[Line2D([], [], marker=m, color=c, markerfacecolor="none", linestyle="none", label=labels[label])
                               for label, (m, c) in list(styles.items())[:4]], fontsize=7, loc="upper left")
    fig.suptitle(f"User-reviewed tracking · {manifest.get('station', '1D')} · Q* ≥ {manifest['threshold']:g} · y/D > {manifest['min_y_exclusive']:g}\n"
                 "User review supports track identity in these encounters; leapfrogging mechanism not yet assessed. Gaps remain open.")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"reviewed_position_time_windows.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--identity-links", type=Path, required=True, help="Explicit JSON links with supporting flag IDs; no automatic note parsing.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory to preserve earlier review exports")
    source = args.source.resolve()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    spec = json.loads(args.identity_links.read_text(encoding="utf-8"))
    connection = sqlite3.connect((source / "review/flags.sqlite3").as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    flags = [dict(row) for row in connection.execute("SELECT * FROM flags ORDER BY id")]
    connection.close()
    original, corrected, events, summaries, all_audit = {}, {}, {}, [], []
    for item in manifest["cases"]:
        case = item["case"]
        path = source / f"{case}_detections.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        case_flags = [f for f in flags if f["case_name"] == case]
        if any(json.loads(f["dataset"])["detection_sha256"] != digest for f in case_flags):
            raise ValueError(f"Flags for {case} include a different saved tracking dataset")
        original[case] = pd.read_csv(path)
        corrected[case], mapping, audit = apply_links(original[case], spec.get(case, []), case_flags)
        all_audit.extend(dict(case=case, **row) for row in audit)
        rerun = recompute_crossings(corrected[case])
        events[case] = attach_review(rerun, case_flags, mapping)
        old_events = pd.read_csv(source / "order_exchanges" / f"{case}_crossings.csv")
        old_selected = old_events[old_events.selected]
        selected = events[case][events[case].selected]
        # Check whether editing IDs changes any screened crossing time/location.
        unchanged = len(old_selected) == len(selected) and np.allclose(
            old_selected.sort_values("crossing_time_s")[["crossing_time_s", "crossing_x_D"]],
            selected.sort_values("crossing_time_s")[["crossing_time_s", "crossing_x_D"]])
        summaries.append(dict(case=case, original_candidates=len(old_selected), corrected_candidates=len(selected),
                              crossing_time_and_position_unchanged=bool(unchanged),
                              original_segments=int(original[case].track.nunique()), reviewed_identities=int(corrected[case].track.nunique()),
                              **{status: int((selected.review_status == status).sum()) for status in
                                 ("accepted", "excluded_by_reviewer", "uncertain", "unreviewed", "conflicting_review", "needs_identity_correction")}))
    args.output.mkdir(parents=True)
    (args.output / "identity_links.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    (args.output / "flags_snapshot.json").write_text(json.dumps(flags, indent=2), encoding="utf-8")
    pd.DataFrame(flags).to_csv(args.output / "flags_snapshot.csv", index=False)
    pd.DataFrame(all_audit).to_csv(args.output / "identity_link_audit.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.output / "comparison_summary.csv", index=False)
    for case in corrected:
        corrected[case].to_csv(args.output / f"{case}_detections.csv", index=False)
        events[case].to_csv(args.output / f"{case}_reviewed_crossings.csv", index=False)
        accepted = events[case][events[case].selected & (events[case].review_status == "accepted")]
        accepted.to_csv(args.output / f"{case}_accepted_crossings.csv", index=False)
        selected = events[case][events[case].selected]
        review_dir = args.output / "order_exchanges"
        review_dir.mkdir(exist_ok=True)
        events[case].to_csv(review_dir / f"{case}_crossings.csv", index=False)
        selected[selected.review_status != "accepted"].to_csv(args.output / f"{case}_followup.csv", index=False)
    manifest["review"] = dict(original_source=str(source), flags_snapshot="flags_snapshot.json",
                              identity_links="identity_links.json", gaps_interpolated=False, summary=summaries)
    # Cache paths remain pointers to the original read-only fields; avoid copying ~400 MB.
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_review(corrected, events, manifest, args.output)
    lines = ["# User-reviewed peak tracking", "", "Original detections and review database are unchanged.",
             "Only explicitly documented segment identities were linked. `original_track` preserves every original ID.",
             "All measured positions and timestamps are unchanged; gaps are neither filled nor connected in plots.",
             "Crossings were recomputed on uninterrupted shared histories using the original screen.", "",
             "| Case | Original candidates | After identity links | Tracking accepted | Excluded by reviewer | Uncertain | Unreviewed |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['case']} | {s['original_candidates']} | {s['corrected_candidates']} | {s['accepted']} | "
                     f"{s['excluded_by_reviewer']} | {s['uncertain']} | {s['unreviewed']} |")
    lines += ["", "The exclusion concerning SurgeLF 301 is the reviewer's relevance decision (low position), not a demonstrated absence of vorticity.",
              "The uncertainty concerning pair 318/323 is retained. Pair 310/323 is unreviewed and shares core 323.",
              "No additional y/D cutoff has been applied; notes about cores below 0.5D are retained without overriding acceptance.",
              "Tracking acceptance refers to the reviewed encounter, not every sample in the recording or confirmed physical leapfrogging.",
              "Counts are selected encounters and are not independent-vortex populations or validated leapfrogging rates.", "",
              "[Reviewed position–time plots](reviewed_position_time_windows.png)",
              "", "See `identity_link_audit.csv` for gap sizes, `*_reviewed_crossings.csv` for all review outcomes, and `*_followup.csv` for non-accepted candidates."]
    (args.output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
