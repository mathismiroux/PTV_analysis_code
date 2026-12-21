"""Inspect spatially filtered Q-peak tracks at a selected measurement station."""
from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from PIL import Image, GifImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.track_q_peaks import detect_peaks
from scripts.pilot_vortex_tracking import track, summarize
from scripts.plot_reynolds_shear_stresses import fingerprint


def filtered_detector(*args, min_y, **kwargs):
    # Detect on the full plane, then filter before temporal association:
    # cropping the Q field first would change maxima near the selection edge.
    peaks, labels = detect_peaks(*args, **kwargs)
    return [p for p in peaks if p["y"] > min_y], labels


def extract_cache(source, cache, duration):
    """Extract the same near-z=0 plane and normalization as the original pilot."""
    provenance = dict(source=fingerprint(source), start=0., duration=duration, stride=2)
    if cache.exists():
        with h5py.File(cache) as f:
            if json.loads(f.attrs["provenance"]) != provenance:
                raise ValueError("Cache settings/source changed; use another output directory")
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source) as src:
        times = src["t"][:]
        dt = float(np.median(np.diff(times)))
        if float(times[-1]) + dt < duration - dt*.1:
            raise ValueError(f"{source}: recording is shorter than {duration} seconds")
        selected = np.flatnonzero((times >= 0) & (times < duration))[::2]
        if len(selected) < 2:
            raise ValueError("Insufficient selected frames")
        iz = int(np.argmin(abs(src["z"][:])))
        temporary = cache.with_suffix(".partial.h5")
        with h5py.File(temporary, "w") as dst:
            dst.attrs["provenance"] = json.dumps(provenance)
            dst.attrs["z_D"] = float(src["z"][iz]/1200)
            for key in ("x", "y"):
                dst.create_dataset(key, data=src[key][:].astype(float)/1200)
            dst.create_dataset("t", data=times[selected].astype(float)*4/1.2)
            for key in ("u", "v", "w", "qcri", "vorz"):
                target = dst.create_dataset(key, shape=(len(selected), *src[key].shape[2:]),
                                            dtype="f8", compression="gzip")
                scale = .25 if key in "uvw" else (1.2**2/4**2 if key == "qcri" else 1.2/4)
                for offset in range(0, len(selected), 100):
                    indices = selected[offset:offset+100]
                    values = src[key][int(indices[0]):int(indices[-1])+1, iz][::2].astype(float)
                    for attr in ("_FillValue", "missing_value"):
                        for value in np.asarray(src[key].attrs.get(attr, [])).ravel():
                            values[values == value] = np.nan
                    target[offset:offset+len(indices)] = values*scale
                print(f"{source.stem}: cached {key} ({len(selected)} frames)", flush=True)
        temporary.replace(cache)


def render(fields, x, y, t, rows, output, case, threshold, min_y, fps, station="1D", q_label="Q*"):
    histories = {identity: g.sort_values("frame") for identity, g in rows.groupby("track")}
    palette = ["#00ffff", "#7fff00", "#ff70ff", "#ffff00", "#58a6ff", "#ff944d",
               "#ff5566", "#bbaaff", "#00ddaa", "#ffccaa", "#aaddff", "#eeaaff"]
    assigned, ends = {}, {}
    for identity, history in sorted(histories.items(), key=lambda item: item[1].frame.min()):
        occupied = {assigned[i] for i, end in ends.items() if end >= history.frame.min()}
        assigned[identity] = next((c for c in palette if c not in occupied),
                                  palette[int(identity) % len(palette)])
        ends[identity] = history.frame.max()
    color = lambda identity: assigned[identity]
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    im = ax.imshow(fields["qcri"][0], origin="lower",
                   extent=[x[0], x[-1], y[0], y[-1]], cmap="gray",
                   vmin=0, vmax=100, aspect="equal")
    ax.set(xlabel="x/D", ylabel="y/D", ylim=(min_y, y[-1]),
           xlim=(x[0], x[-1]))
    fig.colorbar(im, ax=ax, label=f"{q_label} (display capped at 100)")
    title = fig.suptitle("")
    dots = ax.scatter([], [], s=130, facecolors="none", linewidths=2.5, zorder=5)
    trails = LineCollection([], linewidths=2.8, zorder=4,
                            path_effects=[pe.Stroke(linewidth=4.5, foreground="black"), pe.Normal()])
    ax.add_collection(trails)
    texts = []

    def update(k):
        nonlocal texts
        valid = np.logical_and.reduce([np.isfinite(fields[a][k]) for a in ("u", "v", "w", "qcri", "vorz")])
        valid &= np.any(np.stack([fields[a][k] for a in "uvw"]) != 0, axis=0)
        im.set_data(np.where(valid, fields["qcri"][k], np.nan))
        active = rows[rows.frame == k]
        colors = [color(i) for i in active.track]
        dots.set_offsets(active[["x", "y"]].to_numpy())
        dots.set_edgecolors(colors)
        segments = []
        for identity in active.track:
            history = histories[identity]
            history = history[history.frame.between(k - 40, k)]
            segments.append(history[["x", "y"]].to_numpy())
        trails.set_segments(segments)
        trails.set_colors(colors)
        for text in texts:
            text.remove()
        texts = [ax.annotate(str(int(p.track)), (p.x, p.y), xytext=(7, 9),
                             textcoords="offset points", color=color(p.track),
                             fontsize=11, weight="bold", clip_on=True, zorder=6,
                             bbox=dict(facecolor="black", edgecolor=color(p.track),
                                       alpha=.85, boxstyle="round,pad=.15"))
                 for _, p in active.iterrows()]
        title.set_text(f"{case} · {station} · {q_label} ≥ {threshold:g} · y/D > {min_y:g} · t = {t[k]*.3:.3f} s\n"
                       f"{len(active)} active peaks · IDs and 200 ms trails · colours identify tracks (reused)\n"
                       "New IDs indicate new track segments; no gaps bridged")

    update(len(t) // 2)
    fig.savefig(output / f"{case}_filtered.png", dpi=150)
    fig.set_layout_engine("none")
    # Encode one frame at a time: a 10-second slow preview has 1,000 frames,
    # and PillowWriter would retain all uncompressed frames in memory.
    target = output / f"{case}_filtered.gif"
    temporary = target.with_suffix(".partial.gif")
    with temporary.open("wb") as stream:
        for k in range(0, len(t), 2):
            update(k)
            fig.canvas.draw()
            frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).quantize(colors=256)
            if k == 0:
                header, _ = GifImagePlugin.getheader(frame, info={"loop": 0})
                for block in header:
                    stream.write(block)
            for block in GifImagePlugin.getdata(frame, duration=round(1000/fps),
                                                disposal=2, include_color_table=True):
                stream.write(block)
            if k % 400 == 0:
                print(f"{case}: rendered frame {k}/{len(t)}", flush=True)
        stream.write(b";")
    temporary.replace(target)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=40)
    parser.add_argument("--q-sign", choices=("positive", "negative"), default="positive",
                        help="Use exported Q or detect peaks in its negative.")
    parser.add_argument("--min-y", type=float, default=.3)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--station", default="1D", choices=["1D", "1.625D", "2.25D", "3.5D", "4.75D"])
    parser.add_argument("--duration", type=float, help="Extract this many seconds from original exports into output/cache.")
    parser.add_argument("--source-folder", type=Path, default=Path("D:/binning64voxel75overlap_z0"))
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--cases", nargs="+", default=["Static", "SurgeLF"],
                        choices=["Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF"])
    parser.add_argument("--dry-run", action="store_true", help="Check all input paths without extracting or tracking.")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(f"outputs/figures/q_peak_{args.station}_Q{args.threshold:g}_y{args.min_y*100:03.0f}" +
                           (f"_{args.duration:g}s" if args.duration is not None else ""))
    pilot_folder = Path("outputs/figures") / ("vortex_tracking_pilot" if args.station == "3.5D" else f"vortex_tracking_{args.station}")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    if len(set(args.cases)) != len(args.cases):
        parser.error("--cases must not contain duplicates")
    inputs = {}
    for case in args.cases:
        if args.duration is not None:
            stem = f"{case}_{args.station}"
            pattern = f"{stem}__*allvar*.nc"
            sources = list(args.source_folder.glob(pattern))
            short_name = args.source_folder / f"{stem}.nc"
            if not sources and short_name.is_file():
                sources = [short_name]
            if len(sources) != 1:
                parser.error(f"Expected one {case} {args.station} export in {args.source_folder}, "
                             f"matching {pattern} or {short_name.name}; found {len(sources)}. "
                             "Use --source-folder to select the exports directory.")
            inputs[case] = sources[0]
            with h5py.File(inputs[case]) as src:
                missing = [key for key in ("t", "x", "y", "z", "u", "v", "w", "qcri", "vorz") if key not in src]
            if missing:
                parser.error(f"{inputs[case]} is missing required variables: {', '.join(missing)}.")
        else:
            inputs[case] = pilot_folder / f"{case}_plane.h5"
            if not inputs[case].exists():
                parser.error(f"Missing cache {inputs[case]}; use --duration and --source-folder to extract this case.")
    if args.dry_run:
        for case, path in inputs.items():
            print(f"{case}: {path}")
        return
    manifest_path = args.output / "manifest.json"
    if args.render_only and manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        args.q_sign = saved.get("q_sign", "positive")
    args.output.mkdir(parents=True, exist_ok=True)
    q_label = "-Q*" if args.q_sign == "negative" else "Q*"
    reports = []
    for case in args.cases:
        cache = pilot_folder / f"{case}_plane.h5"
        if args.duration is not None:
            cache = args.output / "cache" / f"{case}_plane.h5"
            extract_cache(inputs[case], cache, args.duration)
        with h5py.File(cache) as f:
            fields = {a: f[a][:] for a in ("u", "v", "w", "qcri", "vorz")}
            x, y, t = (f[a][:] for a in ("x", "y", "t"))
            provenance = json.loads(f.attrs["provenance"])
        if np.array_equal(fields["qcri"], fields["vorz"], equal_nan=True):
            raise ValueError("Q aliases vorticity")
        if args.q_sign == "negative":
            fields["qcri"] *= -1
        if args.render_only:
            import pandas as pd
            rows = pd.read_csv(args.output / f"{case}_detections.csv")
        else:
            rows, _ = track(fields, x, y, t, args.threshold, 6,
                            detector=partial(filtered_detector, min_y=args.min_y),
                            region_tracking=False)
        if rows.empty:
            raise ValueError(f"No peaks meet the selection for {case}")
        assert (rows.y > args.min_y).all() and (rows.peak_Q >= args.threshold).all()
        assert all((g.frame.diff().dropna() == 1).all() for _, g in rows.groupby("track"))
        rows.to_csv(args.output / f"{case}_detections.csv", index=False)
        summarize(rows, 16).to_csv(args.output / f"{case}_tracks.csv", index=False)
        print(f"{case}: {len(rows)} detections, {rows.track.nunique()} segments; rendering", flush=True)
        render(fields, x, y, t, rows, args.output, case, args.threshold, args.min_y, args.fps, args.station, q_label)
        reports.append(dict(case=case, cache=fingerprint(cache), source_provenance=provenance,
                            detections=len(rows), segments=int(rows.track.nunique()),
                            analysed_frames=len(t), first_time_s=float(t[0]*.3),
                            last_time_s=float(t[-1]*.3)))
        print(f"Completed {case}", flush=True)
    manifest_path.write_text(json.dumps(dict(
        station=args.station, threshold=args.threshold, q_sign=args.q_sign, min_y_exclusive=args.min_y,
        fps=args.fps, display_frame_stride=2, trail_frame_intervals=40,
        prominence=2, separation_D=.023, cases=reports,
        notes="Full-plane peak detection; y filtering before association. No cross-threshold persistence test."
    ), indent=2), encoding="utf-8")
    (args.output / "README.md").write_text(
        f"# Filtered {args.station} peak tracking\n\n{q_label} ≥ {args.threshold:g}, y/D > {args.min_y:g}. "
        f"Detection and association use {provenance['duration']:g}-second plane caches. All selected peaks shown; "
        "no minimum track-duration filter. Peaks leaving the selection end their segment. "
        "No cross-threshold persistence classification.\n\n"
        f"Every second analysed frame at {args.fps:g} fps; default playback is 10× slower than acquisition "
        "and 4× slower than the previous GIFs. Coloured rings and boxed IDs identify peaks; "
        "200 ms trails show active track histories. Colours repeat; IDs are unique within each case.\n\n"
        + "\n".join(f"- [{case} animation]({case}_filtered.gif)" for case in args.cases) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
