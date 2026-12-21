"""Browse accepted Surge LF crossings over full-depth swirling-strength surfaces."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk

import h5py
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.visualize_q_criterion import surface_mesh


ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "outputs/figures/q_peak_1D_Q60_y030_10s_reviewed_20261021"
VOLUME = Path("E:/binning64voxel50overlap/allvar_invalidnan/SurgeLF_1D.nc")


class EncounterBrowser:
    def __init__(self, root, volume, review):
        self.root = root
        self.volume = volume
        self.xyz = [volume[k][:].astype(float) / 1000 for k in "xyz"]
        self.axes = [a / 1.2 for a in self.xyz]
        self.times = volume["t"][:].astype(float)
        self.events = pd.read_csv(review / "SurgeLF_accepted_crossings.csv").sort_values("crossing_time_s")
        rows = pd.read_csv(review / "SurgeLF_detections.csv")
        self.tracks = {int(i): g.sort_values("time_star") for i, g in rows.groupby("track")}
        manifest = json.loads((review / "manifest.json").read_text(encoding="utf-8"))
        item = next(case for case in manifest["cases"] if case["case"] == "SurgeLF")
        cache = Path(item["cache"]["path"])
        self.review_z = None
        if cache.is_file():
            with h5py.File(cache) as plane:
                self.review_z = float(plane.attrs["z_D"])
        self.norm = Normalize(-10, 75)
        self.cmap = ScalarMappable(norm=self.norm, cmap="YlOrRd")
        self.pending = None
        root.title("Surge LF · 1D · Reviewed crossing browser")
        root.geometry("1160x790")
        controls = ttk.Frame(root, padding=8)
        controls.pack(fill="x")
        options = [f"{i + 1:02d} · {r.crossing_time_s:.3f} s · {r.track_a} / {r.track_b}"
                   for i, r in enumerate(self.events.itertuples())]
        self.case = ttk.Combobox(controls, values=options, state="readonly", width=33)
        self.case.pack(side="left")
        self.case.bind("<<ComboboxSelected>>", self.select)
        for label, direction in [("Previous", -1), ("Next", 1)]:
            ttk.Button(controls, text=label, command=lambda d=direction: self.step(d)).pack(side="left", padx=4)
        ttk.Label(controls, text="Squared swirling strength (s⁻²)").pack(side="left", padx=(12, 4))
        self.level = ttk.Combobox(controls, values=(40, 60, 80, 100, 125, 150), state="readonly", width=6)
        self.level.set("100")
        self.level.pack(side="left")
        self.level.bind("<<ComboboxSelected>>", self.queue_draw)
        ttk.Button(controls, text="Go to crossing", command=self.crossing_frame).pack(side="left", padx=8)
        self.status = tk.StringVar()
        ttk.Label(root, textvariable=self.status, padding=(8, 0)).pack(anchor="w")
        self.slider = ttk.Scale(root, command=self.queue_draw)
        self.slider.pack(fill="x", padx=10, pady=5)

        figure = Figure(figsize=(11, 6), layout="constrained")
        grid = figure.add_gridspec(1, 2, width_ratios=(2.25, 1))
        self.scene = figure.add_subplot(grid[0], projection="3d", computed_zorder=False)
        self.history = figure.add_subplot(grid[1])
        figure.colorbar(self.cmap, ax=self.scene, shrink=.55, label="Velocity deficit at z = 0 (%)")
        self.canvas = FigureCanvasTkAgg(figure, master=root)
        toolbar = NavigationToolbar2Tk(self.canvas, root, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.case.current(0)
        self.select()

    def step(self, direction):
        self.case.current((self.case.current() + direction) % len(self.events))
        self.select()

    def select(self, event=None):
        self.event = self.events.iloc[self.case.current()]
        t = self.event.crossing_time_s
        first = np.searchsorted(self.times, t - .10)
        last = np.searchsorted(self.times, t + .10, side="right") - 1
        self.slider.configure(from_=first, to=last)
        self.crossing_frame()

    def crossing_frame(self):
        self.slider.set(int(np.argmin(abs(self.times - self.event.crossing_time_s))))
        self.queue_draw()

    def queue_draw(self, event=None):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(70, self.draw)

    @lru_cache(maxsize=32)
    def field(self, frame):
        values = []
        for k in "uvw":
            ds = self.volume[k]
            value = ds[frame].astype(float)
            for attr in ("_FillValue", "missing_value"):
                for fill in np.asarray(ds.attrs.get(attr, [])).ravel():
                    value[value == fill] = np.nan
            values.append(value)
        velocity = np.array(values)
        valid = np.isfinite(velocity).all(axis=0) & np.any(velocity != 0, axis=0)
        x, y, z = self.xyz
        stencil = valid[1:-1, 1:-1, 1:-1].copy()
        stencil &= valid[:-2, 1:-1, 1:-1] & valid[2:, 1:-1, 1:-1]
        stencil &= valid[1:-1, :-2, 1:-1] & valid[1:-1, 2:, 1:-1]
        stencil &= valid[1:-1, 1:-1, :-2] & valid[1:-1, 1:-1, 2:]
        gradient = np.stack([np.stack(np.gradient(v, z, y, x)[::-1], axis=-1)
                             for v in velocity], axis=-2)[1:-1, 1:-1, 1:-1]
        swirl = np.full(valid.shape, np.nan)
        swirl[1:-1, 1:-1, 1:-1][stencil] = np.abs(np.linalg.eigvals(gradient[stencil]).imag).max(axis=1)**2
        hi = np.searchsorted(z, 0)
        lo = hi - 1
        w = -z[lo] / (z[hi] - z[lo])
        deficit = np.where(valid[lo] & valid[hi], 100 * (1 - ((1-w)*velocity[0, lo] + w*velocity[0, hi])/4), np.nan)
        return swirl, deficit

    def draw(self):
        self.pending = None
        frame = round(self.slider.get())
        t = self.times[frame]
        level = float(self.level.get())
        swirl, deficit = self.field(frame)
        vertices, faces = surface_mesh(self.axes, swirl, level)
        x, y, z = self.axes
        xx, yy = np.meshgrid(x, y)
        scene, history = self.scene, self.history
        azim, elev = scene.azim, scene.elev
        scene.clear()
        history.clear()
        colors = self.cmap.to_rgba(deficit)
        colors[..., 3] = np.isfinite(deficit) * .6
        scene.plot_surface(xx, np.zeros_like(xx), yy, facecolors=colors, shade=False,
                           rstride=1, cstride=1, linewidth=0, zorder=1)
        if len(faces):
            tri = vertices[faces][:, :, [0, 2, 1]]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-14)
            shade = .55 + .45 * np.abs(normals @ np.array([.25, -.65, .72]))
            scene.add_collection3d(Poly3DCollection(tri, facecolors=shade[:, None] * [.18, .54, .79],
                                                   edgecolors="none", alpha=.9, zorder=2))
        limits = [(a[0], a[-1]) for a in (x, z, y)]
        scene.set(xlim=limits[0], ylim=limits[1], zlim=limits[2],
                  xlabel="x/D", ylabel="z/D", zlabel="y/D", title=f"3D isosurface at {level:g} s⁻²")
        scene.set_box_aspect([b-a for a, b in limits])
        scene.view_init(elev=elev, azim=azim)
        for identity, color in zip([int(self.event.track_a), int(self.event.track_b)], ["#16877a", "#c13979"]):
            track = self.tracks[identity]
            time = track.time_star.to_numpy() * .3
            near = abs(time - self.event.crossing_time_s) <= .125
            history.plot(time[near], track.x[near], color=color, label=f"Track {identity}")
            nearest = int(np.argmin(abs(time - t)))
            if self.review_z is not None and abs(time[nearest] - t) <= .00251:
                row = track.iloc[nearest]
                scene.scatter(row.x, self.review_z, row.y, color=color, edgecolor="white",
                              s=42, depthshade=False, zorder=3)
        history.axvline(self.event.crossing_time_s, color=".3", ls="--", label="Reviewed crossing")
        history.axvline(t, color=".55", ls=":", label="Displayed frame")
        history.set(xlabel="Recording time (s)", ylabel="Core position x/D", title="Reviewed 2D tracks")
        history.grid(alpha=.25)
        history.legend(loc="best", fontsize=8)
        suffix = "" if len(faces) else " · no surface at this threshold"
        self.status.set(f"Frame {frame} · {t:.4f} s · {(t-self.event.crossing_time_s)*1000:+.1f} ms from crossing"
                        f" · colored dots mark reviewed plane detections{suffix}")
        self.canvas.draw_idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", type=Path, default=VOLUME)
    parser.add_argument("--review", type=Path, default=REVIEW)
    args = parser.parse_args()
    if not args.volume.is_file():
        parser.error(f"Cannot find {args.volume}. Mount the data drive or pass --volume.")
    with h5py.File(args.volume) as volume:
        root = tk.Tk()
        EncounterBrowser(root, volume, args.review)
        root.mainloop()


if __name__ == "__main__":
    main()
