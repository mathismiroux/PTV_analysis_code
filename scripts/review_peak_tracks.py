"""Interactive desktop review of saved Q-peak tracks and suspected identity errors."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ptv_flow.track_review import ReviewData, ReviewStore


class TrackReviewer:
    def __init__(self, root, source, case=None, start=0., review_folder=None):
        self.root = root
        self.data = ReviewData(source)
        self.data.open_case(case or next(iter(self.data.cases)))
        self.store = ReviewStore(review_folder or Path(source) / "review")
        self.selected = set()
        self.point = None
        self.index = 0
        self.playing = False
        self.timer = None
        self.updating = False
        self.texts = []
        self.press = None
        root.title("Vortex track review")
        root.geometry("1600x950+20+20")
        root.minsize(1100, 650)
        top = ttk.Frame(root, padding=5)
        top.pack(fill="x")
        ttk.Label(top, text="Case:").pack(side="left")
        self.case_var = tk.StringVar(value=self.data.case)
        case_box = ttk.Combobox(top, textvariable=self.case_var, values=list(self.data.cases), state="readonly", width=12)
        case_box.pack(side="left", padx=5)
        case_box.bind("<<ComboboxSelected>>", self.change_case)
        for label, command in (("◀ Frame", lambda: self.step(-1)), ("Frame ▶", lambda: self.step(1)),
                               ("Play / pause", self.toggle_play), ("Full plane", self.reset_view),
                               ("Previous crossing", lambda: self.crossing(-1)), ("Next crossing", lambda: self.crossing(1))):
            ttk.Button(top, text=label, command=command).pack(side="left", padx=3)
        ttk.Label(top, text="Go to t (s):").pack(side="left", padx=5)
        self.time_var = tk.StringVar(value=str(start))
        time_box = ttk.Entry(top, textvariable=self.time_var, width=8)
        time_box.pack(side="left")
        time_box.bind("<Return>", self.goto_time)
        ttk.Button(top, text="Go", command=self.goto_time).pack(side="left", padx=3)
        self.info = tk.StringVar()
        ttk.Label(root, textvariable=self.info, padding=5).pack(fill="x")
        body = ttk.Panedwindow(root, orient="horizontal")
        view = ttk.Frame(body)
        side_outer = ttk.Frame(body)
        side_scroll = ttk.Scrollbar(side_outer, orient="vertical")
        side_scroll.pack(side="right", fill="y")
        side_canvas = tk.Canvas(side_outer, width=330, highlightthickness=0, yscrollcommand=side_scroll.set)
        side_canvas.pack(side="left", fill="both", expand=True)
        side_scroll.configure(command=side_canvas.yview)
        side = ttk.Frame(side_canvas, padding=8)
        side_window = side_canvas.create_window((0, 0), window=side, anchor="nw")
        side.bind("<Configure>", lambda event: side_canvas.configure(scrollregion=side_canvas.bbox("all")))
        side_canvas.bind("<Configure>", lambda event: side_canvas.itemconfigure(side_window, width=event.width))
        body.add(view, weight=4)
        body.add(side_outer, weight=1)
        self.figure = Figure(figsize=(10, 6), layout="constrained")
        self.axes = self.figure.subplots(1, 2, sharex=True, sharey=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=view)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, view, pack_toolbar=False)
        self.toolbar.pack(fill="x")
        self.canvas.get_tk_widget().pack_forget()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.images, self.dots, self.trails, self.locations = [], [], [], []
        for ax, label, cmap, low, high in zip(self.axes, ("Q*", "Signed vorticity ωz*"),
                                              ("gray", "RdBu_r"), (0, -20), (100, 20)):
            image = ax.imshow(np.zeros((2, 2)), origin="lower", cmap=cmap, vmin=low, vmax=high,
                              interpolation="nearest", aspect="equal")
            self.figure.colorbar(image, ax=ax, orientation="horizontal", pad=.1, label=label)
            ax.set(title=label, xlabel="x/D", ylabel="y/D")
            self.images.append(image)
            self.dots.append(ax.scatter([], [], s=65, facecolors="none", linewidths=1.6, zorder=5))
            lines = LineCollection([], linewidths=1.7, zorder=4,
                                   path_effects=[pe.Stroke(linewidth=2.8, foreground="black"), pe.Normal()])
            ax.add_collection(lines)
            self.trails.append(lines)
            self.locations.append(ax.plot([], [], marker="+", color="yellow", ms=15, mew=2.5, zorder=8)[0])
        self.palette = ["#00ffff", "#7fff00", "#ff70ff", "#ffff00", "#58a6ff", "#ff944d", "#00ddaa", "#bbaaff"]
        ttk.Label(side, text="Review an encounter", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(side, text="Click a peak to select / deselect its ID.\nSelect two IDs to flag a possible swap.\nClick empty space to mark a missing peak.", justify="left").pack(anchor="w", pady=6)
        self.selection_var = tk.StringVar()
        ttk.Label(side, textvariable=self.selection_var, wraplength=280).pack(anchor="w")
        ttk.Button(side, text="Clear selection", command=self.clear_selection).pack(anchor="w", pady=4)
        self.category = tk.StringVar(value="Possible ID swap")
        ttk.Combobox(side, textvariable=self.category, state="readonly", width=27,
                     values=["Possible ID swap", "Broken track", "Missed peak", "False peak", "Uncertain", "Tracking looks correct"]).pack(fill="x", pady=5)
        ttk.Label(side, text="Note:").pack(anchor="w")
        self.note = tk.Text(side, height=4, width=30, wrap="word")
        self.note.pack(fill="x")
        ttk.Button(side, text="Save flag at current frame (F)", command=self.add_flag).pack(fill="x", pady=6)
        self.status = tk.StringVar(value="Flags are saved separately; tracks are unchanged.")
        ttk.Label(side, textvariable=self.status, wraplength=280).pack(anchor="w", pady=5)
        ttk.Label(side, text="Saved flags for these tracks (double-click to revisit):", wraplength=280).pack(anchor="w")
        self.flags = ttk.Treeview(side, columns=("time", "ids", "type"), show="headings", height=8, selectmode="browse")
        for key, label, width in (("time", "t (s)", 60), ("ids", "IDs", 65), ("type", "Flag", 155)):
            self.flags.heading(key, text=label)
            self.flags.column(key, width=width, stretch=key=="type")
        self.flags.pack(fill="both", expand=True, pady=4)
        self.flags.bind("<Double-1>", self.goto_flag)
        ttk.Button(side, text="Remove selected flag", command=self.remove_flag).pack(fill="x")
        ttk.Label(side, text="Display limits:").pack(anchor="w", pady=(10, 0))
        limits = ttk.Frame(side)
        limits.pack(fill="x")
        self.qmax = tk.StringVar(value="100")
        self.omax = tk.StringVar(value="20")
        for label, var in (("Q max", self.qmax), ("|ω*| max", self.omax)):
            ttk.Label(limits, text=label).pack(side="left")
            ttk.Entry(limits, textvariable=var, width=5).pack(side="left", padx=3)
        ttk.Button(side, text="Apply display limits", command=self.set_limits).pack(fill="x", pady=4)
        self.show_labels = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Show IDs", variable=self.show_labels, command=lambda: self.set_frame(self.index)).pack(anchor="w")
        self.only_selected = tk.BooleanVar(value=False)
        ttk.Checkbutton(side, text="Show only selected tracks", variable=self.only_selected, command=lambda: self.set_frame(self.index)).pack(anchor="w")
        navigation = ttk.Frame(root, padding=5)
        navigation.pack(fill="x")
        self.slider = ttk.Scale(navigation, from_=0, to=len(self.data.times)-1, command=self.slider_changed)
        self.slider.pack(fill="x")
        self.slider.bind("<KeyPress>", self.key)
        self.flags.bind("<KeyPress>", self.key)
        ttk.Label(root, text="← / →: one frame   ↑ / ↓: ±10 frames   Space: play/pause   F: save flag   Esc: clear selection   Mouse wheel: zoom   Toolbar: pan / rectangle zoom", padding=5).pack(fill="x")
        body.pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.mouse_press)
        self.canvas.mpl_connect("button_release_event", self.mouse_release)
        self.canvas.mpl_connect("scroll_event", self.zoom)
        root.bind("<KeyPress>", self.key)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.reset_view()
        self.refresh_flags()
        self.set_frame(int(np.argmin(abs(self.data.times-start))))
        self.canvas.get_tk_widget().focus_set()

    def set_frame(self, index):
        self.index, q, omega, active = self.data.frame(index)
        colors = [self.palette[(int(i)-1)%len(self.palette)] for i in active.track]
        if self.only_selected.get():
            active = active[active.track.isin(self.selected)]
            colors = [self.palette[(int(i)-1)%len(self.palette)] for i in active.track]
        dx, dy = np.median(np.diff(self.data.x)), np.median(np.diff(self.data.y))
        extent = [self.data.x[0]-dx/2, self.data.x[-1]+dx/2, self.data.y[0]-dy/2, self.data.y[-1]+dy/2]
        for image, values in zip(self.images, (q, omega)):
            image.set_data(values)
            image.set_extent(extent)
        for text in self.texts:
            text.remove()
        self.texts = []
        segments, trail_colors, trail_widths = [], [], []
        for identity in active.track:
            history = self.data.by_track[int(identity)]
            history = history[(history.frame <= self.index) & (history.time_star*.3 >= self.data.times[self.index]-.2-1e-9)]
            for _, part in history.groupby(history.frame.diff().ne(1).cumsum()):
                segments.append(part[["x", "y"]].to_numpy())
                trail_colors.append(self.palette[(int(identity)-1)%len(self.palette)])
                trail_widths.append(3 if int(identity) in self.selected else 1.5)
        for ax, dots, trails, location in zip(self.axes, self.dots, self.trails, self.locations):
            dots.set_offsets(active[["x", "y"]].to_numpy())
            dots.set_edgecolors(colors)
            dots.set_sizes([150 if int(i) in self.selected else 65 for i in active.track])
            dots.set_linewidths([3 if int(i) in self.selected else 1.6 for i in active.track])
            trails.set_segments(segments)
            trails.set_colors(trail_colors)
            trails.set_linewidths(trail_widths)
            location.set_data([self.point[0]] if self.point else [], [self.point[1]] if self.point else [])
            if self.show_labels.get():
                for (_, row), color in zip(active.iterrows(), colors):
                    self.texts.append(ax.annotate(str(int(row.track)), (row.x, row.y), xytext=(5, 7),
                        textcoords="offset points", color=color, fontsize=9, weight="bold", clip_on=True, zorder=7,
                        bbox=dict(facecolor="black", edgecolor="white" if int(row.track) in self.selected else "none", alpha=.8, pad=1)))
        self.updating = True
        self.slider.set(self.index)
        self.updating = False
        self.time_var.set(f"{self.data.times[self.index]:.4f}")
        dt = float(np.median(np.diff(self.data.times)))
        self.info.set(f"{self.data.case} · {self.data.manifest.get('station', '1D')}  |  frame {self.index} / {len(self.data.times)-1}  |  t = {self.data.times[self.index]:.4f} s  |  Δt = {dt*1000:.2f} ms  |  actual z/D = {self.data.z:.5f}  |  Q* ≥ {self.data.manifest['threshold']:g}, y/D > {self.data.manifest['min_y_exclusive']:g}  |  200 ms trails")
        present = set(self.data.by_frame.get(self.index, self.data.empty).track.astype(int))
        absent = sorted(self.selected-present)
        self.selection_var.set("Selected IDs: " + (", ".join(map(str, sorted(self.selected))) or "none") +
                               (f"\nAbsent in this frame: {absent}" if absent else "") +
                               (f"\nMarked point: ({self.point[0]:.3f}, {self.point[1]:.3f})D" if self.point else ""))
        self.canvas.draw_idle()

    def slider_changed(self, value):
        if not self.updating:
            self.stop()
            self.set_frame(round(float(value)))

    def step(self, amount):
        self.stop()
        self.set_frame(self.index+amount)

    def reset_view(self):
        self.axes[0].set_xlim(self.data.x[0], self.data.x[-1])
        self.axes[0].set_ylim(self.data.y[0], self.data.y[-1])
        self.canvas.draw_idle()

    def zoom(self, event):
        if event.inaxes not in self.axes or event.xdata is None:
            return
        factor = .8 if event.button == "up" else 1.25
        ax = event.inaxes
        ax.set_xlim([event.xdata+(v-event.xdata)*factor for v in ax.get_xlim()])
        ax.set_ylim([event.ydata+(v-event.ydata)*factor for v in ax.get_ylim()])
        self.canvas.draw_idle()

    def mouse_press(self, event):
        self.press = (event.x, event.y)
        if event.inaxes in self.axes:
            self.canvas.get_tk_widget().focus_set()

    def mouse_release(self, event):
        if event.inaxes not in self.axes or event.button != 1 or self.toolbar.mode or self.press is None:
            return
        if np.hypot(event.x-self.press[0], event.y-self.press[1]) > 5:
            return
        self.stop()
        active = self.data.by_frame.get(self.index, self.data.empty)
        if self.only_selected.get():
            active = active[active.track.isin(self.selected)]
        if not active.empty:
            screen = event.inaxes.transData.transform(active[["x", "y"]].to_numpy())
            distances = np.hypot(screen[:, 0]-event.x, screen[:, 1]-event.y)
            nearest = int(np.argmin(distances))
            if distances[nearest] < 15:
                identity = int(active.iloc[nearest].track)
                self.selected.symmetric_difference_update({identity})
                self.point = None
                self.set_frame(self.index)
                return
        self.point = (float(event.xdata), float(event.ydata))
        self.set_frame(self.index)

    def clear_selection(self):
        self.selected.clear()
        self.point = None
        self.set_frame(self.index)

    def goto_time(self, event=None):
        try:
            value = float(self.time_var.get())
            if not np.isfinite(value):
                raise ValueError()
        except ValueError:
            self.status.set("Enter a numeric time in seconds.")
            return
        self.stop()
        self.set_frame(int(np.argmin(abs(self.data.times-value))))
        self.canvas.get_tk_widget().focus_set()

    def change_case(self, event=None):
        self.stop()
        time = self.data.times[self.index]
        try:
            self.data.open_case(self.case_var.get())
        except Exception as error:
            self.case_var.set(self.data.case)
            messagebox.showerror("Cannot open case", str(error))
            return
        self.selected.clear()
        self.point = None
        self.slider.configure(to=len(self.data.times)-1)
        self.refresh_flags()
        self.set_frame(int(np.argmin(abs(self.data.times-time))))
        self.canvas.get_tk_widget().focus_set()

    def crossing(self, direction):
        self.stop()
        time = self.data.times[self.index]
        dt = float(np.median(np.diff(self.data.times)))
        events = [e for e in self.data.events if direction*(e['crossing_time_s']-time) > dt*.6]
        if not events:
            self.status.set("No further screened crossings in this direction.")
            return
        event = events[0] if direction > 0 else events[-1]
        self.selected = {int(event['track_a']), int(event['track_b'])}
        self.point = None
        self.set_frame(int(np.argmin(abs(self.data.times-event['crossing_time_s']))))
        self.status.set("Candidate crossing selected; inspect before and after this frame.")

    def add_flag(self):
        self.stop()
        try:
            identity = self.store.add(self.data, self.index, self.selected, self.point,
                                      self.category.get(), self.note.get("1.0", "end").strip())
        except Exception as error:
            messagebox.showerror("Flag save/export", str(error) + "\nIf CSV export failed, the flag may already be saved in SQLite.")
            self.refresh_flags()
            return
        self.refresh_flags()
        self.status.set(f"Saved flag {identity} at {self.data.times[self.index]:.4f} s. Automatically saved to review/flags.csv and flags.sqlite3.")

    def refresh_flags(self):
        for item in self.flags.get_children():
            self.flags.delete(item)
        self.flag_rows = {str(row['id']): row for row in self.store.list(self.data.identity)}
        for identity, row in self.flag_rows.items():
            self.flags.insert("", "end", iid=identity, values=(f"{row['time_s']:.4f}", row['track_ids'], row['category']))

    def goto_flag(self, event=None):
        selection = self.flags.selection()
        if not selection:
            return
        row = self.flag_rows[selection[0]]
        self.stop()
        self.selected = set(json.loads(row['track_ids']))
        self.point = (row['x_D'], row['y_D']) if row['x_D'] is not None else None
        self.category.set(row['category'])
        self.note.delete("1.0", "end")
        self.note.insert("1.0", row['note'])
        self.set_frame(row['frame'])

    def remove_flag(self):
        selection = self.flags.selection()
        if selection:
            self.store.delete(selection[0])
            self.refresh_flags()
            self.status.set("Selected flag removed; tracking results unchanged.")

    def set_limits(self):
        try:
            q, omega = float(self.qmax.get()), float(self.omax.get())
            if not (np.isfinite(q) and np.isfinite(omega) and q > 0 and omega > 0):
                raise ValueError()
        except ValueError:
            self.status.set("Display limits must be positive numbers.")
            return
        self.images[0].set_clim(0, q)
        self.images[1].set_clim(-omega, omega)
        self.canvas.draw_idle()

    def key(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text)):
            return
        actions = {"Left": lambda: self.step(-1), "Right": lambda: self.step(1),
                   "Up": lambda: self.step(10), "Down": lambda: self.step(-10),
                   "Home": lambda: self.step(-len(self.data.times)), "End": lambda: self.step(len(self.data.times)),
                   "space": self.toggle_play, "f": self.add_flag, "F": self.add_flag, "Escape": self.clear_selection}
        if event.keysym in actions:
            actions[event.keysym]()
            return "break"

    def stop(self):
        self.playing = False
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def toggle_play(self):
        if self.playing:
            self.stop()
        else:
            self.playing = True
            self.tick()

    def tick(self):
        self.timer = None
        if self.playing and self.index < len(self.data.times)-1:
            self.set_frame(self.index+1)
            self.timer = self.root.after(100, self.tick)
        else:
            self.playing = False

    def close(self):
        self.stop()
        self.data.close()
        self.store.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/figures/q_peak_1D_Q60_y030_10s"))
    parser.add_argument("--case", help="Case to open initially; all manifest cases are available in the dropdown.")
    parser.add_argument("--time", type=float, default=0., help="Initial time in seconds.")
    args = parser.parse_args()
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    try:
        TrackReviewer(root, args.source, args.case, args.time)
    except Exception as error:
        root.destroy()
        parser.exit(1, f"Cannot open track review: {error}\n")
    root.mainloop()


if __name__ == "__main__":
    main()
