"""Interactive desktop review of saved Q-peak tracks and suspected identity errors."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.collections import LineCollection
from matplotlib import colormaps
import matplotlib.patheffects as pe

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ptv_flow.track_review import ReviewData, ReviewStore


class IdentityReview:
    decisions = ("Confirm same vortex", "Separate vortices / possible merger",
                 "Superseded by another flag", "Uncertain")

    def __init__(self, reviewer):
        self.reviewer = reviewer
        self.case = reviewer.data.case
        self.dataset = reviewer.data.identity
        self.track_signs = reviewer.data.rows.groupby("track").sign.first().to_dict()
        self.window = tk.Toplevel(reviewer.root)
        self.window.title(f"Confirm tracks · {self.case}")
        self.window.geometry("1050x520")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.job = None
        ttk.Label(self.window, text="Select flags to inspect their traces. Confirm one flag per vortex, or record why a flag is excluded.").pack(anchor="w", padx=8, pady=5)
        table = ttk.Frame(self.window)
        table.pack(fill="both", expand=True, padx=8)
        columns = ("id", "tracks", "conflicts", "decision", "note")
        self.flags = ttk.Treeview(table, columns=columns, show="headings", selectmode="extended")
        for key, label, width in zip(columns, ("Flag ID", "Track IDs", "Shares IDs with flags", "Decision", "Note"),
                                     (60, 260, 145, 210, 260)):
            self.flags.heading(key, text=label)
            self.flags.column(key, width=width, stretch=key in ("tracks", "note"))
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.flags.yview)
        self.flags.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.flags.pack(side="left", fill="both", expand=True)
        self.flags.bind("<Double-1>", self.inspect)
        self.flags.bind("<<TreeviewSelect>>", self.show_decision)
        controls = ttk.Frame(self.window, padding=8)
        controls.pack(fill="x")
        ttk.Button(controls, text="Inspect selected flags", command=self.inspect).pack(side="left")
        ttk.Button(controls, text="Refresh flags", command=self.refresh).pack(side="left", padx=5)
        self.decision = tk.StringVar(value=self.decisions[0])
        ttk.Combobox(controls, textvariable=self.decision, values=self.decisions,
                     state="readonly", width=33).pack(side="left", padx=5)
        ttk.Label(controls, text="Decision note").pack(side="left", padx=(4, 2))
        self.note = ttk.Entry(controls)
        self.note.pack(side="left", fill="x", expand=True)
        ttk.Button(controls, text="Save decision", command=self.save).pack(side="left", padx=5)
        footer = ttk.Frame(self.window, padding=8)
        footer.pack(fill="x")
        self.export_button = ttk.Button(footer, text="Export and count crossings", command=self.export)
        self.export_button.pack(side="left")
        self.status = tk.StringVar()
        ttk.Label(footer, textvariable=self.status).pack(side="left", padx=8)
        self.refresh()

    def refresh(self):
        selected = self.flags.selection()
        self.flags.delete(*self.flags.get_children())
        self.rows = {str(f["id"]): f for f in self.reviewer.store.list(self.dataset)
                     if f["category"] == "Broken track"}
        self.ids = {flag: set(json.loads(row["track_ids"])) for flag, row in self.rows.items()}
        self.saved = self.reviewer.store.link_decisions()
        for flag, ids in self.ids.items():
            conflicts = [other for other in self.ids if other != flag and ids & self.ids[other]]
            decision, note = self.saved.get(int(flag), ("Pending", ""))
            self.flags.insert("", "end", iid=flag, values=(
                flag, ", ".join(map(str, sorted(ids))), ", ".join(conflicts), decision,
                note or self.rows[flag]["note"]))
        self.flags.selection_set([flag for flag in selected if flag in self.rows])
        pending = sum(int(flag) not in self.saved for flag in self.rows)
        self.status.set(f"{len(self.rows)} Broken track flags · {pending} pending")

    def show_decision(self, event=None):
        selected = self.flags.selection()
        if len(selected) == 1:
            flag = selected[0]
            decision, note = self.saved.get(int(flag), (self.decisions[0], self.rows[flag]["note"]))
            self.decision.set(decision)
            self.note.delete(0, "end")
            self.note.insert(0, note)

    def inspect(self, event=None):
        selected = self.flags.selection()
        if not selected:
            return
        reviewer = self.reviewer
        if reviewer.data.case != self.case:
            reviewer.case_var.set(self.case)
            reviewer.change_case()
        reviewer.stop()
        reviewer.selected = set.union(*(self.ids[flag] for flag in selected))
        reviewer.point = None
        reviewer.set_frame(int(self.rows[selected[0]]["frame"]))
        reviewer.show_trajectories()
        view = reviewer.trajectory_view
        points = np.concatenate([p for identity, p in view.parts if identity in reviewer.selected])
        lo, hi = points.min(axis=0), points.max(axis=0)
        dt, dx = np.maximum((hi-lo)*.12, [.025, .02])
        view.ax.set_xlim(lo[0]-dt, hi[0]+dt)
        view.ax.set_ylim(lo[1]-dx, hi[1]+dx)
        view.canvas.draw_idle()

    def save(self):
        selected = self.flags.selection()
        decision = self.decision.get()
        if not selected:
            self.status.set("Select a flag first.")
            return
        if decision == self.decisions[0]:
            confirmed = {flag for flag in self.ids
                         if self.saved.get(int(flag), (None,))[0] == decision} | set(selected)
            used = set()
            for flag in sorted(confirmed, key=int):
                if len(self.ids[flag]) < 2 or used & self.ids[flag]:
                    self.status.set(f"Flag {flag} overlaps another confirmed group or has fewer than two IDs.")
                    return
                signs = {self.track_signs.get(track) for track in self.ids[flag]}
                if None in signs or len(signs) != 1:
                    self.status.set(f"Flag {flag} has missing tracks or different vorticity signs.")
                    return
                used.update(self.ids[flag])
        for flag in selected:
            self.reviewer.store.set_link_decision(int(flag), decision, self.note.get().strip())
        self.refresh()

    def export(self):
        self.refresh()
        pending = sum(int(flag) not in self.saved for flag in self.rows)
        if pending and not messagebox.askyesno("Pending flags", f"Export with {pending} pending flags left unapplied?",
                                               parent=self.window):
            return
        destination = filedialog.askdirectory(parent=self.window, title="Choose a parent folder for the review export",
                                              initialdir=self.reviewer.data.source.parent)
        if not destination:
            return
        output = Path(destination) / f"{self.case}_reviewed_{datetime.now():%Y%m%d_%H%M%S}"
        links = [dict(segments=sorted(self.ids[flag]), flag_id=int(flag),
                      basis=note or "Confirmed as one vortex in the GUI.")
                 for flag in self.ids if int(flag) in self.saved
                 for decision, note in [self.saved[int(flag)]] if decision == self.decisions[0]]
        self.work = TemporaryDirectory()
        spec = Path(self.work.name) / "identity_links.json"
        spec.write_text(json.dumps({self.case: links}, indent=2), encoding="utf-8")
        self.log = (Path(self.work.name) / "export.log").open("w+", encoding="utf-8")
        command = [sys.executable, str(Path(__file__).with_name("apply_peak_review.py")),
                   "--source", str(self.reviewer.data.source), "--case", self.case,
                   "--identity-links", str(spec), "--output", str(output)]
        self.job = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.export_button.state(["disabled"])
        self.status.set("Applying links and counting crossings…")
        self.window.after(250, self.finish_export, output)

    def finish_export(self, output):
        result = self.job.poll()
        if result is None:
            self.window.after(250, self.finish_export, output)
            return
        self.job = None
        self.log.seek(0)
        log = self.log.read()
        self.log.close()
        self.work.cleanup()
        self.export_button.state(["!disabled"])
        if result:
            self.status.set("Export failed.")
            messagebox.showerror("Review export failed", log[-2500:], parent=self.window)
            return
        with (output / "comparison_summary.csv").open(newline="", encoding="utf-8") as stream:
            counts = next(csv.DictReader(stream))
        summary = (f"Original candidates: {counts['original_candidates']}\n"
                   f"Candidates after linking: {counts['corrected_candidates']}\n"
                   f"Accepted by review: {counts['accepted']}\n\n{output}")
        self.status.set(f"{counts['corrected_candidates']} candidates · {counts['accepted']} accepted")
        messagebox.showinfo("Crossing counts", summary, parent=self.window)

    def close(self):
        if self.job is not None:
            self.status.set("Export is still running.")
            return
        self.reviewer.identity_review = None
        self.window.destroy()


class TrajectoryView:
    def __init__(self, reviewer):
        self.reviewer = reviewer
        self.window = tk.Toplevel(reviewer.root)
        self.window.title("Track trajectories")
        self.window.geometry("1200x720")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        controls = ttk.Frame(self.window, padding=5)
        controls.pack(fill="x")
        ttk.Button(controls, text="Select traces", command=self.enable_selection).pack(side="left", padx=5)
        ttk.Button(controls, text="Clear selection", command=reviewer.clear_selection).pack(side="left")
        ttk.Button(controls, text="Save Broken track", command=self.save).pack(side="left", padx=5)
        self.status = tk.StringVar()
        ttk.Label(controls, textvariable=self.status).pack(side="left", padx=5)
        self.note = ttk.Entry(self.window)
        ttk.Label(self.window, text="Link note", padding=(5, 0)).pack(anchor="w")
        self.note.pack(fill="x", padx=5)
        navigation = ttk.Frame(self.window, padding=5)
        navigation.pack(fill="x", side="bottom")
        self.time_label = tk.StringVar()
        ttk.Label(navigation, textvariable=self.time_label, width=17).pack(side="left")
        self.updating_time = False
        self.time_slider = ttk.Scale(navigation, from_=0, command=self.seek)
        self.time_slider.pack(side="left", fill="x", expand=True)
        figure = Figure(layout="constrained")
        self.ax = figure.add_subplot()
        self.canvas = FigureCanvasTkAgg(figure, master=self.window)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.window, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.pick)
        self.canvas.mpl_connect("scroll_event", self.zoom)
        self.load_case()

    def load_case(self):
        data = self.reviewer.data
        self.ax.clear()
        self.ax.set(title=data.case, xlabel="Time within recording (s)", ylabel="Streamwise peak position x/D")
        self.ax.grid(alpha=.2)
        self.parts = []
        for identity, history in data.by_track.items():
            for _, part in history.groupby(history.frame.diff().ne(1).cumsum()):
                points = np.column_stack((data.times[part.frame.to_numpy(dtype=int)], part.x))
                self.parts.append((identity, points))
        # Draw singleton detections as round dots using zero-length segments.
        self.lines = LineCollection(
            [p if len(p) > 1 else np.repeat(p, 2, axis=0) for _, p in self.parts],
            capstyle="round", pickradius=6,
        )
        self.ax.add_collection(self.lines)
        if data.events:
            self.ax.scatter([e["crossing_time_s"] for e in data.events],
                            [e["crossing_x_D"] for e in data.events],
                            facecolors="none", edgecolors=".25", s=32, label="Candidate crossing")
            self.ax.legend(loc="upper left")
        self.ax.autoscale()
        self.ax.set_xlim(data.times[0], data.times[-1])
        self.cursor = self.ax.axvline(data.times[0], color=".4", ls=":", lw=1)
        self.labels = []
        self.toolbar.update()
        self.toolbar.push_current()
        self.updating_time = True
        self.time_slider.configure(to=len(data.times)-1)
        self.updating_time = False
        self.note.delete(0, "end")
        self.refresh()

    def refresh(self):
        reviewer = self.reviewer
        selected = reviewer.selected
        palette = colormaps["tab20"]
        self.lines.set_color([palette(identity % 20, alpha=1 if identity in selected else .45)
                              for identity, _ in self.parts])
        self.lines.set_linewidth([3 if identity in selected else (1 if len(p) >= 16 else 1.5)
                                  for identity, p in self.parts])
        for label in self.labels:
            label.remove()
        self.labels = [self.ax.annotate(str(identity), p[-1], xytext=(3, 3),
                                       textcoords="offset points", annotation_clip=True)
                       for identity, p in self.parts if identity in selected]
        time = reviewer.data.times[reviewer.index]
        self.cursor.set_xdata([time, time])
        self.updating_time = True
        self.time_slider.set(reviewer.index)
        self.updating_time = False
        self.time_label.set(f"Time {time:.4f} s")
        ids = ", ".join(map(str, sorted(selected))) or "none"
        self.status.set(f"Selected IDs: {ids}  |  Scroll to zoom  |  Click traces to select")
        self.canvas.draw_idle()

    def seek(self, value):
        if self.updating_time:
            return
        reviewer = self.reviewer
        reviewer.stop()
        index = round(float(value))
        times = reviewer.data.times
        width = np.diff(self.ax.get_xlim())[0]
        if 0 < width < times[-1] - times[0]:
            left = np.clip(times[index] - width / 2, times[0], times[-1] - width)
            self.ax.set_xlim(left, left + width)
        reviewer.set_frame(index)

    def zoom(self, event):
        if event.inaxes != self.ax or self.toolbar.mode:
            return
        factor = .8 if event.step > 0 else 1.25
        self.ax.set_xlim([event.xdata + factor * (x - event.xdata) for x in self.ax.get_xlim()])
        self.ax.set_ylim([event.ydata + factor * (y - event.ydata) for y in self.ax.get_ylim()])
        self.toolbar.push_current()
        self.canvas.draw_idle()

    def enable_selection(self):
        if self.toolbar.mode == "zoom rect":
            self.toolbar.zoom()
        elif self.toolbar.mode == "pan/zoom":
            self.toolbar.pan()

    def pick(self, event):
        if event.inaxes != self.ax or event.button != 1 or self.toolbar.mode:
            return
        reviewer = self.reviewer
        reviewer.stop()
        if not event.dblclick:
            _, hits = self.lines.contains(event)
            if len(hits["ind"]):
                def distance(i):
                    points = self.parts[i][1]
                    time = np.clip(event.xdata, points[0, 0], points[-1, 0])
                    position = np.interp(time, points[:, 0], points[:, 1])
                    return np.linalg.norm(self.ax.transData.transform((time, position)) - (event.x, event.y))
                identity, _ = self.parts[min(hits["ind"], key=distance)]
                reviewer.selected.symmetric_difference_update({identity})
                reviewer.point = None
        else:
            reviewer.root.lift()
        reviewer.set_frame(int(np.argmin(abs(reviewer.data.times-event.xdata))))

    def save(self):
        reviewer = self.reviewer
        if len(reviewer.selected) < 2:
            self.status.set("Select at least two track segments.")
            return
        histories = sorted((reviewer.data.by_track[i] for i in reviewer.selected),
                           key=lambda history: history.frame.iloc[0])
        if len({sign for history in histories for sign in history.sign}) != 1:
            self.status.set("Selected segments have different vorticity signs.")
            return
        reviewer.category.set("Broken track")
        reviewer.note.delete("1.0", "end")
        chain = " → ".join(str(int(h.track.iloc[0])) for h in histories)
        reviewer.note.insert("1.0", f"Segments {chain}. {self.note.get()}".strip())
        reviewer.point = None
        reviewer.set_frame(int(histories[0].frame.iloc[-1]))
        identity = reviewer.add_flag()
        if identity is not None:
            self.status.set(f"Saved Broken track flag {identity} for {chain}.")

    def close(self):
        self.reviewer.trajectory_view = None
        self.window.destroy()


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
        self.trajectory_view = None
        self.identity_review = None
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
                               ("Previous crossing", lambda: self.crossing(-1)), ("Next crossing", lambda: self.crossing(1)),
                               ("Trajectories", self.show_trajectories)):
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
        for ax, label, cmap, low, high in zip(self.axes, (self.data.q_label, "Signed vorticity ωz*"),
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
        self.flags = ttk.Treeview(side, columns=("id", "time", "ids", "type"), show="headings", height=8, selectmode="browse")
        for key, label, width in (("id", "Flag ID", 48), ("time", "t (s)", 55), ("ids", "Track IDs", 65), ("type", "Category", 115)):
            self.flags.heading(key, text=label)
            self.flags.column(key, width=width, stretch=key=="type")
        self.flags.pack(fill="both", expand=True, pady=4)
        self.flags.bind("<Double-1>", self.goto_flag)
        ttk.Button(side, text="Next unreviewed crossing", command=self.next_unreviewed).pack(fill="x")
        ttk.Button(side, text="Confirm tracks and count crossings", command=self.show_identity_review).pack(fill="x")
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

    def show_trajectories(self):
        if self.trajectory_view is None:
            self.stop()
            self.trajectory_view = TrajectoryView(self)
        else:
            self.trajectory_view.window.lift()

    def show_identity_review(self):
        if self.identity_review is not None and self.identity_review.dataset != self.data.identity:
            self.identity_review.close()
        if self.identity_review is None:
            self.identity_review = IdentityReview(self)
        else:
            self.identity_review.refresh()
            self.identity_review.window.lift()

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
        if self.trajectory_view is not None:
            self.trajectory_view.refresh()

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
        if self.trajectory_view is not None:
            self.trajectory_view.load_case()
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
        self.show_crossing(event)
        self.status.set("Candidate crossing selected; inspect before and after this frame.")

    def next_unreviewed(self):
        self.stop()
        events = self.data.unreviewed_crossings(self.store.list(self.data.identity))
        if not events:
            self.status.set("No unreviewed crossings remain.")
            return
        time = self.data.times[self.index]
        tolerance = np.median(np.diff(self.data.times)) * .6
        event = next((e for e in events if e["crossing_time_s"] > time + tolerance), events[0])
        self.show_crossing(event)
        self.status.set(f"{len(events)} unreviewed · {event['crossing_time_s']:.4f} s · "
                        f"tracks {event['track_a']} and {event['track_b']}")

    def show_crossing(self, event):
        self.selected = {int(event['track_a']), int(event['track_b'])}
        self.point = None
        self.set_frame(int(np.argmin(abs(self.data.times-event['crossing_time_s']))))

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
        return identity

    def refresh_flags(self):
        for item in self.flags.get_children():
            self.flags.delete(item)
        self.flag_rows = {str(row['id']): row for row in self.store.list(self.data.identity)}
        for identity, row in self.flag_rows.items():
            self.flags.insert("", "end", iid=identity, values=(identity, f"{row['time_s']:.4f}", row['track_ids'], row['category']))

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
        if self.identity_review is not None:
            self.identity_review.close()
            if self.identity_review is not None:
                return
        self.stop()
        if self.trajectory_view is not None:
            self.trajectory_view.close()
        self.data.close()
        self.store.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/figures/q_peak_1D_Q60_y030_10s"))
    parser.add_argument("--case", help="Case to open initially; all manifest cases are available in the dropdown.")
    parser.add_argument("--time", type=float, default=0., help="Initial time in seconds.")
    parser.add_argument("--trajectories", action="store_true", help="Open the trajectory view at startup.")
    args = parser.parse_args()
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    try:
        reviewer = TrackReviewer(root, args.source, args.case, args.time)
        if args.trajectories:
            reviewer.show_trajectories()
    except Exception as error:
        root.destroy()
        parser.exit(1, f"Cannot open track review: {error}\n")
    root.mainloop()


if __name__ == "__main__":
    main()
