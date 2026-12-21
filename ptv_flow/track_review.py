"""Read saved peak tracks and store review annotations independently of the analysis."""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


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


class ReviewData:
    def __init__(self, source: Path):
        self.source = Path(source).resolve()
        self.manifest = json.loads((self.source / "manifest.json").read_text(encoding="utf-8"))
        self.q_multiplier = -1 if self.manifest.get("q_sign") == "negative" else 1
        self.q_label = "-Q*" if self.q_multiplier == -1 else "Q*"
        self.cases = {item["case"]: item for item in self.manifest["cases"]}
        self.handle = None

    def open_case(self, case):
        item = self.cases[case]
        cache = self.source / "cache" / f"{case}_plane.h5"
        if not cache.exists():
            cache = Path(item["cache"]["path"])
        # Open new inputs first, preserving the previous view if loading fails.
        csv_path = self.source / f"{case}_detections.csv"
        rows = pd.read_csv(csv_path)
        handle = h5py.File(cache, "r")
        try:
            times = handle["t"][:].astype(float) * .3
            if rows.duplicated(["frame", "track"]).any():
                raise ValueError("Multiple detections for one ID/frame; select a single-threshold analysis")
            if not rows.empty and (rows.frame.min() < 0 or rows.frame.max() >= len(times)):
                raise ValueError("Saved detection frames do not match the plane cache")
            if not rows.empty and not np.allclose(rows.time_star.to_numpy()*.3, times[rows.frame.to_numpy(dtype=int)], atol=1e-6):
                raise ValueError("Saved detection times do not match the plane cache")
        except Exception:
            handle.close()
            raise
        self.close()
        self.case, self.handle, self.rows, self.times = case, handle, rows, times
        self.x, self.y = handle["x"][:], handle["y"][:]
        self.z = float(handle.attrs["z_D"])
        self.by_frame = {int(k): g for k, g in rows.groupby("frame")}
        self.by_track = {int(k): g.sort_values("frame") for k, g in rows.groupby("track")}
        self.empty = rows.iloc[:0]
        self.identity = json.dumps(dict(source=str(self.source), case=case,
                                       detection_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                                       cache_provenance=json.loads(handle.attrs["provenance"])), sort_keys=True)
        self.events = []
        paths = sorted(self.source.glob(f"order_exchanges*/{case}_crossings.csv"))
        if paths:
            events = pd.read_csv(paths[0])
            if not events.empty:
                self.events = events[events.selected == True].sort_values("crossing_time_s").to_dict("records")

    def frame(self, index):
        index = int(np.clip(index, 0, len(self.times)-1))
        # Five planes per frame only; never load the complete recording into RAM.
        fields = {key: self.handle[key][index] for key in ("u", "v", "w", "qcri", "vorz")}
        valid = np.logical_and.reduce([np.isfinite(a) for a in fields.values()])
        valid &= (fields["u"] != 0) | (fields["v"] != 0) | (fields["w"] != 0)
        return index, np.where(valid, self.q_multiplier * fields["qcri"], np.nan), np.where(valid, fields["vorz"], np.nan), self.by_frame.get(index, self.empty)

    def unreviewed_crossings(self, flags):
        if not self.events:
            return []
        events = pd.DataFrame(self.events)
        local = attach_review(events, flags, {})
        pending = local.review_status.eq("unreviewed")
        if "review_status" in events:
            pending &= events.review_status.fillna("unreviewed").eq("unreviewed")
        return events.loc[pending].to_dict("records")

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None


class ReviewStore:
    """SQLite is authoritative; CSV export is a readable mirror, not a track edit."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "flags.sqlite3")
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS flags (
            id INTEGER PRIMARY KEY, created_utc TEXT NOT NULL,
            dataset TEXT NOT NULL, case_name TEXT NOT NULL, frame INTEGER NOT NULL,
            time_s REAL NOT NULL, z_D REAL NOT NULL, track_ids TEXT NOT NULL,
            x_D REAL, y_D REAL, category TEXT NOT NULL, note TEXT NOT NULL)""")
        self.db.commit()
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS link_decisions (
                flag_id INTEGER PRIMARY KEY, decision TEXT NOT NULL, note TEXT NOT NULL)""")

    def add(self, data, frame, ids, point, category, note):
        x, y = point if point is not None else (None, None)
        with self.db:
            cursor = self.db.execute("INSERT INTO flags VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?)",
                                     (datetime.now(timezone.utc).isoformat(), data.identity, data.case,
                                      int(frame), float(data.times[frame]), data.z,
                                      json.dumps(sorted(int(i) for i in ids)), x, y, category, note))
        self.export()
        return cursor.lastrowid

    def list(self, dataset=None):
        if dataset is None:
            return [dict(row) for row in self.db.execute("SELECT * FROM flags ORDER BY id")]
        return [dict(row) for row in self.db.execute("SELECT * FROM flags WHERE dataset=? ORDER BY frame,id", (dataset,))]

    def delete(self, identity):
        with self.db:
            self.db.execute("DELETE FROM link_decisions WHERE flag_id=?", (int(identity),))
            self.db.execute("DELETE FROM flags WHERE id=?", (int(identity),))
        self.export()

    def link_decisions(self):
        return {row["flag_id"]: (row["decision"], row["note"])
                for row in self.db.execute("SELECT * FROM link_decisions")}

    def set_link_decision(self, flag_id, decision, note):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO link_decisions VALUES (?,?,?)",
                            (flag_id, decision, note))

    def export(self):
        rows = self.list()
        columns = [item[1] for item in self.db.execute("PRAGMA table_info(flags)")]
        temporary = self.folder / "flags.partial.csv"
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(self.folder / "flags.csv")

    def close(self):
        self.db.close()
