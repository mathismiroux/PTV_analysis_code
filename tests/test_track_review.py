import json

import h5py
import numpy as np
import pandas as pd
import pytest

from ptv_flow.track_review import ReviewData, ReviewStore


@pytest.fixture
def review_source(tmp_path):
    (tmp_path / "cache").mkdir()
    cases = []
    for case in ("Static", "SurgeLF"):
        path = tmp_path / "cache" / f"{case}_plane.h5"
        provenance = dict(source=dict(path="original.nc"), duration=.02, stride=2)
        with h5py.File(path, "w") as f:
            f.attrs["z_D"] = .003
            f.attrs["provenance"] = json.dumps(provenance)
            f["x"], f["y"], f["t"] = np.arange(4)*.1, np.arange(3)*.1, np.arange(4)*.005/.3
            for key in ("u", "v", "w", "qcri", "vorz"):
                a = np.ones((4, 3, 4)) * (70 if key == "qcri" else 1)
                a[0, 0, 0] = np.nan
                f[key] = a
        cases.append(dict(case=case, cache=dict(path=str(path)), source_provenance=provenance))
        pd.DataFrame([dict(frame=i, time_star=i*.005/.3, track=7, x=.1+i*.01, y=.1, sign=1)
                      for i in (0, 1, 3)]).to_csv(tmp_path / f"{case}_detections.csv", index=False)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(cases=cases, threshold=60, min_y_exclusive=.3)))
    return tmp_path


def test_lazy_planes_missing_frame_and_case_switch(review_source):
    data = ReviewData(review_source)
    data.open_case("Static")
    assert isinstance(data.handle["qcri"], h5py.Dataset)
    frame, q, omega, peaks = data.frame(-1)
    assert frame == 0 and np.isnan(q[0, 0]) and np.isnan(omega[0, 0])
    assert peaks.track.tolist() == [7]
    assert data.frame(2)[3].empty
    assert data.frame(99)[0] == 3
    old = data.handle
    data.open_case("SurgeLF")
    assert not old.id.valid and data.case == "SurgeLF"
    data.close()


def test_flags_survive_reopen_without_changing_tracks(review_source):
    original = (review_source / "Static_detections.csv").read_bytes()
    data = ReviewData(review_source)
    data.open_case("Static")
    store = ReviewStore(review_source / "review")
    identity = store.add(data, 1, {7, 8}, (.15, .1), "Possible ID swap", "Check after overtaking")
    store.close()
    store = ReviewStore(review_source / "review")
    row = store.list(data.identity)[0]
    assert row["id"] == identity and row["frame"] == 1
    assert row["time_s"] == pytest.approx(.005)
    assert json.loads(row["track_ids"]) == [7, 8]
    assert row["x_D"] == .15
    assert len(pd.read_csv(review_source / "review/flags.csv")) == 1
    data.open_case("SurgeLF")
    assert store.list(data.identity) == []
    assert (review_source / "Static_detections.csv").read_bytes() == original
    store.delete(identity)
    assert pd.read_csv(review_source / "review/flags.csv").empty
    store.close()
    data.close()


def test_rejects_misaligned_saved_times(review_source):
    path = review_source / "Static_detections.csv"
    rows = pd.read_csv(path)
    rows.loc[0, "time_star"] = 999
    rows.to_csv(path, index=False)
    data = ReviewData(review_source)
    with pytest.raises(ValueError, match="times do not match"):
        data.open_case("Static")


def test_window_navigation_zoom_and_flag_roundtrip(review_source):
    import tkinter as tk
    from types import SimpleNamespace
    from scripts.review_peak_tracks import TrackReviewer
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display unavailable")
    root.withdraw()
    app = TrackReviewer(root, review_source)
    try:
        app.axes[0].set_xlim(.05, .2)
        app.axes[0].set_ylim(.05, .15)
        app.step(1)
        assert app.index == 1
        np.testing.assert_allclose(app.axes[0].get_xlim(), [.05, .2])
        np.testing.assert_allclose(app.axes[1].get_ylim(), [.05, .15])
        app.key(SimpleNamespace(widget=app.canvas.get_tk_widget(), keysym="Right"))
        assert app.index == 2
        app.key(SimpleNamespace(widget=app.note, keysym="Left"))
        assert app.index == 2  # Typing/editing notes must not change the frame.
        app.step(-1)
        app.selected = {7}
        app.note.insert("1.0", "Follow this ID")
        app.add_flag()
        flag_id = app.flags.get_children()[0]
        app.step(2)
        app.flags.selection_set(flag_id)
        app.goto_flag()
        assert app.index == 1 and app.selected == {7}
        app.case_var.set("SurgeLF")
        app.change_case()
        assert app.index == 1 and not app.selected and not app.flags.get_children()
        app.step(1)  # A frame with no detections must still render.
        app.canvas.draw()
        app.step(1)
        assert len(app.trails[0].get_segments()) == 2  # Never draw a line through a missing frame.
    finally:
        app.close()
