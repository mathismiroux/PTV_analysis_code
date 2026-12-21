import json

import numpy as np
import pandas as pd
import pytest

from scripts.apply_peak_review import apply_links, attach_review, recompute_crossings


def gap_example():
    rows = []
    for frame in range(30):
        rows.append(dict(track=3, frame=frame, time_star=frame*.005/.3, x=1., y=.6, sign=-1, boundary=False))
        if frame < 10 or frame >= 20:
            rows.append(dict(track=1 if frame < 10 else 2, frame=frame, time_star=frame*.005/.3,
                             x=.95 if frame < 10 else 1.05, y=.5, sign=-1, boundary=False))
    return pd.DataFrame(rows)


def test_manual_identity_links_do_not_invent_crossings_through_gaps():
    rows = gap_example()
    result, mapping, audit = apply_links(rows, [dict(segments=[1, 2], flag_id=1, basis="Reviewed continuation")], [dict(id=1)])
    assert mapping == {1: 1, 2: 1}
    assert len(result) == len(rows) and result.track.nunique() == 2
    assert audit[0]["missing_frames"] == 10
    assert recompute_crossings(result).empty
    np.testing.assert_array_equal(rows[["frame", "x", "y"]], result[["frame", "x", "y"]])


def test_overlap_uses_midpoint_and_preserves_contributing_ids():
    rows = gap_example()
    link = [dict(segments=[1, 3], flag_id=1, basis="reviewed duplicate detections")]
    result, _, audit = apply_links(rows, link, [dict(id=1)])
    first = result[result.frame == 0].iloc[0]
    np.testing.assert_allclose([first.x, first.y], [.975, .55])
    assert json.loads(first.source_track_ids) == [1, 3]
    assert first.source_detection_count == 2
    assert audit[0]["shared_frames"] == 10
    assert not result.duplicated(["track", "frame"]).any()


def test_opposite_rotation_signs_prevent_join():
    rows = gap_example()
    rows.loc[rows.track == 2, "sign"] = 1
    with pytest.raises(ValueError, match="vorticity signs"):
        apply_links(rows, [dict(segments=[1, 2], flag_id=1, basis="mistaken link")], [dict(id=1)])


def test_review_applies_only_to_matching_pair_and_time_interval():
    events = pd.DataFrame([dict(track_a=1, track_b=3, overlap_start_s=0., overlap_end_s=.2),
                           dict(track_a=1, track_b=3, overlap_start_s=1., overlap_end_s=1.2),
                           dict(track_a=1, track_b=4, overlap_start_s=0., overlap_end_s=.2)])
    flag = dict(id=2, track_ids=json.dumps([2, 3]), time_s=.1, category="Tracking looks correct", note="below 0.5D")
    result = attach_review(events, [flag], {2: 1})
    assert result.review_status.tolist() == ["accepted", "unreviewed", "unreviewed"]
    conflict = dict(flag, id=3, category="Uncertain")
    assert attach_review(events, [flag, conflict], {2: 1}).review_status.iloc[0] == "conflicting_review"
