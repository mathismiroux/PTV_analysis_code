import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import plot_peak_order_exchanges as plots


def trajectories(crossing):
    rows = []
    for identity in (1, 2):
        for frame in range(20):
            dx = np.linspace(-.04, .04, 20)[frame] if crossing else -.04
            rows.append(dict(track=identity, frame=frame, time_star=frame*.005/.3,
                             x=.8 + frame*.01 + (dx if identity == 1 else 0),
                             y=.5 if identity == 1 else .55, sign=-1, boundary=False))
    return pd.DataFrame(rows)


def test_pitch_surge_selection_and_case_without_crossings(tmp_path, monkeypatch):
    cases = ["PitchLF", "SurgeHF"]
    manifest = dict(station="1.625D", threshold=60, min_y_exclusive=.3,
                    cases=[dict(case=c, source_provenance=dict(duration=2)) for c in cases])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for case, crossing in zip(cases, (True, False)):
        trajectories(crossing).to_csv(tmp_path / f"{case}_detections.csv", index=False)
    seen_titles = []

    def inspect_plot(fig, name):
        seen_titles.extend(ax.get_title() for ax in fig.axes)
        if fig._suptitle:
            seen_titles.append(fig._suptitle.get_text())
        plots.plt.close(fig)

    monkeypatch.setattr(plots, "save", inspect_plot)
    monkeypatch.setattr(plots, "SOURCE", plots.SOURCE)
    monkeypatch.setattr(plots, "OUTPUT", plots.OUTPUT)
    monkeypatch.setattr(sys, "argv", ["plot", "--source", str(tmp_path), "--cases", *cases])
    plots.main()
    output = tmp_path / "order_exchanges_PitchLF_SurgeHF"
    pitch = pd.read_csv(output / "PitchLF_crossings.csv")
    surge = pd.read_csv(output / "SurgeHF_crossings.csv")
    assert len(pitch) == 1 and pitch.selected.all()
    assert surge.empty and "selected" in surge
    examples = json.loads((output / "examples.json").read_text())
    assert examples["SurgeHF"] is None
    assert any("Low-frequency pitch" in title for title in seen_titles)
    assert any("High-frequency surge" in title for title in seen_titles)
    assert any("1.625D" in title for title in seen_titles)


def test_missing_input_fails_before_creating_output(tmp_path):
    output = tmp_path / "result"
    result = subprocess.run([sys.executable, "scripts/preview_filtered_q_peaks.py",
                             "--cases", "PitchLF", "SurgeHF", "--duration", "10",
                             "--source-folder", str(tmp_path), "--output", str(output), "--dry-run"],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Expected one original PitchLF" in result.stderr
    assert not output.exists()


def test_station_dry_run_selects_requested_volume_only(tmp_path):
    for case in ("Static", "SurgeLF"):
        for station in ("1D", "1.625D"):
            (tmp_path / f"{case}_{station}__allvar_test.nc").touch()
    result = subprocess.run([sys.executable, "scripts/preview_filtered_q_peaks.py",
                             "--station", "1.625D", "--duration", "10", "--source-folder", str(tmp_path),
                             "--output", str(tmp_path / "output"), "--dry-run"],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Static_1.625D__" in result.stdout and "SurgeLF_1.625D__" in result.stdout
    assert "Static_1D__" not in result.stdout
    assert not (tmp_path / "output").exists()
