"""Reproduce the numerical audit for the completed Results text."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(r"D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10\figures")
OUT = Path(__file__).resolve().parent
SOURCES = {
    "deficit": ROOT / "plane_profiles_thirds_004/radial_wake_deficit_profiles_data.csv",
    "integral": ROOT / "rotor_radial_deficit_integrated/from_radial_5/integrated_wake_deficit.csv",
    "ti": ROOT / "radial_turbulence_intensity_profiles/radial_turbulence_intensity_profiles.csv",
}
data = {k: list(csv.DictReader(p.open(encoding="utf-8"))) for k, p in SOURCES.items()}
audit = []


def record(label, value, source, rows, calculation="Direct CSV value"):
    audit.append(dict(label=label, value=float(value), source=str(SOURCES[source]),
                      calculation=calculation, source_rows=rows))


def deficit(case, distance, fraction, radius):
    rows = [r for r in data["deficit"] if r["case_key"] == case
            and r["distance_label"] == distance and np.isclose(float(r["x_fraction"]), fraction)]
    return min(rows, key=lambda r: abs(float(r["coordinate_over_d"]) - radius))


def ti(case, column, radius):
    rows = [r for r in data["ti"] if r["case"] == case and int(r["column"]) == column]
    return min(rows, key=lambda r: abs(float(r["r_over_d"]) - radius))


for case, dist, frac, radius, label in [
    ("Static", "1D", 1/3, 437.5/1200, "Near-wake static deficit maximum"),
    ("SurgeLF", "1D", 1/3, 662.5/1200, "Largest near-wake deficit reduction"),
    ("PitchHF", "1D", 1/3, 437.5/1200, "Largest reduction at the static deficit maximum"),
    ("SurgeLF", "4.75D", 2/3, 12.5/1200, "Final profile, low-frequency surge"),
    ("PitchLF", "4.75D", 2/3, 12.5/1200, "Final profile, low-frequency pitch"),
    ("SurgeHF", "3.5D", 1/3, 587.5/1200, "Intermediate higher-frequency surge increase"),
]:
    row = deficit(case, dist, frac, radius)
    reference = deficit("Static", dist, frac, radius)
    record(label + ": case deficit", row["wake_deficit"], "deficit", [row])
    record(label + ": static deficit", reference["wake_deficit"], "deficit", [reference])
    record(label + ": signed difference", float(row["wake_deficit"]) - float(reference["wake_deficit"]),
           "deficit", [row, reference], "case deficit - static deficit")

static = {(r["distance_label"], r["plot_distance_d"]): r
          for r in data["integral"] if r["case_key"] == "Static"}
for case in ("Static", "SurgeLF", "PitchLF", "SurgeHF", "PitchHF"):
    rows = [r for r in data["integral"] if r["case_key"] == case]
    final = max(rows, key=lambda r: float(r["plot_distance_d"]))
    ref = static[final["distance_label"], final["plot_distance_d"]]
    record(case + ": final area-weighted deficit", final["wake_deficit"], "integral", [final])
    reduction = float(ref["wake_deficit"]) - float(final["wake_deficit"])
    record(case + ": final absolute reduction", reduction, "integral", [final, ref], "static - case")
    record(case + ": final relative reduction (%)", 100 * reduction / float(ref["wake_deficit"]),
           "integral", [final, ref], "100 * (static - case) / static")
    if case in ("SurgeLF", "PitchLF", "SurgeHF"):
        differences = [float(r["wake_deficit"]) - float(static[r["distance_label"], r["plot_distance_d"]]["wake_deficit"])
                       for r in rows]
        index = int(np.argmax(differences) if case == "SurgeHF" else np.argmin(differences))
        row = rows[index]
        record(case + ": extreme integrated signed difference", differences[index], "integral",
               [row, static[row["distance_label"], row["plot_distance_d"]]],
               "Maximum (SurgeHF) or minimum (LF) case - static over all saved x positions")

for case, column, radius, label in [
    ("PitchLF", 0, 662.5/1200, "TI at near-wake static outer peak"),
    ("PitchLF", 0, 312.5/1200, "TI largest LF pitch increase in 0.20<=r/D<=0.30"),
    ("SurgeHF", 0, 637.5/1200, "TI largest near-wake surge increase"),
    ("PitchLF", 7, 312.5/1200, "TI downstream comparison at the same radius"),
    ("PitchLF", 7, 137.5/1200, "TI largest final-volume inner-wake reduction"),
    ("PitchHF", 6, 337.5/1200, "TI small positive inner-wake exception"),
]:
    row, ref = ti(case, column, radius), ti("Static", column, radius)
    record(label + ": case TI", row["ti"], "ti", [row])
    record(label + ": static TI", ref["ti"], "ti", [ref])
    record(label + ": signed difference", float(row["ti"]) - float(ref["ti"]), "ti", [row, ref], "case TI - static TI")

(OUT / "numerical_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
with (OUT / "numerical_audit.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=["label", "value", "source", "calculation", "source_rows"])
    writer.writeheader()
    for item in audit:
        writer.writerow({**item, "source_rows": json.dumps(item["source_rows"])})
print(f"Saved {len(audit)} audited values with their original source rows.")
