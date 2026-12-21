"""Plot diary-selected turbine wake deficits; run from the repository root."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl

from compare_7hp_floor import load_samples


def main():
    root = Path(__file__).resolve().parents[1]
    diary = root / "7HP_data/testdiary7HP.xlsx"
    data_dir = root / "7HP_data/Data7HPpost"
    output = root / "outputs/7hp_turbine_deficits"
    output.mkdir(parents=True, exist_ok=True)
    workbook = openpyxl.load_workbook(diary, data_only=True)
    cases = [r for r in list(workbook["PD"].values)[1:]
             if r[1] == "wtm1" and r[7] == "yes" and r[8] == 1 and r[9]]
    workbook.close()
    distances = sorted({r[2] for r in cases})
    styles = [("static", "Static", "black"),
              ("surge_lf", "Surge, LF", "#386bff"),
              ("surge_hf", "Surge, HF", "#ff386b"),
              ("pitch_lf", "Pitch, LF", "#00ad83"),
              ("pitch_hf", "Pitch, HF", "#ff8b22")]
    fig, axes = plt.subplots(1, len(distances), figsize=(13, 5),
                             sharex=True, sharey=True, squeeze=False)
    records, audit = [], {}
    for ax, distance in zip(axes[0], distances):
        for motion, label, color in styles:
            matches = [r for r in cases if r[2] == distance and r[4] == motion]
            if len(matches) != 1:
                raise ValueError(f"Expected one recording: {distance}, {motion}")
            case = matches[0]
            ids = [int(v) for v in case[9:11] if v is not None]
            samples, info = load_samples(
                [data_dir / f"post_rec{i}.txt" for i in ids], column=4, sign=-1)
            audit[str(ids[0])] = info
            heights = np.array(list(samples))
            means = np.array([np.mean(v) for v in samples.values()])
            z = (heights - 100) / 1200
            deficit = 1 - means / 4
            ax.plot(deficit, z, color=color, lw=1.8, label=label)
            for h, zz, u, d in zip(heights, z, means, deficit):
                records.append(dict(x_over_D=distance, motion=motion,
                                    recordings="+".join(map(str, ids)),
                                    height_mm=h, z_over_D=zz,
                                    mean_U_m_s=u, deficit=d, n=len(samples[h])))
        ax.set_title(rf"$x/D = {distance:g}$", fontsize=13)
        ax.set_xlabel(r"$\delta = 1-\overline{U}/U_{\mathrm{ref}}$")
        ax.grid(alpha=0.3)
        ax.axvline(0, color="0.6", ls=":", lw=1)
        ax.axhline(0, color="0.6", ls="--", lw=1)
    axes[0, 0].set_ylabel(r"$z/D$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.025))
    fig.suptitle("7-hole probe · Turbine · Floor present", fontsize=14)
    fig.text(0.5, 0.005, "Uref = 4 m/s · D = 1.2 m · z = recorded height − 100 mm · repeat 1",
             ha="center", fontsize=9, color="0.35")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"turbine_wake_deficits.{extension}", dpi=220)
    plt.close(fig)
    with (output / "profiles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    manifest = dict(diary=str(diary), selection="wtm1, floor=yes, rep=1",
                    Uref_m_s=4, D_m=1.2, height_offset_mm=100,
                    velocity="negative of raw column 4, signed mean",
                    deficit="1 - mean_U / Uref", height="raw columns 1 + 2",
                    notes="100 mm grid; straight lines between measured heights; LF/HF as in diary; height offset inherited from MATLAB, physical datum unconfirmed",
                    recordings=audit)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(records)} profile points from {len(audit)} cases to {output}")


if __name__ == "__main__":
    main()
