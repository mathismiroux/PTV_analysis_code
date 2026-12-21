"""Annular-weighted turbine deficit trends from 7HP vertical traverses."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pymupdf

from compare_7hp_floor import load_samples


def annular_mean(radius, deficit, tip=0.5):
    """Exactly integrate a piecewise-linear profile times r; no extrapolation."""
    radius, deficit = np.asarray(radius), np.asarray(deficit)
    if radius[0] > 0 or radius[-1] < tip:
        raise ValueError("Profile does not cover the complete integration interval")
    nodes = np.r_[0., radius[(radius > 0) & (radius < tip)], tip]
    values = np.interp(nodes, radius, deficit)
    a, b = nodes[:-1], nodes[1:]
    slope = np.diff(values) / (b - a)
    intercept = values[:-1] - slope * a
    return float(2 / tip**2 * np.sum(
        slope * (b**3 - a**3) / 3 + intercept * (b**2 - a**2) / 2))


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radial-origin-mm", type=float, default=100,
                        help="Raw height of assumed radial origin (default 100, inherited from MATLAB)")
    parser.add_argument("--output", type=Path, default=root / "outputs/7hp_integrated_deficit")
    args = parser.parse_args()
    if not np.isfinite(args.radial_origin_mm):
        parser.error("Radial origin must be finite")
    diary = root / "7HP_data/testdiary7HP.xlsx"
    book = openpyxl.load_workbook(diary, data_only=True)
    cases = [r for r in list(book["PD"].values)[1:]
             if r[1] == "wtm1" and r[7] == "yes" and r[8] == 1 and r[9]]
    book.close()
    styles = [("static", "Static", "black"),
              ("surge_lf", r"Surge, $St=0.6$", "#386bff"),
              ("surge_hf", r"Surge, $St=1.5$", "#ff386b"),
              ("pitch_lf", r"Pitch, $St=0.6$", "#00ad83"),
              ("pitch_hf", r"Pitch, $St=1.5$", "#ff8b22")]
    rows, audit = [], {}
    # Match scripts/plot_manuscript_integrated_deficit.py.
    plt.rcParams.update({"font.size": 12, "text.usetex": True,
                         "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                         "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}"})
    fig, ax = plt.subplots(figsize=(6.97, 6.97 * 4.6 / 7.2), layout="constrained")
    for motion, label, color in styles:
        motion_rows = []
        for case in sorted((r for r in cases if r[4] == motion), key=lambda r: r[2]):
            ids = [int(i) for i in case[9:11] if i is not None]
            samples, info = load_samples([root / f"7HP_data/Data7HPpost/post_rec{i}.txt"
                                          for i in ids], column=4, sign=-1)
            radius = (np.array(list(samples)) - args.radial_origin_mm) / 1200
            deficit = 1 - np.array([np.mean(v) for v in samples.values()]) / 4
            mean = annular_mean(radius, deficit)
            row = dict(motion=motion, x_over_D=case[2], recording=ids[0],
                       annular_mean_deficit=mean,
                       measured_points_in_interval=int(((radius >= 0) & (radius <= .5)).sum()))
            rows.append(row)
            motion_rows.append(row)
            audit[str(ids[0])] = info
        ax.plot([r["x_over_D"] for r in motion_rows],
                [r["annular_mean_deficit"] for r in motion_rows],
                "o-", color=color, lw=1.1, ms=1.5, label=label)
    ax.set(xlabel=r"$x/D$", ylabel=r"$\langle\delta_{\mathrm{rotor}}\rangle$",
           xticks=[2, 3, 4, 5])
    ax.axhline(0, color=".45", linestyle=":", lw=.8)
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncol=5, frameon=False,
               columnspacing=.9, handlelength=1.5, handletextpad=.45)
    args.output.mkdir(parents=True, exist_ok=True)
    pdf = args.output / "integrated_deficit.pdf"
    fig.savefig(pdf, dpi=300)
    plt.close(fig)
    with pymupdf.open(pdf) as doc:
        doc[0].get_pixmap(dpi=300, alpha=False).save(args.output / "integrated_deficit.png")
    with (args.output / "integrated_deficit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(diary=str(diary), selection="wtm1, floor=yes, rep=1",
                    radial_origin_mm=args.radial_origin_mm, D_mm=1200, Uref_m_s=4,
                    definition="2/R^2 integral_0^R (1-mean(-column4)/4)*r dr; R/D=0.5",
                    method="Exact integration of piecewise-linear radial profiles; no extrapolation; no sample-count weighting",
                    strouhal_labels={"lf": 0.6, "hf": 1.5},
                    limitations="Radial origin inherited, unconfirmed. Single vertical traverse treated as radial profile representative of annuli; not measured full-disk average. Lines between downstream points are visual guides. LF/HF mapped to St=0.6/1.5 to match the manuscript reference, as requested.",
                    recordings=audit)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(rows)} case averages to {args.output}")


if __name__ == "__main__":
    main()
