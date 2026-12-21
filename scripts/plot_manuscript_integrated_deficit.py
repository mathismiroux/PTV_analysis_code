"""Render the saved rotor-integrated streamwise deficit in manuscript style."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pymupdf

from scripts.plot_integrated_wake_deficit import group_by_case, load_radial_run_integrals
from scripts.plot_reynolds_shear_stresses import CASES, _case_style
from scripts.plot_upper_band_uv_profiles import LEGEND_LABELS, WIDTH_INCHES


SOURCE = Path("E:/binning64voxel50overlap/outputs/interpolation_x5_t2_t-x-y-z_N10"
              "/figures/radial_wake_deficit/5/radial_wake_deficit_run.json")
OUTPUT = Path("artifacts/paper_section31/figures/integrated_deficit/integrated_wake_deficit")
CURVE_WIDTH = 1.1


def render(values, output):
    fig, ax = plt.subplots(figsize=(WIDTH_INCHES, WIDTH_INCHES * 4.6 / 7.2), layout="constrained")
    groups = group_by_case(values)
    colors = {case: _case_style(i)["color"] for i, case in enumerate(CASES)}
    for case, items in groups.items():
        volumes = {}
        for item in items:
            volumes.setdefault(item.path, []).append(item)
        for volume in volumes.values():
            points = [item for item in volume if item.plot_distance_d is not None]
            x = [item.plot_distance_d for item in points]
            y = [item.wake_deficit for item in points]
            isolated = np.count_nonzero(np.isfinite(y)) == 1
            ax.plot(x, y, color=colors[case], lw=CURVE_WIDTH, marker="o" if isolated else None, ms=1.5)
    ax.axhline(0, color=".45", linestyle=":", lw=.8)
    ax.grid(alpha=.18)
    ax.set_axisbelow(True)
    ax.set(xlabel=r"$x/D$", ylabel=r"$\langle\delta\rangle_{\mathrm{rotor}}$")
    handles = [Line2D([], [], lw=CURVE_WIDTH, color=colors[c], label=LEGEND_LABELS[c])
               for c in CASES if c in groups]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
               columnspacing=.9, handlelength=1.5, handletextpad=.45)
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = output.with_suffix(".pdf")
    fig.savefig(pdf, dpi=300)
    plt.close(fig)
    with pymupdf.open(pdf) as doc:
        doc[0].get_pixmap(dpi=300, alpha=False).save(output.with_suffix(".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radial-run", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    values, _, _ = load_radial_run_integrals(args.radial_run, exclude_1_625d=True)
    if not any(np.isfinite(item.wake_deficit) for item in values):
        raise ValueError(f"No supported rotor integrals in {args.radial_run}")
    with plt.rc_context({"font.size": 12, "text.usetex": True, "font.family": "serif",
                         "font.serif": ["Computer Modern Roman"],
                         "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}"}):
        render(values, args.output)


if __name__ == "__main__":
    main()
