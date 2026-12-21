"""Plot radial deficit or TI profiles from the manuscript's centre planes."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pymupdf

from scripts.plot_manuscript_deficit_maps import MEAN_ROOT, SOURCE, TI_SOURCE, load_planes
from scripts.plot_upper_band_uv_profiles import FONT_SIZE, LEGEND_LABELS, WIDTH_INCHES
from scripts.plot_reynolds_shear_stresses import CASES, _case_style


OUTPUT = Path("artifacts/paper_section31/figures/deficit_profiles/radial_wake_deficit_profiles_centreplanes")
TI_OUTPUT = OUTPUT.parent.parent / "ti_profiles/radial_turbulence_intensity_profiles"
PANEL_WIDTH_PT = 127.111  # Measured from the exported Figure 10.
PANEL_HEIGHT_PT = 95.333


def radial_profiles(mean_root=MEAN_ROOT, source=SOURCE):
    chosen, panels, metadata = load_planes(mean_root, source)
    dr = 25. / metadata["arguments"]["rotor_diameter"]
    profiles = []
    for col, record in enumerate(chosen):
        z, y, baseline = panels["Static", col]
        fields = {"Static": baseline}
        fields.update({case: baseline + panels[case, col][2] for case in CASES if case != "Static"})
        support = np.logical_and.reduce([np.isfinite(field) for field in fields.values()])
        radius = np.hypot(z[:, None], y[None, :])
        indices = np.floor(radius / dr).astype(int)[support]
        count = np.bincount(indices)
        if not len(count):
            raise ValueError(f"No common support at x/D={record['x_over_d']}")
        means = {}
        for case, field in fields.items():
            sums = np.bincount(indices, weights=field[support], minlength=len(count))
            means[case] = np.divide(sums, count, out=np.full(len(count), np.nan), where=count > 0)
        profiles.append((record["x_over_d"], (np.arange(len(count)) + .5) * dr, means))
    return profiles


def render(profiles, output=OUTPUT, xlabel=r"$\delta$"):
    width = WIDTH_INCHES * 72
    left, right, gap_x, bottom = 40., 7., 13., 47.
    panel_width = (width - left - right - 3 * gap_x) / 4
    panel_height = panel_width * PANEL_HEIGHT_PT / PANEL_WIDTH_PT
    height = bottom + panel_height + 22.
    fig = plt.figure(figsize=(WIDTH_INCHES, height / 72))
    axes = []
    xmax = max(np.nanmax(v) for _, _, fields in profiles for v in fields.values())
    xmin = min(0., min(np.nanmin(v) for _, _, fields in profiles for v in fields.values()))
    rmax = max(r[-1] for _, r, _ in profiles)
    colors = {case: _case_style(i)["color"] for i, case in enumerate(CASES)}
    for i, (_, radius, fields) in enumerate(profiles):
        x = left + i * (panel_width + gap_x)
        shared = axes[0] if axes else None
        ax = fig.add_axes([x / width, bottom / height, panel_width / width, panel_height / height],
                          sharex=shared, sharey=shared)
        axes.append(ax)
        for case, values in fields.items():
            ax.plot(values, radius, lw=.8, color=colors[case])
        ax.axhline(.5, color="black", ls="--", lw=.8)
        ax.axvline(0, color=".5", ls=":", lw=.65)
        ax.set(xlim=(xmin - .02, xmax + .02), ylim=(0, rmax + .01),
               xlabel=xlabel, ylabel=r"$r/D$" if i == 0 else "")
        ax.tick_params(labelleft=i == 0)
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
        ax.set_title(f"({chr(97 + i)})", loc="left",
                     fontweight="normal", fontsize=FONT_SIZE, pad=4)
    handles = [Line2D([], [], lw=.8, color=colors[case], label=LEGEND_LABELS[case]) for case in CASES]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .012), ncol=len(handles),
               frameon=False, columnspacing=.9, handlelength=1.5, handletextpad=.45)
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = output.with_suffix(".pdf")
    fig.savefig(pdf, dpi=300)
    plt.close(fig)
    with pymupdf.open(pdf) as doc:
        doc[0].get_pixmap(dpi=300, alpha=False).save(output.with_suffix(".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantity", choices=("wake-deficit", "turbulence-intensity"), default="wake-deficit")
    parser.add_argument("--mean-root", type=Path, default=MEAN_ROOT)
    args = parser.parse_args()
    with plt.rc_context({"font.size": FONT_SIZE, "text.usetex": True, "font.family": "serif",
                         "font.serif": ["Times"]}):
        if args.quantity == "turbulence-intensity":
            render(radial_profiles(args.mean_root, TI_SOURCE), TI_OUTPUT, r"$\mathrm{TI}$")
        else:
            render(radial_profiles(args.mean_root))
