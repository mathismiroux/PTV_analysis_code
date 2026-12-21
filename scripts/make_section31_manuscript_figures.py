"""Rebuild the revised mean-wake figures from the centre-plane manuscript analyses."""
import argparse
import csv
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
import numpy as np
import pymupdf

from scripts.plot_manuscript_deficit_maps import MEAN_ROOT, TI_SOURCE, TI_OUTPUT, load_planes
from scripts.plot_manuscript_deficit_profiles import radial_profiles
from scripts.plot_manuscript_integrated_deficit import OUTPUT as INTEGRAL
from scripts.plot_manuscript_radial_deficit import (
    BOTTOM, DEFICIT_TYPOGRAPHY, FONT_SIZE, PANEL_HEIGHT_PT, ROW_GAP,
    SOURCE as RADIAL_SOURCE, STEM as RADIAL_STEM,
    TOP, deficit_colorbars,
)
from scripts.plot_radial_wake_deficit import _valid_count_mask
from scripts.plot_reynolds_shear_stresses import CASES, _case_style
from scripts.plot_upper_band_uv_profiles import LEGEND_LABELS, WIDTH_INCHES
from scripts.plot_wake_deficit_yz import interpolate_axis


OUT = Path("artifacts/paper_section31/manuscript_figures")
STEMS = ("fig1_radial_deficit", "fig2_mean_velocity", "fig3_radial_deficit_ti",
         "fig4_integrated_deficit", "figS1_ti_maps")


def save(fig, out, stem):
    pdf = out / (stem + ".pdf")
    fig.savefig(pdf, dpi=300)
    plt.close(fig)
    with pymupdf.open(pdf) as document:
        document[0].get_pixmap(dpi=300, alpha=False).save(pdf.with_suffix(".png"))


def crossflow(path, target, z, y, options):
    diameter = options["rotor_diameter"]
    with h5py.File(path) as f:
        uinf = float(f.attrs["u_inf"])
        if not np.isclose(uinf, 4.):
            raise ValueError(f"Unexpected reference velocity in {path}")
        coords = [f[k][:].astype(float) for k in "zyx"]
        retained = []
        for axis in coords:
            margin = options["crop_fraction"] * np.ptp(axis)
            retained.append(np.flatnonzero((axis >= axis[0]+margin) & (axis <= axis[-1]-margin)))
        coords = [axis[idx] for axis, idx in zip(coords, retained)]
        if not coords[2][0] <= target * diameter <= coords[2][-1]:
            raise ValueError(f"Plane outside retained support in {path}")
        fields = []
        for comp in "wv":
            valid = _valid_count_mask(f, comp, options["min_valid_fraction"])
            values = np.where(valid, f[comp+"_mean"][:]/uinf, np.nan)[np.ix_(*retained)]
            values = interpolate_axis(values, coords[2], [target*diameter], 2)[:, :, 0]
            values = interpolate_axis(values, coords[0], z*diameter + options["rotor_z"], 0)
            fields.append(interpolate_axis(values, coords[1], y*diameter + options["rotor_y"], 1))
    return fields


@plt.rc_context(DEFICIT_TYPOGRAPHY)
def velocity_map(root, out):
    stations, panels, meta = load_planes(root)
    with (RADIAL_SOURCE / f"{RADIAL_STEM}.csv").open(newline="", encoding="utf-8") as stream:
        styles = {r["case_key"]: r for r in csv.DictReader(stream)}
    rows, cols = len(CASES), len(stations)
    height = PANEL_HEIGHT_PT * (rows + (rows - 1) * ROW_GAP) / (72 * (TOP - BOTTOM))
    panel_width = PANEL_HEIGHT_PT * (.67 / .68) / (72 * WIDTH_INCHES)
    left = .80 - panel_width * (cols + (cols - 1) * .06)
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH_INCHES, height), sharex=True, sharey=True)
    fig.subplots_adjust(left=left, right=.80, top=TOP, bottom=BOTTOM, wspace=.06, hspace=ROW_GAP)
    artists = []
    for row, case in enumerate(CASES):
        style = styles[case]
        low, high = float(style["vmin"]), float(style["vmax"])
        for col, record in enumerate(stations):
            ax = axes[row, col]
            s = record["x_over_d"]
            z, y, field = panels[case, col]  # Static deficit or moving minus static deficit.
            mesh = ax.pcolormesh(z, y, field.T, cmap=style["cmap"],
                                 vmin=low, vmax=high, shading="nearest", rasterized=True)
            w, v = crossflow(root / f"{case}_{s:g}D/mean.nc", s, z, y, meta["arguments"])
            valid = np.isfinite(field) & np.isfinite(w) & np.isfinite(v)
            idx = (slice(1, None, 3), slice(1, None, 3))
            zz, yy = np.meshgrid(z, y, indexing="ij")
            shown = valid[idx]
            if not shown.any():
                raise ValueError(f"Missing vectors at {case}, {s:g}D")
            arrows = ax.quiver(zz[idx][shown], yy[idx][shown], w[idx][shown], v[idx][shown],
                               angles="xy", scale_units="xy", scale=1.5, width=.006,
                               color="#17232b", edgecolor="white", linewidth=.22, pivot="mid")
            ax.add_patch(Arc((0, 0), 1, 1, theta1=0, theta2=180, ls="--", lw=.65, color=".3"))
            ax.set(xlim=(-.335, .335), ylim=(0, .68), aspect="equal",
                   xticks=[-.2, 0, .2], yticks=[0, .25, .5])
            ax.tick_params(pad=2, length=2, labelsize=FONT_SIZE)
            if row == 0:
                ax.set_title(rf"$x/D={s:g}$", fontsize=FONT_SIZE, pad=5)
            if col == 0:
                ax.text(-.72, .5, LEGEND_LABELS[case].replace(", ", "\n"), transform=ax.transAxes,
                        ha="center", va="center")
                if row < 2:
                    artists.append(mesh)
    fig.text(.018, .53, "$y/D$", rotation=90, ha="center")
    fig.text((left + .80)/2, .055, "$z/D$", ha="center")
    deficit_colorbars(fig, artists, axes[:, -1])
    axes[-1,-1].quiverkey(arrows, .40, .025, .10, r"$0.10\,U_\infty$ mean cross-flow", labelpos="E",
                          coordinates="figure", fontproperties={"size": FONT_SIZE})
    save(fig, out, STEMS[1])


@plt.rc_context(DEFICIT_TYPOGRAPHY)
def combined_profiles(root, out):
    fields = [radial_profiles(root), radial_profiles(root, TI_SOURCE)]
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH_INCHES, 4.1), sharex="row", sharey=True)
    fig.subplots_adjust(left=.10, right=.98, top=.90, bottom=.18, hspace=.52, wspace=.14)
    rows = []
    for col, (a, b) in enumerate(zip(*fields)):
        if a[0] != b[0]:
            raise ValueError("Deficit and TI station mismatch")
        np.testing.assert_array_equal(a[1], b[1])
        axes[0,col].set_title(rf"$x/D={a[0]:g}$", fontsize=FONT_SIZE)
        for row, (_, r, cases) in enumerate((a,b)):
            ax = axes[row,col]
            for i, case in enumerate(CASES):
                ax.plot(cases[case], r, color=_case_style(i)["color"], lw=1.15,
                        label=LEGEND_LABELS[case], ls="--" if case.endswith("HF") else "-")
            ax.axhline(.5, color=".35", ls="--", lw=.8)
            ax.axvline(0, color=".5", ls=":", lw=.65)
            ax.grid(alpha=.17)
            ax.tick_params(length=2, pad=2, labelsize=10, labelbottom=True)
            ax.set_xticks([0, .3, .6] if row == 0 else [0, .1, .2, .3])
            ax.set_xlabel(r"$\delta$" if row == 0 else r"$\mathrm{TI}$", labelpad=1)
        for case in CASES:
            rows.extend(zip([a[0]]*len(a[1]), [case]*len(a[1]), a[1], a[2][case], b[2][case]))
    axes[0,0].set(ylim=(0, max(r[-1] for group in fields for _, r, _ in group) + .015),
                  yticks=[0, .2, .4, .6])
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$r/D$", labelpad=2)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(.5,.018), fontsize=10, handlelength=1.55, columnspacing=.9,
               handletextpad=.4)
    with (out / "fig3_profile_values.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x_D", "case", "r_D", "mean_deficit", "streamwise_TI"])
        writer.writerows(rows)
    save(fig, out, STEMS[2])


def package(out):
    with ZipFile(out / "section31_manuscript.zip", "w", ZIP_DEFLATED) as archive:
        for filename in [*(s + ".pdf" for s in STEMS), "main_figures.tex", "supplement_figure.tex",
                         "fig3_profile_values.csv"]:
            archive.write(out / filename, filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=MEAN_ROOT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    velocity_map(args.root, out)
    combined_profiles(args.root, out)
    # Exact visible-slide exports for the three figures whose content is retained.
    radial = Path("artifacts/paper_section31/figures/radial_streamwise/combined_radial_wake_deficit")
    for stem, source in zip((STEMS[0], STEMS[3], STEMS[4]), (radial, INTEGRAL, TI_OUTPUT)):
        for ext in (".pdf", ".png"):
            shutil.copyfile(source.with_suffix(ext), out / (stem + ext))
    for filename in ("main_figures.tex", "supplement_figure.tex"):
        if out.resolve() != OUT.resolve():
            shutil.copyfile(OUT / filename, out / filename)
    package(out)


if __name__ == "__main__":
    main()
