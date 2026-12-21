"""Plot signed total Ruv, optionally including the 1.625D acquisition."""
from pathlib import Path
import argparse
import json

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_radial_wake_deficit import _radial_edges, combined_case_label
from scripts.common_mask_slab_velocity import align_axis

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "outputs/figures/transport_valid_gt50/reynolds_shear_stresses/native"
CASES = ("Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF")
STATIONS = (1, 2.25, 3.5, 4.75)


def read_native(path):
    with h5py.File(path) as f:
        coords = [f[k + "_D"][:] for k in "zyx"]
        meta = json.loads(f.attrs["metadata_json"])
        assert meta["rotor_diameter"] == 1200 and meta["rotor_y"] == meta["rotor_z"] == 0
        cov = f["total_uv"][:] / 4.0**2
        support = f["support"][:].astype(bool) & np.isfinite(cov)
    return crop_native(coords, cov, support)


def crop_native(coords, field, support):
    keep = []
    for axis in coords:
        margin = .1 * np.ptp(axis)
        keep.append(np.flatnonzero((axis >= axis.min()+margin) & (axis <= axis.max()-margin)))
    index = np.ix_(*keep)
    return [a[i] for a, i in zip(coords, keep)], field[index], support[index]


def radial_table(station, direct=False):
    data = {}
    for case in CASES:
        path = NATIVE / f"{case}_{station:g}D.h5"
        if not path.exists():
            path = ROOT / "outputs/figures/transport_20261202/native" / path.name
        data[case] = read_native(path)
    return reduce_radial(data, station, direct)


def reduce_radial(data, station, direct, value_name="total_Ruv_over_Uinf2", baseline_name="static_Ruv_over_Uinf2"):
    grid = []
    for k, axis in enumerate(data["Static"][0]):
        lo = max(coords[k][0] for coords, _, _ in data.values())
        hi = min(coords[k][-1] for coords, _, _ in data.values())
        grid.append(axis[(axis >= lo) & (axis <= hi)])
    fields = {}
    masks = []
    for case, (coords, values, supported) in data.items():
        for k, (src, dst) in enumerate(zip(coords, grid)):
            values, supported = align_axis(values, supported, src, dst, k)
        fields[case] = values
        masks.append(supported)
    z, y, x = grid
    radius = np.hypot(z[:, None], y[None, :])
    common = np.logical_and.reduce(masks) & (y[None, :, None] >= 0)
    rows = []
    edges = _radial_edges(radius.max()*1200, 25)/1200
    for lo, hi in zip(edges[:-1], edges[1:]):
        active = common & ((radius >= lo) & (radius < hi))[:, :, None]
        count = active.sum((0, 1))
        means = {}
        for case, values in fields.items():
            sums = np.where(active, values, 0).sum((0, 1))
            means[case] = np.divide(sums, count, out=np.full(x.size, np.nan), where=count > 0)
        for case in CASES:
            plotted = means[case] if direct or case == "Static" else means[case]-means["Static"]
            rows.append(pd.DataFrame(dict(case=case, station_D=station, x_D=x, r_D=(lo+hi)/2,
                matched_cells=count, **{value_name:means[case], baseline_name:means["Static"]}, plotted=plotted)))
    return pd.concat(rows, ignore_index=True)


def render(frame, output, stem, direct=False, direct_label=r"$R_{uv}/U_\infty^2$", direct_limit=None,
           static_label=r"$R_{uv,\mathrm{static}}/U_\infty^2$",
           difference_label=r"$(R_{uv,\mathrm{moving}}-R_{uv,\mathrm{static}})/U_\infty^2$",
           panel_limits=None):
    fig = plt.figure(figsize=(11, 9.55), layout="constrained")
    grid = fig.add_gridspec(5, 2, width_ratios=[1, .025])
    axes = []
    images = []
    bounds = frame.groupby("station_D").x_D.agg(["min", "max"])
    added = 1.625 in bounds.index
    windows = {s: [r["min"], r["max"]] for s, r in bounds.iterrows()}
    for a, b in zip(bounds.index[:-1], bounds.index[1:]):
        if windows[a][1] > windows[b][0]:
            cut = (windows[a][1]+windows[b][0])/2
            windows[a][1] = windows[b][0] = cut
    reference = frame[frame.station_D != 1.625]
    shared_limit = frame.plotted.abs().max() if direct_limit is None else direct_limit
    extensions = []
    for i, case in enumerate(CASES):
        ax = fig.add_subplot(grid[i, 0], sharex=axes[0] if axes else None,
                            sharey=axes[0] if axes else None)
        axes.append(ax)
        limit = shared_limit if direct else reference.loc[(reference.case == "Static") == (i == 0), "plotted"].abs().max()
        if panel_limits is not None:
            limit = panel_limits[0 if i == 0 else 1]
        values = frame.loc[(frame.case == "Static") == (i == 0), "plotted"]
        extensions.append({(False,False):"neither",(True,False):"min",(False,True):"max",
                           (True,True):"both"}[(values.min() < -limit, values.max() > limit)])
        for station, group in frame[frame.case == case].groupby("station_D"):
            field = group.pivot(index="r_D", columns="x_D", values="plotted")
            x = field.columns.to_numpy()
            xe = np.r_[x[0], (x[1:]+x[:-1])/2, x[-1]]
            left, right = windows[station]
            use = (xe[1:] > left) & (xe[:-1] < right)
            xe = np.clip(xe[np.r_[use,False] | np.r_[False,use]], left, right)
            re = np.r_[0, field.index.to_numpy()+12.5/1200]
            image = ax.pcolormesh(xe, re, field.to_numpy()[:,use], shading="flat",
                cmap="PuOr_r" if i == 0 and not direct else "RdBu_r", vmin=-limit, vmax=limit, rasterized=True)
        images.append(image)
        if added:
            for boundary in windows[1.625]:
                ax.axvline(boundary, color=".3", lw=.65, ls=":")
            if i == 0:
                ax.text(np.mean(windows[1.625]), 1.02, "1.625D volume",
                        transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
        ax.axhline(.5, color="k", ls="--", lw=.9)
        ax.set_ylabel("$r/D$")
        ax.text(-.12, .5, combined_case_label(case, .6, 1.5), ha="right", va="center",
                transform=ax.transAxes)
        ax.tick_params(labelbottom=i == 4)
    axes[-1].set_xlabel("$x/D$")
    if direct:
        fig.colorbar(images[0], cax=fig.add_subplot(grid[:, 1]), label=direct_label)
    else:
        fig.colorbar(images[0], cax=fig.add_subplot(grid[0, 1]), extend=extensions[0], label=static_label)
        fig.colorbar(images[1], cax=fig.add_subplot(grid[1:, 1]),
                     extend=extensions[1], label=difference_label)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-1-625d", action="store_true")
    parser.add_argument("--direct", action="store_true", help="Plot each case's signed covariance on one common colour scale")
    parser.add_argument("--output-folder", type=Path, default=ROOT/"artifacts/paper_section31/figures/radial_total_Ruv")
    args = parser.parse_args()
    args.output_folder.mkdir(parents=True, exist_ok=True)
    stations = sorted((*STATIONS, 1.625)) if args.include_1_625d else STATIONS
    stem = "radial_total_Ruv_with_1p625D" if args.include_1_625d else "radial_total_Ruv"
    if args.direct:
        stem += "_direct"
    frame = pd.concat([radial_table(s, direct=args.direct) for s in stations], ignore_index=True)
    frame.to_csv(args.output_folder/f"{stem}.csv", index=False)
    render(frame, args.output_folder, stem, direct=args.direct)
