"""Compute upper-band Reynolds shear stresses from the flow-only recordings."""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.plot_reynolds_shear_stresses import REGIONS, reduce_station, supported_curve

STATIONS = (1, 1.625, 2.25, 3.5, 4.75)


def profiles(path, station):
    bounds = REGIONS["upper_band"]
    with h5py.File(path) as source:
        x, y, z = (source[axis][:] / 1200 for axis in "xyz")
        slices = []
        for axis, coord in (("z", z), ("y", y)):
            lo, hi = np.searchsorted(coord, bounds[axis])
            slices.append(slice(max(0, lo - 2), min(len(coord), hi + 2)))
        zs, ys = slices
        shape = (len(z[zs]), len(y[ys]), len(x))
        count = np.zeros(shape)
        sums = np.zeros((3, *shape))
        products = np.zeros((2, *shape))
        samples = source["u"].shape[0]
        for start in range(0, samples, 128):
            data = np.stack([source[key][start:start+128, zs, ys, :] for key in "uvw"]).astype(float)
            valid = np.isfinite(data).all(axis=0)
            for i, key in enumerate("uvw"):
                for attr in ("_FillValue", "missing_value"):
                    if attr in source[key].attrs:
                        for fill in np.atleast_1d(source[key].attrs[attr]):
                            valid &= data[i] != fill
            data = np.where(valid, data, 0)
            count += valid.sum(axis=0)
            sums += data.sum(axis=1)
            products += (data[0] * data[1:]).sum(axis=1)
    n = np.maximum(count, 1)
    covariance = products / n - sums[0] * sums[1:] / n**2
    bins = range(int(np.floor(np.round(x[0]/.1, 10))) + 1,
                 int(np.ceil(np.round(x[-1]/.1, 10))) - 1)
    rows = reduce_station(station, (z[zs], y[ys], x),
                          {"Flow": dict(zip(("total_uv", "total_uw"), covariance))},
                          count > .5*samples, bins, 4.)
    return [row for row in rows if row["region"] == "upper_band"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/figures/transport_valid_gt50/reynolds_shear_stresses"))
    args = parser.parse_args()
    rows = []
    for station in STATIONS:
        rows.extend(profiles(args.root / f"Flow_{station:g}D" / "interpolated_velocity.nc", station))
        print(f"Processed {station:g}D", flush=True)
    data = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / "flow_only_upper_band_reynolds_shear_stresses"
    data.to_csv(stem.with_suffix(".csv"), index=False)
    with plt.rc_context({"font.family":"serif", "font.serif":["Times New Roman"], "font.size":9,
                         "mathtext.fontset":"stix"}):
        fig, axes = plt.subplots(1, 2, figsize=(6.97, 2.45), sharey=True, layout="constrained")
        for ax, pair, letter in zip(axes, ("uv", "uw"), "ab"):
            for _, group in data.groupby("station_D"):
                supported_curve(ax, group.to_dict("records"), 1000*group[f"total_{pair}"],
                                "Static", marker="o", markersize=2, linewidth=.9)
            ax.axhline(0, color=".5", lw=.65)
            ax.grid(alpha=.18)
            ax.set_axisbelow(True)
            ax.set(xlabel=r"$x/D$", ylabel=rf"$R_{{{pair}}}/U_\infty^2$ ($10^{{-3}}$)",
                   xlim=(.5, 5.3), xticks=range(1, 6))
            ax.set_title(f"({letter})", loc="left")
        fig.savefig(stem.with_suffix(".pdf"))
        fig.savefig(stem.with_suffix(".png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
