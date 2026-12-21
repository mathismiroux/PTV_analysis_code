"""Reproduce the surge/pitch TI, streamwise vorticity and cross-flow figure."""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Arc
import numpy as np

from scripts.plot_wake_deficit_yz import interpolate_axis, load_volume


ROOT = Path("E:/binning64voxel50overlap")
CASES = ("SurgeLF", "PitchLF", "SurgeHF", "PitchHF")
STATIONS = (1, 2.25, 3.5, 4.75)
D_MM = 1200.
OUTPUT = Path("artifacts/paper_section31/figures/transverse_velocity_mechanisms")


def mean_vorticity(path, mean, xs):
    """Signed temporal mean on the two native planes bracketing the station."""
    with h5py.File(path) as raw:
        for axis in "zyx":
            np.testing.assert_array_equal(raw[axis][:], mean[axis][:])
        omega = raw["vorx"]
        nt, nz, ny, nx = omega.shape
        if (nz, ny, nx) != mean["u_mean"].shape or nt != len(mean["t"]):
            raise ValueError(f"Acquisition dimensions differ for {path}")
        total = np.zeros((nz, ny, xs.stop - xs.start))
        count = np.zeros_like(total, dtype=int)
        for start in range(0, nt, 96):
            # Contiguous reads avoid thousands of seeks in the native exports.
            block = omega[start:start + 96][..., xs]
            good = np.isfinite(block)
            for key in ("missing_value", "_FillValue"):
                for value in np.ravel(omega.attrs.get(key, [])):
                    good &= block != value
            total += np.sum(block, axis=0, where=good, dtype=float)
            count += good.sum(axis=0)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count >= nt / 2)


def read_plane(root, mean_root, case, station):
    label = f"{case}_{station:g}D"
    path = mean_root / label / "mean.nc"
    cache = mean_root / "figures/turbulence_intensity_yz/above_y0_8slices_autumn_RdBu"
    options = argparse.Namespace(quantity="turbulence-intensity", output_folder=cache,
                                 crop_fraction=.1, min_valid_fraction=.5,
                                 invalid_samples="zero-or-nan", u_inf=None)
    (z, y, x), ti, uinf = load_volume(path, options)
    target = np.array([station * D_MM])
    if not x[0] < target[0] < x[-1]:
        raise ValueError(f"Station outside cropped acquisition {label}")
    ti = interpolate_axis(ti, x, target, 2)[..., 0] * 100
    with h5py.File(path) as mean:
        full_x = mean["x"][:]
        right = full_x.searchsorted(target[0])
        xs = slice(right - 1, right + 1)
        zi = mean["z"][:].searchsorted(z)
        yi = mean["y"][:].searchsorted(y)
        export, = root.glob(f"allvar_invalidnan*/{label}.nc")
        omega = mean_vorticity(export, mean, xs) * (D_MM / 1000) / uinf
        valid = mean["vector_count"][..., xs] >= len(mean["t"]) / 2
        fields = [ti]
        for a in (omega, mean["w_mean"][..., xs] / uinf, mean["v_mean"][..., xs] / uinf):
            a = np.where(valid, a, np.nan)[zi][:, yi]
            fields.append(interpolate_axis(a, full_x[xs], target, 2)[..., 0])
    above = y > 0
    return z / D_MM, y[above] / D_MM, np.stack(fields)[:, :, above]


def common_planes(root, mean_root, cases=CASES):
    result = {}
    for station in STATIONS:
        native = [read_plane(root, mean_root, case, station) for case in cases]
        # A cell edge at z=0 divides the two quantities exactly.
        dz = np.median(np.diff(native[0][0]))
        z = (np.arange(-round(1 / dz), round(1 / dz)) + .5) * dz
        z = z[(z >= max(row[0][0] for row in native)) & (z <= min(row[0][-1] for row in native))]
        y = native[0][1]
        aligned = []
        for src_z, src_y, values in native:
            values = interpolate_axis(values, src_z, z, 1)
            aligned.append(interpolate_axis(values, src_y, y, 2))
        values = np.stack(aligned)  # case, quantity, z, y
        common = np.isfinite(values).all(axis=(0, 1))
        values[:, :, ~common] = np.nan
        values[:, 1] = abs(values[:, 1])
        for side in (z < 0, z > 0):
            if not common[side].any():
                raise ValueError(f"Empty half-plane at {station}D")
        result[station] = z, y, values
        print(f"x/D = {station:g}: {common.sum()} common cells", flush=True)
    return result


def render(planes, output, cases=CASES):
    limits = []
    for index, step in ((0, 5.), (1, .5)):
        a = np.concatenate([v[:, index, z < 0 if index == 0 else z > 0].ravel()
                            for z, _, v in planes.values()])
        limits.append(step * np.ceil(np.nanpercentile(a, 99) / step))
    fig, axes = plt.subplots(len(cases), 4, figsize=(7.4, 7.45 + 1.65 * (len(cases) - 4)),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.16, right=.985, top=.955, bottom=.16, wspace=.06, hspace=.08)
    cmaps = ("viridis", "YlOrRd")
    labels = {"Static": "Static", **{c: c[:-2] + "\n" + (r"$St=0.6$" if c.endswith("LF")
                                                         else r"$St=1.5$") for c in CASES}}
    for col, (station, (z, y, values)) in enumerate(planes.items()):
        axes[0, col].set_title(rf"$x/D={station:g}$", fontsize=10)
        for row, ax in enumerate(axes[:, col]):
            ti, omega, w, v = values[row]
            for i, (side, field) in enumerate(((z < 0, ti), (z > 0, omega))):
                ax.pcolormesh(z[side], y, field[side].T, cmap=cmaps[i],
                              norm=Normalize(0, limits[i]), shading="nearest", rasterized=True)
            stride = (slice(1, None, 3), slice(1, None, 3))
            zz, yy = np.meshgrid(z, y, indexing="ij")
            arrows = ax.quiver(zz[stride], yy[stride], w[stride], v[stride], angles="xy",
                               scale_units="xy", scale=1.5, pivot="mid", width=.006,
                               color="#17232b", edgecolor="white", linewidth=.22)
            ax.add_patch(Arc((0, 0), 1, 1, theta1=0, theta2=180, ls="--", lw=.65, color=".3"))
            ax.axvline(0, color=".35", lw=.45)
            ax.set(xlim=(-.34, .34), ylim=(0, .7), aspect="equal",
                   xticks=[-.2, 0, .2], yticks=[0, .25, .5])
            ax.tick_params(length=2.2, pad=2, labelsize=8)
            if col == 0:
                ax.text(-.42, .5, labels[cases[row]],
                        ha="center", va="center", transform=ax.transAxes, fontsize=9)
    fig.text(.022 if len(cases) == 5 else .087, .56, r"$y/D$", rotation=90,
             ha="center", va="center", fontsize=10)
    fig.text(.57, .115, r"$z/D$", ha="center", fontsize=10)
    barlabels = (r"Left: streamwise TI (%)", r"Right: $|\overline{\omega}_x|D/U_\infty$")
    for i, left in enumerate((.11, .43)):
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, limits[i]), cmap=cmaps[i]),
                           cax=fig.add_axes((left, .061, .255, .012)), orientation="horizontal",
                           extend="max")
        bar.ax.set_title(barlabels[i], fontsize=9, pad=5)
        bar.ax.tick_params(labelsize=8, length=2)
    axes[-1, -1].quiverkey(arrows, .79, .062, .10, r"$0.10\,U_\infty$", coordinates="figure",
                            labelpos="E", fontproperties={"size": 9})
    fig.text(.84, .084, "Mean cross-flow", ha="center", fontsize=9)
    for ext, dpi in (("pdf", 350), ("png", 300)):
        fig.savefig(output / f"transverse_velocity_mechanisms.{ext}", dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-static", action="store_true")
    args = parser.parse_args()
    mean_root = args.root / "outputs/interpolation_x5_t2_t-x-y-z_N10"
    cases = ("Static", *CASES) if args.include_static else CASES
    if args.output is None:
        args.output = OUTPUT.with_name(OUTPUT.name + "_with_static") if args.include_static else OUTPUT
    planes = common_planes(args.root, mean_root, cases)
    args.output.mkdir(parents=True, exist_ok=True)
    arrays = {"cases": cases, "fields": ["TI_percent", "abs_mean_omega_x_D_Uinf",
                                          "w_mean_Uinf", "v_mean_Uinf"]}
    for station, (z, y, data) in planes.items():
        arrays.update({f"{station:g}D_{k}": a for k, a in zip(("z_D", "y_D", "values"),
                                                               (z, y, data))})
    np.savez_compressed(args.output / "planes.npz", **arrays)
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        render(planes, args.output, cases)


if __name__ == "__main__":
    main()
