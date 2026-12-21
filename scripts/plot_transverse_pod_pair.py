"""Plot the first two pooled volume POD modes and animate their measured sum."""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.colors import Normalize
from matplotlib.patches import Arc
import numpy as np

from scripts.plot_transverse_velocity_mechanisms import CASES as MOVING, D_MM, STATIONS

CASES = ("Static", *MOVING)
LABELS = ("Static", "Surge\n$St=0.6$", "Pitch\n$St=0.6$", "Surge\n$St=1.5$", "Pitch\n$St=1.5$")
UINF = 4.0
OUTPUT = Path("artifacts/paper_section31/figures/transverse_pod_pair")
MOVIE_TIMES = np.arange(80) / 40


def load(root):
    planes = []
    for station in STATIONS:
        with h5py.File(root / f"volume_{station:g}D/pod.h5") as pod:
            x, y, z = [pod[k][:] / D_MM for k in "xyz"]
            hi = np.searchsorted(x, station)
            if not 0 < hi < len(x):
                raise ValueError(f"No bracketing planes at {station}D")
            weight = (station - x[hi-1]) / (x[hi] - x[hi-1])
            support = pod["support"][:, :, hi-1:hi+1].all(axis=-1)
            modes = []
            for c in "uvw":
                slab = pod["mode_" + c][:2, :, :, hi-1:hi+1]
                field = (1 - weight) * slab[..., 0] + weight * slab[..., 1]
                field[:, ~support] = np.nan
                modes.append(field[:, :, y > 0] / UINF)
            modes = np.stack(modes)  # component, mode, lateral, vertical
            rms, energy, samples = [], [], []
            for case in CASES:
                g = pod["cases"][case]
                t = g["t"][:]
                a = g["temporal_coefficients"][:, :2]
                np.testing.assert_allclose(a.mean(axis=0), 0, atol=1e-8)
                sigma = a.std(axis=0)
                total = json.loads(g.attrs["metadata_json"])["total_fluctuation_energy"]
                fractions = sigma**2 / (2 * total)
                np.testing.assert_allclose(fractions, g["energy_fraction"][:2])
                indices = np.rint(MOVIE_TIMES / np.median(np.diff(t))).astype(int)
                np.testing.assert_allclose(t[indices] - t[0], MOVIE_TIMES, atol=1e-6)
                rms.append(sigma)
                energy.append(100 * fractions)
                samples.append(a[indices])
            planes.append(dict(z=z, y=y[y>0], modes=modes, rms=np.array(rms),
                               energy=np.array(energy), samples=np.array(samples)))
    return planes


def draw_plane(ax, plane, field, norm):
    z, y = plane["z"], plane["y"]
    ax.set_facecolor("#e6e6e6")
    mesh = ax.pcolormesh(z, y, field[0].T, cmap="RdBu_r", norm=norm, shading="nearest",
                         rasterized=True)
    step = (slice(1, None, 3), slice(1, None, 3))
    zz, yy = np.meshgrid(z, y, indexing="ij")
    arrows = ax.quiver(zz[step], yy[step], field[2][step], field[1][step],
                       angles="xy", scale_units="xy", scale=1.5, width=.006, pivot="mid",
                       color="#182127", edgecolor="white", linewidth=.22)
    ax.add_patch(Arc((0, 0), 1, 1, theta1=0, theta2=180, ls="--", lw=.65, color=".40"))
    ax.set(aspect="equal", xlim=(-.34, .34), ylim=(0, .68),
           xticks=[-.2, 0, .2], yticks=[0, .25, .5])
    ax.tick_params(pad=2, length=2)
    return mesh, arrows, step


def legend(fig, ax, mesh, arrows, label):
    bar = fig.colorbar(mesh, cax=fig.add_axes((.20, .068, .36, .014)), orientation="horizontal",
                       extend="both", ticks=np.linspace(mesh.norm.vmin, mesh.norm.vmax, 5))
    bar.set_label(label, labelpad=1)
    ax.quiverkey(arrows, .69, .071, .10, r"$0.10\,U_\infty$ cross-plane", labelpos="E",
                 coordinates="figure", fontproperties={"size": 9})


def scale(planes, movie):
    fields = []
    for p in planes:
        u = p["modes"][0]
        if movie:
            fields.append(np.einsum("ctm,mzy->ctzy", p["samples"], u).ravel())
        else:
            fields.append((p["rms"][:, :, None, None] * u).ravel())
    lim = .025 * np.ceil(np.nanpercentile(abs(np.concatenate(fields)), 99) / .025)
    return Normalize(-lim, lim)


def paper(planes, output):
    norm = scale(planes, False)
    fig = plt.figure(figsize=(12.7, 8.15))
    grid = fig.add_gridspec(1, 4, left=.115, right=.995, bottom=.145, top=.92, wspace=.16)
    for i, p in enumerate(planes):
        pair = grid[i].subgridspec(5, 2, hspace=.06, wspace=.035)
        for r, label in enumerate(LABELS):
            for j in range(2):
                ax = fig.add_subplot(pair[r, j])
                field = p["modes"][:, j] * p["rms"][r, j]
                mesh, arrows, _ = draw_plane(ax, p, field, norm)
                ax.tick_params(labelbottom=r == 4, labelleft=i == j == 0)
                ax.text(.96, .96, f'{p["energy"][r,j]:.1f}%', transform=ax.transAxes,
                        ha="right", va="top", fontsize=8)
                if r == 0:
                    ax.set_title(f"Mode {j+1}", fontsize=9, pad=4)
                if i == j == 0:
                    ax.text(-.58, .50, label, ha="center", va="center", transform=ax.transAxes)
        box = grid[i].get_position(fig)
        fig.text((box.x0 + box.x1) / 2, .968, rf"$x/D={STATIONS[i]:g}$", ha="center", fontsize=12)
    fig.text(.073, .58, "$y/D$", rotation=90, ha="center")
    fig.text(.55, .108, "$z/D$", ha="center")
    legend(fig, ax, mesh, arrows, r"Streamwise modal velocity, $\sigma(a_j)\,\phi_{j,u}/U_\infty$")
    for ext in ("pdf", "png"):
        fig.savefig(output / f"transverse_pod_modes.{ext}", dpi=300)
    plt.close(fig)


def movie(planes, output):
    norm = scale(planes, True)
    fig, axes = plt.subplots(5, 4, figsize=(7.8, 8.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=.16, right=.985, bottom=.15, top=.90, wspace=.07, hspace=.07)
    artists = []
    for col, p in enumerate(planes):
        axes[0, col].set_title(rf"$x/D={STATIONS[col]:g}$")
        for row, ax in enumerate(axes[:, col]):
            fields = np.einsum("tm,cmzy->tczy", p["samples"][row], p["modes"])
            mesh, arrows, step = draw_plane(ax, p, fields[0], norm)
            artists.append((fields, mesh, arrows, step))
            if col == 0:
                ax.text(-.49, .5, LABELS[row], ha="center", va="center", transform=ax.transAxes)
    fig.text(.06, .52, "$y/D$", rotation=90, ha="center")
    fig.text(.55, .108, "$z/D$", ha="center")
    title = fig.text(.55, .97, "", ha="center", va="center", fontsize=12)
    fig.text(.55, .94, "Elapsed time within each independent recording", ha="center", fontsize=9)
    legend(fig, ax, mesh, arrows, r"Pair reconstruction, $u'_{1+2}/U_\infty$")
    writer = PillowWriter(fps=10)
    with writer.saving(fig, output / "transverse_pod_pair.gif", dpi=100):
        for i, t in enumerate(MOVIE_TIMES):
            title.set_text(f"Modes 1 + 2     $t={t:.3f}$ s")
            for fields, mesh, arrows, step in artists:
                u, v, w = fields[i]
                mesh.set_array(u.T)
                arrows.set_UVC(w[step], v[step])
            writer.grab_frame()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/pooled_pod_valid50_modes100"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    planes = load(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family":"serif", "mathtext.fontset":"stix", "pdf.fonttype":42,
                         "font.size":10, "xtick.labelsize":8, "ytick.labelsize":8}):
        paper(planes, args.output)
        movie(planes, args.output)


if __name__ == "__main__":
    main()
