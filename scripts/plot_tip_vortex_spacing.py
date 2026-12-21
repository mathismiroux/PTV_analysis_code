"""Plot nearest inter-blade filament spacing for the prescribed surging-rotor model."""
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


DIAMETER = 1.2
FREE_STREAM = CONVECTION = 4.0
TSR = 7.5
STROUHAL = 0.6
RELATIVE_SPEED = 0.1
OMEGA = TSR * FREE_STREAM / (DIAMETER / 2)
ROTOR_PERIOD = 2 * np.pi / OMEGA
SURGE_PERIOD = DIAMETER / (STROUHAL * FREE_STREAM)
AMPLITUDE_D = RELATIVE_SPEED / (2 * np.pi * STROUHAL)
OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "tip-vortex-model"


def nearest_distance(tree, vertices, points):
    """Project onto the segments on both sides of the nearest sampled vertex."""
    _, nearest = tree.query(points)
    starts = np.clip(np.column_stack((nearest - 1, nearest)), 0, len(vertices) - 2)
    edges = vertices[starts + 1] - vertices[starts]
    offsets = points[:, None, :] - vertices[starts]
    fraction = np.sum(offsets * edges, axis=2) / np.sum(edges**2, axis=2)
    residual = offsets - np.clip(fraction, 0, 1)[:, :, None] * edges
    return np.sqrt(np.min(np.sum(residual**2, axis=2), axis=1))


def spacing_at_time(time, stations, amplitude_d=AMPLITUDE_D, samples_per_turn=192,
                    surge_period=SURGE_PERIOD):
    """Return d/D at fixed lab-frame stations. Upstream stations have no filament."""
    count = int(np.ceil(time / ROTOR_PERIOD * samples_per_turn)) + 1
    release = np.linspace(0, time, count)
    axial = (CONVECTION / DIAMETER) * (time - release)
    axial += amplitude_d * np.sin(2 * np.pi * release / surge_period)
    angle = OMEGA * release
    vertices = np.column_stack((axial, 0.5 * np.cos(angle), 0.5 * np.sin(angle)))
    tree = cKDTree(vertices)

    present = (stations >= axial[-1] - 1e-12) & (stations <= axial[0] + 1e-12)
    x = stations[present]
    theta = OMEGA * np.interp(x, axial[::-1], release[::-1])
    # By threefold symmetry all blades give the same minimum. Rotate the query
    # into each neighbour's frame so both searches can use the same tree.
    distances = []
    for phase in (-2 * np.pi / 3, 2 * np.pi / 3):
        points = np.column_stack((x, 0.5 * np.cos(theta + phase), 0.5 * np.sin(theta + phase)))
        distances.append(nearest_distance(tree, vertices, points))
    result = np.full(stations.shape, np.nan)
    result[present] = np.minimum(*distances)
    return result


def main(compare=False):
    stations = np.linspace(0, 5, 501)
    phase = np.arange(360) / 360
    # At t=2 s the wake extends beyond 5D and both forcings cross zero downstream.
    fixed = spacing_at_time(2., stations, amplitude_d=0)
    frequencies = [1 / SURGE_PERIOD, 5.] if compare else [1 / SURGE_PERIOD]
    fig = plt.figure(figsize=(12.2 if compare else 10.4, 6.7), layout="constrained")
    grid = fig.add_gridspec(2, len(frequencies), height_ratios=(1.15, 1), hspace=0.10)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    heatmaps = []
    for column, frequency in enumerate(frequencies):
        ax = fig.add_subplot(grid[0, column])
        heatmaps.append(ax)
        stats = fig.add_subplot(grid[1, column], sharex=ax)
        period = 1 / frequency
        st = frequency * DIAMETER / FREE_STREAM
        amplitude = RELATIVE_SPEED / (2 * np.pi * st)
        spacing = np.array([spacing_at_time(2 + p * period, stations, amplitude, surge_period=period)
                            for p in phase])
        minimum, mean, maximum = (fn(spacing, axis=0) for fn in (np.nanmin, np.nanmean, np.nanmax))
        field = ax.pcolormesh(stations, phase, spacing, shading="nearest", cmap=cmap,
                              vmin=0.124, vmax=0.153, rasterized=True)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.tick_params(labelbottom=False)
        ax.set_title(f"{frequency:g} Hz surge  ·  St = {st:g}  ·  period {period:g} s", loc="left")
        stats.fill_between(stations, minimum, maximum, color="#a6d9cd", label="Cycle min–max")
        stats.plot(stations, mean, color="#137460", linewidth=2.1, label="Cycle mean")
        stats.plot(stations, fixed, "--", color="#3f4754", linewidth=1.4, label="Fixed turbine")
        stats.set(xlim=(0, 5), ylim=(0.122, 0.160), xlabel="Downstream distance  x/D")
        stats.yaxis.set_major_locator(MultipleLocator(0.01))
        stats.xaxis.set_major_locator(MultipleLocator(1 if compare else 0.5))
        stats.set_axisbelow(True)
        stats.grid(axis="y", alpha=.22)
        if column == 0:
            ax.set_ylabel("Surge phase (cycles)")
            stats.set_ylabel("Nearest spacing  d/D")
            stats.legend(loc="upper right", ncol=3, frameon=False, fontsize=9)
        for axis in (ax, stats):
            axis.spines[["top", "right"]].set_visible(False)
        for x in (0, .1, .2, 1, 3, 5):
            i = np.argmin(abs(stations - x))
            print(f"{frequency:g} Hz, x/D={x:g}: min={minimum[i]:.6f}  mean={mean[i]:.6f}  "
                  f"max={maximum[i]:.6f}  fixed={fixed[i]:.6f}")
    fig.colorbar(field, ax=heatmaps, label="Nearest spacing  d/D", pad=.02, aspect=32)
    fig.suptitle("Nearest distance between tip-vortex centrelines", fontsize=17, weight="medium")
    fig.supxlabel("TSR 7.5   ·   Peak surge speed 0.10 U∞   ·   Constant convection at U∞\n"
                  "Phase 0: rotor crosses x = 0 moving downstream. Grey: station upstream of rotor; excluded from statistics.",
                  fontsize=9, color="#424951")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    filename = "tip-vortex-spacing-2hz-5hz.png" if compare else "tip-vortex-spacing.png"
    fig.savefig(OUTPUT / filename, dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="compare 2 Hz and 5 Hz at fixed peak surge speed")
    main(parser.parse_args().compare)
