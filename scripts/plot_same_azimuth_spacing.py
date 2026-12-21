"""Axial gaps and fixed-probe passage intervals for successive blades at top azimuth."""
import matplotlib
import numpy as np

from plot_tip_vortex_spacing import (
    CONVECTION, DIAMETER, FREE_STREAM, OUTPUT, RELATIVE_SPEED, ROTOR_PERIOD,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator


def main():
    blade_interval = ROTOR_PERIOD / 3
    release = np.arange(61) * blade_interval  # 20 revolutions, first blade starts at the top
    reference = CONVECTION * blade_interval / DIAMETER
    probe_x = 1.0  # x/D from the mean rotor plane
    window = (1.90, 2.50)
    colors = Normalize(.125, .154)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), layout="constrained")
    for column, frequency in enumerate((2., 5.)):
        upper, lower = axes[:, column]
        amplitude = RELATIVE_SPEED * FREE_STREAM / (2 * np.pi * frequency)
        rotor_x = amplitude * np.sin(2 * np.pi * frequency * release)
        # A pair exists once the second blade has passed the chosen azimuth.
        gaps = (CONVECTION * blade_interval - np.diff(rotor_x)) / DIAMETER
        probe_time = release + (probe_x * DIAMETER - rotor_x) / CONVECTION
        np.testing.assert_allclose(np.diff(probe_time), gaps * DIAMETER / CONVECTION)
        # Each line follows the second member of one pair from release to x/D=5.
        far_time = release[1:] + (5 * DIAMETER - rotor_x[1:]) / CONVECTION
        start = np.column_stack((rotor_x[1:] / DIAMETER, release[1:]))
        stop = np.column_stack((np.full_like(far_time, 5.), far_time))
        lines = LineCollection(np.stack((start, stop), axis=1), array=gaps,
                               cmap="viridis", norm=colors, linewidths=2.2)
        upper.add_collection(lines)
        upper.axvline(probe_x, color="#424951", ls=":", lw=1.2)
        upper.set(xlim=(0, 5), ylim=window, xlabel="Downstream distance  x/D",
                  title=f"{frequency:g} Hz surge   ·   St = {frequency * DIAMETER / FREE_STREAM:g}")
        upper.yaxis.set_major_locator(MultipleLocator(.2))
        interval = 1000 * np.diff(probe_time)
        lower.axhline(1000 * blade_interval, ls="--", color="#647080", lw=1, label="Fixed turbine")
        lower.scatter(probe_time[1:], interval, c=gaps, norm=colors, cmap="viridis",
                      edgecolor="#353b41", linewidth=.45, s=35, zorder=3)
        lower.set(xlim=window, ylim=(36, 48), xlabel="Time of second passage at x/D = 1 (s)")
        lower.xaxis.set_major_locator(MultipleLocator(.1))
        lower.grid(axis="y", alpha=.18)
        if column == 0:
            upper.set_ylabel("Time (s)")
            lower.set_ylabel("Time between passages (ms)")
            lower.legend(loc="upper left", frameon=False, fontsize=9)
        for ax in (upper, lower):
            ax.spines[["top", "right"]].set_visible(False)
        swing = 2 * amplitude * np.sin(np.pi * frequency * blade_interval) / DIAMETER
        print(f"{frequency:g} Hz: full-phase axial gap = {reference:.7f} ± {swing:.7f} D")

    fig.colorbar(lines, ax=axes[0, :], label="Axial gap  Δx/D", pad=.02, aspect=32)
    fig.suptitle("Spacing between successive tip vortices at the top azimuth", fontsize=16)
    fig.supxlabel("Each coloured track follows the trailing member of one pair. "
                  "Dots show consecutive passages at the 1D probe.\n"
                  "TSR 7.5   ·   Peak platform speed 0.4 m/s   ·   Convection speed 4 m/s",
                  fontsize=9, color="#424951")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "same-azimuth-vortex-spacing.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
