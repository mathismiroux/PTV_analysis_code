"""Minimum same-azimuth axial gap over the relative blade–surge phase."""

import numpy as np

from plot_tip_vortex_spacing import CONVECTION, DIAMETER, FREE_STREAM, OUTPUT, RELATIVE_SPEED
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROTOR_HZ = 8.0  # Nominal experimental 1P; three blade passages per revolution.
BLADE_PASS_HZ = 3 * ROTOR_HZ
ST_3P = BLADE_PASS_HZ * DIAMETER / FREE_STREAM


def minimum_gap_ratio(st):
    """Use a stationary platform at St=0 and fixed peak surge speed for St>0."""
    st = np.asarray(st)
    forced = 1 - RELATIVE_SPEED * FREE_STREAM / CONVECTION * np.abs(np.sinc(st / ST_3P))
    return np.where(st == 0, 1., forced)


def main():
    fig, ax = plt.subplots(figsize=(10.2, 5.7), layout="constrained")
    st = np.unique(np.r_[np.linspace(0.001, 10.8, 1600), ST_3P])
    ax.plot(st, minimum_gap_ratio(st), lw=2.6, color="#155b70")
    ax.axhline(1, color="#68747a", lw=1, ls="--")
    ax.scatter(0, minimum_gap_ratio(0), color="#314152", s=48, clip_on=False, zorder=5)
    ax.text(.18, 1.0015, "Static turbine (zero surge speed)", color="#45525a", fontsize=9)
    limit = 1 - RELATIVE_SPEED * FREE_STREAM / CONVECTION
    ax.scatter(0, limit, facecolor="white", edgecolor="#155b70", linewidth=1.6,
               s=46, clip_on=False, zorder=5)
    ax.annotate("Low-frequency limit at fixed peak speed", xy=(0, limit),
                xytext=(.48, .891), color="#155b70", fontsize=9,
                arrowprops=dict(arrowstyle="-", color="#155b70", lw=.9, shrinkB=4))
    ax.set(xlim=(0, 10.8), ylim=(.888, 1.009),
           xlabel=r"Platform Strouhal number   $St=f_s D/U_\infty$",
           ylabel=r"Minimum axial gap relative to fixed turbine   $g_{\min}/g_0$")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(.02))
    ax.grid(axis="y", color="#e0e5e6", lw=.8)
    ax.set_axisbelow(True)
    top = ax.secondary_xaxis("top", functions=(lambda s: s*FREE_STREAM/DIAMETER,
                                                lambda f: f*DIAMETER/FREE_STREAM))
    top.set_xlabel("Platform frequency (Hz)")
    top.xaxis.set_major_locator(MultipleLocator(5))
    ax.spines["right"].set_visible(False)

    landmarks = [
        (.3, "Wake resonance reference", "D", "#875c86", (.22, .968)),
        (.6, "Tested", "o", "#be581c", (1.3, .945)),
        (1.5, "Tested", "o", "#be581c", (1.9, .931)),
        (ST_3P / 3, "1P", "s", "#314152", (3.15, .905)),
        (ST_3P, "3P", "s", "#314152", (8.0, 1.0045)),
    ]
    for value, label, marker, color, position in landmarks:
        ratio = minimum_gap_ratio(value)
        frequency = value * FREE_STREAM / DIAMETER
        ax.scatter(value, ratio, s=48, marker=marker, facecolor=color,
                   edgecolor="white", linewidth=.8, zorder=4)
        ax.annotate(f"{label}\nSt {value:g}  ·  {frequency:g} Hz", xy=(value, ratio),
                    xytext=position, ha="left", va="center", color=color, fontsize=9.5,
                    arrowprops=dict(arrowstyle="-", color=color, lw=.9, shrinkB=4))
        print(f"St={value:g}, f={frequency:g} Hz, minimum gap / fixed gap={ratio:.6f}")

    fig.suptitle("Minimum axial gap between successive tip vortices at the same azimuth",
                 fontsize=16)
    fig.supxlabel("Three blades  ·  1P = 8 Hz  ·  Peak surge speed for St > 0 = 0.4 m/s  ·  "
                  "Convection speed = 4 m/s  ·  Fixed-turbine gap = 166.7 mm",
                  fontsize=9, color="#45525a")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "same-azimuth-gap-vs-strouhal.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
