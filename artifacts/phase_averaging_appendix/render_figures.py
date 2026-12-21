"""Render the three Appendix D figures from the archived probe statistics."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
data = here.parents[1] / "outputs/phase_amplitude_reliability/revised"
plt.rcParams.update({"font.size": 9, "font.family": "serif", "text.usetex": True,
                     "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}"})
locations = ["Core", "Shear layer", "Outside shear layer"]
colors = dict(u="#0072B2", v="#D55E00", w="#009E73")
waves, scores, amps, cycles = [pd.read_csv(data / (name + ".csv")) for name in
    ["harmonic_oscillations", "harmonic_fit_r2", "amplitude_summary", "cycle_sensitivity"]]

def panels(rows, height, bottom):
    fig, axes = plt.subplots(rows, 3, figsize=(6.75, height), squeeze=False,
                             sharey=True, sharex=True)
    fig.subplots_adjust(left=.092, right=.985, bottom=bottom, top=1-.23/height,
                        wspace=.16, hspace=.30)
    for i, ax in enumerate(axes.flat):
        name = locations[i % 3] if i < 3 else ""
        ax.set_title(r"\textbf{(" + chr(97+i) + ")} " + name, loc="left", fontsize=9, pad=4)
        ax.set_box_aspect((2.45*(.895-.31))/(5.18*(.985-.145)/2.36))
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    return fig, axes

def save(fig, name):
    fig.savefig(here / "figures" / (name + ".pdf"))
    plt.close(fig)

wavefig, wax = panels(1, 2.45, .29)
ampfig, aax = panels(1, 2.45, .29)
cycfig, cax = panels(3, 5.85, .105)
for col, loc in enumerate(locations):
    for row, (comp, color) in enumerate(colors.items()):
        def pick(frame):
            return frame[(frame.location == loc) & (frame.source_component == comp)]
        wave = pick(waves)
        def design(phi):
            rad = np.deg2rad(phi)
            return np.column_stack([np.ones_like(rad), np.cos(rad), np.sin(rad)])
        coeff = np.linalg.lstsq(design(wave.phase_deg), wave.harmonic_over_Uref, rcond=None)[0]
        np.testing.assert_allclose(design(wave.phase_deg) @ coeff, wave.harmonic_over_Uref, atol=1e-12)
        ax = wax[0,col]
        ax.plot(wave.phase_deg, wave.mean_over_Uref, "o", ms=2.3, color=color)
        phase = np.linspace(0,360,361)
        ax.plot(phase, design(phase) @ coeff, "--", lw=.85, color=color)
        stat = pick(scores).iloc[0].r2
        ax.text(.05 + .32*row, -.48, rf"${comp}$: {stat:.2f}", color=color, transform=ax.transAxes, ha="left", fontsize=8)
        ax.set(xlim=(0,360), xticks=[0,90,180,270,360], xlabel=r"Phase [$^\circ$]")
        summary = pick(amps).sort_values("block_cycles")
        amp = summary.iloc[0].amplitude_over_Uref
        ax = aax[0,col]
        for j, entry in enumerate(summary.itertuples()):
            ax.errorbar(row + (j-1)*.18, amp, yerr=[[amp-entry.lower95],[entry.upper95-amp]],
                        fmt=["o","s","^"][j], ms=3, color=color, capsize=2, lw=.8)
        ax.plot(row+.34, summary.iloc[0].original_only_amplitude/4, "x", color=color, ms=4)
        ax.set(xticks=[0,1,2], xticklabels=[r"$u$",r"$v$",r"$w$"], xlim=(-.48,2.55), ylim=(0,.25))
        s = pick(cycles).sort_values("cycles")
        ax = cax[row,col]
        ax.fill_between(s.cycles, s.subset_p05, s.subset_p95, color=color, alpha=.19, linewidth=0)
        ax.plot(s.cycles, s.subset_median, color=color, lw=1)
        ax.plot(s.cycles, s.chronological_amplitude, "--", color=".2", lw=.85)
        ax.axhline(amp, ls=":", lw=1, color=color)
        ax.set(xlim=(3,20), xticks=[4,8,12,16,20], ylim=(0,.25))
        if col == 0:
            ax.set_ylabel(rf"$A_{comp}/U_\infty$")
        if row == 2:
            ax.set_xlabel("Number of cycles")
wax[0,0].set_ylabel(r"$\langle u_i\rangle_\phi/U_\infty$")
aax[0,0].set_ylabel(r"$A_q/U_\infty$")
from matplotlib.lines import Line2D
ampfig.legend([Line2D([], [], marker=m, ls="none", color=".2", ms=4) for m in "os^x"],
              ["1-cycle blocks","2-cycle blocks","4-cycle blocks","Filled samples excluded"],
              loc="lower center", ncol=4, handlelength=1, columnspacing=.9, frameon=False)
for fig, name in [(wavefig,"phase_waveforms"),(ampfig,"phase_uncertainty"),(cycfig,"phase_cycle_count")]:
    save(fig,name)
