"""Plot physical modal energy and its fraction of each case's full energy."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES = ("Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF")
LABELS = ("Static", "Surge LF", "Surge HF", "Pitch LF", "Pitch HF")
STATIONS = (1, 1.625, 2.25, 3.5, 4.75)


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    energies, totals, rows = [], [], []
    for station in STATIONS:
        e, t = [], []
        with h5py.File(root / f"volume_{station:g}D" / "pod.h5") as f:
            for case in CASES:
                g = f["cases"][case]
                energy = g["modal_variance"][:] / 2
                total = json.loads(g.attrs["metadata_json"])["total_fluctuation_energy"]
                np.testing.assert_allclose(
                    energy / total, g["energy_fraction"][:], rtol=1e-8, atol=1e-12
                )
                assert total > 0 and np.all(energy >= 0)
                assert energy.sum() <= total * (1 + 1e-8)
                e.append(energy)
                t.append(total)
                for j, value in enumerate(energy, 1):
                    rows.append(dict(volume_D=station, case=case, mode=j,
                                     modal_energy_m2_s2=float(value),
                                     full_case_energy_m2_s2=total,
                                     percent_full_case_energy=100 * value / total))
        energies.append(e)
        totals.append(t)
    energies = np.array(energies)
    totals = np.array(totals)
    relative = 100 * energies / totals[..., None]
    with (out / "modal_energy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none"})
    for count in (30, energies.shape[-1]):
        fig, axes = plt.subplots(5, 2, figsize=(17, 12), layout="constrained")
        for col, (values, title, unit) in enumerate((
            (energies, "Absolute modal energy", r"$E_j=\mathrm{Var}(a_j)/2$  (m$^2$ s$^{-2}$)"),
            (relative, "Relative to this case's full fluctuation energy",
             r"$100\,E_j/E_{\mathrm{total,\,case,\,volume}}$  (%)"),
        )):
            maximum = float(values.max())
            for i, station in enumerate(STATIONS):
                ax = axes[i, col]
                im = ax.imshow(values[i, :, :count], aspect="auto", cmap="magma",
                               vmin=0, vmax=maximum,
                               extent=(.5, count + .5, 4.5, -.5), interpolation="nearest")
                ax.set(yticks=range(5), yticklabels=LABELS,
                       title=f"{station:g}D", xlabel="Shared mode within this volume")
                ax.set_xticks([1] + list(range(5 if count == 30 else 10, count + 1,
                                             5 if count == 30 else 10)))
                if i == 0:
                    ax.set_title(f"{title}\n{station:g}D", fontsize=12)
            fig.colorbar(im, ax=axes[:, col], location="bottom", shrink=.9,
                         pad=.025, label=unit)
        fig.suptitle(
            f"Case-dependent modal energy — first {count} shared modes\n"
            "One common basis per volume; independent bases between volumes",
            fontsize=15,
        )
        for extension in ("png", "pdf", "svg"):
            fig.savefig(out / f"modal_energy_absolute_relative_{count}modes.{extension}",
                        dpi=200, bbox_inches="tight")
        plt.close(fig)
    (out / "README.md").write_text(
        "# Absolute and case-normalized modal energy\n\n"
        "Each volume has five rows: Static, Surge LF, Surge HF, Pitch LF, Pitch HF. "
        "The left column shows E_j = Var(a_j)/2 in m²/s². With the existing "
        "volume-normalized spatial weights, this is volume-averaged fluctuation "
        "kinetic energy per unit mass, not energy in joules.\n\n"
        "The right column shows 100 E_j / E_total for the same case and volume. "
        "For example, Pitch LF at 1D uses the full Pitch LF fluctuation energy at 1D. "
        "The denominator includes energy beyond the saved 100 modes; it is not "
        "the sum of the displayed modes. Means were subtracted separately per case, "
        "so mean-flow kinetic energy is excluded.\n\n"
        "Each column has a single linear color scale across all cases and volumes. "
        "Values are modal energies themselves, without Static subtraction. "
        "The first-30 and all-100 versions use identical scales. Mode identities "
        "are shared across cases within each volume only.\n\n"
        "Source: ../pooled_pod_valid50_modes100 (50% completeness common masks). "
        "All 2,500 entries and their denominators are saved in modal_energy.csv. "
        "Computed fractions were checked against the original POD energy_fraction datasets.\n\n"
        "Reproduce from the repository root:\n\n"
        "```powershell\n"
        "python scripts/plot_case_modal_energy.py --root outputs/pooled_pod_valid50_modes100 "
        "--output outputs/pooled_pod_case_modal_energy\n"
        "```\n",
        encoding="utf-8",
    )
    print(f"Saved figures and {len(rows)} modal energies to {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
