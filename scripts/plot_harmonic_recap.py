"""Compare LF/HF harmonic amplitudes using one shared color scale."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import plot_harmonic_amplitude_z0 as harmonic

np = harmonic.np
plt = harmonic.plt
CASES = (("SurgeLF", "Surge LF", 2), ("PitchLF", "Pitch LF", 2),
         ("SurgeHF", "Surge HF", 5), ("PitchHF", "Pitch HF", 5))


def load_cases(args):
    groups = {case: [] for case, _, _ in CASES}
    expected = {case.casefold(): (case, frequency) for case, _, frequency in CASES}
    for path in harmonic.discover_phase_average_files(args.root):
        frequency = harmonic.filename_frequency(path)
        if frequency not in (2, 5):
            continue
        with harmonic.PhaseAverageVolume(path) as volume:
            label = harmonic.label_for_path(path, volume)
            case, _, distance = harmonic.parse_case_distance(label)
            key = re.sub(r"[\s_-]", "", case).casefold()
            if key not in expected:
                case, _, distance = harmonic.parse_case_distance(path.parent.name)
                key = re.sub(r"[\s_-]", "", case).casefold()
            if key not in expected or frequency != expected[key][1]:
                continue
            if distance is not None and any(
                np.isclose(distance, value, rtol=0, atol=1e-9)
                for value in args.exclude_distance
            ):
                continue
            stored = volume._file.attrs.get("frequency_hz")
            if stored is not None and not np.isclose(float(stored), frequency):
                raise SystemExit(f"Frequency metadata disagrees with filename: {path} ({stored} Hz)")
        plane = harmonic.load_harmonic_plane(
            path, "z", args.plane_value, args.component, "amplitude", args.min_valid_fraction,
        )
        if args.min_r2 is not None:
            plane = harmonic.apply_r2_mask(plane, args.component, args.min_r2)
        groups[expected[key][0]].append(plane)
    for case, _, frequency in CASES:
        if not groups[case]:
            raise SystemExit(f"No selected {case} phase_average_{frequency}Hz.nc files found in {args.root}")
        distances = [plane.distance_value for plane in groups[case]]
        if len(set(distances)) != len(distances):
            raise SystemExit(f"Duplicate distances for {case}; use a root with one volume per distance")
    return groups


def plot_recap(args, groups):
    planes = [plane for group in groups.values() for plane in group]
    finite = [plane.values[np.isfinite(plane.values)] for plane in planes]
    maximum = max((float(values.max()) for values in finite if values.size), default=0.0)
    vmin, vmax = (0.0, maximum if maximum > 0 else 1.0) if args.vmin is None else (args.vmin, args.vmax)
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True, sharey=True, constrained_layout=True)
    rows = []
    for ax, (case, label, frequency) in zip(axes, CASES):
        case_rows = harmonic.plot_harmonic_composite(
            groups[case], args.component, "amplitude", args.plane_value,
            args.output, args.cmap, vmin, vmax, f"{label} ({frequency} Hz)", args.dpi,
            rotor_diameter=args.rotor_diameter, ax=ax, add_colorbar=False,
        )
        for row in case_rows:
            row.update(recap_case=case, frequency_hz=frequency,
                       min_valid_fraction=args.min_valid_fraction, rotor_diameter=args.rotor_diameter)
        rows.extend(case_rows)
        ax.set_title("")
        st = args.st_lf if case.endswith("LF") else args.st_hf
        case_label = case[:-2] + "\n" + rf"$St={st:g}$"
        ax.text(-0.12, 0.5, case_label, transform=ax.transAxes,
                ha="right", va="center", fontsize=11)
        ax.set_xlabel("")
    axes[-1].set_xlabel("$x/D$")
    axes[-1].set_xlim(min(p.horizontal.min() for p in planes) / args.rotor_diameter,
                      max(p.horizontal.max() for p in planes) / args.rotor_diameter)
    axes[-1].set_ylim(min(p.vertical.min() for p in planes) / args.rotor_diameter,
                      max(p.vertical.max() for p in planes) / args.rotor_diameter)
    fig.colorbar(axes[0].images[0], ax=list(axes), label=harmonic.colorbar_label(args.component, "amplitude"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--harmonic-component", "--component", dest="component", choices=("u", "v", "w"), default="u")
    parser.add_argument("--plane-value", type=float, default=0.0)
    parser.add_argument("--rotor-diameter", type=float, default=1200.0)
    parser.add_argument("--st-lf", type=float, default=0.6, help="Strouhal number for LF labels")
    parser.add_argument("--st-hf", type=float, default=1.5, help="Strouhal number for HF labels")
    parser.add_argument("--min-r2", type=float, default=0.90)
    parser.add_argument("--no-r2-filter", action="store_true")
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument("--exclude-distance", type=float, nargs="+", default=[1.625])
    parser.add_argument("--include-all-distances", action="store_true")
    parser.add_argument("--cmap", default="magma")
    parser.add_argument("--vmin", type=float)
    parser.add_argument("--vmax", type=float)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--output", type=Path, default=Path("outputs/figures/harmonic_recap.png"))
    args = parser.parse_args()
    if not np.isfinite(args.rotor_diameter) or args.rotor_diameter <= 0:
        parser.error("--rotor-diameter must be finite and positive")
    for name in ("min_r2", "min_valid_fraction"):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    harmonic.color_limits_for_values([], "amplitude", args.vmin, args.vmax)
    if args.no_r2_filter:
        args.min_r2 = None
    if args.include_all_distances:
        args.exclude_distance = []
    plot_recap(args, load_cases(args))
    print(f"Saved recap: {args.output.resolve()}")
    print(f"Saved manifest: {args.output.with_suffix('.csv').resolve()}")


if __name__ == "__main__":
    main()
