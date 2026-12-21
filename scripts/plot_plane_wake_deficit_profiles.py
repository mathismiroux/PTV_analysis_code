from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import datetime, timezone
from dataclasses import dataclass
from math import ceil
from pathlib import Path
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plot_integrated_wake_deficit import case_order
from scripts.plot_radial_wake_deficit import combined_case_label

from ptv_flow.validity import INVALID_SAMPLE_MODES, valid_component_samples
from scripts.plot_mean_wake_z0 import (
    discover_mean_files,
    nearest_index,
    parse_case_distance,
    require_new_output_folder,
)


@dataclass(frozen=True)
class PlaneWakeProfile:
    case_key: str
    distance_label: str
    distance_value: float | None
    source_label: str
    path: Path
    plane_axis: str
    plane_requested: float
    plane_used: float
    x_used: float
    profile_coordinate: np.ndarray
    profile_coordinate_over_d: np.ndarray
    wake_deficit: np.ndarray
    valid: np.ndarray
    x_fraction: float | None = None
    x_requested: float | None = None


def _infer_u_inf(h5: h5py.File, explicit_u_inf: float | None) -> float:
    if explicit_u_inf is not None:
        return explicit_u_inf
    if "u_inf" not in h5.attrs:
        raise ValueError("Missing u_inf metadata; pass --u-inf explicitly")
    return float(h5.attrs["u_inf"])


def _center_x_index(x: np.ndarray) -> int:
    return nearest_index(x, 0.5 * (float(np.nanmin(x)) + float(np.nanmax(x))))


def _profile_from_plane(
    h5: h5py.File,
    plane_axis: str,
    plane_value: float,
    x_value: float | None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    x = h5["x"][:].astype(np.float64)
    y = h5["y"][:].astype(np.float64)
    z = h5["z"][:].astype(np.float64)
    u = h5["u_mean"][:].astype(np.float64)

    x_index = _center_x_index(x) if x_value is None else nearest_index(x, x_value)
    if plane_axis == "z":
        plane_index = nearest_index(z, plane_value)
        return y, u[plane_index, :, x_index], float(z[plane_index]), float(x[x_index])
    if plane_axis == "y":
        plane_index = nearest_index(y, plane_value)
        return z, u[:, plane_index, x_index], float(y[plane_index]), float(x[x_index])
    raise ValueError("plane_axis must be 'z' or 'y'")


def load_plane_wake_profile(
    path: Path,
    plane_axis: str,
    plane_value: float,
    axis_coordinate: float,
    rotor_diameter: float,
    invalid_samples: str,
    u_inf: float | None,
    x_value: float | None = None,
    x_fraction: float | None = None,
) -> PlaneWakeProfile:
    with h5py.File(path, "r") as h5:
        label = str(h5.attrs.get("label", path.parent.name))
        case_key, distance_label, distance_value = parse_case_distance(label)
        free_stream = _infer_u_inf(h5, u_inf)
        if x_fraction is not None:
            if x_value is not None:
                raise ValueError("Use x_value or x_fraction, not both")
            if not 0 <= x_fraction <= 1:
                raise ValueError("x_fraction must be in [0, 1]")
            x = h5["x"][:]
            x_value = float(x.min()) + x_fraction * float(x.max() - x.min())
        coordinate, u_profile, plane_used, x_used = _profile_from_plane(
            h5,
            plane_axis=plane_axis,
            plane_value=plane_value,
            x_value=x_value,
        )

    valid = valid_component_samples(u_profile, invalid_samples) & np.isfinite(u_profile)
    wake_deficit = (free_stream - u_profile) / free_stream
    wake_deficit[~valid] = np.nan
    coordinate_over_d = (coordinate - axis_coordinate) / rotor_diameter
    return PlaneWakeProfile(
        case_key=case_key,
        distance_label=distance_label,
        distance_value=distance_value,
        source_label=label,
        path=path,
        plane_axis=plane_axis,
        plane_requested=plane_value,
        plane_used=plane_used,
        x_used=x_used,
        profile_coordinate=coordinate,
        profile_coordinate_over_d=coordinate_over_d,
        wake_deficit=wake_deficit,
        valid=valid,
        x_fraction=x_fraction,
        x_requested=x_value,
    )


def group_profiles_by_distance(
    profiles: list[PlaneWakeProfile],
) -> dict[str, list[PlaneWakeProfile]]:
    groups: dict[str, list[PlaneWakeProfile]] = {}
    for profile in profiles:
        groups.setdefault(profile.distance_label, []).append(profile)
    return {
        key: sorted(items, key=lambda item: (case_order(item.case_key), item.source_label))
        for key, items in sorted(
            groups.items(),
            key=lambda item: (
                float("inf")
                if item[1][0].distance_value is None
                else item[1][0].distance_value,
                item[0],
            ),
        )
    }


def load_radial_run_profiles(
    run_path: Path, two_planes: bool = False, x_value: float | None = None,
    exclude_1_625d: bool = False,
) -> tuple[list[PlaneWakeProfile], float, dict, Path]:
    """Read saved radial means, without accessing the original velocity volumes."""
    if run_path.is_dir():
        candidates = sorted(run_path.glob("radial_wake_deficit_run*.json"))
        if len(candidates) != 1:
            raise ValueError("Pass a specific radial run JSON when the folder contains zero or multiple run manifests")
        run_path = candidates[0]
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise ValueError("The radial run must have status 'complete'")
    diameter = float(run["options"]["rotor_diameter"])
    labels = {item["path"]: item["label"] for item in run["inputs"]}
    profiles = []
    for output in run["outputs"]:
        # Prefer adjacent artifacts so that a saved run folder can be moved.
        stored_path = Path(output["data_csv"])
        csv_path = run_path.parent / stored_path.name
        if not csv_path.exists():
            csv_path = stored_path
        grouped = {}
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                label = row.get("source_label") or labels[row["source_path"]]
                grouped.setdefault((row["case_key"], label), []).append(row)
        for (case_key, label), records in grouped.items():
            _, distance_label, distance = parse_case_distance(label)
            if exclude_1_625d and distance is not None and np.isclose(distance, 1.625):
                continue
            x = np.array(sorted({float(row["x_over_d"]) * diameter for row in records}))
            for fraction in ((1 / 3, 2 / 3) if two_planes else (None,)):
                requested = (float(x.min() + (x.max() - x.min()) * fraction)
                             if fraction is not None else
                             float((x.min() + x.max()) / 2) if x_value is None else x_value)
                used = float(x[nearest_index(x, requested)])
                selected = sorted((row for row in records
                                   if float(row["x_over_d"]) * diameter == used),
                                  key=lambda row: float(row["r_over_d"]))
                radius = np.array([float(row["r_over_d"]) for row in selected])
                deficit = np.array([float(row.get("case_deficit", row.get("wake_deficit")))
                                    for row in selected])
                # Preserve the original plot's overlap mask as well as missing bins.
                for index, row in enumerate(selected):
                    if (row.get("masked_as_downstream_overlap", "").lower() == "true"
                            or ("plotted_value" in row and not np.isfinite(float(row["plotted_value"])))):
                        deficit[index] = np.nan
                profiles.append(PlaneWakeProfile(
                    case_key, distance_label, distance, label, csv_path,
                    "radial", np.nan, np.nan, used, radius * diameter, radius,
                    deficit, np.isfinite(deficit), fraction, requested))
    if not profiles:
        raise ValueError("No radial profiles found in the selected run")
    return profiles, diameter, run, run_path


def _case_style(case_key: str, index: int) -> dict[str, object]:
    index = case_order(case_key)[0] if case_order(case_key)[0] < 5 else index
    colors = [
        "black",
        "#2f6bff",
        "#ff2f6b",
        "#00a676",
        "#f28e2b",
        "#7f3c8d",
    ]
    linestyles = ["-", "-", "--", "-.", ":"]
    return {
        "color": colors[index % len(colors)],
        "linestyle": linestyles[(index // len(colors)) % len(linestyles)],
        "linewidth": 1.6,
    }


def plot_profile_grid(
    profiles: list[PlaneWakeProfile],
    output_folder: Path,
    plane_axis: str,
    plane_value: float,
    axis_coordinate: float,
    rotor_diameter: float,
    invalid_samples: str,
    two_planes: bool = False,
    st_lf: float = 0.6,
    st_hf: float = 1.5,
) -> Path:
    distance_groups = group_profiles_by_distance(profiles)
    case_keys = sorted({profile.case_key for profile in profiles}, key=case_order)
    style_by_case = {
        case_key: _case_style(case_key, index) for index, case_key in enumerate(case_keys)
    }
    finite_arrays = [
        profile.wake_deficit[np.isfinite(profile.wake_deficit)]
        for profile in profiles
        if np.isfinite(profile.wake_deficit).any()
    ]
    if not finite_arrays:
        raise ValueError("No finite wake-deficit values found")
    finite_values = np.concatenate(finite_arrays)
    xmin = float(np.nanpercentile(finite_values, 1.0))
    xmax = float(np.nanpercentile(finite_values, 99.0))
    margin = 0.08 * max(xmax - xmin, 1e-12)
    xmin -= margin
    xmax += margin

    if two_planes:
        columns = len(distance_groups)
        rows = 2
        panels = [(distance, [p for p in items if p.x_fraction == fraction], fraction)
                  for fraction in (1 / 3, 2 / 3) for distance, items in distance_groups.items()]
    else:
        columns = min(4, len(distance_groups))
        rows = ceil(len(distance_groups) / columns)
        panels = [(distance, items, None) for distance, items in distance_groups.items()]
    # Static is first within each panel; use its sampled x for the shared label.
    # If static is absent, use the first available case and retain per-case x in CSV.
    panels.sort(key=lambda panel: panel[1][0].x_used / rotor_diameter)
    panel_count = len(panels)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.0 * columns, 3.2 * rows),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes).ravel()
    data_rows = []
    manifest_rows = []

    for panel_index, (ax, (distance_label, items, fraction)) in enumerate(zip(axes_array, panels)):
        panel_x_over_d = items[0].x_used / rotor_diameter
        for profile in items:
            ax.plot(
                profile.wake_deficit,
                profile.profile_coordinate_over_d,
                label=combined_case_label(profile.case_key, st_lf, st_hf).replace("\n", ", "),
                **style_by_case[profile.case_key],
            )
            manifest_rows.append(
                {
                    "case_key": profile.case_key,
                    "source_label": profile.source_label,
                    "distance_label": profile.distance_label,
                    "panel_index": panel_index,
                    "panel_x_over_d": panel_x_over_d,
                    "x_over_d": profile.x_used / rotor_diameter,
                    "plane_axis": profile.plane_axis,
                    "plane_requested": profile.plane_requested,
                    "plane_used": profile.plane_used,
                    "x_used": profile.x_used,
                    "x_fraction": profile.x_fraction,
                    "x_requested": profile.x_requested,
                    "axis_coordinate": axis_coordinate,
                    "rotor_diameter": rotor_diameter,
                    "invalid_samples": invalid_samples,
                    "valid_points": int(np.isfinite(profile.wake_deficit).sum()),
                    "path": str(profile.path),
                }
            )
            for coordinate, coordinate_over_d, deficit, valid in zip(
                profile.profile_coordinate,
                profile.profile_coordinate_over_d,
                profile.wake_deficit,
                profile.valid,
            ):
                data_rows.append(
                    {
                        "case_key": profile.case_key,
                        "source_label": profile.source_label,
                        "distance_label": profile.distance_label,
                        "coordinate": float(coordinate),
                        "coordinate_over_d": float(coordinate_over_d),
                        "wake_deficit": deficit,
                        "valid": bool(valid),
                        "plane_used": profile.plane_used,
                        "x_used": profile.x_used,
                    "x_fraction": profile.x_fraction,
                    "x_requested": profile.x_requested,
                    }
                )
        ax.axhline(0.0, color="0.45", linestyle="--", linewidth=0.8, zorder=0)
        if plane_axis == "radial":
            ax.axhline(0.5, color="black", linestyle="--", linewidth=1.0, zorder=6)
        ax.axvline(0.0, color="0.45", linestyle=":", linewidth=0.8, zorder=0)
        ax.grid(True, color="0.75", linewidth=0.55, alpha=0.75)
        ax.set_title(rf"$x/D={panel_x_over_d:.2f}$")
        ax.set_xlim(xmin, xmax)

    for ax in axes_array[panel_count:]:
        ax.axis("off")

    label_axis = "r" if plane_axis == "radial" else "y" if plane_axis == "z" else "z"
    for ax in axes_array[:panel_count]:
        ax.set_xlabel(r"$\delta$")
    for ax in axes_array[::columns]:
        ax.set_ylabel(rf"${label_axis}/D$")

    legend_items = {}
    for ax in axes_array[:panel_count]:
        panel_handles, panel_labels = ax.get_legend_handles_labels()
        legend_items.update(zip(panel_labels, panel_handles))
    labels = [combined_case_label(key, st_lf, st_hf).replace("\n", ", ") for key in case_keys]
    handles = [legend_items[label] for label in labels]
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(len(labels), 5),
            frameon=True,
            bbox_to_anchor=(0.5, -0.08),
        )
    stem = "radial_wake_deficit_profiles" if plane_axis == "radial" else f"plane_{plane_axis}{plane_value:g}_wake_deficit_profiles"
    output = output_folder / f"{stem}.png"
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    write_csv(output.with_suffix(".csv"), manifest_rows)
    write_csv(
        output_folder / f"{stem}_data.csv",
        data_rows,
    )
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot wake-deficit profiles from one selected plane of each prepared "
            "3D mean wake product."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("mean_products_folder", type=Path, nargs="?")
    parser.add_argument("--radial-run", type=Path,
                        help="saved radial run JSON (or folder containing exactly one); plot saved case deficits against r/D")
    parser.add_argument(
        "--output-folder",
        type=Path,
        required=True,
        help="new folder where plot PNGs and CSVs are written",
    )
    parser.add_argument(
        "--plane-axis",
        choices=("z", "y"),
        default="z",
        help=(
            "constant coordinate used to select the plane; z gives a vertical "
            "y profile, y gives a lateral z profile"
        ),
    )
    parser.add_argument(
        "--plane-value",
        type=float,
        default=0.0,
        help="requested plane coordinate; nearest available plane is used",
    )
    parser.add_argument(
        "--x-value",
        type=float,
        default=None,
        help="streamwise coordinate for the profile; default uses each volume centre",
    )
    parser.add_argument(
        "--axis-coordinate",
        type=float,
        default=None,
        help=(
            "legacy rotor-axis coordinate along the profile direction; prefer "
            "--rotor-y for z planes and --rotor-z for y planes"
        ),
    )
    parser.add_argument(
        "--rotor-y",
        type=float,
        default=None,
        help="rotor-axis y coordinate, i.e. vertical coordinate, used for z-plane profiles",
    )
    parser.add_argument(
        "--rotor-z",
        type=float,
        default=None,
        help="rotor-axis z coordinate, i.e. lateral coordinate, used for y-plane profiles",
    )
    parser.add_argument(
        "--rotor-diameter",
        type=float,
        default=1200.0,
        help="rotor diameter in the same units as the file coordinates",
    )
    parser.add_argument(
        "--invalid-samples",
        choices=INVALID_SAMPLE_MODES,
        default="nan",
        help="mean velocity samples excluded before plotting",
    )
    parser.add_argument(
        "--u-inf",
        type=float,
        default=None,
        help="free-stream velocity; default reads u_inf from each mean.nc",
    )
    parser.add_argument("--two-planes", action="store_true",
                        help="sample x_min+(x_max-x_min)/3 and x_min+2*(x_max-x_min)/3; panels ordered by sampled x/D, left to right then next row")
    parser.add_argument("--exclude-1-625d", action="store_true", help="exclude 1.625D volumes")
    parser.add_argument("--st-lf", type=float, default=0.6, help="St label for LF cases")
    parser.add_argument("--st-hf", type=float, default=1.5, help="St label for HF cases")
    return parser


def resolve_axis_coordinate(args: argparse.Namespace) -> float:
    if args.plane_axis == "z":
        if args.rotor_y is not None:
            return float(args.rotor_y)
        if args.axis_coordinate is not None:
            return float(args.axis_coordinate)
        raise SystemExit("For --plane-axis z, pass --rotor-y.")
    if args.rotor_z is not None:
        return float(args.rotor_z)
    if args.axis_coordinate is not None:
        return float(args.axis_coordinate)
    raise SystemExit("For --plane-axis y, pass --rotor-z.")


def main() -> None:
    args = build_parser().parse_args()
    if args.two_planes and args.x_value is not None:
        raise SystemExit("--two-planes cannot be combined with --x-value")
    if args.radial_run is not None:
        if args.mean_products_folder is not None:
            raise SystemExit("Use --radial-run or mean_products_folder, not both")
        incompatible = {"--plane-axis", "--plane-value", "--rotor-y", "--rotor-z",
                        "--axis-coordinate", "--rotor-diameter", "--invalid-samples", "--u-inf"}
        supplied = incompatible.intersection(token.split("=", 1)[0] for token in sys.argv[1:])
        if supplied:
            raise SystemExit("--radial-run uses saved coordinates and filtering; omit " + ", ".join(sorted(supplied)))
        try:
            profiles, diameter, source_run, source_path = load_radial_run_profiles(
                args.radial_run, args.two_planes, args.x_value, args.exclude_1_625d)
        except (ValueError, OSError, KeyError) as exc:
            raise SystemExit(str(exc)) from exc
        output_folder = args.output_folder.resolve()
        require_new_output_folder(output_folder)
        output_folder.mkdir(parents=True)
        output = plot_profile_grid(
            profiles, output_folder, "radial", 0, 0, diameter, "saved radial run",
            args.two_planes, args.st_lf, args.st_hf)
        manifest = {"status": "complete", "options": vars(args),
                    "source_run_path": str(source_path.resolve()), "source_run": source_run,
                    "assumptions": {"deficit": "Saved case deficit, not moving-minus-static difference; saved plot masks retained",
                                    "coordinates": "r/D from saved radial bins",
                                    "x_sampling": "Nearest saved x to centre or requested fraction of each saved volume span"},
                    "plot": str(output.resolve())}
        output.with_name(output.stem + "_run.json").write_text(
            json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"Saved plot: {output.resolve()}", flush=True)
        return
    if args.mean_products_folder is None:
        raise SystemExit("Pass mean_products_folder or --radial-run")
    if not np.isfinite(args.rotor_diameter) or args.rotor_diameter <= 0:
        raise SystemExit("--rotor-diameter must be finite and positive")
    output_folder = args.output_folder.resolve()
    require_new_output_folder(output_folder)
    output_folder.mkdir(parents=True)

    mean_files = discover_mean_files(args.mean_products_folder)
    if args.exclude_1_625d:
        selected = []
        for path in mean_files:
            with h5py.File(path, "r") as h5:
                distance = parse_case_distance(str(h5.attrs.get("label", path.parent.name)))[2]
            if distance is None or not np.isclose(distance, 1.625):
                selected.append(path)
        mean_files = selected
    if not mean_files:
        raise SystemExit(f"No mean.nc files found in {args.mean_products_folder}")
    axis_coordinate = resolve_axis_coordinate(args)

    profiles = [
        load_plane_wake_profile(
            path,
            plane_axis=args.plane_axis,
            plane_value=args.plane_value,
            axis_coordinate=axis_coordinate,
            rotor_diameter=args.rotor_diameter,
            invalid_samples=args.invalid_samples,
            u_inf=args.u_inf,
            x_value=args.x_value,
            x_fraction=fraction,
        )
        for path in mean_files
        for fraction in ((1 / 3, 2 / 3) if args.two_planes else (None,))
    ]
    output = plot_profile_grid(
        profiles,
        output_folder=output_folder,
        plane_axis=args.plane_axis,
        plane_value=args.plane_value,
        axis_coordinate=axis_coordinate,
        rotor_diameter=args.rotor_diameter,
        invalid_samples=args.invalid_samples,
        two_planes=args.two_planes,
        st_lf=args.st_lf,
        st_hf=args.st_hf,
    )
    manifest = {"status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "argv": [sys.executable, *sys.argv], "command_line": subprocess.list2cmdline([sys.executable, *sys.argv]),
                "working_directory": str(Path.cwd()), "options": vars(args),
                "inputs": [str(path.resolve()) for path in mean_files],
                "assumptions": {"x_sampling": "Nearest stored x to fraction of full physical x span; no cropping; panels sorted by sampled x/D left to right then next row; title uses Static sampled x/D, or first available case if Static absent; per-case coordinates in CSV",
                                "deficit": "delta=(u_inf-u_mean)/u_inf; file u_inf unless overridden",
                                "coordinates": "File coordinates; y vertical, z lateral; profile centered on supplied rotor coordinate",
                                "presentation": "Static black first, Surge LF/HF blue/pink, Pitch LF/HF green/orange; math-mode St labels"},
                "plot": str(output.resolve()), "profile_manifest": str(output.with_suffix(".csv").resolve())}
    output.with_name(output.stem + "_run.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Found {len(mean_files)} mean files.", flush=True)
    print(f"Saved plot: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
