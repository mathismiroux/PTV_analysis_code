"""Common transverse support for three interior planes per measurement volume."""
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from ptv_flow.pod import cell_widths

ROOT = Path("outputs/pooled_pod_valid50_modes100")
OUT = Path("outputs/common_plane_coverage_40_60_80_without_1p625D")
STATIONS = (1, 2.25, 3.5, 4.75)
FRACTIONS = (.4, .6, .8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for station in STATIONS:
        with h5py.File(ROOT / f"volume_{station:g}D/pod.h5") as f:
            data[station] = dict(
                coords={k: f[k][:].astype(float) / 1200 for k in "zyx"},
                mask=f["support"][:].astype(bool))
    bounds = {k: (max(d["coords"][k][0] for d in data.values()),
                  min(d["coords"][k][-1] for d in data.values())) for k in "zy"}
    spacing = {k: max(np.median(np.diff(d["coords"][k])) for d in data.values())
               for k in "zy"}
    target = {k: np.arange(bounds[k][0], bounds[k][1] + 1e-10, spacing[k]) for k in "zy"}
    zz, yy = np.meshgrid(target["z"], target["y"], indexing="ij")
    da = cell_widths(target["z"])[:, None] * cell_widths(target["y"])[None, :]
    rows, masks = [], []
    for station, d in data.items():
        c = d["coords"]
        interp = RegularGridInterpolator(tuple(c[k] for k in "zyx"), d["mask"].astype(float),
                                         bounds_error=True)
        nz, ny = np.meshgrid(c["z"], c["y"], indexing="ij")
        native_da = cell_widths(c["z"])[:, None] * cell_widths(c["y"])[None, :]
        for fraction in FRACTIONS:
            x = c["x"][0] + fraction * (c["x"][-1] - c["x"][0])
            native = interp(np.stack((nz, ny, np.full_like(nz, x)), axis=-1)) >= 1 - 1e-10
            mapped = interp(np.stack((zz, yy, np.full_like(zz, x)), axis=-1)) >= 1 - 1e-10
            masks.append(mapped)
            rows.append(dict(station_D=station, fraction_from_upstream=fraction,
                             plane_x_D=float(x),
                             original_eligible_area_D2=float(native_da[native].sum()),
                             original_rectangular_area_D2=float(native_da.sum()),
                             eligible_area_on_reference_D2=float(da[mapped].sum())))
    common = np.logical_and.reduce(masks)
    area = float(da[common].sum())
    for row in rows:
        row.update(common_area_D2=area,
                   retained_percent=100 * area / row["original_eligible_area_D2"],
                   lost_percent=100 * (1 - area / row["original_eligible_area_D2"]),
                   retained_percent_of_original_rectangle=100 * area / row["original_rectangular_area_D2"])
    with (OUT / "plane_coverage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    results = dict(common_area_D2=area, common_area_m2=area * 1.2**2,
                   common_points=int(common.sum()), reference_points=int(common.size),
                   reference_rectangle_retained_percent=100 * float(common.mean()),
                   reference_shape_zy=common.shape, spacing_D=spacing,
                   cases=["Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF"],
                   method="Exact 40/60/80% positions between existing x-coordinate endpoints; all contributing interpolation corners eligible; unchanged transverse coordinates",
                   limitation="Existing mask intersection estimate; temporal completeness must be rechecked on interpolated velocity fields",
                   planes=rows)
    (OUT / "coverage.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(OUT / "plane_support.npz", **target, common=common,
                        plane_masks=np.array(masks), plane_x_D=[r["plane_x_D"] for r in rows])
    fig, axes = plt.subplots(4, 3, figsize=(11, 11), layout="constrained")
    cmap = ListedColormap(["#f0f0f0", "#e8a85b", "#237eab"])
    for ax, row, mask in zip(axes.flat, rows, masks):
        values = mask.astype(int)
        values[common] = 2
        ax.pcolormesh(target["y"], target["z"], values, cmap=cmap, vmin=0, vmax=2,
                      shading="nearest")
        ax.set(title=f'{row["station_D"]:g}D — {row["fraction_from_upstream"]:.0%} '
                     f'(x/D={row["plane_x_D"]:.3f})\n'
                     f'{row["retained_percent"]:.1f}% eligible area retained',
               xlabel="y/D", ylabel="z/D", aspect="equal")
    fig.suptitle("Common support across all 12 planes and five cases\n"
                 "Blue: retained by all; orange: eligible here only; grey: ineligible here\n"
                 "Shown on the reference rectangle; percentages also include area outside it",
                 fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"plane_coverage.{ext}", dpi=180)
    plt.close(fig)
    lines = [
        "# Common support for 12 interior planes",
        "",
        "Volumes: 1D, 2.25D, 3.5D, 4.75D. Static and all four moving cases contribute "
        "through their existing case-common >=50% completeness masks.",
        "",
        "Planes are located at exactly 40%, 60%, 80% of the interval between the "
        "first and last saved x coordinates in each volume. Transverse coordinates "
        "are not shifted or rescaled. D = 1.2 m.",
        "",
        f"Common area: {area:.6f} D² ({area*1.44:.6f} m²), "
        f"{common.sum()} of {common.size} reference points "
        f"({100*common.mean():.2f}% of the reference rectangle).",
        "",
        "Retained/lost percentages use each plane's original eligible physical area "
        "as denominator, not its full rectangular field of view. Native eligible area "
        "requires all contributing streamwise interpolation corners to pass the existing "
        "mask. The reference masks additionally require all transverse interpolation "
        "corners to pass. Area uses the existing POD cell-width convention.",
        "",
        "| Volume | Position | x/D | Eligible area (D²) | Retained | Lost |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f'| {r["station_D"]:g}D | {r["fraction_from_upstream"]:.0%} | '
                     f'{r["plane_x_D"]:.4f} | {r["original_eligible_area_D2"]:.4f} | '
                     f'{r["retained_percent"]:.1f}% | {r["lost_percent"]:.1f}% |')
    lines += ["", "This is a mask-based spatial estimate, not an audit of temporal "
              "completeness after interpolating instantaneous velocity fields. Neighboring "
              "points may have noncoincident valid samples. The >=50% criterion must be "
              "rechecked before a new POD. No POD was run or source data modified.",
              "", "The grid spacing is approximately 0.02294D in both transverse directions. "
              "Counts and estimated areas depend on grid placement and interpolation policy.",
              "", "Reproduce: `python scripts/check_pooled_plane_coverage.py`."]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
