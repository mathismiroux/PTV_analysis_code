"""Estimate common local-coordinate support from existing case-common POD masks."""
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
from ptv_flow.pod import cell_widths

ROOT = Path("outputs/pooled_pod_valid50_modes100")
OUT = Path("outputs/common_volume_coverage_without_1p625D")
STATIONS = (1, 2.25, 3.5, 4.75)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for station in STATIONS:
        with h5py.File(ROOT / f"volume_{station:g}D/pod.h5") as f:
            coords = {k: f[k][:].astype(float) / 1200 - (station if k == "x" else 0)
                      for k in "zyx"}
            mask = f["support"][:].astype(bool)
        dv = (cell_widths(coords["z"])[:, None, None] *
              cell_widths(coords["y"])[None, :, None] *
              cell_widths(coords["x"])[None, None, :])
        data[station] = dict(coords=coords, mask=mask,
                             original_volume_D3=float(dv[mask].sum()),
                             original_voxels=int(mask.sum()))
    bounds = {k: [max(d["coords"][k][0] for d in data.values()),
                  min(d["coords"][k][-1] for d in data.values())] for k in "zyx"}
    # Anchor at the common lower bound, and avoid extrapolation.
    # Use the coarsest median spacing on each axis.
    spacing = {k: max(float(np.median(np.diff(d["coords"][k]))) for d in data.values())
               for k in "zyx"}
    coords = {k: np.arange(bounds[k][0], bounds[k][1] + 1e-10, spacing[k]) for k in "zyx"}
    points = np.stack(np.meshgrid(*(coords[k] for k in "zyx"), indexing="ij"), axis=-1)
    mapped = []
    for station, d in data.items():
        interp = RegularGridInterpolator(tuple(d["coords"][k] for k in "zyx"),
                                         d["mask"].astype(float), bounds_error=True)
        # Require every nonzero-weight interpolation corner to be eligible.
        mapped.append(interp(points) >= 1 - 1e-10)
    common = np.logical_and.reduce(mapped)
    dv = (cell_widths(coords["z"])[:, None, None] *
          cell_widths(coords["y"])[None, :, None] *
          cell_widths(coords["x"])[None, None, :])
    volume = float(dv[common].sum())
    rows = [dict(station_D=s, original_voxels=d["original_voxels"],
                 original_volume_D3=d["original_volume_D3"],
                 retained_fraction=volume / d["original_volume_D3"],
                 eligible_on_target_grid=int(m.sum()))
            for (s, d), m in zip(data.items(), mapped)]
    result = dict(stations_D=STATIONS, rotor_diameter_mm=1200,
                  alignment="xi/D=x/D-station_D; y/D and z/D unchanged",
                  method="Linear mask interpolation; all contributing corners must be eligible",
                  limitation="Overlap of existing >=50% case-common masks; not a new temporal-validity audit after regridding",
                  target_shape_zyx=common.shape, target_spacing_D=spacing,
                  common_coordinate_bounds_D=bounds,
                  retained_voxels=int(common.sum()), target_voxels=int(common.size),
                  retained_target_fraction=float(common.mean()),
                  retained_volume_D3=volume, retained_volume_m3=volume * 1.2**3,
                  per_volume=rows)
    np.savez_compressed(OUT / "common_support.npz", **coords, support=common,
                        mapped_masks=np.array(mapped), stations_D=STATIONS)
    (OUT / "coverage.json").write_text(json.dumps(result, indent=2))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, summed, horizontal, vertical in (
        (axes[0], 0, "x", "y"), (axes[1], 1, "x", "z"), (axes[2], 2, "y", "z")
    ):
        fraction = common.mean(axis=summed)
        im = ax.pcolormesh(coords[horizontal], coords[vertical], fraction,
                           shading="nearest", vmin=0, vmax=1, cmap="viridis")
        ax.set(xlabel="xi/D" if horizontal == "x" else horizontal + "/D",
               ylabel=vertical + "/D", aspect="equal")
    fig.colorbar(im, ax=axes, label="Fraction of target-grid depth retained")
    fig.suptitle("Common 3D support: 1D, 2.25D, 3.5D, 4.75D\n"
                 "Existing 50%-complete masks; streamwise translation only")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"coverage_projections.{ext}", dpi=180)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
