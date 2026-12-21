"""Time-average the signed exported spanwise vorticity, then average in radial bins."""
from pathlib import Path
import argparse
import json

import h5py
import numpy as np
import pandas as pd

from plot_radial_streamwise_vertical_covariance import CASES, ROOT, STATIONS, crop_native, reduce_radial, render


def samples(dataset, index):
    a = dataset[index].astype(float)
    for key in ("missing_value", "_FillValue"):
        for value in np.asarray(dataset.attrs.get(key, [])).ravel():
            a[a == value] = np.nan
    return a


def mean_field(source, cache):
    stat = source.stat()
    signature = json.dumps([str(source.resolve()), stat.st_size, stat.st_mtime_ns])
    if cache.exists():
        with np.load(cache) as f:
            if str(f["signature"]) == signature:
                return crop_native([f[a] for a in "zyx"], f["mean"], f["support"]), json.loads(str(f["audit"]))
    with h5py.File(source) as f:
        coords = [f[a][:].astype(float) for a in "zyx"]
        omega = f["vorz"]
        nt = len(f["t"])
        assert omega.shape == (nt, *map(len, coords))
        total = np.zeros(omega.shape[1:])
        count = np.zeros_like(total, dtype=int)
        for start in range(0, nt, 96):
            block = samples(omega, slice(start, start+96))
            good = np.isfinite(block)
            total += np.where(good, block, 0).sum(axis=0)
            count += good.sum(axis=0)
        support = count > nt/2
        mean = np.divide(total, count, out=np.full_like(total, np.nan), where=support)*1.2/4
        # Compare exported s^-1 against the signed velocity curl on finite interior stencils.
        xy, measured = [], []
        for frame in np.linspace(0, nt-1, 5, dtype=int):
            curl = (np.gradient(samples(f["v"],frame), coords[2]/1000, axis=2)
                    - np.gradient(samples(f["u"],frame), coords[1]/1000, axis=1))
            central = np.s_[:, 1:-1, 1:-1]
            expected = curl[central]
            observed = samples(omega,frame)[central]
            valid = np.isfinite(expected) & np.isfinite(observed)
            xy.append(expected[valid]); measured.append(observed[valid])
        expected, observed = np.concatenate(xy), np.concatenate(measured)
        correlation = float(np.corrcoef(expected, observed)[0,1])
        slope = float(np.dot(expected, observed)/np.dot(expected, expected))
        if correlation < .8 or not .5 < slope < 2:
            raise ValueError(f"Check signed curl and scaling for {source}: {correlation}, {slope}")
        audit = dict(source=str(source),frames=nt,curl_correlation=correlation,export_to_curl_slope=slope)
    coords = [a/1200 for a in coords]
    tmp = cache.with_suffix(".partial.npz")
    np.savez_compressed(tmp, z=coords[0], y=coords[1], x=coords[2], mean=mean,
                        support=support, signature=signature, audit=json.dumps(audit))
    tmp.replace(cache)
    return crop_native(coords, mean, support), audit


def render_differences(frame, output):
    keys = ["station_D", "x_D", "r_D"]
    value = "mean_omega_z_D_over_Uinf"
    static = frame.loc[frame.case == "Static", keys + [value, "matched_cells"]]
    data = frame.merge(static, on=keys, suffixes=("", "_ref"), validate="many_to_one", how="left")
    np.testing.assert_array_equal(data.matched_cells, data.matched_cells_ref)
    np.testing.assert_allclose(data[value+"_ref"], data["static_"+value], equal_nan=True)
    moving = data.case != "Static"
    data["plotted"] = data[value].where(~moving, data[value] - data[value+"_ref"])
    data = data.drop(columns=[value+"_ref", "matched_cells_ref"])
    limits = (data.loc[~moving,"plotted"].abs().max(), data.loc[moving,"plotted"].abs().max())
    for stem, subset in [("radial_omega_z_difference_with_1p625D", data),
                         ("radial_omega_z_difference", data[data.station_D != 1.625])]:
        subset.to_csv(output/f"{stem}.csv",index=False)
        render(subset, output, stem, static_label=r"$\overline{\omega}_{z,\mathrm{static}}\,D/U_\infty$",
               difference_label=r"$(\overline{\omega}_{z,\mathrm{moving}}-\overline{\omega}_{z,\mathrm{static}})\,D/U_\infty$",
               panel_limits=limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("E:/binning64voxel50overlap"))
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts/paper_section31/figures/radial_spanwise_vorticity")
    parser.add_argument("--differences-from-csv", action="store_true", help="Render difference plots from the saved five-volume table")
    args = parser.parse_args()
    if args.differences_from_csv:
        render_differences(pd.read_csv(args.output/"radial_mean_omega_z_with_1p625D.csv"),args.output)
        return
    cache = args.output/"mean_cache"
    cache.mkdir(parents=True,exist_ok=True)
    rows, audit = [], []
    for station in sorted((*STATIONS, 1.625)):
        data = {}
        for case in CASES:
            label = f"{case}_{station:g}D"
            files = list(args.root.glob(f"allvar_invalidnan*/{label}.nc"))
            if len(files) != 1:
                raise ValueError(f"Expected one matching export for {label}, found {files}")
            data[case], record = mean_field(files[0],cache/f"{label}.npz")
            audit.append(record)
            print(label,flush=True)
        rows.append(reduce_radial(data, station, True, "mean_omega_z_D_over_Uinf", "static_mean_omega_z_D_over_Uinf"))
    frame = pd.concat(rows,ignore_index=True)
    render_differences(frame,args.output)
    limit = frame.plotted.abs().max()
    for stem,subset in [("radial_mean_omega_z_with_1p625D",frame),
                        ("radial_mean_omega_z",frame[frame.station_D!=1.625])]:
        subset.to_csv(args.output/f"{stem}.csv",index=False)
        render(subset,args.output,stem,True,r"$\overline{\omega_z}\,D/U_\infty$",limit)
    (args.output/"provenance.json").write_text(json.dumps(dict(records=audit,component="exported vorz",
        normalization="D=1.2 m, Uinf=4 m/s",statistic="signed temporal mean over finite exported vorz, >50% samples; source preprocessing masks zeros as NaN",
        radial="upper half wake, common five-case spatial support, native 10% crop on each axis, 25 mm radial bins, equal weight per supported aligned cell",
        color_limits=[-limit,limit]),indent=2))


if __name__ == "__main__":
    main()
