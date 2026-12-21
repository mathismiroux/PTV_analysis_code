"""Read-only source-data audit of Figures 8/9; writes a new audit directory.

Run from the repository: python scripts/audit_phase_spatial_support.py
No source scripts, source data, manuscript figures or slides are overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_wake_pulsing import calculate, sector_area_weights
from scripts.harmonic_radial_average import load_radial_harmonic

CASES = ["SurgeLF", "PitchLF", "SurgeHF", "PitchHF"]
STATIONS = ["1D", "2.25D", "3.5D", "4.75D"]
COLORS = dict(zip(CASES, ["#386bff", "#00ae86", "#ff3479", "#ff891f"]))
LABELS = {c: c[:-2] + (r", $St=0.6$" if c.endswith("LF") else r", $St=1.5$") for c in CASES}
EDGES = np.arange(25) * 25.
WEIGHTS = np.diff((EDGES / 600.) ** 2)


def peak_to_peak(curve):
    """All phases required; no NaN-skipping extrema."""
    curve = np.asarray(curve)
    return float(np.ptp(curve)) if np.isfinite(curve).all() else np.nan


def integrate(values, masks, bins, minimum=1):
    """Equal cells per annulus, fixed prescribed annular weights, all 24 required."""
    if values.ndim != 2 or masks.shape != values.shape:
        raise ValueError("Expected phase x cell arrays with matching shapes")
    result = np.zeros(len(values))
    complete = np.ones(len(values), bool)
    counts = np.zeros((len(values), 24), int)
    for j, weight in enumerate(WEIGHTS):
        chosen = masks & (bins == j)[None, :]
        counts[:, j] = chosen.sum(axis=1)
        if not np.isfinite(values[chosen]).all():
            raise ValueError("An included observation is missing")
        # Zero here is only an arithmetic neutral element for excluded cells.
        # Unsupported bins/estimates are explicitly NaN, never filled with zero.
        total = np.where(chosen, values, 0.).sum(axis=1)
        means = np.divide(total, counts[:, j], out=np.zeros(len(values)), where=counts[:, j] > 0)
        complete &= counts[:, j] >= minimum
        result += weight * means
    result[~complete] = np.nan
    return result, counts


def geometry(y, z):
    yy, zz = np.meshgrid(y, z)
    rr = np.hypot(yy, zz).ravel()
    selected = (yy.ravel() >= 0) & (rr < 600)
    bins = np.floor(rr / 25).astype(int)
    bins[~selected] = -1
    angles = np.degrees(np.arctan2(zz, yy)).ravel()
    sectors = np.clip(np.floor((angles + 90) / 15).astype(int), 0, 11)
    return bins, sectors


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_volume(path):
    with h5py.File(path) as f:
        full_coords = {k: f[k][:].astype(float) for k in "zyx"}
        selectors = {k: np.flatnonzero((c >= c.min()+.1*np.ptp(c)) &
                                      (c <= c.max()-.1*np.ptp(c))) for k, c in full_coords.items()}
        coords = {k: full_coords[k][selectors[k]] for k in "zyx"}
        zi, yi, xi = [selectors[k] for k in "zyx"]
        pick = np.ix_(np.arange(len(f["phase"])), zi, yi, xi)
        uinf = float(f.attrs["u_inf"])
        deficit = 1 - f["u_phase_mean"][:][pick].astype(float) / uinf
        counts = f["u_phase_count"][:][pick]
        mean = 1 - f["u_mean"][:][np.ix_(zi, yi, xi)].astype(float) / uinf
        samples = f["phase_sample_count"][:]
        bins, sectors = geometry(coords["y"], coords["z"])
        data = deficit.reshape(len(samples), -1, len(xi))
        count = counts.reshape(data.shape)
        masks = np.isfinite(data) & (count > 0) & (samples > 0)[:, None, None] & (bins >= 0)[None, :, None]
        fixed = masks.all(axis=0)
        fixed50 = (masks & (count >= np.ceil(.5*samples)[:, None, None])).all(axis=0)
        area, _ = sector_area_weights(coords["y"], coords["z"], 0, 0, 600, (-90, 90), 16)
        return dict(path=path, coords=coords, bins=bins, sectors=sectors,
                    data=data, masks=masks, fixed=fixed, fixed50=fixed50,
                    mean=mean.reshape(-1, len(xi)), phase=f["phase_degrees"][:],
                    samples=samples, area=area.ravel(), counts=count,
                    stored_threshold=float(f.attrs["min_valid_fraction"]),
                    phase_source=str(f.attrs["phase_source"]),
                    phase_offset=float(f.attrs["phase_offset"]), uinf=uinf,
                    selected=selectors, original_coords=full_coords)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path(
        r"E:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10"))
    parser.add_argument("--original-folder", type=Path, default=ROOT/"outputs/wake_pulsing_radial_annular_available")
    parser.add_argument("--figure8-folder", type=Path, default=ROOT/"outputs/phase_results_revision_20261120_175813")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = (args.output or ROOT/"outputs"/("phase_support_audit_"+datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/"source_snapshots").mkdir()
    sources = ["scripts/plot_wake_pulsing.py", "scripts/plot_wake_pulsing_peak_to_peak.py",
               "scripts/harmonic_radial_average.py", "scripts/plot_harmonic_recap.py",
               "scripts/plot_harmonic_amplitude_z0.py", "ptv_flow/postprocess.py", "ptv_flow/validity.py",
               "scripts/add_harmonic_r2_to_phase_average_files.py",
               "scripts/build_phase_results_revision.py", "scripts/audit_phase_spatial_support.py"]
    hashes = {}
    for name in sources:
        p = ROOT/name
        hashes[name] = hash_file(p)
        shutil.copy2(p, out/"source_snapshots"/p.name)
    settings = json.loads((args.original_folder/"calculation_settings.json").read_text())
    shutil.copy2(args.original_folder/"calculation_settings.json", out/"original_calculation_settings.json")
    original = pd.read_csv(args.original_folder/"peak_to_peak_clean/wake_pulsing_peak_to_peak.csv")
    original_phase = pd.read_csv(args.original_folder/"wake_pulsing_phase.csv")
    errors, volumes = [], {}
    # Reproduce the old production calculation before computing any alternatives.
    for source, old in original.groupby("source_file"):
        source = Path(source)
        path = args.raw_root/source.parent.name/source.name
        result = calculate(path, settings["bounds"], 1200., .5, .6, 0, annular=settings["annular"])
        old = old.sort_values("x_over_D")
        oldphase = original_phase[original_phase.source_file == str(source)].pivot(
            index="phase_degrees", columns="x_over_D", values="D_m").to_numpy()
        np.testing.assert_allclose(result["x"], old.x_over_D, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["dm"], oldphase, atol=1e-12, rtol=0, equal_nan=True)
        pp = np.ptp(result["dm"], axis=0)
        np.testing.assert_allclose(pp, old.peak_to_peak, atol=1e-12, rtol=0, equal_nan=True)
        errors.append(dict(source=str(path), waveform_max_abs_error=float(np.nanmax(abs(result["dm"]-oldphase))),
                           peak_to_peak_max_abs_error=float(np.nanmax(abs(pp-old.peak_to_peak.to_numpy())))))
        v = read_volume(path)
        v["original"] = result["dm"]
        case, station = path.parent.name.split("_")
        volumes[case, station] = v
        print(f"Reproduced {case} {station}", flush=True)
    pd.DataFrame(errors).to_csv(out/"reproduction.csv", index=False)
    print("All originals reproduced. Starting support diagnostics.", flush=True)
    rows, binrows, phases, positionrows = [], [], [], []
    for (case, station), v in volumes.items():
        B, C, X = v["data"].shape
        bins, sectors = v["bins"], v["sectors"]
        downstream_common = v["fixed"].all(axis=1)
        curves = {k: np.full((B, X), np.nan) for k in ["original", "fixed", "fixed_min3", "fixed50",
                                                       "support_only", "fixed_mean_control", "within_volume_fixed"]}
        for xi, x in enumerate(v["coords"]["x"]/1200):
            d, m, f = v["data"][:, :, xi], v["masks"][:, :, xi], v["fixed"][:, xi]
            fixedmask = np.broadcast_to(f, m.shape)
            curves["original"][:, xi], n = integrate(d, m, bins)
            np.testing.assert_allclose(curves["original"][:, xi], v["original"][:, xi],
                                       atol=1e-12, rtol=0, equal_nan=True)
            curves["fixed"][:, xi], fn = integrate(d, fixedmask, bins)
            curves["fixed_min3"][:, xi], _ = integrate(d, fixedmask, bins, 3)
            curves["fixed50"][:, xi], _ = integrate(d, np.broadcast_to(v["fixed50"][:, xi], m.shape), bins)
            stationary = np.broadcast_to(v["mean"][:, xi], d.shape)
            curves["support_only"][:, xi], _ = integrate(stationary, m, bins)
            curves["fixed_mean_control"][:, xi], _ = integrate(stationary, fixedmask, bins)
            curves["within_volume_fixed"][:, xi], _ = integrate(d, np.broadcast_to(downstream_common, m.shape), bins)
            control_pp = peak_to_peak(curves["fixed_mean_control"][:, xi])
            if np.isfinite(control_pp):
                assert control_pp < 1e-12
            union = m.any(axis=0)
            totals = m.sum(axis=1)
            fractions = totals / max(1, union.sum())
            # Effective weights explicitly retain radial annular factors.
            weights = np.zeros(m.shape)
            for j, w in enumerate(WEIGHTS):
                selected = m & (bins == j)[None, :]
                np.divide(w*selected, n[:, j, None], out=weights,
                          where=selected & (n[:, j, None] > 0))
            pairwise_tv = .5 * abs(weights[:, None, :] - weights[None, :, :]).sum(axis=2)
            pairwise_union = np.logical_or(m[:, None, :], m[None, :, :]).sum(axis=2)
            pairwise_intersection = np.logical_and(m[:, None, :], m[None, :, :]).sum(axis=2)
            jaccard = np.divide(pairwise_intersection, pairwise_union,
                               out=np.ones((B, B)), where=pairwise_union > 0)
            pp = {k+"_pp": peak_to_peak(a[:, xi]) for k, a in curves.items()}
            row = dict(case=case, volume=station, x_over_D=x, **pp,
                       original_cells_min=int(totals.min()), original_cells_max=int(totals.max()),
                       fixed_cells=int(f.sum()), union_cells=int(union.sum()),
                       variable_membership_cells=int((union & ~f).sum()),
                       fixed_loss_vs_mean_phase_count=1-f.sum()/totals.mean() if totals.mean() else np.nan,
                       fixed_loss_vs_union=1-f.sum()/union.sum() if union.sum() else np.nan,
                       minimum_pairwise_jaccard=float(jaccard.min()),
                       maximum_weight_total_variation=float(pairwise_tv.max()),
                       original_complete_phases=int((n>0).all(axis=1).sum()),
                       fixed_complete_bins=int((fn[0]>0).sum()), fixed_min_cells_per_bin=int(fn[0].min()),
                       fixed_min3_complete_bins=int((fn[0]>=3).sum()),
                       within_volume_common_cells=int(downstream_common.sum()),
                       area_upper_fraction_min=float((m*v["area"]).sum(axis=1).min()/(np.pi*600**2/2)),
                       area_upper_fraction_max=float((m*v["area"]).sum(axis=1).max()/(np.pi*600**2/2)),
                       fixed_area_upper_fraction=float((f*v["area"]).sum()/(np.pi*600**2/2)))
            row["fixed_minus_original"] = row["fixed_pp"]-row["original_pp"]
            row["absolute_change"] = abs(row["fixed_minus_original"])
            row["waveform_max_abs_change"] = (float(abs(curves["fixed"][:, xi]-curves["original"][:, xi]).max())
                                              if np.isfinite(curves["fixed"][:, xi]).all() else np.nan)
            # Do not fabricate an amplitude-resolution threshold: absolute changes only.
            rows.append(row)
            for bi in range(24):
                geometric = bins == bi
                occupied_fixed = np.unique(sectors[f & geometric]).size
                variable = (union & ~f & geometric).sum()
                for pi in range(B):
                    selected = m[pi] & geometric
                    binrows.append(dict(case=case, volume=station, x_over_D=x,
                        phase_degrees=v["phase"][pi], radial_bin=bi, r_inner_over_D=EDGES[bi]/1200,
                        r_outer_over_D=EDGES[bi+1]/1200, count=int(n[pi, bi]),
                        fixed_count=int(fn[0, bi]), union_count=int((union & geometric).sum()),
                        phase_variable_cells=int(variable),
                        occupied_15degree_sectors=int(np.unique(sectors[selected]).size),
                        fixed_occupied_15degree_sectors=int(occupied_fixed),
                        geometric_occupied_15degree_sectors=int(np.unique(sectors[geometric]).size)))
            for pi, phase in enumerate(v["phase"]):
                phases.append(dict(case=case, volume=station, x_over_D=x, phase_degrees=phase,
                                   **{k: a[pi, xi] for k, a in curves.items()}))
        v["curves"] = curves
        np.savez_compressed(out/f"membership_{case}_{station}.npz", mask=v["masks"], fixed=v["fixed"],
                            x=v["coords"]["x"], y=v["coords"]["y"], z=v["coords"]["z"],
                            phase=v["phase"], radial_bin=bins)
        for target in settings["locations"]:
            if v["coords"]["x"][0]/1200 <= target <= v["coords"]["x"][-1]/1200:
                ix = int(np.argmin(abs(v["coords"]["x"]/1200-target)))
                if np.isfinite(curves["original"][:, ix]).all():
                    positionrows.append(dict(case=case, volume=station, target_x_over_D=target,
                                             actual_x_over_D=v["coords"]["x"][ix]/1200))
        print(f"Diagnosed {case} {station}", flush=True)
    summary, phaseframe = pd.DataFrame(rows), pd.DataFrame(phases)
    summary.to_csv(out/"support_summary.csv", index=False)
    phaseframe.to_csv(out/"phase_waveforms.csv", index=False)
    pd.DataFrame(binrows).to_csv(out/"radial_phase_counts.csv.gz", index=False, compression="gzip")
    pd.DataFrame(positionrows).to_csv(out/"plotted_profile_positions.csv", index=False)

    # Cross-case comparisons use only EXACT common physical coordinates.
    commonrows, commonphases, alignment = [], [], []
    groups = dict(LF_pair=["SurgeLF", "PitchLF"], HF_pair=["SurgeHF", "PitchHF"],
                  surge_frequencies=["SurgeLF", "SurgeHF"], pitch_frequencies=["PitchLF", "PitchHF"],
                  all_cases=CASES)
    for station in STATIONS:
        for name, cases in groups.items():
            chosen = [volumes[c, station] for c in cases]
            coords = {}
            for axis in "zyx":
                common = chosen[0]["coords"][axis]
                for v in chosen[1:]:
                    common = np.intersect1d(common, v["coords"][axis])
                coords[axis] = common
            alignment.append(dict(volume=station, group=name, cases=";".join(cases),
                                  **{axis+"_exact_common_nodes":len(coords[axis]) for axis in "zyx"},
                                  method="exact physical-coordinate intersection; no interpolation"))
            if any(len(a)==0 for a in coords.values()):
                continue
            aligned = []
            for v in chosen:
                inds = {a:np.searchsorted(v["coords"][a], coords[a]) for a in "zyx"}
                for a in "zyx":
                    np.testing.assert_array_equal(v["coords"][a][inds[a]], coords[a])
                shape = (len(v["phase"]), len(v["coords"]["z"]), len(v["coords"]["y"]), len(v["coords"]["x"]))
                d = v["data"].reshape(shape)[np.ix_(np.arange(shape[0]), inds["z"], inds["y"], inds["x"])]
                f = v["fixed"].reshape(shape[1:])[np.ix_(inds["z"], inds["y"], inds["x"])]
                aligned.append((d.reshape(shape[0], -1, len(coords["x"])), f.reshape(-1, len(coords["x"]))))
            commonmask = np.logical_and.reduce([f for _, f in aligned])
            bins, _ = geometry(coords["y"], coords["z"])
            for ci, (case, (d, f)) in enumerate(zip(cases, aligned)):
                for xi, x in enumerate(coords["x"]/1200):
                    cm = np.broadcast_to(commonmask[:, xi], d[:, :, xi].shape)
                    curve, count = integrate(d[:, :, xi], cm, bins)
                    owncurve, _ = integrate(d[:, :, xi], np.broadcast_to(f[:, xi], cm.shape), bins)
                    commonrows.append(dict(group=name, case=case, volume=station, x_over_D=x,
                        common_pp=peak_to_peak(curve), own_on_shared_grid_pp=peak_to_peak(owncurve),
                        common_cells=int(commonmask[:, xi].sum()), own_cells_on_shared_grid=int(f[:, xi].sum()),
                        complete_bins=int((count[0]>0).sum()), min_cells_per_bin=int(count[0].min())))
                    for pi, phi in enumerate(chosen[ci]["phase"]):
                        commonphases.append(dict(group=name, case=case, volume=station, x_over_D=x,
                                                 phase_degrees=phi, common_deficit=curve[pi]))
    pd.DataFrame(alignment).to_csv(out/"coordinate_alignment.csv", index=False)
    commonframe = pd.DataFrame(commonrows)
    commonframe.to_csv(out/"common_case_support.csv", index=False)
    pd.DataFrame(commonphases).to_csv(out/"common_case_phase_waveforms.csv", index=False)

    # Figure 8: independently reproduce the exact arrays exported with the new deck.
    fig8 = pd.read_csv(args.figure8_folder/"figure8.radial.csv")
    maxima, fig8repro, maskoverlap, fig8masks = [], [], [], {}
    for (case, component, source), old in fig8.groupby(["case","component","source_file"]):
        p = Path(source)
        path = args.raw_root/p.parent.name/p.name
        options = SimpleNamespace(component=component, radial_average="amplitude", min_valid_fraction=.5,
            min_r2=.9, radial_x_crop=.1, axis_y=0., axis_z=0., radial_bin_width=25.,
            angular_support="voxel", radial_min_cells=1, include_below_nacelle=False)
        plane = load_radial_harmonic(path, options)
        ordered = old.sort_values(["r_over_D","x_over_D"])
        np.testing.assert_allclose(plane.values.ravel(), ordered.amplitude, atol=1e-12, rtol=0, equal_nan=True)
        np.testing.assert_array_equal(plane.counts.ravel(), ordered.contributing_voxels)
        fig8repro.append(dict(case=case, component=component, source=str(path),
            max_abs_error=float(np.nanmax(abs(plane.values.ravel()-ordered.amplitude.to_numpy())))))
        with h5py.File(path) as h:
            amp = h[component+"_harmonic_amplitude"][:]
            mask = np.isfinite(amp) & np.isfinite(h[component+"_harmonic_r2"][:]) & (h[component+"_harmonic_r2"][:]>.9)
            for pi, ns in enumerate(h["phase_sample_count"][:]):
                mask &= (h[component+"_phase_count"][pi]>.5*ns) & (ns>0)
            z,y,x=[h[a][:] for a in "zyx"]
            mask &= (y>=0)[None,:,None]
            ix=np.flatnonzero((x>=x.min()+.1*np.ptp(x)) & (x<=x.max()-.1*np.ptp(x)))
            fig8masks[case,p.parent.name.split("_")[1],component]=(mask[:,:,ix],dict(z=z,y=y,x=x[ix]))
    pd.DataFrame(fig8repro).to_csv(out/"figure8_reproduction.csv", index=False)
    for (case, station, component), (mask, coords) in fig8masks.items():
        if component!="u":
            continue
        other=fig8masks[case,station,"v"][0]
        maskoverlap.append(dict(case=case,volume=station,comparison="u_vs_v",
            u_cells=int(mask.sum()),v_cells=int(other.sum()), shared_cells=int((mask&other).sum()),
            union_cells=int((mask|other).sum()), identical=bool(np.array_equal(mask,other))))
    pd.DataFrame(maskoverlap).to_csv(out/"figure8_component_mask_overlap.csv", index=False)
    cross8=[]
    for station in STATIONS:
        for group, cases in groups.items():
            for component in ["u","v"]:
                entries=[fig8masks[c,station,component] for c in cases]
                coordinates={}
                for axis in "zyx":
                    common=entries[0][1][axis]
                    for _,co in entries[1:]:
                        common=np.intersect1d(common,co[axis])
                    coordinates[axis]=common
                if any(len(a)==0 for a in coordinates.values()):
                    cross8.append(dict(volume=station,group=group,component=component,
                                       exact_grid_available=False,identical=False))
                    continue
                masks=[m[np.ix_(*[np.searchsorted(co[a],coordinates[a]) for a in "zyx"])] for m,co in entries]
                intersection=np.logical_and.reduce(masks)
                union=np.logical_or.reduce(masks)
                cross8.append(dict(volume=station,group=group,component=component,exact_grid_available=True,
                    identical=all(np.array_equal(masks[0],m) for m in masks[1:]),
                    intersection_cells=int(intersection.sum()),union_cells=int(union.sum())))
    pd.DataFrame(cross8).to_csv(out/"figure8_cross_case_mask_overlap.csv",index=False)
    window=fig8[(fig8.x_over_D>=2)&(fig8.x_over_D<=2.5)&(fig8.r_over_D<.5)]
    for (case, comp), g in window.groupby(["case","component"]):
        row=g.loc[g.amplitude.idxmax()].to_dict()
        row["amplitude_over_Uinf"]=row["amplitude"]/4
        maxima.append(row)
    pd.DataFrame(maxima).to_csv(out/"figure8_quoted_window_maxima.csv",index=False)
    selections=[]
    for (case,station), g in summary.groupby(["case","volume"]):
        targets=([2.5] if station=="2.25D" else [3.23,3.5] if station=="3.5D" else
                 [g.x_over_D.min(),4.75,g.x_over_D.max()] if station=="4.75D" else [1.])
        for t in targets:
            row=g.loc[(g.x_over_D-t).abs().idxmin()].to_dict()
            row["requested_x_over_D"]=t
            selections.append(row)
    pd.DataFrame(selections).to_csv(out/"key_locations.csv",index=False)
    peaks=[]
    for case,g in summary.groupby("case"):
        for kind in ["original","fixed","fixed_min3","fixed50","within_volume_fixed","support_only"]:
            available=g[g[kind+"_pp"].notna()]
            if len(available):
                row=available.loc[available[kind+"_pp"].idxmax()]
                peaks.append(dict(case=case,estimator=kind,peak=row[kind+"_pp"],x_over_D=row.x_over_D,
                                  volume=row.volume,valid_positions=len(available),total_positions=len(g)))
            else:
                peaks.append(dict(case=case,estimator=kind,peak=np.nan,x_over_D=np.nan,
                                  valid_positions=0,total_positions=len(g)))
    pd.DataFrame(peaks).to_csv(out/"peak_comparison.csv",index=False)
    draw_figures(out,summary,phaseframe,commonframe)
    for name,digest in hashes.items():
        assert hash_file(ROOT/name)==digest, f"Source changed during audit: {name}"
    manifest=dict(arguments={k:str(v) for k,v in vars(args).items()}, output=str(out),
                  source_sha256=hashes, raw_root=str(args.raw_root), reproduced_volumes=len(errors),
                  relative_changes="Not reported: no calibrated amplitude-resolution threshold is available.",
                  mean_field="u_mean from the SAME phase_average file: all-valid-sample temporal mean, before phase-bin filtering",
                  fixed_definition="Intersection of currently finite stored phase means, positive counts, all 32 phases; >=1 cell in EVERY one of 24 bins",
                  sensitivities="minimum 3 cells/bin and >=50% phase-bin samples are separate sensitivity checks, not the primary result",
                  area_proxy="16x16 cell-overlap quadrature over upper semicircle, cropped-grid midpoint footprints; not statistical representativeness",
                  angular_proxy="occupied 15-degree sectors over upper 180 degrees, based on retained cell centres; not a measured arc fraction",
                  input_files=[dict(path=str(v["path"]),size=v["path"].stat().st_size,
                                    mtime_ns=v["path"].stat().st_mtime_ns,
                                    stored_threshold=v["stored_threshold"],phase_source=v["phase_source"],
                                    phase_offset=v["phase_offset"]) for v in volumes.values()])
    (out/"audit_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"AUDIT_OUTPUT={out}",flush=True)


def draw_figures(out,s,p,common):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig, axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True,layout="constrained")
    for case,ax in zip(CASES,axes.ravel()):
        for vi,station in enumerate(STATIONS):
            g=s[(s.case==case)&(s.volume==station)].sort_values("x_over_D")
            for key,style,color,label in [
                ("original_pp","-","0.55","Original: phase-varying support"),
                ("fixed_pp","-",COLORS[case],"Fixed cells across phase"),
                ("support_only_pp",":","#9c27b0","Support-only temporal-mean control")]:
                ax.plot(g.x_over_D,g[key],style,color=color,label=label if vi==0 else None)
            bad=g.fixed_pp.isna()
            if bad.any():
                ax.scatter(g.loc[bad,"x_over_D"],np.zeros(bad.sum()),marker="x",s=15,color="red",
                           label="Fixed estimate unavailable" if vi==0 else None)
        ax.set(title=LABELS[case],xlabel="$x/D$",ylabel="$A_{pp}$",ylim=(0,None))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Figure 9 audit: same radial interval, different phase support")
    fig.savefig(out/"01_original_fixed_support_only.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(4,4,figsize=(16,11),layout="constrained")
    targets=[("2.25D",2.5),("3.5D",3.23),("4.75D",4.75),("4.75D",5.12)]
    for ri,case in enumerate(CASES):
        for ci,(station,target) in enumerate(targets):
            ax=axes[ri,ci]
            g=p[(p.case==case)&(p.volume==station)]
            xx=g.loc[(g.x_over_D-target).abs().idxmin(),"x_over_D"]
            g=g[g.x_over_D==xx].sort_values("phase_degrees")
            for key,style,color in [("original","-","0.55"),("fixed","-",COLORS[case]),("support_only",":","#9c27b0")]:
                ax.plot(g.phase_degrees,g[key],style,color=color,label=key.replace("_"," "))
            ax.set(title=f"{LABELS[case]}; x/D={xx:.3f}",xlabel="Imposed-motion phase [degrees]",ylabel=r"$\delta_m$")
            ax.set_xticks([0,90,180,270,360]);ax.grid(alpha=.2)
            if g.fixed.isna().all():ax.text(.05,.08,"Fixed support unavailable",transform=ax.transAxes,color="red")
    axes[0,0].legend(fontsize=8)
    fig.savefig(out/"02_phase_waveforms.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True,layout="constrained")
    for case in CASES:
        for vi,station in enumerate(STATIONS):
            g=s[(s.case==case)&(s.volume==station)].sort_values("x_over_D")
            axes[0].plot(g.x_over_D,g.fixed_loss_vs_mean_phase_count*100,color=COLORS[case],
                         label=LABELS[case] if vi==0 else None)
            axes[1].plot(g.x_over_D,g.fixed_complete_bins,color=COLORS[case])
            axes[2].plot(g.x_over_D,g.fixed_area_upper_fraction*100,color=COLORS[case])
    for ax in axes:ax.grid(alpha=.2)
    axes[0].set_ylabel("Cells lost vs mean phase count [%]");axes[0].legend(ncol=2)
    axes[1].set_ylabel("Nonempty fixed-support bins / 24");axes[1].axhline(24,color="0.4",ls=":")
    axes[2].set(ylabel="Fixed cell-footprint area / upper disk [%]",xlabel="$x/D$")
    fig.savefig(out/"03_support_coverage.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout="constrained",sharex=True,sharey=True)
    for group,ax in zip(["LF_pair","HF_pair","surge_frequencies","pitch_frequencies"],axes.ravel()):
        for case in common[common.group==group].case.unique():
            for vi,station in enumerate(STATIONS):
                g=common[(common.group==group)&(common.case==case)&(common.volume==station)].sort_values("x_over_D")
                ax.plot(g.x_over_D,g.common_pp,color=COLORS[case],label=LABELS[case] if vi==1 else None)
        ax.set(title=group.replace("_"," "),xlabel="$x/D$",ylabel="$A_{pp}$",ylim=(0,None));ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Phase-invariant AND cross-case-common cells; exact physical grids only")
    fig.savefig(out/"04_common_case_support.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True,layout="constrained")
    for case,ax in zip(CASES,axes.ravel()):
        for vi,station in enumerate(STATIONS):
            g=s[(s.case==case)&(s.volume==station)].sort_values("x_over_D")
            for key,ls,label in [("fixed_pp","-","Fixed; >=1 cell/bin"),
                                 ("fixed_min3_pp","--","Fixed; >=3 cells/bin"),
                                 ("fixed50_pp",":","Fixed; >=50% per-bin samples"),
                                 ("within_volume_fixed_pp","-.","Fixed across phase AND x within volume")]:
                ax.plot(g.x_over_D,g[key],ls,color=COLORS[case] if key=="fixed_pp" else
                        {"fixed_min3_pp":"#444444","fixed50_pp":"#ad7020","within_volume_fixed_pp":"#9933aa"}[key],
                        label=label if vi==0 else None)
        ax.set(title=LABELS[case],xlabel="$x/D$",ylabel="$A_{pp}$",ylim=(0,None));ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(out/"05_support_sensitivities.png",dpi=180);plt.close(fig)


if __name__=="__main__":
    main()
