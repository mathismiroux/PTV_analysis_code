"""Plot and analyse the common transverse-plane POD without rereading velocities."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ptv_flow.pod_spectra import calculate_spectra
from ptv_flow.pod_support import fingerprint
from scripts.plot_modal_phase_energy import phase_partition, save, write_csv, CASES, COLORS, LABELS
from scripts.analyze_pooled_mode_activity import covariance, subspace, overlap, energy_set


def analyse(t, a, full, frequency, bins, half_width):
    """Reuse the established spectra and observed-count phase decomposition."""
    spec = calculate_spectra(t, a)
    energy = spec["variance"] / 2
    df = spec["frequency"][1] - spec["frequency"][0]
    np.testing.assert_allclose(spec["rectangular"].sum(axis=0)*df/2, energy,
                               rtol=1e-8, atol=1e-12)
    bands = {}
    for hz in (2., 5.):
        select = abs(spec["frequency"]-hz) <= half_width + df*1e-6
        if not select.any():
            raise ValueError(f"No spectral bins in {hz:g} Hz band")
        bands[hz] = spec["rectangular"][select].sum(axis=0)*df/2
    result = dict(energy=energy, full=full, cov=covariance(a), bands=bands, spec=spec)
    if frequency is not None:
        part = phase_partition(t, a, frequency, bins)
        theta = 2*np.pi*frequency*t
        beta = np.linalg.lstsq(np.column_stack((np.ones(len(t)), np.cos(theta), np.sin(theta))),
                               a, rcond=None)[0]
        result.update(phase=part, harmonic=beta[1]-1j*beta[2],
                      cv=float(1-part["cv_phase_error"].sum()/part["cv_mean_error"].sum()))
    return result


def run(args):
    source = args.root / "pod.h5"
    original = fingerprint(source)
    if args.output.exists():
        raise FileExistsError("Choose a new output folder; existing figures are not overwritten")
    if args.band_half_width <= 0 or args.bins < 2 or args.display_modes < 1:
        raise ValueError("Band width, bins and display modes must be positive")
    args.output.mkdir(parents=True)
    manifest = dict(status="running", source=original, settings={
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    try:
        data, modal_rows, summaries = {}, [], []
        with h5py.File(source) as f, h5py.File(args.output / "analysis.h5", "w") as dst:
            meta = json.loads(f.attrs["metadata_json"])
            if meta["status"] != "complete":
                raise ValueError("Input POD has not completed")
            modes = np.stack([f["mode_"+k][:] for k in "uvw"])
            coords = {k: f[k][:]/1200 for k in "zy"}
            ev = f["eigenvalue"][:]
            rank = len(ev)
            if any(j < 1 or j > rank for j in args.selected_modes + args.pair):
                raise ValueError(f"Selected modes and pair must be between 1 and {rank}")
            for name, g in f["datasets"].items():
                m = json.loads(g.attrs["metadata_json"])
                key = (m["station_D"], m["fraction_from_upstream"])
                case = m["case"]
                if case not in CASES:
                    raise ValueError(f"Unexpected case: {case}")
                frequency = None if case == "Static" else (2. if case.endswith("LF") else 5.)
                print(f"Analysing {name}", flush=True)
                r = analyse(g["t"][:], g["temporal_coefficients"][:], m["total_energy"],
                            frequency, args.bins, args.band_half_width)
                if r["full"] <= 0:
                    raise ValueError(f"Nonpositive full energy: {name}")
                np.testing.assert_allclose(r["energy"], g["modal_variance"][:]/2, rtol=1e-7, atol=1e-11)
                np.testing.assert_allclose(r["energy"]/r["full"], g["energy_fraction"][:], rtol=1e-7, atol=1e-11)
                r.update(x=m["plane_x_D"], case=case, metadata=m)
                data.setdefault(key, {})[case] = r
                out = dst.create_group(name)
                out.attrs["metadata_json"] = json.dumps(m)
                out["energy"] = r["energy"]
                out["covariance"] = r["cov"]
                for hz, b in r["bands"].items():
                    out[f"band_{hz:g}Hz_energy"] = b
                for k, value in r["spec"].items():
                    out.create_dataset("spectra/"+k, data=value)
                if frequency:
                    for k, value in r["phase"].items():
                        out.create_dataset("phase/"+k, data=value)
                    out["harmonic"] = r["harmonic"]
                for j, e in enumerate(r["energy"]):
                    modal_rows.append(dict(dataset=name, station_D=key[0],
                        plane_fraction=key[1], x_D=r["x"], case=case, mode=j+1,
                        energy=e, percent_full_case_plane=100*e/r["full"],
                        band_2Hz_energy=r["bands"][2.][j], band_5Hz_energy=r["bands"][5.][j],
                        phase_energy=r["phase"]["coherent"][j] if frequency else None))
                summaries.append(dict(dataset=name, x_D=r["x"], case=case, full_energy=r["full"],
                    saved_fraction=r["energy"].sum()/r["full"],
                    phase_fraction_full=r["phase"]["coherent"].sum()/r["full"] if frequency else None,
                    phase_cv=r["cv"] if frequency else None,
                    phase90_modes=",".join(str(j+1) for j in energy_set(r["phase"]["coherent"])) if frequency else None))
            keys = sorted(data, key=lambda k: data[k][next(iter(data[k]))]["x"])
            for key in keys:
                if set(data[key]) != set(CASES):
                    raise ValueError(f"Missing cases at {key}")
            static_rows, similarities = [], []
            for key in keys:
                d = data[key]
                for case in CASES[1:]:
                    r = d[case]
                    v, fraction = subspace(d["Static"]["cov"], r["cov"], .9)
                    phase_cov = covariance(r["phase"]["phase_means"], r["phase"]["phase_counts"])
                    static_rows.append(dict(station_D=key[0], plane_fraction=key[1], x_D=r["x"],
                        case=case, dimension=v.shape[1], resolved_fraction=fraction,
                        full_fraction=fraction*r["energy"].sum()/r["full"],
                        phase_fraction=float(np.trace(v.T@phase_cov@v)/np.trace(phase_cov))
                        if np.trace(phase_cov)>0 else float("nan"), phase_cv=r["cv"]))
                for suffix in ("LF", "HF"):
                    a, b = d["Surge"+suffix], d["Pitch"+suffix]
                    hz = 2. if suffix == "LF" else 5.
                    similarities.append(dict(station_D=key[0], x_D=a["x"], family=suffix,
                        total_overlap=overlap(a["energy"], b["energy"]),
                        band_overlap=overlap(a["bands"][hz], b["bands"][hz]),
                        phase_overlap=overlap(a["phase"]["coherent"], b["phase"]["coherent"]),
                        harmonic_similarity=float(abs(np.vdot(a["harmonic"], b["harmonic"])) /
                            (np.linalg.norm(a["harmonic"])*np.linalg.norm(b["harmonic"]))),
                        surge_cv=a["cv"], pitch_cv=b["cv"]))
        write_csv(args.output/"modal_energy.csv", modal_rows)
        write_csv(args.output/"case_plane_summary.csv", summaries)
        write_csv(args.output/"static_subspace.csv", static_rows)
        write_csv(args.output/"surge_pitch_similarity.csv", similarities)
        print("Rendering figures", flush=True)
        plot(data, keys, coords, modes, ev, static_rows, similarities, args)
        if fingerprint(source) != original:
            raise ValueError("Input POD changed during plotting")
        manifest.update(status="complete", datasets=len(summaries), planes=len(keys),
                        saved_modes=rank, source_unchanged=True,
                        validation="Coefficient energy, full-energy fractions and PSD Parseval checked; phase variance closure checked by reused phase_partition",
                        phase_reference="Original recording t; no independently measured platform phase alignment")
        manifest_path.write_text(json.dumps(manifest, indent=2))
        (args.output/"README.md").write_text(report(args), encoding="utf-8")
        print(f"Complete: {args.output.resolve()}", flush=True)
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        manifest_path.write_text(json.dumps(manifest, indent=2))
        raise


def plane_title(key, data):
    return f'{key[0]:g}D, {key[1]:.0%}: x/D={data[key]["Static"]["x"]:.3f}'


def panels(keys, figsize=(15, 10)):
    cols = 3
    fig, axes = plt.subplots(int(np.ceil(len(keys)/cols)), cols, figsize=figsize,
                             squeeze=False, layout="constrained")
    for ax in axes.flat[len(keys):]:
        ax.set_visible(False)
    return fig, list(axes.flat)


def downstream(ax, data, keys, case, values, **kwargs):
    # Connect within measured volumes only; no implied observations across gaps.
    for i, station in enumerate(sorted(set(k[0] for k in keys))):
        group = [k for k in keys if k[0] == station]
        ax.plot([data[k][case]["x"] for k in group], [values(data[k][case]) for k in group],
                "o-", color=COLORS[case], label=LABELS[case] if i == 0 else None, **kwargs)


def plot(data, keys, coords, modes, ev, static_rows, similarities, args):
    out = args.output
    plt.rcParams.update({"font.size":9, "pdf.fonttype":42, "svg.fonttype":"none"})
    n = min(args.display_modes, len(ev))
    stations = sorted(set(k[0] for k in keys))
    absolute_max = max(data[k][c]["energy"][:n].max() for k in keys for c in CASES)
    relative_max = max((100*data[k][c]["energy"][:n]/data[k][c]["full"]).max() for k in keys for c in CASES)
    delta_max = max(abs(data[k][c]["energy"][:n]-data[k]["Static"]["energy"][:n]).max() for k in keys for c in CASES[1:])
    delta_relative_max = max((100*abs(data[k][c]["energy"][:n]-data[k]["Static"]["energy"][:n])/data[k]["Static"]["full"]).max() for k in keys for c in CASES[1:])
    for station in stations:
        group = [k for k in keys if k[0] == station]
        for difference in (False, True):
            fig, axes = plt.subplots(len(group), 2, figsize=(14, 3*len(group)+1), squeeze=False, layout="constrained")
            for i, key in enumerate(group):
                d = data[key]
                cases = CASES[1:] if difference else CASES
                values = np.array([d[c]["energy"][:n] for c in cases])
                if difference:
                    values -= d["Static"]["energy"][:n]
                    relative = 100*values/d["Static"]["full"]
                else:
                    relative = 100*values/np.array([d[c]["full"] for c in cases])[:, None]
                for col, arr in enumerate((values, relative)):
                    limit = (delta_max if col == 0 else delta_relative_max) if difference else (absolute_max if col == 0 else relative_max)
                    im = axes[i,col].imshow(arr, aspect="auto", origin="upper",
                        extent=(.5,n+.5,len(cases)-.5,-.5), vmin=-limit if difference else 0,
                        vmax=limit, cmap="RdBu_r" if difference else "magma")
                    axes[i,col].set(yticks=range(len(cases)), yticklabels=[LABELS[c] for c in cases],
                        xlabel="Common mode", title=plane_title(key,data))
                    if i == 0:
                        axes[i,col].set_title(("Absolute" if col == 0 else "Relative")+"\n"+plane_title(key,data))
                    if i == len(group)-1:
                        label = ("Moving minus Static energy (m²/s²)" if difference else "Modal energy (m²/s²)") if col == 0 else (
                            "100 (moving − Static) / full Static energy (%)" if difference else "100 modal / full energy of this case and plane (%)")
                        fig.colorbar(im, ax=axes[:,col], location="bottom", label=label, shrink=.9)
            fig.suptitle("Change from Static at the same plane" if difference else "Absolute and case-plane-normalized modal energy")
            save(fig,out,f'{"02_static_difference" if difference else "01_modal_energy"}_{station:g}D')
    for coherent in (False, True):
        fig, axes = panels(keys)
        for ax, key in zip(axes, keys):
            for case in CASES[1:] if coherent else CASES:
                r = data[key][case]
                energy = r["phase"]["coherent"] if coherent else r["energy"]
                denominator = energy.sum() if coherent else r["full"]
                ax.plot(np.arange(1,len(ev)+1),100*np.cumsum(energy)/denominator,
                        color=COLORS[case],label=LABELS[case])
            ax.set(title=plane_title(key,data),xlabel="Number of leading common modes",
                   ylabel="Cumulative energy (%)",ylim=(0,102))
        axes[0].legend(fontsize=7)
        fig.suptitle("Phase energy capture / resolved phase energy" if coherent else "Cumulative modal energy / full case-plane energy")
        save(fig,out,"03b_phase_capture" if coherent else "03_cumulative_energy")
    for suffix, hz in (("LF",2.),("HF",5.)):
        fig, axes = panels(keys)
        for ax,key in zip(axes,keys):
            for case in ("Static","Surge"+suffix,"Pitch"+suffix):
                r=data[key][case]
                ax.plot(np.arange(1,n+1),r["bands"][hz][:n],color=COLORS[case],label=LABELS[case])
            ax.set(title=plane_title(key,data),xlabel="Common mode",ylabel="Band energy (m²/s²)",yscale="log")
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{suffix}: {hz:g} ± {args.band_half_width:g} Hz band; includes broadband background")
        save(fig,out,f"04_forcing_band_{suffix}")
        fig, axes = panels(keys)
        pair=np.array(args.pair)-1
        phase=np.arange(args.bins)*360/args.bins+180/args.bins
        for ax,key in zip(axes,keys):
            notes=[]
            for case in ("Surge"+suffix,"Pitch"+suffix):
                r=data[key][case]
                for j,ls in zip(pair,("-","--")):
                    ax.plot(phase,r["phase"]["phase_means"][:,j],ls,color=COLORS[case],
                            label=f"{LABELS[case]}, mode {j+1}")
                h=r["harmonic"]
                lag=np.degrees(np.angle(h[pair[1]]*np.conj(h[pair[0]])))
                notes.append(f'{case[:-2]}: Δφ={lag:.0f}°, CV={r["cv"]:.2f}')
            ax.set(title=plane_title(key,data),xlabel="Recording-based forcing phase (°)",ylabel="Coefficient (m/s)")
            ax.text(.02,.97,"\n".join(notes),transform=ax.transAxes,va="top",fontsize=7,
                    bbox=dict(facecolor="white",alpha=.8,edgecolor="none"))
        axes[-1].legend(fontsize=6)
        fig.suptitle(f"{suffix} mode pair {args.pair}: phase averages; arbitrary recording phase origin\n"
                     "Δφ is mode 2 of the selected pair minus mode 1; CV is the all-mode held-out-cycle score")
        save(fig,out,f"06_phase_pair_{suffix}")
    selected=np.array(args.selected_modes)-1
    fig,axes=plt.subplots(len(selected),3,figsize=(11,2.6*len(selected)),squeeze=False,layout="constrained")
    fields=modes[:,selected]*np.sqrt(ev[selected])[None,:,None,None]
    limit=np.nanmax(abs(fields))
    for i,j in enumerate(selected):
        for ic,k in enumerate("uvw"):
            im=axes[i,ic].pcolormesh(coords["y"],coords["z"],fields[ic,i],cmap="RdBu_r",
                                    vmin=-limit,vmax=limit,shading="nearest")
            axes[i,ic].set(title=f"Mode {j+1}: {k}",xlabel="y/D",ylabel="z/D",aspect="equal")
    fig.colorbar(im,ax=axes,label="Mode × pooled coefficient RMS (m/s)",shrink=.6)
    fig.suptitle("Common transverse modes: same spatial fields for every case and plane")
    save(fig,out,"05_shared_spatial_modes")
    for quantity in ("absolute","relative","band_LF","band_HF"):
        fig,axes=plt.subplots(int(np.ceil(len(selected)/2)),2,figsize=(12,3*np.ceil(len(selected)/2)),squeeze=False,layout="constrained")
        for ax,j in zip(axes.flat,selected):
            cases=CASES
            if quantity.startswith("band"):
                suffix=quantity[-2:];hz=2. if suffix=="LF" else 5.
                cases=("Static","Surge"+suffix,"Pitch"+suffix)
                value=lambda r:r["bands"][hz][j]
            else:
                value=(lambda r:r["energy"][j]) if quantity=="absolute" else (lambda r:100*r["energy"][j]/r["full"])
            for case in cases:
                downstream(ax,data,keys,case,value)
            ax.set(title=f"Mode {j+1}",xlabel="Plane x/D",ylabel="Energy (%)" if quantity=="relative" else "Energy (m²/s²)")
        for ax in list(axes.flat)[len(selected):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f"Downstream modal activity: {quantity.replace('_',' ')}\nConnections only within measured volumes")
        save(fig,out,"07_downstream_"+quantity)
    fig,axes=plt.subplots(2,1,figsize=(15,7),layout="constrained")
    for ax,column,title in zip(axes,("resolved_fraction","phase_fraction"),("Moving resolved energy","Moving resolved phase energy")):
        values=np.array([[next(r[column] for r in static_rows if r["station_D"]==k[0] and r["plane_fraction"]==k[1] and r["case"]==c) for k in keys] for c in CASES[1:]])
        im=ax.imshow(100*values,vmin=0,vmax=100,aspect="auto",cmap="viridis")
        for i,c in enumerate(CASES[1:]):
            for j,k in enumerate(keys):
                text=f"{100*values[i,j]:.0f}%"
                if column=="phase_fraction":text+=f'\nCV {data[k][c]["cv"]:.2f}'
                ax.text(j,i,text,ha="center",va="center",fontsize=7,color="white" if values[i,j]<.5 else "black")
        dims=[next(r["dimension"] for r in static_rows if r["station_D"]==k[0] and r["plane_fraction"]==k[1]) for k in keys]
        ax.set(yticks=range(4),yticklabels=[LABELS[c] for c in CASES[1:]],
               xticks=range(len(keys)),xticklabels=[f'{data[k]["Static"]["x"]:.2f}\nk={dim}' for k,dim in zip(keys,dims)],
               xlabel="x/D and Static subspace dimension",title=title)
    fig.colorbar(im,ax=axes,label="Energy in local Static-90% subspace (%)")
    fig.suptitle("Static subspace at each plane within saved modes; spatial overlap, not causal inheritance")
    save(fig,out,"08_static_subspace")
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout="constrained")
    for ax,suffix in zip(axes,("LF","HF")):
        for column,label in (("total_overlap","Total energy"),("band_overlap","Forcing band"),
                             ("phase_overlap","Phase energy"),("harmonic_similarity","Harmonic spatial similarity")):
            for i,station in enumerate(stations):
                rows=sorted([r for r in similarities if r["family"]==suffix and r["station_D"]==station],key=lambda r:r["x_D"])
                ax.plot([r["x_D"] for r in rows],[r[column] for r in rows],"o-",
                        color=f"C{('total_overlap','band_overlap','phase_overlap','harmonic_similarity').index(column)}",
                        label=label if i==0 else None)
        ax.set(title=suffix,xlabel="x/D",ylabel="Similarity",ylim=(0,1.03));ax.legend(fontsize=8)
    fig.suptitle("Surge–Pitch similarity: interpret with response strength and phase prediction scores")
    save(fig,out,"09_surge_pitch_similarity")


def report(args):
    return f"""# Plane GPOD plots

Source: `{args.root}`. All modes are shared across all cases and planes.

- 01: physical modal energies and percentages of the same case-plane's full fluctuation energy.
- 02: moving minus Static at the same plane, absolute and divided by that plane's full Static energy.
- 03: cumulative energy in pooled mode order; full-energy denominator. 03b uses resolved phase energy.
- 04: rectangular-PSD integrals in forcing bands ±{args.band_half_width:g} Hz, with Static background.
- 05: selected shared spatial modes, scaled by pooled coefficient RMS.
- 06: selected pair's phase averages and first-harmonic phase difference; all-mode held-out-cycle CV.
- 07: selected modes versus actual downstream position, with no lines across unmeasured gaps.
- 08: moving energy projected onto local Static covariance eigenvectors explaining 90% of resolved Static energy.
- 09: normalized modal-distribution overlap and complex harmonic spatial similarity between Surge and Pitch.

PNG, PDF and SVG figures, full-mode CSV tables and `analysis.h5` are saved.
The latter contains per-recording PSDs, phase coefficients and covariances.
The input file is read-only and its size/mtime fingerprint is checked afterwards.

Normalizations use the final common mask and the full mean-imputed fluctuation energy,
not just the first 100 modes. Means and mean-flow energy are excluded.
Frequency-band energy includes background and leakage. Phase averages can overfit weak
responses: consult held-out-cycle CV, particularly for HF and downstream planes.
The fitted spatial basis uses the full recordings, so CV is conditional temporal validation.
Phase zero comes from recorded time, not independent platform-phase measurements.
Mode signs are arbitrary; selected-pair phase differences depend on that convention.
Static-subspace capture measures spatial overlap within the saved modes, not causal inheritance.
Adjacent planes share recordings and are not independent experimental repeats.
No uncertainty intervals or statistical significance are asserted.

The first {args.display_modes} modes are displayed in heatmaps; all saved modes appear in CSV/HDF5.
Spatial/downstream modes: {args.selected_modes}; phase pair: {args.pair}.
Existing code is reused from `plot_modal_phase_energy.py`, `analyze_pooled_mode_activity.py`
and `ptv_flow/pod_spectra.py`.
"""


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("outputs/pooled_planes_valid50_validated_modes100"))
    p.add_argument("--output",type=Path,default=Path("outputs/pooled_plane_pod_figures"))
    p.add_argument("--display-modes",type=int,default=30)
    p.add_argument("--selected-modes",type=int,nargs="+",default=[1,2,3,4,5,6])
    p.add_argument("--pair",type=int,nargs=2,default=[1,2])
    p.add_argument("--bins",type=int,default=32)
    p.add_argument("--band-half-width",type=float,default=.2)
    return p


if __name__=="__main__":
    run(parser().parse_args())
