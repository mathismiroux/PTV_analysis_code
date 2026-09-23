"""Compare existing common-support POD modes and saved spectra; never rerun POD."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def spatial_similarity(flow, static, weight):
    """Signed weighted cosine of vector fields shaped (mode, component, voxel)."""
    supported = weight > 0
    a, b = flow[..., supported], static[..., supported]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite mode on retained support")
    root = np.sqrt(weight[supported])
    a = (a * root).reshape(len(a), -1)
    b = (b * root).reshape(len(b), -1)
    norm = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None, :]
    return np.divide(a @ b.T, norm, out=np.full(norm.shape, np.nan), where=norm > 0)


def spectral_overlap(fa, pa, fb, pb):
    """Integral of minimum unit-area PSDs, on a shared interpolated frequency grid."""
    low, high = max(fa[0], fb[0]), min(fa[-1], fb[-1])
    grid = np.unique(np.r_[fa[(fa >= low) & (fa <= high)], fb[(fb >= low) & (fb <= high)]])
    if len(grid) < 2:
        raise ValueError("No overlapping spectral range")
    a = np.column_stack([np.interp(grid, fa, p) for p in pa.T])
    b = np.column_stack([np.interp(grid, fb, p) for p in pb.T])
    na, nb = np.trapezoid(a, grid, axis=0), np.trapezoid(b, grid, axis=0)
    if np.any(na <= 0) or np.any(nb <= 0):
        raise ValueError("Zero spectral area")
    a, b = a / na, b / nb
    return np.array([[np.trapezoid(np.minimum(x, y), grid) for y in b.T] for x in a.T])


def load(root, case, station, pod_folder, spectra_folder):
    path = root / f"{case}_{station:g}D" / pod_folder / "pod.h5"
    with h5py.File(path) as f:
        data = {k: f[k][:] for k in ("x", "y", "z", "support", "spatial_weight",
                                    "energy_fraction", "relative_eigen_residual")}
        # Only small saved spatial arrays are read, not the raw velocity record.
        data["modes"] = np.stack([f["mode_" + c][:] for c in "uvw"], axis=1)
        data["metadata"] = json.loads(f.attrs["metadata_json"])
    spectrum_path = path.parent / spectra_folder / "modal_spectra.h5"
    with h5py.File(spectrum_path) as f:
        data["frequency"] = f["welch_frequency"][:]
        data["psd"] = f["welch"][:]
        data["spectral_metadata"] = json.loads(f.attrs["metadata_json"])
    recorded_source = Path(data["spectral_metadata"]["pod_file"])
    if recorded_source.resolve() != path.resolve():
        raise ValueError(f"Spectra belong to a different POD: {spectrum_path}")
    if data["psd"].shape[1] != len(data["modes"]) or len(data["modes"]) < 5:
        raise ValueError("Require at least five modes and corresponding spectra")
    data["paths"] = [str(path.resolve()), str(spectrum_path.resolve())]
    return data


def save_figure(fig, stem, output, pdf):
    fig.savefig(output / (stem + ".png"), dpi=180)
    fig.savefig(output / (stem + ".pdf"))
    pdf.savefig(fig)
    plt.close(fig)


def spatial_panel(pair, station, plane, keep, diameter, output, pdf):
    reference = pair["Flow"]
    x, y, z = [reference[c] / diameter for c in "xyz"]
    # Pick the nearest supported slice to the requested physical centre.
    support = reference["support"].astype(bool) & keep[None, None, :]
    if plane == "xy":
        candidates = np.flatnonzero(support.any(axis=(1, 2)))
        index = candidates[np.argmin(abs(z[candidates]))]
        horizontal, vertical = x[keep], y
        extract = lambda modes: modes[:, :, index, :, :][..., keep]
        location = f"z/D = {z[index]:.3f}"
    else:
        candidates = np.flatnonzero(support.any(axis=(0, 1)))
        index = candidates[np.argmin(abs(x[candidates] - np.mean(x[keep])))]
        horizontal, vertical = z, y
        extract = lambda modes: modes[..., index].transpose(0, 1, 3, 2)
        location = f"x/D = {x[index]:.3f}"
    fields = {case: extract(data["display_modes"]) for case, data in pair.items()}
    limit = max(np.nanmax(abs(values)) for values in fields.values())
    fig, axes = plt.subplots(5, 6, figsize=(13, 10.5), layout="constrained", sharex=True, sharey=True)
    for mode in range(5):
        for col in range(6):
            component, case = col // 2, ("Flow", "Static")[col % 2]
            ax = axes[mode, col]
            artist = ax.pcolormesh(horizontal, vertical, fields[case][mode, component],
                                   cmap="RdBu_r", vmin=-limit, vmax=limit, shading="auto", rasterized=True)
            ax.set_facecolor("0.92")
            ax.set_aspect("equal")
            fraction = pair[case]["energy_fraction"][mode] * 100
            ax.set_title(f"M{mode+1} · {fraction:.1f}%", fontsize=8)
            if mode == 0:
                ax.set_title(f"{case}: {'uvw'[component]}\nM1 · {fraction:.1f}%", fontsize=9)
            if col == 0:
                ax.set_ylabel("y/D")
            if mode == 4:
                ax.set_xlabel("x/D" if plane == "xy" else "z/D")
            ax.tick_params(labelsize=7)
    fig.colorbar(artist, ax=axes, shrink=.7, label="Dimensionless spatial mode (shared scale)", pad=.015)
    fig.suptitle(f"{station:g}D · first five modes, {plane} plane · {location}\n"
                 "Rows follow energy rank, not matched pairs; percentages refer to each full-volume POD", fontsize=12)
    save_figure(fig, f"modes_{station:g}D_{plane}", output, pdf)
    return dict(plane=plane, slice_index=int(index), location=location, symmetric_color_limit=float(limit))


def run(args):
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    if args.diameter <= 0 or args.slab_width_d <= 0 or args.edge_slabs < 0 or args.max_hz <= 0:
        raise ValueError("Invalid geometry/frequency settings")
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    loaded, audits, matches, pages = {}, [], [], []
    for station in args.stations:
        pair = {case: load(root, case, station, args.pod_folder, args.spectra_folder)
                for case, root in (("Flow", args.flow_root), ("Static", args.static_root))}
        a, b = pair["Flow"], pair["Static"]
        for key in ("x", "y", "z", "support", "spatial_weight"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"Common grid/support/weights required: {station}D {key}")
        bins = np.floor(np.round(a["x"] / args.diameter / args.slab_width_d, 10)).astype(int)
        keep = (bins >= bins.min()+args.edge_slabs) & (bins <= bins.max()-args.edge_slabs)
        weight = a["spatial_weight"] * keep[None, None, :]
        if not weight.any():
            raise ValueError("No interior support remains")
        flat = {case: d["modes"].reshape(len(d["modes"]), 3, -1) for case, d in pair.items()}
        signed = spatial_similarity(flat["Flow"][:5], flat["Static"], weight.ravel())
        similarity = np.abs(signed)
        overlap = spectral_overlap(a["frequency"], a["psd"][:, :5], b["frequency"], b["psd"])
        if not np.isfinite(similarity).all():
            raise ValueError("A compared mode has no finite interior norm")
        for i in range(5):
            best5, bestall = int(np.argmax(similarity[i, :5])), int(np.argmax(similarity[i]))
            matches.append(dict(station_D=station, flow_mode=i+1, best_static_first5=best5+1,
                                similarity_first5=float(similarity[i, best5]),
                                best_static_saved=bestall+1, similarity_saved=float(similarity[i, bestall]),
                                spectral_overlap_best_saved=float(overlap[i, bestall])))
        # Fix only arbitrary display signs; never reorder energy-ranked modes.
        for case, d in pair.items():
            signs = []
            for mode in range(5):
                if case == "Flow":
                    vector = flat[case][mode, :, weight.ravel() > 0]
                    sign = np.sign(vector.ravel()[np.argmax(abs(vector))]) or 1
                else:
                    ref = int(np.argmax(similarity[:, mode]))
                    sign = (np.sign(signed[ref, mode]) or 1) * pair["Flow"]["display_signs"][ref]
                signs.append(float(sign))
            d["display_signs"] = signs
            d["display_modes"] = d["modes"][:5] * np.array(signs)[:, None, None, None, None]
        loaded[station] = (pair, keep, similarity, overlap)
        audits.append(dict(station_D=station, interior_voxels=int((weight > 0).sum()),
                           sources={c: d["paths"] for c, d in pair.items()},
                           display_signs={c:d["display_signs"] for c,d in pair.items()},
                           first5_residuals={c:d["relative_eigen_residual"][:5].tolist() for c,d in pair.items()}))
    args.output.mkdir(parents=True)
    with PdfPages(args.output / "flow_static_mode_panels.pdf") as pdf:
        fig, axes = plt.subplots(len(args.stations), 2, figsize=(9, 3.2*len(args.stations)),
                                 squeeze=False, layout="constrained")
        for row, station in enumerate(args.stations):
            _, _, similarity, overlap = loaded[station]
            for col, (matrix, title) in enumerate(((similarity[:, :5], "Spatial similarity |weighted cosine|"),
                                                  (overlap[:, :5], "Spectral overlap (unit-area Welch PSD)"))):
                ax = axes[row, col]
                im = ax.imshow(matrix, vmin=0, vmax=1, cmap="cividis")
                for i in range(5):
                    for j in range(5):
                        ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                                color="white" if matrix[i,j] < .5 else "black", fontsize=9)
                ax.set(xticks=range(5), xticklabels=range(1,6), yticks=range(5), yticklabels=range(1,6),
                       xlabel="Static mode", ylabel=f"{station:g}D · Flow mode", title=title)
                fig.colorbar(im, ax=ax, shrink=.8)
        fig.suptitle("Do the first five Flow and Static modes resemble each other?", fontsize=13)
        save_figure(fig, "similarity_overview", args.output, pdf)
        pages.append("similarity_overview")
        fig, axes = plt.subplots(5, len(args.stations), figsize=(12, 11), squeeze=False,
                                 sharex=True, sharey=True, layout="constrained")
        for col, station in enumerate(args.stations):
            pair = loaded[station][0]
            for mode in range(5):
                ax = axes[mode,col]
                for case, color, style in (("Flow", "#0072B2", "--"), ("Static", "#D55E00", "-")):
                    d = pair[case]
                    p = d["psd"][:,mode]
                    normalized = p / np.trapezoid(p, d["frequency"])
                    positive = d["frequency"] > 0
                    ax.semilogy(d["frequency"][positive], normalized[positive], color=color,
                                linestyle=style, linewidth=1.25, label=case)
                ax.set_title(f"{station:g}D · M{mode+1}", fontsize=10)
                ax.set_xlim(0, args.max_hz)
                ax.grid(alpha=.15)
                if col == 0:
                    ax.set_ylabel("Normalized PSD [Hz⁻¹]")
                if mode == 4:
                    ax.set_xlabel("Frequency [Hz]")
        axes[0,0].legend(frameon=False)
        fig.suptitle("First-five modal frequency distributions · normalized over the full saved frequency range\n"
                     "Same-rank overlays are not matched modes; spectra retain original POD volume", fontsize=12)
        save_figure(fig, "frequency_panel", args.output, pdf)
        pages.append("frequency_panel")
        for audit, station in zip(audits, args.stations):
            pair, keep, _, _ = loaded[station]
            audit["slices"] = [spatial_panel(pair, station, plane, keep, args.diameter, args.output, pdf)
                                for plane in ("xy", "yz")]
            pages.extend([f"modes_{station:g}D_xy", f"modes_{station:g}D_yz"])
    with (args.output / "best_matches.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(matches[0]))
        writer.writeheader(); writer.writerows(matches)
    arrays = {}
    for station, (_, _, similarity, overlap) in loaded.items():
        arrays[f"spatial_{station:g}D"] = similarity
        arrays[f"spectral_{station:g}D"] = overlap
    np.savez_compressed(args.output / "similarity_matrices.npz", **arrays)
    notes = ("Spatial similarity is absolute weighted cosine across u/v/w on the retained interior 3D support. "
             "It is sign invariant, not a probability or proof of a shared physical mechanism. "
             "Best matches are independent per Flow mode (not a one-to-one assignment). "
             "Spectral overlap integrates the minimum of unit-area Welch PSDs over their shared saved frequency range. "
             "It compares distributions, not phase or coherence across separate recordings. "
             "PODs are unchanged; spectra and energy fractions retain their original full-volume support and mean-imputed gaps. "
             "Only spatial views and spatial similarities exclude first/last slab. Near-degenerate modes can rotate within their subspace.")
    (args.output / "manifest.json").write_text(json.dumps(dict(
        stations=args.stations, diameter=args.diameter, edge_slabs=args.edge_slabs,
        slab_width_d=args.slab_width_d, max_hz=args.max_hz, volumes=audits, method=notes), indent=2))
    report = ["# Flow–Static POD comparison", "", notes, "",
              "| Station | Flow mode | Best Static (first 5) | Spatial similarity | Best Static (all saved) | Spatial similarity | Spectral overlap of best saved match |",
              "|---|---|---|---|---|---|---|"]
    for r in matches:
        report.append(f"| {r['station_D']:g}D | {r['flow_mode']} | {r['best_static_first5']} | {r['similarity_first5']:.3f} | "
                      f"{r['best_static_saved']} | {r['similarity_saved']:.3f} | {r['spectral_overlap_best_saved']:.3f} |")
    (args.output / "report.md").write_text("\n".join(report), encoding="utf-8")
    html = '<!doctype html><meta charset="utf-8"><title>Flow–Static POD comparison</title><style>body{max-width:1300px;margin:30px auto;font:16px sans-serif}img{width:100%}p{line-height:1.5}</style>'
    html += '<h1>Flow–Static POD comparison</h1><p><a href="flow_static_mode_panels.pdf">Download all panels (PDF)</a> · <a href="report.md">Methods and best matches</a></p><p>'+notes+'</p>'
    for page in pages:
        html += f'<h2>{page.replace("_", " ")}</h2><a href="{page}.pdf"><img src="{page}.png"></a>'
    (args.output / "index.html").write_text(html, encoding="utf-8")
    print(f"Saved {len(pages)} panels: {args.output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-root", type=Path, required=True)
    parser.add_argument("--static-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stations", type=float, nargs="+", default=[1, 3.5, 4.75])
    parser.add_argument("--pod-folder", default="pod_common_valid80_modes100")
    parser.add_argument("--spectra-folder", default="modal_spectra_common100")
    parser.add_argument("--diameter", type=float, default=1200.)
    parser.add_argument("--edge-slabs", type=int, default=1)
    parser.add_argument("--slab-width-d", type=float, default=.1)
    parser.add_argument("--max-hz", type=float, default=20.)
    run(parser.parse_args())
