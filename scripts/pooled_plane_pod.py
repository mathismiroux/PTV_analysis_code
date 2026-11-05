"""Agnese-style pooled POD across cases and transverse planes (three components)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
from ptv_flow.pod import cell_widths
from ptv_flow.pod_support import fingerprint
from ptv_flow.pooled_pod import aligned_blocks, spatial_pod


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(plan_path, mask_dir):
    plan = json.loads(Path(plan_path).read_text())
    coverage = json.loads((mask_dir / "coverage.json").read_text())
    with np.load(mask_dir / "plane_support.npz") as f:
        coords = {k: f[k].astype(float) * 1200 for k in "zy"}
        mask = f["common"].astype(bool)
        np.testing.assert_allclose(f["plane_x_D"], [p["plane_x_D"] for p in coverage["planes"]])
    if mask.shape != (len(coords["z"]), len(coords["y"])) or not mask.any():
        raise ValueError("Invalid or empty plane mask")
    groups, records = [], []
    for group in plan["groups"]:
        planes = [p for p in coverage["planes"] if p["station_D"] == group["distance_d"]]
        if not planes:
            continue
        planes = sorted(planes, key=lambda p: p["plane_x_D"])
        target = dict(coords, x=np.array([p["plane_x_D"] * 1200 for p in planes]))
        for case in group["cases"]:
            if case["case"] not in coverage["cases"]:
                continue
            source = fingerprint(case["source"])
            if source not in group["sources"]:
                raise ValueError(f"Source changed since mask preparation: {case['source']}")
            with h5py.File(case["source"]) as f:
                nt = len(f["t"])
                if nt != case["snapshots"]:
                    raise ValueError("Snapshot count changed")
                for k in "zyx":
                    if target[k][0] < f[k][0] or target[k][-1] > f[k][-1]:
                        raise ValueError(f"Target requires extrapolation: {case['case']} {k}")
            ids = []
            for p in planes:
                ids.append(len(records))
                records.append(dict(case=case["case"], station_D=group["distance_d"],
                                    fraction_from_upstream=p["fraction_from_upstream"],
                                    plane_x_D=p["plane_x_D"], snapshots=nt,
                                    source=source))
            groups.append(dict(source=source, target=target, ids=ids))
    expected = len(coverage["planes"]) * len(coverage["cases"])
    if len(records) != expected:
        raise ValueError(f"Expected {expected} case-plane datasets; found {len(records)}")
    return plan, coords, mask, groups, records


def run(args):
    plan, coords, candidate, groups, records = prepare(args.plan, args.mask_dir)
    n0 = int(candidate.sum())
    ns = sum(r["snapshots"] for r in records)
    print(f"{len(records)} datasets; {n0} candidate points; {ns} snapshots pooled", flush=True)
    print(f"Temporary raw array: {ns * 3 * n0 * 4 / 1e9:.2f} GB; "
          f"weighted array up to {ns * 3 * n0 * 8 / 1e9:.2f} GB", flush=True)
    if args.check_inputs:
        return
    if args.output.exists():
        raise FileExistsError("Choose a new output folder; existing outputs are not overwritten")
    args.output.mkdir(parents=True)
    manifest = dict(status="running", method="common transverse-plane POD across cases and locations",
                    settings=vars(args).copy(), dataset_count=len(records),
                    candidate_points=n0, input_plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
                    mask_sha256=hashlib.sha256((args.mask_dir / "plane_support.npz").read_bytes()).hexdigest(),
                    weighting="equal case-plane datasets; no energy normalization",
                    missing_policy="separate mean per case-plane; missing fluctuations set to zero",
                    coordinates="source mm; plane locations from saved coverage; D=1200 mm")
    manifest["settings"] = {k: str(v) if isinstance(v, Path) else v
                            for k, v in manifest["settings"].items()}
    def save_status():
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    save_status()
    try:
        with tempfile.TemporaryDirectory(prefix="plane_pod_", dir=args.scratch) as tmp:
            raw = np.memmap(Path(tmp) / "raw.dat", dtype="float32", mode="w+", shape=(ns, 3, n0))
            matrix = None
            try:
                offset = 0
                for r in records:
                    r["start"] = offset
                    offset += r["snapshots"]
                    r["stop"] = offset
                threshold = plan["settings"]["min_valid_fraction"]
                passed = np.ones(n0, dtype=bool)
                for group in groups:
                    print(f"Reading {group['source']['path']}", flush=True)
                    counts = np.zeros((len(group["ids"]), n0), dtype=np.int64)
                    with h5py.File(group["source"]["path"]) as src:
                        t = src["t"][:]
                        if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
                            raise ValueError("Time coordinate must be finite and increasing")
                        for start, stop, values, valid in aligned_blocks(
                                src, group["target"], plan["settings"]["exclude_filled"],
                                plan["settings"]["zero_invalid"]):
                            for ip, ir in enumerate(group["ids"]):
                                r = records[ir]
                                ok = valid[..., ip][:, candidate]
                                v = values[..., ip][:, :, candidate].transpose(1, 0, 2)
                                raw[r["start"] + start:r["start"] + stop] = np.where(ok[:, None], v, np.nan)
                                counts[ip] += ok.sum(axis=0)
                    if fingerprint(group["source"]["path"]) != group["source"]:
                        raise ValueError("Source changed while reading")
                    for ip, ir in enumerate(group["ids"]):
                        r = records[ir]
                        r["t"] = t
                        r["counts"] = counts[ip]
                        passed &= counts[ip] >= max(2, int(np.ceil(threshold * len(t))))
                support = candidate.copy()
                support[candidate] = passed
                np.savez_compressed(args.output / "validated_support.npz", **coords,
                                    candidate=candidate, support=support,
                                    valid_counts=np.array([r["counts"] for r in records]))
                manifest.update(validated_points=int(passed.sum()),
                                removed_points=int((~passed).sum()))
                save_status()
                if not passed.all() and args.mask_policy == "strict":
                    raise ValueError(f"{(~passed).sum()} candidate points fail post-interpolation "
                                     f"{threshold:.0%} completeness. Audit saved; use a NEW output "
                                     "and --mask-policy shrink to intersect all validated masks.")
                if not passed.any():
                    raise ValueError("No common points satisfy post-interpolation completeness")
                nv = int(passed.sum())
                area = cell_widths(coords["z"])[:, None] * cell_widths(coords["y"])[None, :]
                weights = np.where(support, area / area[support].sum(), 0)
                sqrtw = np.sqrt(np.tile(weights[support], 3))
                matrix = np.memmap(Path(tmp) / "weighted.dat", dtype="float64",
                                   mode="w+", shape=(ns, 3 * nv))
                for r in records:
                    nt = r["snapshots"]
                    sums = np.zeros((3, nv))
                    for start in range(r["start"], r["stop"], 256):
                        v = np.asarray(raw[start:min(start + 256, r["stop"])])[:, :, passed]
                        sums += np.nansum(v, axis=0, dtype=np.float64)
                    mean = sums / r["counts"][passed]
                    r["mean"] = mean
                    r["scale"] = 1 / np.sqrt(len(records) * nt)
                    total = 0.
                    for start in range(r["start"], r["stop"], 256):
                        stop = min(start + 256, r["stop"])
                        v = np.asarray(raw[start:stop])[:, :, passed].astype(float) - mean
                        v = np.nan_to_num(v, nan=0).reshape(stop - start, -1) * sqrtw
                        total += np.sum(v * v) / nt
                        matrix[start:stop] = v * r["scale"]
                    r["total_energy"] = float(total / 2)
                matrix.flush()
                basis, ev, trace, residual = spatial_pod(
                    matrix, args.modes, args.oversampling, args.iterations, args.seed)
                np.testing.assert_allclose(basis.T @ basis, np.eye(len(ev)), atol=1e-8)
                summary = []
                variances = []
                with h5py.File(args.output / "pod.h5", "w") as f:
                    for key, value in dict(**coords, support=support, spatial_weight=weights,
                                           eigenvalue=ev, energy_fraction=ev / trace,
                                           relative_eigen_residual=residual).items():
                        f[key] = value
                    modes = (basis / sqrtw[:, None]).reshape(3, nv, -1)
                    for ic, key in enumerate("uvw"):
                        full = np.full((len(ev), *support.shape), np.nan)
                        full[:, support] = modes[ic].T
                        f["mode_" + key] = full
                    for idx, r in enumerate(records):
                        coeff = np.empty((r["snapshots"], len(ev)))
                        for start in range(r["start"], r["stop"], 256):
                            stop = min(start + 256, r["stop"])
                            coeff[start-r["start"]:stop-r["start"]] = matrix[start:stop] @ basis / r["scale"]
                        var = np.mean(coeff**2, axis=0)
                        variances.append(var)
                        captured = float(var.sum() / 2)
                        if captured > r["total_energy"] + 1e-8:
                            raise ValueError("Projection exceeds full energy")
                        label = f'{r["case"]}_{r["station_D"]:g}D_p{round(100*r["fraction_from_upstream"])}'
                        g = f.create_group("datasets/" + label)
                        for key, value in dict(t=r["t"], temporal_coefficients=coeff,
                                               modal_variance=var, mean=r["mean"],
                                               valid_fraction=r["counts"][passed]/r["snapshots"],
                                               coefficient_covariance=coeff.T @ coeff / len(coeff)).items():
                            g[key] = value
                        fraction = var / (2 * r["total_energy"]) if r["total_energy"] else np.zeros_like(var)
                        g["energy_fraction"] = fraction
                        metadata = {k: r[k] for k in ("case", "station_D", "plane_x_D",
                                                     "fraction_from_upstream", "source", "snapshots", "total_energy")}
                        g.attrs["metadata_json"] = json.dumps(metadata)
                        folder = args.output / "datasets" / label
                        folder.mkdir(parents=True)
                        np.savetxt(folder / "coefficients.csv", np.column_stack((r["t"], coeff)),
                                   delimiter=",", header="time," + ",".join(f"mode_{j+1}" for j in range(len(ev))), comments="")
                        write_csv(folder / "modal_energy.csv", [
                            dict(mode=j+1, energy=float(var[j]/2), fraction_full_case_plane=float(fraction[j]))
                            for j in range(len(ev))])
                        summary.append(dict(dataset=label, total_energy=r["total_energy"],
                                            captured_energy=captured,
                                            captured_fraction=captured/r["total_energy"] if r["total_energy"] else 0,
                                            residual_energy=r["total_energy"]-captured))
                    np.testing.assert_allclose(np.mean(variances, axis=0), ev, rtol=1e-6, atol=1e-10)
                    np.testing.assert_allclose(np.mean([r["total_energy"] for r in records]), trace/2, rtol=1e-8)
                    manifest.update(status="complete", saved_modes=len(ev),
                                    total_pooled_energy=trace/2,
                                    saved_energy_fraction=float(ev.sum()/trace),
                                    retained_area_m2=float(area[support].sum()/1e6),
                                    max_relative_eigen_residual=float(residual.max()))
                    f.attrs["metadata_json"] = json.dumps(manifest)
                write_csv(args.output / "case_plane_summary.csv", summary)
                write_csv(args.output / "pooled_modal_energy.csv", [
                    dict(mode=j+1, energy=float(ev[j]/2), fraction=float(ev[j]/trace),
                         relative_eigen_residual=float(residual[j])) for j in range(len(ev))])
            finally:
                raw._mmap.close()
                if matrix is not None:
                    matrix._mmap.close()
        save_status()
        print(f"Complete: {args.output.resolve()}", flush=True)
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        save_status()
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=Path("outputs/pod_common_wake_valid50_review/plan.json"))
    p.add_argument("--mask-dir", type=Path, default=Path("outputs/common_plane_coverage_40_60_80_without_1p625D"))
    p.add_argument("--output", type=Path, default=Path("outputs/pooled_planes_valid50_modes100"))
    p.add_argument("--scratch", type=Path, help="Existing temporary-storage directory; default system temp")
    p.add_argument("--modes", type=int, default=100)
    p.add_argument("--oversampling", type=int, default=15)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mask-policy", choices=("strict", "shrink"), default="strict",
                   help="Strict stops if any requested point fails; shrink uses the validated intersection")
    p.add_argument("--check-inputs", action="store_true", help="Check paths, provenance and geometry without reading velocity arrays")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
