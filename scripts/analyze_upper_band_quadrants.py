"""Compare instantaneous and phase-coherent Ruv quadrants on common upper-band support."""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from scripts import plot_reynolds_shear_stresses as stress
from scripts.reynolds_stress_robustness import interpolation_matrix, moving_block_counts
from ptv_flow.forcing_response import group_sums


CASES = ("Static", "SurgeLF", "PitchLF")
BASE = Path("outputs/figures/transport_valid_gt50")
ROOT = Path("E:/binning64voxel50overlap/outputs/interpolation_x5_t2_t-x-y-z_N10")
LABELS = {"Static": "Static", "SurgeLF": "LF surge", "PitchLF": "LF pitch"}
COLORS = {"Static": "#666666", "SurgeLF": "#0072B2", "PitchLF": "#D55E00"}
QUADRANTS = ("Q1", "Q2", "Q3", "Q4", "Q2+Q4", "Net")
BOUNDS = stress.REGIONS["upper_band"]
U_INF = 4.0
BLOCK_SECONDS = 1.0
MIN_VALID_DRAW_FRACTION = 0.9
SCALE = 1000
AXIS_LABEL = r"$R_{uv}/U_\infty^2$ ($\times 10^{-3}$)"


def load_inputs(root, station, cases=CASES):
    loaded, sources = {}, {}
    for case in cases:
        label = f"{case}_{station:g}D"
        source = root / label / "interpolated_velocity.nc"
        with h5py.File(BASE / "reynolds_shear_stresses/native" / f"{label}.h5") as cache:
            provenance = json.loads(cache.attrs["provenance_json"])
            actual = stress.fingerprint(source)
            if any(actual[k] != provenance["source"][k] for k in ("bytes", "mtime_ns")):
                raise ValueError(f"Raw record differs from native stress cache: {source}")
            coords = [cache[f"{a}_D"][:] for a in "zyx"]
            maps = {k: cache[k][:] for k in ("support", "valid_fraction", "total_uv", "coherent_uv")}
            meta = json.loads(cache.attrs["metadata_json"])
        loaded[case] = coords, maps, meta
        sources[case] = actual
    return loaded, sources


def weights_on_grid(coords, common, x_bounds, y_bounds):
    bounds = (BOUNDS["z"], y_bounds, x_bounds)
    widths = [stress.clipped_widths(stress.cell_edges(c), b) for c, b in zip(coords, bounds)]
    weights = widths[0][:, None, None] * widths[1][None, :, None] * widths[2][None, None, :] * common
    coverage = weights.sum() / np.prod([hi - lo for lo, hi in bounds])
    return weights.ravel() / weights.sum() if coverage else weights.ravel(), float(coverage)


def read_velocity(source, coords, meta, selected):
    with h5py.File(source) as f:
        t = f["t"][:].astype(float)
        if len(t) != meta["snapshots"] or np.any(np.diff(t) <= 0):
            raise ValueError(f"Unexpected time axis: {source}")
        for axis, c, origin in zip("zyx", coords, (meta["rotor_z"], meta["rotor_y"], 0)):
            np.testing.assert_allclose((f[axis][:].astype(float) - origin) / meta["rotor_diameter"], c)
        ijk = np.unravel_index(selected, f["u"].shape[1:])
        box = tuple(slice(int(a.min()), int(a.max()) + 1) for a in ijk)
        local = np.ravel_multi_index(tuple(a - s.start for a, s in zip(ijk, box)),
                                    tuple(s.stop - s.start for s in box))
        u, v = (np.empty((len(t), len(selected)), dtype=np.float64) for _ in range(2))
        valid = np.empty(u.shape, dtype=bool)
        fills = [[value for attr in ("_FillValue", "missing_value")
                  for value in np.asarray(f[k].attrs.get(attr, [])).ravel()] for k in "uvw"]
        block = min(f["u"].chunks[0] if f["u"].chunks else 100, 250)
        for start in range(0, len(t), block):
            stop = min(start + block, len(t))
            sl = (slice(start, stop),) + box
            data = [f[k][sl].reshape(stop - start, -1)[:, local] for k in "uvw"]
            good = np.logical_and.reduce([np.isfinite(a) for a in data])
            for a, values in zip(data, fills):
                for value in values:
                    good &= a != value
            if meta["zero_invalid"]:
                good &= np.logical_or.reduce([a != 0 for a in data])
            if meta["exclude_filled"]:
                good &= ~f["filled_mask"][sl].reshape(stop - start, -1)[:, local].astype(bool)
            valid[start:stop] = good
            u[start:stop] = np.where(good, data[0], 0)
            v[start:stop] = np.where(good, data[1], 0)
    return t, u, v, valid


def four_quadrants(du, dv, weights, frequency=False):
    """Reduce sample or phase axis; weights already include validity and occupancy."""
    up, vp = du >= 0, dv >= 0
    flags = (up & vp, ~up & vp, ~up & ~vp, up & ~vp)
    weighted_product = du * dv * weights / U_INF**2
    stress_q = np.stack([np.sum(weighted_product, axis=0, where=q) for q in flags], axis=-1)
    freq_q = np.stack([np.sum(weights, axis=0, where=q) for q in flags], axis=-1) if frequency else None
    return stress_q, freq_q


def instantaneous(u, v, valid, multiplicity, frequency=False):
    counts = multiplicity @ valid
    weights = valid * (multiplicity[:, None] / counts)
    return four_quadrants(u - (multiplicity @ u) / counts,
                          v - (multiplicity @ v) / counts, weights, frequency)


def instantaneous_draws(u, v, valid, multipliers, units, spatial, fast_pool=None):
    results = np.empty((len(multipliers), len(QUADRANTS)))
    samples = multipliers[:, units].copy(order="C")
    if fast_pool is not None:
        counts = samples @ valid
        scale = np.divide(1., counts, out=np.zeros_like(counts), where=counts > 0)
        mean_u, mean_v = (samples @ u) * scale, (samples @ v) * scale
    for i, sample_counts in enumerate(samples):
        if fast_pool is None:
            q, _ = instantaneous(u, v, valid, sample_counts)
            pooled = spatial @ q
        elif np.any(counts[i] == 0):
            pooled = np.full(4, np.nan)
        else:
            pooled = fast_pool(u, v, valid, sample_counts, mean_u[i], mean_v[i], spatial * scale[i])
        results[i] = extend(pooled)
    return results


def pool_quadrants(u, v, valid, mult, mean_u, mean_v, weights):
    """Whole-slab bootstrap reduction, with a compiled fast path when available."""
    pooled = np.zeros(4)
    for i in range(len(mult)):
        if mult[i] == 0:
            continue
        for j in range(len(weights)):
            if valid[i, j]:
                a = u[i, j] - mean_u[j]
                b = v[i, j] - mean_v[j]
                if a >= 0:
                    q = 0 if b >= 0 else 3
                else:
                    q = 1 if b >= 0 else 2
                pooled[q] += a * b * weights[j] * mult[i]
    return pooled / U_INF**2


def coherent(counts, sums, frequency=False):
    totals = counts.sum(axis=0)
    supported = np.all(counts > 0, axis=0)
    means = sums / np.maximum(counts, 1)
    fluct = means - (sums.sum(axis=1) / totals)[:, None]
    quadrants, freq = four_quadrants(*fluct, counts / totals, frequency)
    quadrants[~supported] = np.nan
    return quadrants, freq


def extend(values):
    return np.concatenate([values, (values[..., 1] + values[..., 3])[..., None],
                           values.sum(axis=-1, keepdims=True)], axis=-1)


def run_station(root, station, replicates, fast_pool=None, cases=CASES):
    loaded, sources = load_inputs(root, station, cases)
    coords, aligned, common, bins = stress.align_station(loaded)
    if not bins or np.any(np.diff(bins) != 1):
        raise ValueError("Expected a contiguous set of retained streamwise slabs")
    xb = (bins[0] / 10, (bins[-1] + 1) / 10)
    central = min(bins, key=lambda b: (round(abs((b + .5) / 10 - station), 10), b))
    central_bounds = (central / 10, (central + 1) / 10)
    y_edges = np.linspace(*BOUNDS["y"], 7)
    regions = [("band", xb, BOUNDS["y"]), ("central_slab", central_bounds, BOUNDS["y"])]
    regions += [("height", xb, (a, b)) for a, b in zip(y_edges[:-1], y_edges[1:])]
    spatial = [weights_on_grid(coords, common, x, y) for _, x, y in regions]
    grid_weights = np.stack([item[0] for item in spatial])
    if any(coverage <= 0 for _, coverage in spatial[:2]):
        raise ValueError(f"Empty common upper band or central slab at {station:g}D")
    point_rows, draws, audit = [], {}, []
    for ci, case in enumerate(cases):
        print(f"{station:g}D {case}: reading upper-band velocity", flush=True)
        native, maps, meta = loaded[case]
        native_weights = (sparse.csr_matrix(grid_weights) @ interpolation_matrix(native, coords)).tocsr()
        selected = np.unique(native_weights.indices)
        w = native_weights[:, selected].toarray()
        t, u, v, valid = read_velocity(Path(sources[case]["path"]), native, meta, selected)
        np.testing.assert_allclose(valid.mean(axis=0), maps["valid_fraction"].ravel()[selected], atol=1e-12)
        ones = np.ones(len(t))
        inst_q, inst_freq = instantaneous(u, v, valid, ones, True)
        products = {"instantaneous": (inst_q, inst_freq, "total_uv")}
        freq = meta["frequency_hz"]
        # Moving cases use whole forcing cycles. Static uses 0.1 s units.
        unit_hz = freq or 10.
        units = np.floor((t - t[0]) * unit_hz + 1e-5).astype(int)
        nu = units.max() + 1
        expected = 1 / (unit_hz * np.median(np.diff(t)))
        if not np.all(np.abs(np.bincount(units) - expected) < 1.01):
            raise ValueError("Unexpected partial resampling unit")
        if freq:
            nb = meta["phase_bins"]
            phase = np.mod(2 * np.pi * freq * t + meta["phase_offset"], 2 * np.pi)
            phase_bin = np.minimum((phase * nb / (2 * np.pi)).astype(int), nb - 1)
            count, sums = group_sums(np.stack((u, v)), valid, units * nb + phase_bin, nu * nb)
            count = count.reshape(nu, nb, -1)
            sums = sums.reshape(2, nu, nb, -1)
            if np.any(count.sum(axis=0) < meta["min_phase_samples"]):
                raise ValueError("Phase support differs from reference")
            phase_q, phase_freq = coherent(count.sum(axis=0), sums.sum(axis=1), True)
            products["coherent"] = (phase_q, phase_freq, "coherent_uv")
        for method, (q, occ, field) in products.items():
            native_expected = maps[field].ravel()[selected] / U_INF**2
            np.testing.assert_allclose(q.sum(axis=1), native_expected, atol=2e-12, rtol=1e-8)
            np.testing.assert_allclose(w @ q.sum(axis=1), grid_weights @ np.nan_to_num(
                aligned[case][field].ravel()) / U_INF**2, atol=2e-12)
            estimates, frequencies = extend(w @ q), extend(w @ occ)
            for ri, (region, (x0, x1), (y0, y1)) in enumerate(regions):
                coverage = spatial[ri][1]
                for qi, quadrant in enumerate(QUADRANTS):
                    fraction = frequencies[ri, qi]
                    point_rows.append(dict(station=station, case=case, method=method, region=region,
                                           x_low=x0, x_high=x1, y_low=y0, y_high=y1, coverage=coverage,
                                           quadrant=quadrant, stress=estimates[ri, qi] if coverage else np.nan,
                                           fraction=fraction if coverage else np.nan,
                                           conditional_product=estimates[ri, qi] / fraction if fraction else np.nan))
        slab = w[1] > 0
        slab_w = w[1, slab]
        u_slab, v_slab, valid_slab = [np.ascontiguousarray(a[:, slab]) for a in (u, v, valid)]
        del u, v, valid
        multiplicities = moving_block_counts(nu, round(BLOCK_SECONDS * unit_hz), replicates,
                                             20261204 + round(100 * station) + ci)
        print(f"{station:g}D {case}: {replicates} central-slab draws ({slab.sum()} native voxels)", flush=True)
        instant_draws = instantaneous_draws(u_slab, v_slab, valid_slab, multiplicities,
                                            units, slab_w, fast_pool)
        draws[case, "instantaneous"] = instant_draws
        if freq:
            count_slab = count[:, :, slab]
            sums_slab = sums[:, :, :, slab]
            phase_draws = np.empty_like(instant_draws)
            for i, mult in enumerate(multiplicities):
                c = np.einsum("i,ibv->bv", mult, count_slab)
                s = np.einsum("i,kibv->kbv", mult, sums_slab)
                q, _ = coherent(c, s)
                phase_draws[i] = extend(slab_w @ q)
            draws[case, "coherent"] = phase_draws
        audit.append(dict(case=case, frequency_hz=freq, samples=len(t), native_voxels=len(selected),
                          central_slab_voxels=int(slab.sum()), **sources[case]))
    points = pd.DataFrame(point_rows)
    central_points = points[points.region == "central_slab"].set_index(["case", "method", "quadrant"]).stress
    comparisons = [(c, "Static", "instantaneous") for c in cases[1:]]
    comparisons += [("PitchLF", "SurgeLF", method) for method in ("instantaneous", "coherent")]
    if "SurgeHF" in cases:
        comparisons += [(a, b, "instantaneous") for a, b in
                        (("SurgeHF", "SurgeLF"), ("PitchHF", "PitchLF"), ("PitchHF", "SurgeHF"))]
    contrasts = []
    for a, b, method in comparisons:
        samples = draws[a, method] - draws[b, method]
        for i, q in enumerate(QUADRANTS):
            valid = samples[np.isfinite(samples[:, i]), i]
            lo, hi = (np.percentile(valid, (2.5, 97.5))
                      if len(valid) >= MIN_VALID_DRAW_FRACTION * replicates else (np.nan, np.nan))
            contrasts.append(dict(station=station, case=a, reference=b, method=method, quadrant=q,
                                  x_low=central_bounds[0], x_high=central_bounds[1], coverage=spatial[1][1],
                                  estimate=central_points[a, method, q] - central_points[b, method, q],
                                  low=lo, high=hi, valid_draws=len(valid)))
    return points, pd.DataFrame(contrasts), audit


def save(fig, out, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=200)
    plt.close(fig)


def plot(points, contrasts, out):
    stations = points.station.unique()
    fig, axes = plt.subplots(len(stations), 2, figsize=(10, 3.2 * len(stations)),
                             squeeze=False, sharey="row", layout="constrained")
    for row, station in enumerate(stations):
        for col, method in enumerate(("instantaneous", "coherent")):
            ax = axes[row, col]
            p = points[(points.station == station) & (points.region == "band") & (points.method == method)]
            for i, case in enumerate(CASES):
                g = p[p.case == case].set_index("quadrant")
                if not g.empty:
                    ax.bar(np.arange(5) + (i - 1) * .23, g.loc[[*QUADRANTS[:4], "Net"], "stress"] * SCALE,
                           width=.21, color=COLORS[case], label=LABELS[case])
            ax.axhline(0, color=".35", lw=.8)
            ax.set(xticks=np.arange(5), xticklabels=[*QUADRANTS[:4], "Net"], ylabel=AXIS_LABEL,
                   title=f"{station:g}D · {method.capitalize()} · {p.coverage.iloc[0]:.0%} coverage")
            if row == 0:
                ax.legend(frameon=False, ncol=3, fontsize=9)
    fig.suptitle(r"Upper shear layer ($0.35<y/D<0.65$, $|z/D|<0.2$)")
    save(fig, out, "quadrant_budgets")

    fig, axes = plt.subplots(len(stations), 3, figsize=(11, 3 * len(stations)),
                             squeeze=False, layout="constrained")
    p = points[(points.region == "height") & (points.method == "instantaneous")].copy()
    p["height"] = (p.y_low + p.y_high) / 2
    profile_rows = []
    for row, station in enumerate(stations):
        for col, q in enumerate(("Q2", "Q4", "Net")):
            ax = axes[row, col]
            g = p[(p.station == station) & (p.quadrant == q)].set_index(["case", "height"])
            baseline = g.loc["Static"]
            for case in CASES[1:]:
                a = g.loc[case]
                delta = (a.stress - baseline.stress) * SCALE
                coverage = a.coverage
                profile_rows.extend(dict(station=station, case=case, quadrant=q, y_D=h, coverage=coverage[h],
                                         moving_minus_static=x / SCALE) for h, x in delta.items())
                good = coverage >= .5
                ax.plot(delta.where(good), delta.index, "o-", color=COLORS[case], label=LABELS[case])
                partial = (coverage >= .1) & ~good
                ax.plot(delta[partial], delta.index[partial], "o", mfc="white", color=COLORS[case])
            ax.axvline(0, color=".35", lw=.8)
            ax.set(xlabel=r"Moving $-$ static ($\times 10^{-3}U_\infty^2$)",
                   ylim=BOUNDS["y"], title=f"{station:g}D · {q}")
            if col == 0:
                ax.set_ylabel(r"$y/D$")
            if row == col == 0:
                ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Instantaneous stress by height · Open symbols show 10–50% coverage")
    pd.DataFrame(profile_rows).to_csv(out / "height_contrasts.csv", index=False)
    save(fig, out, "height_contrasts")

    fig, axes = plt.subplots(1, len(stations), figsize=(5 * len(stations), 3.6),
                             squeeze=False, layout="constrained")
    for ax, station in zip(axes[0], stations):
        p = contrasts[(contrasts.station == station) & (contrasts.reference == "Static")]
        shown = ["Q1", "Q2", "Q3", "Q4", "Net"]
        for i, case in enumerate(CASES[1:]):
            g = p[p.case == case].set_index("quadrant").loc[shown]
            x = np.arange(len(shown)) + (i - .5) * .26
            ax.vlines(x, g.low * SCALE, g.high * SCALE, color=COLORS[case], lw=1.5)
            ax.scatter(x, g.estimate * SCALE, color=COLORS[case], label=LABELS[case], zorder=3)
        ax.axhline(0, color=".35", lw=.8)
        ax.set(xticks=np.arange(len(shown)), xticklabels=shown,
               ylabel=r"Moving $-$ static ($\times 10^{-3}U_\infty^2$)",
               title=f"{station:g}D · {g.x_low.iloc[0]:g} < x/D < {g.x_high.iloc[0]:g}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncol=2)
    fig.suptitle("Instantaneous central-slab contrasts · Pointwise 95% block intervals")
    save(fig, out, "slab_contrasts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stations", nargs="+", type=float, default=[2.25, 3.5])
    parser.add_argument("--replicates", type=int, default=499)
    parser.add_argument("--all-cases", action="store_true", help="Include HF cases on the shared five-case mask.")
    args = parser.parse_args()
    if args.output is None:
        args.output = BASE / ("upper_band_quadrants_all_cases" if args.all_cases else "upper_band_quadrants")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        from numba import njit
    except ImportError:
        fast_pool = None
    else:
        fast_pool = njit(pool_quadrants)
    with threadpool_limits(limits=1):
        cases = tuple(stress.CASES) if args.all_cases else CASES
        results = [run_station(args.root, station, args.replicates, fast_pool, cases) for station in args.stations]
    points = pd.concat([r[0] for r in results], ignore_index=True)
    contrasts = pd.concat([r[1] for r in results], ignore_index=True)
    points.to_csv(args.output / "quadrant_estimates.csv", index=False)
    contrasts.to_csv(args.output / "slab_contrasts.csv", index=False)
    manifest = dict(bounds_D=BOUNDS, normalization_velocity_m_s=U_INF, bootstrap_block_s=BLOCK_SECONDS,
                    replicates=args.replicates, phase_bins=32, hole_threshold=0,
                    minimum_valid_bootstrap_fraction=MIN_VALID_DRAW_FRACTION,
                    native_closure="Verified each native point against saved total and coherent Ruv.",
                    estimator="Classify native local velocities before interpolation and clipped volume averaging.",
                    sources={f"{s:g}D": r[2] for s, r in zip(args.stations, results)})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not args.all_cases:
        plot(points, contrasts, args.output)


if __name__ == "__main__":
    main()
