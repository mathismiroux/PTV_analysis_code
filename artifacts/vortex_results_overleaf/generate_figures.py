"""Reproduce the Overleaf vortex figures from the saved analysis inputs."""

import argparse
from datetime import datetime, timezone
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib import patheffects
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd


FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parents[1]
OUTPUTS = ROOT / "outputs/figures"
OUTPUT = FOLDER / "figures"
MEAN_CSV = ROOT / "artifacts/paper_section31/figures/radial_spanwise_vorticity/radial_mean_omega_z_with_1p625D.csv"
PHASE_FOLDER = OUTPUTS / "surge_vorticity_phase_75overlap"
VOLUME = Path("E:/binning64voxel50overlap/allvar_invalidnan/SurgeLF_1D.nc")
CROSSING_Q_VOLUME = Path("E:/binning64voxel75overlap_z0/SurgeLF_1D__b64v75oz3allvar_f.nc")
INTERACTION_VOLUME = VOLUME.with_name("SurgeLF_1.625D.nc")
INTERACTION_TRACKS = OUTPUTS / "q_peak_1.625D_Q60_y030_10s"
INTERACTION_FRAMES = range(1524, 1574, 7)  # Tracking frames at 200 Hz.
INTERACTION_HISTORY_START = INTERACTION_FRAMES.start - 40  # Keep the initial 200 ms of context.
INTERACTION_LEVEL = 250
VORTEX_COLORS = ("#16877a", "#c13979", "#e1a532")
CENTREPLANE_FONT_SIZE = 13
CROSSING_FONT_SIZE = 8


def centreplane_vorticity_data(cases, stations):
    from scipy.interpolate import RegularGridInterpolator

    cache = MEAN_CSV.parent / "mean_cache"
    tables = []
    for station in stations:
        with np.load(cache / f"Static_{station:g}D.npz") as reference:
            x = reference["x"]
        x = x[(x >= x.min() + .1*np.ptp(x)) & (x <= x.max() - .1*np.ptp(x))]
        y = np.linspace(0, .7, 71)
        xx, yy = np.meshgrid(x, y)
        target = np.stack((np.zeros_like(xx), yy, xx), axis=-1)
        fields = []
        for case in cases:
            with np.load(cache / f"{case}_{station:g}D.npz") as data:
                z = data["z"]
                hi = np.searchsorted(z, 0)
                slab = slice(hi-1, hi+1)
                mean = np.where(data["support"], data["mean"], np.nan)
                field = mean[slab]
                grid = (z[slab], data["y"], data["x"])
                plane = RegularGridInterpolator(grid, field, bounds_error=False)(target)
                if case == "SurgeHF" and station == 1.625:
                    # Interpolate across the closest valid samples on either side of z=0.
                    recovered = np.full(mean.shape[1:], np.nan)
                    for j, k in np.argwhere(~np.isfinite(field).all(axis=0)):
                        if not (.30 <= data["y"][j] <= .43 and 1.50 <= data["x"][k] <= 1.92):
                            continue
                        valid = np.isfinite(mean[:, j, k])
                        below = np.flatnonzero(valid & (z < 0))
                        above = np.flatnonzero(valid & (z > 0))
                        if below.size and above.size:
                            pair = [below[-1], above[0]]
                            recovered[j, k] = np.interp(0, z[pair], mean[pair, j, k])
                        elif valid.any():
                            nearest = np.flatnonzero(valid)
                            index = nearest[np.argmin(np.abs(z[nearest]))]
                            recovered[j, k] = mean[index, j, k]
                    central = np.interp(0, z[slab], [0, 1])
                    native = (1-central)*field[0] + central*field[1]
                    filled = np.where(np.isfinite(native), native, recovered)
                    fill = RegularGridInterpolator(grid[1:], filled, bounds_error=False)(target[..., 1:])
                    plane = np.where(np.isfinite(plane), plane, fill)
                fields.append(plane)
        for case, field in zip(cases, fields):
            tables.append(pd.DataFrame({
                "case": case, "station_D": station, "x_D": xx.ravel(), "r_D": yy.ravel(),
                "mean_omega_z_D_over_Uinf": field.ravel(),
            }))
    return pd.concat(tables, ignore_index=True)


def mean_vorticity(centreplane=False):
    stations = (1., 1.625, 2.25)
    data = pd.read_csv(MEAN_CSV).query("station_D in @stations")
    column = "mean_omega_z_D_over_Uinf"
    cases = ("Static", "SurgeLF", "SurgeHF", "PitchLF", "PitchHF")
    limit = data[column].abs().max()
    coordinate = "y" if centreplane else "r"
    if centreplane:
        data = centreplane_vorticity_data(cases, stations)
    labels = ("Static", "Surge\n$St=0.6$", "Surge\n$St=1.5$", "Pitch\n$St=0.6$", "Pitch\n$St=1.5$")
    radial = np.sort(data.r_D.unique())
    bounds = data.groupby("station_D").x_D.agg(["min", "max"]).loc[list(stations)].to_numpy()
    x = np.unique(np.r_[np.linspace(bounds[0, 0], bounds[-1, 1], 950), bounds.ravel()])
    weights = np.ones((len(stations), len(x)))
    for i, (start, end) in enumerate(zip(bounds[1:, 0], bounds[:-1, 1])):
        fade = np.clip((x - start) / (end - start), 0, 1)
        weights[i] *= 1 - fade
        weights[i+1] *= fade
    contour_color = "#a25214"
    if centreplane:
        labels = ("Static", "Surge,\n$St=0.6$", "Surge,\n$St=1.5$",
                  "Pitch,\n$St=0.6$", "Pitch,\n$St=1.5$")
    fig, axes = plt.subplots(5, 1, figsize=(6.97, 7.3) if centreplane else (8.55, 9.3),
                             sharex=True, sharey=True)
    if centreplane:
        fig.subplots_adjust(left=.24, right=.84, top=.957, bottom=.142, hspace=.24)
    else:
        fig.subplots_adjust(left=.18, right=.865, top=.964, bottom=.115, hspace=.095)
    for row, (case, label, ax) in enumerate(zip(cases, labels, axes)):
        grids = []
        for station in stations:
            grid = data[data.case.eq(case) & data.station_D.eq(station)].pivot(
                index="r_D", columns="x_D", values=column).reindex(radial)
            grids.append([np.interp(x, grid.columns, row, left=np.nan, right=np.nan)
                          for row in grid.to_numpy()])
        values = np.asarray(grids)
        valid = np.isfinite(values)
        w = weights[:, None, :] * valid
        denom = w.sum(axis=0)
        available = np.where(valid, values, 0)
        blended = np.divide((available*w).sum(axis=0), denom,
                            out=np.full(denom.shape, np.nan), where=denom > 0)
        lone = valid.sum(axis=0) == 1
        blended[lone] = available.sum(axis=0)[lone]
        ax.set_facecolor("#e4e7ea")
        image = ax.pcolormesh(x, radial, blended, shading="auto", cmap="PRGn",
                              vmin=-limit, vmax=limit, rasterized=True)
        lower, upper = blended[:-1], blended[1:]
        cols = np.arange(len(x))
        for level in (-.5, .5):
            hits = (lower >= level) & (upper < level)
            # The descending branch faces the opposite-sign band.
            i = hits.shape[0] - 1 - np.argmax(hits[::-1], axis=0)
            a, b = lower[i, cols], upper[i, cols]
            fraction = np.divide(a-level, a-b, out=np.zeros(len(x)), where=hits[i, cols])
            branch = radial[i] + fraction*np.diff(radial)[i]
            keep = hits.any(axis=0) & (branch >= .15) & (branch <= .5)
            ax.plot(x, np.where(keep, branch, np.nan), color=contour_color,
                    ls="--", linewidth=.8 if centreplane else 1.18, zorder=3)
        ax.axhline(.5, lw=.75, color=".25", ls="--", alpha=.75, zorder=2)
        ax.set(ylim=(0, .7), yticks=[0, .25, .5], xlim=(x[0], x[-1]))
        ax.set_ylabel(f"${coordinate}/D$", labelpad=3)
        ax.tick_params(labelsize=CENTREPLANE_FONT_SIZE if centreplane else 9, length=2.5)
        if centreplane:
            ax.annotate(f"({chr(97 + row)})", (0, 1), xycoords="axes fraction",
                        xytext=(0, 3), textcoords="offset points", va="bottom")
            ax.text(-.27, .5, label, transform=ax.transAxes, ha="center", va="center")
        else:
            ax.text(-.18, .5, label, transform=ax.transAxes, ha="center",
                    va="center", fontsize=11, linespacing=1.22)
    axes[-1].set_xlabel("$x/D$")
    axes[-1].xaxis.set_major_locator(MultipleLocator(.25))
    bar = fig.colorbar(image, cax=fig.add_axes([.868 if centreplane else .895, .25, .018, .49]))
    bar.set_label(
        r"$\overline{\omega_z}D/U_\infty$" if centreplane else
        r"Signed mean spanwise vorticity, $\overline{\omega_z}D/U_\infty$",
        fontsize=CENTREPLANE_FONT_SIZE if centreplane else 10,
    )
    bar.locator = MaxNLocator(nbins=6, symmetric=True, prune="both")
    bar.update_ticks()
    bar.ax.tick_params(labelsize=CENTREPLANE_FONT_SIZE if centreplane else 9, length=2)
    handles = [
        Line2D([], [], color=contour_color, ls="--", lw=.8 if centreplane else 1.2,
               label=r"$\overline{\omega_z}D/U_\infty=\pm0.5$"),
        Line2D([], [], color=".25", ls="--", lw=.75, label=f"${coordinate}/D=0.5$"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .012 if centreplane else .022),
               ncol=2, frameon=False, fontsize=CENTREPLANE_FONT_SIZE if centreplane else 9)
    suffix = "_centreplane" if centreplane else ""
    return fig, f"vortex_mean_spanwise_vorticity{suffix}"


def phase_vorticity():
    stations = ("1.625D", "2.25D")
    cases = ("SurgeLF", "SurgeHF")
    records = {}
    for station in stations:
        with np.load(PHASE_FOLDER / f"vorticity_phase_{station}.npz") as source:
            records[station] = {key: source[key] for key in source.files}
    limit = np.quantile(np.concatenate([
        np.abs(data[case+"_phase_anomaly"][:, data["common_mask"]]).ravel()
        for data in records.values() for case in cases
    ]), .99)
    cmap = "BrBG"
    fig = plt.figure(figsize=(6.97, 3.55))
    grid = fig.add_gridspec(5, 4, height_ratios=[1, 1, .25, 1, 1], left=.17, right=.885,
                            bottom=.115, top=.875, wspace=.14, hspace=.36)
    case_label_x = -.68
    for station_index, (station, data) in enumerate(records.items()):
        iy = np.flatnonzero((data["SurgeLF_y_D"] >= .43) & (data["SurgeLF_y_D"] <= .53))
        supported = np.flatnonzero(data["common_mask"][1, iy].all(axis=0))
        ix = max(np.split(supported, np.flatnonzero(np.diff(supported) > 1) + 1), key=len)
        if not len(ix):
            raise ValueError(f"No shared upper-wake strip at {station}")
        for case_index, case in enumerate(cases):
            anomaly = data[case+"_phase_anomaly"]
            for col, phase_bin in enumerate((0, 8, 16, 24)):
                ax = fig.add_subplot(grid[3*station_index + case_index, col])
                x, y = data[case+"_x_D"][ix], data[case+"_y_D"][iy]
                # The quarter-cycle phases lie halfway between neighboring bin centers.
                omega = ((anomaly[phase_bin-1, 1] + anomaly[phase_bin, 1]) / 2)[np.ix_(iy, ix)]
                ax.pcolormesh(x, y, omega, cmap=cmap, vmin=-limit, vmax=limit,
                              shading="auto", rasterized=True)
                ax.set_yticks([.45, .50])
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.tick_params(labelsize=CROSSING_FONT_SIZE, length=2, labelleft=col == 0, labelbottom=case_index == 1)
                letter = chr(ord("a") + (2*station_index + case_index)*4 + col)
                ax.text(0, 1.02, f"({letter})", transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=CROSSING_FONT_SIZE, clip_on=False)
                if col == 0:
                    ax.set_ylabel("$y/D$", fontsize=CROSSING_FONT_SIZE)
                    ax.text(case_label_x, .5, ("Surge,\n$St=0.6$", "Surge,\n$St=1.5$")[case_index],
                            transform=ax.transAxes, ha="center", va="center", fontsize=CROSSING_FONT_SIZE)
                if station_index == 0 and case_index == 0:
                    center = ax.get_position()
                    if col == 0:
                        fig.text(center.x0 + case_label_x * center.width, .938, "Platform phase",
                                 ha="center", va="center", fontsize=CROSSING_FONT_SIZE)
                    fig.text((center.x0+center.x1)/2, .938, rf"$ {col*90}^\circ $",
                             ha="center", va="center", fontsize=CROSSING_FONT_SIZE)
    fig.text(.535, .032, "$x/D$", ha="center", fontsize=CROSSING_FONT_SIZE)
    fig.colorbar(ScalarMappable(norm=Normalize(-limit, limit), cmap=cmap),
                 cax=fig.add_axes([.912, .235, .014, .55]), extend="both",
                 label=r"$\widetilde{\omega}_z D/U_\infty$")
    return fig, "vortex_phase_vorticity_lf_hf"


def centerplane_mean_velocity(file, z):
    hi = np.searchsorted(z, 0)
    lo = hi - 1
    weight = -z[lo]/(z[hi]-z[lo])
    n_frames = len(file["t"])
    total = np.zeros(file["u"].shape[-2:])
    count = np.zeros(total.shape, dtype=int)
    for start in range(0, n_frames, 200):
        velocities = []
        for key in "uvw":
            dataset = file[key]
            values = dataset[start:start+200, lo:hi+1].astype(float)
            for attr in ("_FillValue", "missing_value"):
                for fill in np.asarray(dataset.attrs.get(attr, [])).ravel():
                    values[values == fill] = np.nan
            velocities.append(values)
        v = np.asarray(velocities)
        valid = (np.isfinite(v).all(axis=0) & np.any(v != 0, axis=0)).all(axis=1)
        u0 = (1-weight)*v[0, :, 0] + weight*v[0, :, 1]
        total += np.where(valid, u0, 0).sum(axis=0)
        count += valid.sum(axis=0)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > n_frames/2)


def project_swirl(swirl):
    finite = np.isfinite(swirl)
    maximum = np.max(np.where(finite, swirl, -np.inf), axis=0)
    return np.where(finite.any(axis=0), maximum, np.nan)


def masked_q_plane(u, v, w, q, omega):
    valid = np.isfinite([u, v, w, q, omega]).all(axis=0) & ((u != 0) | (v != 0) | (w != 0))
    return np.ma.masked_where(~valid, q)


def draw_vortex_trail(ax, trail, color, linewidth=1.35):
    ax.plot(trail.x, trail.y, color=color, linestyle=(0, (3, 2)), linewidth=linewidth, alpha=1, zorder=3,
            path_effects=[patheffects.Stroke(linewidth=linewidth + .95, foreground="white", alpha=1),
                          patheffects.Normal()])


def crossing(volume, q_volume=None):
    import h5py

    sys.path.insert(0, str(ROOT))
    from scripts.browse_surge_lf_encounters import EncounterBrowser, REVIEW

    rows = pd.read_csv(REVIEW / "SurgeLF_detections.csv")
    ids, colors = (53, 54), VORTEX_COLORS[:2]
    tracks = {identity: rows.loc[rows.track.eq(identity)].sort_values("frame").set_index("frame")
              for identity in ids}
    frames = (489, 509, 529, 538)
    background_color = "#e9edf0"
    fields = EncounterBrowser.__new__(EncounterBrowser)
    with h5py.File(volume) as file:
        fields.volume = file
        fields.xyz = [file[k][:].astype(float)/1000 for k in "xyz"]
        fields.axes = [axis/1.2 for axis in fields.xyz]
        x, y, z = fields.axes
        time = file["t"][:]
        if q_volume is not None:
            with h5py.File(q_volume) as tracking:
                q_time = tracking["t"][:]
                if time.shape != q_time.shape or not np.allclose(time, q_time, atol=1e-6, rtol=0):
                    raise ValueError("The tracking volume and velocity background have different timestamps")
                q_x, q_y = (tracking[key][:].astype(float)/1200 for key in "xy")
                iz = int(np.argmin(abs(tracking["z"][:])))
                q_frames = {}
                for frame in frames:
                    values = []
                    for key in ("u", "v", "w", "qcri", "vorz"):
                        dataset = tracking[key]
                        plane = dataset[frame, iz].astype(float)
                        for attr in ("_FillValue", "missing_value"):
                            for fill in np.asarray(dataset.attrs.get(attr, [])).ravel():
                                plane[plane == fill] = np.nan
                        values.append(plane)
                    q_frames[frame] = masked_q_plane(*values)*.3**2
        velocity = centerplane_mean_velocity(file, z)/4
        outline = "#37b8e3"
        q_plot = q_volume is not None
        fig, axes = plt.subplots(1, 4, figsize=(6.97, 1.9) if q_plot else (11.6, 3.4),
                                 sharex=True, sharey=True)
        if q_plot:
            fig.subplots_adjust(left=.106, right=.86, top=.90, bottom=.34, wspace=.13)
        else:
            fig.subplots_adjust(left=.064, right=.89, top=.905, bottom=.24, wspace=.09)
        for ax, frame, panel in zip(axes, frames, "abcd"):
            ax.set_facecolor(background_color)
            image = ax.pcolormesh(x, y, velocity, shading="auto", cmap="magma",
                                  vmin=0, vmax=1, alpha=.62 if q_volume is not None else None, rasterized=True)
            if q_volume is not None:
                ax.contour(q_x, q_y, q_frames[frame], levels=[60], colors=[outline],
                           linewidths=.8, corner_mask=False, zorder=5)
            else:
                swirl, _ = fields.field(frame)
                ax.contour(x, y, project_swirl(swirl), levels=[200], colors=[outline],
                           linewidths=1.35, corner_mask=False)
            for identity, color in zip(ids, colors):
                track = tracks[identity]
                distance = abs(track.time_star*.3-time[frame])
                if distance.min() > .00251:
                    raise ValueError(f"No reviewed detection for track {identity} in frame {frame}")
                point = track.loc[distance.idxmin()]
                if q_volume is not None:
                    trail = track.reindex(range(track.index[0], point.name + 1))
                    draw_vortex_trail(ax, trail, color, linewidth=.8)
                ax.scatter(point.x, point.y, c=color, s=28 if q_plot else 38,
                           edgecolor="white", linewidth=.6 if q_plot else .85, zorder=4)
            ax.set(ylim=(0, y[-1]), xticks=[.7, 1, 1.3] if q_plot else [.6, .8, 1, 1.2, 1.4],
                   yticks=[0, .2, .4, .6])
            ax.tick_params(labelsize=CROSSING_FONT_SIZE if q_plot else 9, length=3)
            if q_plot:
                ax.set_box_aspect(.80124)
                ax.annotate(f"({panel})", (0, 1), xycoords="axes fraction",
                            xytext=(0, 3), textcoords="offset points", va="bottom")
            else:
                ax.set_aspect("equal")
                ax.text(0, 1.015, f"({panel})", transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=11, clip_on=False, zorder=5)
        fields.field.cache_clear()
    axes[0].set_ylabel("$y/D$")
    if q_plot:
        axes[-1].apply_aspect()
        panel = axes[-1].get_position()
        colorbar_bounds = [.875, panel.y0, .012, panel.height]
        fig.supxlabel("$x/D$", x=.483, y=panel.y0 - 25 / (72 * fig.get_figheight()),
                      fontsize=CROSSING_FONT_SIZE)
    else:
        colorbar_bounds = [.91, .275, .014, .655]
        fig.supxlabel("$x/D$", x=.477, y=.113, fontsize=11)
    bar = fig.colorbar(image, cax=fig.add_axes(colorbar_bounds),
                       label=r"$\overline{u}/U_\infty$", ticks=np.linspace(0, 1, 6), extend="max")
    if q_volume is not None:
        bar.ax.set_facecolor(background_color)
    bar.ax.tick_params(labelsize=CROSSING_FONT_SIZE if q_plot else 9, length=3)
    contour_label = r"$Q^*=60$" if q_volume is not None else r"Swirling strength squared, $200\,\mathrm{s}^{-2}$"
    handles = [Line2D([], [], color=outline, lw=.8 if q_plot else 1.35, label=contour_label)]
    # Track 53 leads track 54 at the first shared detection and in panel (a).
    trail_style = (0, (3, 2)) if q_volume is not None else "none"
    labels = ("Vortex 1", "Vortex 2") if q_volume is not None else ("Leading vortex", "Trailing vortex")
    handles.extend(Line2D([], [], marker="o", color=color, linestyle=trail_style, label=label,
                          **({"lw": .8, "markersize": 3.5} if q_plot else {}))
                   for color, label in zip(colors, labels))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.477, .015),
               ncol=3, frameon=False, fontsize=CROSSING_FONT_SIZE if q_plot else 9.5)
    return fig, "vortex_crossing_lf_Q60" if q_volume is not None else "vortex_crossing_lf_200"


def interaction(volume, criterion):
    import h5py
    from scipy.ndimage import label

    sys.path.insert(0, str(ROOT))
    from scripts.browse_surge_lf_encounters import EncounterBrowser

    mapping = pd.read_csv(INTERACTION_TRACKS / "SurgeLF_1.625D_Q_snapshots_628_633_636_manual_ids.csv")
    detections = pd.read_csv(INTERACTION_TRACKS / "SurgeLF_detections.csv")
    identities = mapping.loc[mapping.status.eq("identified"), ["saved_track_id", "vortex_id"]].drop_duplicates()
    identities["saved_track_id"] = identities.saved_track_id.astype(int)
    in_sequence = detections.frame.between(INTERACTION_HISTORY_START, INTERACTION_FRAMES[-1])
    points = detections.loc[in_sequence].merge(
        identities, left_on="track", right_on="saved_track_id", validate="many_to_one",
    )
    markers = points.groupby(["vortex_id", "frame"], as_index=False)[["x", "y"]].mean()
    history_frames = range(INTERACTION_HISTORY_START, INTERACTION_FRAMES[-1] + 1)
    trajectories = {
        identity: rows.set_index("frame")[["x", "y"]].reindex(history_frames).interpolate(limit_area="inside")
        for identity, rows in markers.groupby("vortex_id")
    }
    with h5py.File(INTERACTION_TRACKS / "cache/SurgeLF_plane.h5") as cache:
        track_times = cache["t"][:]*.3
        review_z = float(cache.attrs["z_D"])
        if criterion == "q":
            q_x, q_y = cache["x"][:], cache["y"][:]
            q_frames = {}
            for frame in INTERACTION_FRAMES:
                q_frames[frame] = masked_q_plane(*(cache[name][frame] for name in ("u", "v", "w", "qcri", "vorz")))

    fields = EncounterBrowser.__new__(EncounterBrowser)
    with h5py.File(volume) as file:
        fields.volume = file
        fields.xyz = [file[k][:].astype(float)/1000 for k in "xyz"]
        x, y, z = [axis/1.2 for axis in fields.xyz]
        time = file["t"][:]
        if time[::2].shape != track_times.shape or not np.allclose(time[::2], track_times, atol=1e-6, rtol=0):
            raise ValueError("Full-volume timestamps do not match the tracking cache")
        mean = centerplane_mean_velocity(file, z)/4
        spacing = [np.median(np.diff(axis)) for axis in (x, y, z)]
        cell_diagonal = np.linalg.norm(spacing)
        outline = "#37b8e3"
        background_color = "#e9edf0"
        background_alpha = .62
        vortex_numbers = {636: 1, 633: 2, 628: 3}
        colors = {identity: VORTEX_COLORS[vortex_numbers[identity] - 1] for identity in sorted(vortex_numbers)}
        q_plot = criterion == "q"
        fig, axes = plt.subplots(2, 4, figsize=(6.97, 3.15) if q_plot else (11.6, 6),
                                 sharex=True, sharey=True)
        if q_plot:
            fig.subplots_adjust(left=.106, right=.86, top=.94, bottom=.21, wspace=.13, hspace=.24)
        else:
            fig.subplots_adjust(left=.064, right=.89, top=.942, bottom=.13, wspace=.09, hspace=.23)
        for ax, track_frame, panel in zip(axes.flat, INTERACTION_FRAMES, "abcdefgh"):
            selected = points.loc[points.frame.eq(track_frame)]
            frame = 2*track_frame
            ax.set_facecolor(background_color)
            image = ax.pcolormesh(x, y, mean, shading="auto", cmap="magma",
                                  vmin=0, vmax=1, alpha=background_alpha, rasterized=True)
            if criterion == "q":
                ax.contour(q_x, q_y, q_frames[track_frame], levels=[60], colors=[outline],
                           linewidths=.8, corner_mask=False)
            else:
                swirl, _ = fields.field(frame)
                regions, _ = label(swirl >= INTERACTION_LEVEL)
                iz, iy, ix = np.nonzero(regions)
                selected_regions = set()
                if ix.size:
                    # Associate each finer-grid detection with a nearby coarse-grid region in 3D.
                    for point in selected.itertuples():
                        distance_sq = (x[ix]-point.x)**2 + (y[iy]-point.y)**2 + (z[iz]-review_z)**2
                        nearest = np.argmin(distance_sq)
                        if distance_sq[nearest] <= cell_diagonal**2:
                            selected_regions.add(regions[iz[nearest], iy[nearest], ix[nearest]])
                for region in sorted(selected_regions):
                    projected = (regions == region).any(axis=0)
                    ax.contour(x, y, projected, levels=[.5], colors=[outline], linewidths=1.15)
            for identity, color in colors.items():
                trail = trajectories[identity].loc[:track_frame]
                draw_vortex_trail(ax, trail, color, linewidth=.8 if q_plot else 1.35)
            positions = {identity: trail.loc[track_frame] for identity, trail in trajectories.items()}
            current = pd.DataFrame.from_dict(positions, orient="index").dropna()
            ax.scatter(current.x, current.y, c=current.index.map(colors), s=28 if q_plot else 132,
                       edgecolor="white", linewidth=.6 if q_plot else .85, zorder=4)
            ax.set(xlim=(x[0], x[-1]+spacing[0]/2), ylim=(0, y[-1]),
                   xticks=[1.35, 1.65, 1.95] if q_plot else [1.25, 1.5, 1.75, 2],
                   yticks=[0, .2, .4, .6])
            ax.tick_params(labelsize=CROSSING_FONT_SIZE if q_plot else 9, length=3)
            if q_plot:
                ax.set_box_aspect(.80124)
                ax.annotate(f"({panel})", (0, 1), xycoords="axes fraction",
                            xytext=(0, 3), textcoords="offset points", va="bottom")
            else:
                ax.set_aspect("equal")
                ax.text(0, 1.015, f"({panel})", transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=11, clip_on=False, zorder=5)
        fields.field.cache_clear()

    for ax in axes[:, 0]:
        ax.set_ylabel("$y/D$")
    if q_plot:
        for ax in axes[:, -1]:
            ax.apply_aspect()
        top, bottom = [ax.get_position() for ax in axes[:, -1]]
        colorbar_bounds = [.875, bottom.y0, .012, top.y1 - bottom.y0]
        fig.supxlabel("$x/D$", x=.483, y=bottom.y0 - 25 / (72 * fig.get_figheight()),
                      fontsize=CROSSING_FONT_SIZE)
    else:
        colorbar_bounds = [.91, .143, .014, .776]
        fig.supxlabel("$x/D$", x=.477, y=.072, fontsize=11)
    bar = fig.colorbar(image, cax=fig.add_axes(colorbar_bounds),
                       label=r"$\overline{u}/U_\infty$", ticks=np.linspace(0, 1, 6), extend="max")
    bar.ax.set_facecolor(background_color)
    bar.ax.tick_params(labelsize=CROSSING_FONT_SIZE if q_plot else 9, length=3)
    if criterion == "q":
        contour_label = r"$Q^*=60$"
        stem = "vortex_interaction_lf_1p625D_Q60_mean"
    else:
        contour_label = rf"Projected 3D regions, $\lambda_{{ci}}^2\geq {INTERACTION_LEVEL}\,\mathrm{{s}}^{{-2}}$"
        stem = f"vortex_interaction_lf_1p625D_{INTERACTION_LEVEL}_mean"
    handles = [Line2D([], [], color=outline, lw=.8 if q_plot else 1.15, label=contour_label)]
    legend_ids = vortex_numbers if criterion == "q" else colors
    for identity in legend_ids:
        number = vortex_numbers[identity] if criterion == "q" else identity
        handles.append(Line2D([], [], marker="o", color=colors[identity], linestyle=(0, (3, 2)),
                              label=f"Vortex {number}", **({"lw": .8, "markersize": 3.5} if q_plot else {})))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.477, .015),
               ncol=4, frameon=False, fontsize=CROSSING_FONT_SIZE if q_plot else 9.5)
    return fig, stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("mean", "mean-centreplane", "phase", "crossing", "crossing-q", "interaction", "interaction-q", "all"))
    parser.add_argument("--volume", type=Path, default=VOLUME, help="NetCDF source for crossing 8")
    parser.add_argument("--crossing-q-volume", type=Path, default=CROSSING_Q_VOLUME,
                        help="Fine-grid NetCDF source for Q in crossing 8")
    parser.add_argument("--interaction-volume", type=Path, default=INTERACTION_VOLUME,
                        help="NetCDF source for the LF surge sequence at 1.625D")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    renderers = {
        "mean": mean_vorticity,
        "mean-centreplane": lambda: mean_vorticity(centreplane=True),
        "phase": phase_vorticity,
        "crossing": lambda: crossing(args.volume),
        "crossing-q": lambda: crossing(args.volume, args.crossing_q_volume),
        "interaction": lambda: interaction(args.interaction_volume, "swirl"),
        "interaction-q": lambda: interaction(args.interaction_volume, "q"),
    }
    figures = list(renderers) if args.figure == "all" else [args.figure]
    for name in figures:
        png_only = name == "interaction"
        style = ({"font.size": CENTREPLANE_FONT_SIZE if name == "mean-centreplane" else CROSSING_FONT_SIZE,
                  "text.usetex": True, "font.family": "serif",
                  "font.serif": ["Computer Modern Roman"],
                  "text.latex.preamble": r"\renewcommand{\rmdefault}{ptm}"}
                 if name in ("mean-centreplane", "crossing-q", "interaction-q", "phase") else {})
        with plt.rc_context(style):
            fig, stem = renderers[name]()
            pdf = args.output_dir / f"{stem}.pdf"
            png = args.output_dir / f"{stem}.png"
            if name in ("crossing", "mean-centreplane", "crossing-q", "interaction-q", "phase"):
                import pymupdf
                fig.savefig(pdf, dpi=200 if name == "crossing" else 300)
                with pymupdf.open(pdf) as doc:
                    doc[0].get_pixmap(dpi=300, alpha=False).save(png)
            elif png_only:
                fig.savefig(png, dpi=300)
            else:
                fig.savefig(pdf, dpi=300)
                fig.savefig(png, dpi=300)
        print(png if png_only else f"{png}\n{pdf}", flush=True)
        plt.close(fig)
        if args.output_dir.resolve() == OUTPUT.resolve():
            command = subprocess.list2cmdline(
                ["python", str(Path(__file__).resolve().relative_to(ROOT)), *sys.argv[1:]]
            )
            with (FOLDER / "figure_generation.log").open("a", encoding="utf-8") as log:
                date = datetime.now(timezone.utc).isoformat(timespec="seconds")
                formats = ".png" if png_only else ".png and .pdf"
                log.write(f"\n{date} | {stem}{formats}\nRan from repository root: {command}\n")
                if name == "crossing":
                    log.write(f"Volume: {args.volume.resolve()}\n")
                if name == "mean-centreplane":
                    log.write(
                        "Exported signed mean spanwise vorticity from the native mean caches, "
                        "interpolated to z/D=0 using each case's valid spatial support. "
                        "The interior HF surge gap at 1.625D uses the nearest valid bracketing spanwise "
                        "samples in the same volume, or the nearest valid plane where only one side is available. "
                        "Adjacent volumes are blended linearly over their streamwise overlap.\n"
                    )
                if name == "crossing-q":
                    log.write(
                        f"Mean velocity volume: {args.volume.resolve()}\n"
                        f"Tracking volume: {args.crossing_q_volume.resolve()}\n"
                        "Snapshots: 1.2225, 1.2725, 1.3225, and 1.3450 s, unchanged from crossing 8. "
                        "Outlines are Q*=60 contours at the native snapshot times in the tracking plane "
                        "at z/D=0.00291. Markers use the nearest reviewed detection and have twice the "
                        "original radius. Contours sit above the markers to keep small regions visible. "
                        "The recording-mean z=0 background is drawn at 62% opacity. "
                        "Opaque dashed trails show each reviewed trajectory from its first detection to the marked position. "
                        "The legend labels track 53 as Vortex 1 and track 54 as Vortex 2.\n"
                    )
                if name in ("interaction", "interaction-q"):
                    log.write(
                        f"Volume: {args.interaction_volume.resolve()}\n"
                        "Snapshots: 7.620 to 7.865 s in 35 ms steps. "
                        "The background is the recording-mean z=0 streamwise velocity normalized by U_inf, "
                        "drawn at 62% opacity.\n"
                    )
                    if name == "interaction-q":
                        log.write(
                            "Outlines are Q*=60 contours on the fine-grid tracking plane at z/D=-0.0042. "
                            "The legend labels manual identities 636, 633, and 628 as Vortices 1, 2, and 3.\n"
                        )
                    else:
                        log.write(
                            f"Connected 3D regions at squared swirling strength >= {INTERACTION_LEVEL} s^-2 "
                            "were associated with manually identified peaks within one coarse grid-cell diagonal "
                            "and projected separately over the full measured depth.\n"
                        )
                    log.write(
                        "Markers use the mean position of coincident detections assigned the same identity. "
                        "Opaque dashed trails accumulate from a shared start time 200 ms before panel (a). "
                        "Positions within gaps are linearly interpolated between observations assigned "
                        "to the same vortex. Trails and markers use the same style across those gaps. "
                        "Marker radii were doubled and only panel letters are displayed above the plots.\n"
                    )


if __name__ == "__main__":
    main()
