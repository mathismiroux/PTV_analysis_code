"""Average stored harmonics over measured y-z annuli at each x."""
from dataclasses import dataclass

from scripts import plot_harmonic_amplitude_z0 as harmonic

np = harmonic.np


@dataclass(frozen=True)
class RadialHarmonicPlane(harmonic.HarmonicPlane):
    counts: np.ndarray | None = None
    angular_counts: np.ndarray | None = None


def average_annuli(values, valid, radius, edges, min_cells):
    """Equal-voxel means; complex inputs preserve harmonic phase cancellation."""
    result = np.full((len(edges) - 1, values.shape[-1]), np.nan)
    counts = np.zeros(result.shape, dtype=np.int64)
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        selected = valid & ((radius >= lower) & (radius < upper))[:, :, None]
        counts[index] = selected.sum(axis=(0, 1))
        total = np.where(selected, values, 0).sum(axis=(0, 1))
        mean = np.divide(total, counts[index], out=np.zeros_like(total), where=counts[index] > 0)
        result[index] = np.where(counts[index] >= min_cells, np.abs(mean), np.nan)
    return result, counts


def average_angular_sectors(values, valid, radius, theta, edges, min_cells,
                            nsectors, common, upper_half=False):
    """Equal sector weights; common mode requires each sector at every x.

    Support is selected separately for each radius and source volume. The
    accepted voxels within a sector may still differ between x positions.
    """
    shape = (len(edges) - 1, values.shape[-1])
    result = np.full(shape, np.nan)
    counts = np.zeros(shape, dtype=np.int64)
    angular_counts = np.zeros(shape, dtype=np.int64)
    if upper_half:
        valid = valid & ((theta >= -np.pi / 2) & (theta <= np.pi / 2))[:, :, None]
        sector_ids = np.floor((theta + np.pi / 2) * nsectors / np.pi).astype(int)
    else:
        sector_ids = np.floor(np.mod(theta, 2 * np.pi) * nsectors / (2 * np.pi)).astype(int)
    sector_ids = np.minimum(sector_ids, nsectors - 1)
    for ri, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        annulus = (radius >= lower) & (radius < upper)
        means = np.zeros((nsectors, shape[1]), dtype=values.dtype)
        numbers = np.zeros(means.shape, dtype=np.int64)
        for si in range(nsectors):
            selected = valid & (annulus & (sector_ids == si))[:, :, None]
            numbers[si] = selected.sum(axis=(0, 1))
            total = np.where(selected, values, 0).sum(axis=(0, 1))
            np.divide(total, numbers[si], out=means[si], where=numbers[si] > 0)
        support = numbers > 0
        if common:
            support = np.broadcast_to(support.all(axis=1)[:, None], support.shape)
        angular_counts[ri] = support.sum(axis=0)
        counts[ri] = np.where(support, numbers, 0).sum(axis=0)
        total = np.where(support, means, 0).sum(axis=0)
        mean = np.divide(total, angular_counts[ri], out=np.zeros_like(total),
                         where=angular_counts[ri] > 0)
        result[ri] = np.where((counts[ri] >= min_cells) & (angular_counts[ri] > 0),
                              np.abs(mean), np.nan)
    return result, counts, angular_counts


def load_radial_harmonic(path, args):
    with harmonic.PhaseAverageVolume(path) as volume:
        h5 = volume._file
        component = args.component
        if args.radial_average == "coherent":
            values = (h5[f"{component}_harmonic_a"][:].astype(float)
                      + 1j * h5[f"{component}_harmonic_b"][:].astype(float))
        else:
            values = h5[f"{component}_harmonic_amplitude"][:].astype(float)
        valid = np.isfinite(values)
        if args.min_valid_fraction > 0:
            # Read one phase at a time to avoid allocating the full 4D count array.
            for index, samples in enumerate(h5["phase_sample_count"][:]):
                counts = h5[f"{component}_phase_count"][index]
                valid &= (counts > args.min_valid_fraction * samples) & (samples > 0)
        if args.min_r2 is not None:
            name = f"{component}_harmonic_r2"
            if name not in h5:
                raise SystemExit(f"Missing {name} in {path}; add harmonic R2 before radial averaging")
            r2 = h5[name][:]
            valid &= np.isfinite(r2) & (r2 > args.min_r2)
        x, y, z = (volume.coordinate(axis).astype(float) for axis in ("x", "y", "z"))
        crop = getattr(args, "radial_x_crop", 0.0)
        margin = crop * np.ptp(x)
        keep = (x >= x.min() + margin) & (x <= x.max() - margin)
        if keep.sum() < 2:
            raise ValueError(f"Radial x crop leaves fewer than two x positions in {path}")
        x, values, valid = x[keep], values[:, :, keep], valid[:, :, keep]
        yy, zz = np.meshgrid(y, z)
        upper_half = not getattr(args, "include_below_nacelle", False)
        if upper_half:
            valid &= (yy >= args.axis_y)[:, :, None]
        radius = np.hypot(yy - args.axis_y, zz - args.axis_z)
        nbins = int(np.floor(radius.max() / args.radial_bin_width)) + 1
        edges = np.arange(nbins + 1) * args.radial_bin_width
        support = getattr(args, "angular_support", "voxel")
        angular_counts = None
        if support == "voxel":
            result, counts = average_annuli(values, valid, radius, edges, args.radial_min_cells)
        else:
            theta = np.arctan2(zz - args.axis_z, yy - args.axis_y)
            result, counts, angular_counts = average_angular_sectors(
                values, valid, radius, theta, edges, args.radial_min_cells,
                args.angular_sectors, support == "common", upper_half=upper_half)
        label = harmonic.label_for_path(path, volume)
        case, distance_label, distance = harmonic.parse_case_distance(label)
        return RadialHarmonicPlane(
            case_key=case, distance_label=distance_label, distance_value=distance,
            source_label=label, motion_type=harmonic.motion_type_for_path(path, volume),
            path=path, plane_axis="radial", plane_value=float("nan"),
            horizontal_axis="x", vertical_axis="r", horizontal=x,
            vertical=(edges[:-1] + edges[1:]) / 2, values=result,
            accepted_cells=int(valid.sum()), min_valid_fraction_values=None,
            min_r2=args.min_r2, counts=counts, angular_counts=angular_counts,
        )
