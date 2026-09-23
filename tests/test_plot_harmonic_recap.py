from argparse import Namespace

import h5py
import numpy as np
import pytest

from scripts import plot_harmonic_recap as recap
from test_plot_harmonic_amplitude_z0 import _write_phase_average


@pytest.mark.parametrize("component", ["u", "v", "w"])
def test_recap_frequency_order_shared_scale_and_axes(tmp_path, component):
    for index, (case, _, frequency) in enumerate(recap.CASES):
        for distance in (1, 1.625, 4.75):
            for candidate in (2, 5):
                path = tmp_path / f"{case}_{distance}D" / f"freq{candidate}" / "phase_average.nc"
                _write_phase_average(path, f"{case}_{distance}D", index + 1 if candidate == frequency else 999)
                with h5py.File(path, "r+") as h5:
                    h5["x"][:] = [distance * 1200, distance * 1200 + 600]
                    h5[f"{component}_harmonic_r2"][:] = 0.95
                    if component != "u":
                        h5["u_harmonic_amplitude"][:] = 777
                    h5.attrs["frequency_hz"] = candidate
                path.rename(path.with_name(f"phase_average_{candidate}Hz.nc"))
    args = Namespace(root=tmp_path, exclude_distance=[1.625], component=component,
                     min_r2=0.9, min_valid_fraction=0.5, plane_value=0,
                     rotor_diameter=1200, st_lf=0.6, st_hf=1.5, cmap="magma", vmin=None, vmax=None,
                     dpi=50, output=tmp_path / "recap.png")
    groups = recap.load_cases(args)
    assert [len(group) for group in groups.values()] == [2, 2, 2, 2]
    for case, _, frequency in recap.CASES:
        assert all(p.path.name == f"phase_average_{frequency}Hz.nc" for p in groups[case])
    fig = recap.plot_recap(args, groups)
    assert args.output.exists()
    assert fig.axes[-1].get_ylabel() == f"{component} harmonic amplitude"
    for ax, (_, label, frequency) in zip(fig.axes[:4], recap.CASES):
        assert ax.get_title() == ""
        st = 0.6 if frequency == 2 else 1.5
        assert ax.texts[0].get_text() == label.split()[0] + "\n" + rf"$St={st:g}$"
        np.testing.assert_allclose(ax.get_xlim(), [1, 5.25])
        assert all(image.get_clim() == (0, 4) for image in ax.images)
    wrong = groups["SurgeLF"][0].path
    with h5py.File(wrong, "r+") as h5:
        h5.attrs["frequency_hz"] = 5
    with pytest.raises(SystemExit, match="metadata disagrees"):
        recap.load_cases(args)
