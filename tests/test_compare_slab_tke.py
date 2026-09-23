from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_slab_tke import slab_rows, trim_edge_slabs


def test_common_support_components_difference_and_bin_edges():
    coords = [np.array([0.]), np.array([0.]), np.array([0., .05, .1, .15, .2])]
    flow = [np.array([[[1., 999., 2., 2., 3.]]])] * 3
    static = [a + 2 for a in flow]
    common = np.array([[[True, False, True, True, True]]])
    rows = slab_rows(1., coords, {"Flow": flow, "Static": static}, common, 1., .1)
    assert [r["retained_voxels"] for r in rows] == [1, 2, 1]
    assert [r["Flow_total"] for r in rows] == [3., 6., 9.]
    assert all(r["difference_total"] == 6. for r in rows)
    assert all(r["difference_u"] == 2. for r in rows)
    np.testing.assert_allclose([r["flow_percent_of_static_u"] for r in rows],
                               [100 / 3, 50, 60])


def test_empty_bins_are_nan():
    coords = [np.array([0.]), np.array([0.]), np.array([0., .3])]
    values = [np.ones((1, 1, 2))] * 3
    rows = slab_rows(1., coords, {"Flow": values, "Static": values}, np.ones((1, 1, 2), dtype=bool), 1., .1)
    assert len(rows) == 4
    assert rows[1]["retained_voxels"] == 0
    assert np.isnan(rows[1]["Flow_total"])


def test_edges_removed_even_when_boundary_bin_empty():
    rows = [dict(x_over_d=x, retained_voxels=n) for x, n in
            [(1.05, 0), (1.15, 10), (1.25, 10), (1.35, 2)]]
    assert trim_edge_slabs(rows) == rows[1:3]
    assert trim_edge_slabs(rows, 0) == rows
    assert trim_edge_slabs(rows, 2) == []


def test_zero_static_energy_has_undefined_percentage():
    coords = [np.array([0.])] * 3
    values = [np.zeros((1, 1, 1))] * 3
    rows = slab_rows(1., coords, {"Flow": values, "Static": values},
                     np.ones((1, 1, 1), dtype=bool), 1., .1)
    assert np.isnan(rows[0]["flow_percent_of_static_u"])
