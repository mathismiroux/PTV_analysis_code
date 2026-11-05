import numpy as np
import pytest
from scripts.plot_pooled_plane_pod import analyse


def test_known_frequency_energies_and_pair_phase():
    t = np.arange(4000)/200
    a = np.column_stack((2*np.cos(2*np.pi*2*t), 3*np.sin(2*np.pi*2*t),
                         np.cos(2*np.pi*5*t)))
    r = analyse(t, a, full=10., frequency=2., bins=32, half_width=.2)
    np.testing.assert_allclose(r["energy"], [1., 2.25, .25], atol=1e-12)
    np.testing.assert_allclose(r["bands"][2.], [1., 2.25, 0.], atol=1e-12)
    np.testing.assert_allclose(r["bands"][5.], [0., 0., .25], atol=1e-12)
    assert np.degrees(np.angle(r["harmonic"][1]*np.conj(r["harmonic"][0]))) == pytest.approx(-90.)
    assert r["full"] == 10.
    np.testing.assert_allclose(r["phase"]["total"],
                               r["phase"]["coherent"]+r["phase"]["residual"], atol=1e-12)
