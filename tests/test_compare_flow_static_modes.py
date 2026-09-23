from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_flow_static_modes import spatial_similarity, spectral_overlap


def test_spatial_matching_handles_sign_rank_and_excluded_nan():
    flow = np.array([[[1., 0., np.nan]], [[0., 1., np.nan]]])
    static = np.array([[[0., -2., np.nan]], [[3., 0., np.nan]]])
    signed = spatial_similarity(flow, static, np.array([.2, .8, 0.]))
    np.testing.assert_allclose(signed, [[0., 1.], [-1., 0.]])


def test_spectral_overlap_is_amplitude_invariant_and_detects_disjoint_bands():
    frequency = np.arange(5.)
    spectra = np.array([[0., 0.], [1., 0.], [0., 0.], [0., 1.], [0., 0.]])
    np.testing.assert_allclose(spectral_overlap(frequency, spectra, frequency, spectra * 5), np.eye(2))
