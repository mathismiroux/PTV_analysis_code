import numpy as np
from scripts.analyze_pooled_mode_activity import energy_set,overlap,subspace


def test_energy_sets_and_overlap():
    np.testing.assert_array_equal(energy_set([1.,8.,1.]),[1,0])
    assert overlap([2,0],[4,0])==1
    assert overlap([2,0],[0,4])==0
    assert overlap([1,1],[3,1])==.75


def test_static_subspace_is_rotation_invariant_and_uses_cross_terms():
    static=np.diag([9.,1.,0.])
    moving=np.array([[3.,1.,0.],[1.,2.,0.],[0.,0.,5.]])
    v,share=subspace(static,moving,.9)
    assert v.shape==(3,1)
    np.testing.assert_allclose(share,.3)
    q=np.linalg.qr(np.random.default_rng(0).normal(size=(3,3)))[0]
    _,rotated=subspace(q.T@static@q,q.T@moving@q,.9)
    np.testing.assert_allclose(rotated,share,atol=1e-12)
