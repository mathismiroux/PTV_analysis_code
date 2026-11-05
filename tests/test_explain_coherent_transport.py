import numpy as np
from scripts.explain_coherent_transport import coherent_fields

def test_phase_components_use_local_means_and_cancel_fixed_offsets():
    c=np.array([[[2.,1.],[1.,2.]],[[1.,2.],[2.,1.]]])
    velocities=np.array([[[1.,4.],[3.,2.]],[[2.,3.],[4.,1.]],[[0.,0.],[0.,0.]]])
    s=velocities[:,None]*c[None]
    f,occ,valid=coherent_fields(c,s,0,2)
    np.testing.assert_allclose((f*occ).sum(axis=1),0,atol=1e-12)
    offset=np.array([[10.,-20.],[5.,6.],[-4.,8.]])
    shifted=s+offset[:,None,None,:]*c[None]
    actual,_,_=coherent_fields(c,shifted,0,2)
    np.testing.assert_allclose(f,actual)
    assert valid.all()
    # Local products retain covariance even if spatial mean velocities cancel.
    u=f[0,0];v=f[1,0]
    assert not np.isclose(np.mean(u*v),np.mean(u)*np.mean(v))

def test_empty_phase_is_invalid_without_changing_support():
    c=np.ones((2,2,2));c[:,0,1]=0
    s=np.ones((3,2,2,2))*c
    f,_,valid=coherent_fields(c,s,0,2)
    np.testing.assert_array_equal(valid,[True,False])
    assert np.isnan(f[:,:,1]).all()
