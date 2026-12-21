import numpy as np
from scripts.analyze_vortex_momentum import moments, covariance, bootstrap_stats
from scripts.check_vortex_transport_harmonics import harmonic_fit


def test_covariance_ignores_missing_zero_vectors():
    u=np.array([0.,1.,3.,8.])[:,None,None]
    v=np.array([0.,4.,2.,-1.])[:,None,None]
    ok=np.array([False,True,True,True])[:,None,None]
    actual=covariance(moments(u,v,ok))[0,0]
    assert np.isclose(actual,np.mean((u[ok]-u[ok].mean())*(v[ok]-v[ok].mean())))


def test_bootstrap_refits_local_means():
    u=np.array([1.,3.,9.,11.])[:,None,None]
    v=np.array([4.,2.,8.,6.])[:,None,None]
    ok=np.ones_like(u,dtype=bool)
    blocks=np.array([moments(u[:2],v[:2],ok[:2]),moments(u[2:],v[2:],ok[2:])])
    result=bootstrap_stats(blocks,np.ones((1,1)),np.array([[2,0],[0,2],[1,1]]))
    np.testing.assert_allclose(result[:2,1],[-1,-1])
    assert np.isclose(result[2,1],covariance(moments(u,v,ok))[0,0])


def test_harmonic_fit_preserves_missing_sample_orthogonality():
    t=np.arange(2000)*.005
    u=(.7+.1*np.cos(4*np.pi*t))[:,None,None]
    v=(.03-.2*np.cos(4*np.pi*t))[:,None,None]
    ok=np.ones_like(u,dtype=bool);ok[::7]=False
    np.testing.assert_allclose(harmonic_fit(u,v,ok,t,1),covariance(moments(u,v,ok)),atol=1e-12)


def test_low_harmonics_do_not_include_blade_passing():
    t=np.arange(2000)*.005
    u=(.7+.1*np.cos(4*np.pi*t)+.2*np.cos(48*np.pi*t))[:,None,None]
    v=(.03-.2*np.cos(4*np.pi*t)+.3*np.cos(48*np.pi*t))[:,None,None]
    ok=np.ones_like(u,dtype=bool)
    np.testing.assert_allclose(harmonic_fit(u,v,ok,t,3),-.01,atol=1e-12)
    np.testing.assert_allclose(covariance(moments(u,v,ok)),.02,atol=1e-12)
