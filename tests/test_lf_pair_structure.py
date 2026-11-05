import numpy as np
from scripts.plot_lf_pair_structure import component_moments, harmonic_fields, phase_interpolate


def test_reconstruction_invariant_under_rotated_pair():
    rng=np.random.default_rng(1)
    modes=rng.normal(size=(3,2,2,3,4))
    weights=np.ones((2,3,4))/24
    coefficients=rng.normal(size=(200,2))
    coefficients[:,1]+=.7*coefficients[:,0]
    cov=coefficients.T@coefficients/200
    q=np.array([[1.,-1.],[1.,1.]])/np.sqrt(2)
    rotated=np.einsum('cmzyx,mn->cnzyx',modes,q)
    result=component_moments(modes,weights,cov)
    fields=np.einsum('tm,cmzyx->tczyx',coefficients,modes)
    direct=np.einsum('tczyx,tdzyx,zyx->cd',fields,fields,weights)/200
    np.testing.assert_allclose(result,direct,atol=1e-12)
    np.testing.assert_allclose(result,component_moments(rotated,weights,q.T@cov@q),atol=1e-12)
    beta=rng.normal(size=(3,2))
    np.testing.assert_allclose(harmonic_fields(modes,beta),harmonic_fields(rotated,beta@q),atol=1e-12)


def test_phase_interpolation_wraps_periodically():
    means=np.column_stack([np.cos((np.arange(32)+.5)*2*np.pi/32),np.sin((np.arange(32)+.5)*2*np.pi/32)])
    values=phase_interpolate(means,[0,360,90])
    np.testing.assert_allclose(values[0],values[1],atol=1e-12)
    np.testing.assert_allclose(values[2],[0,np.cos(np.pi/32)],atol=1e-12)
