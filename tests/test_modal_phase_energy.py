import numpy as np
from scripts.plot_modal_phase_energy import phase_partition


def test_partition_with_unequal_phase_counts_and_offset():
    t=np.arange(2000)/100
    a=np.column_stack([np.cos(2*np.pi*2*t),np.sin(2*np.pi*2*t)])
    a+=np.random.default_rng(4).normal(0,.3,a.shape)
    result=phase_partition(t,a,2,16)
    shifted=phase_partition(t,a+np.array([3.,-2.]),2,16)
    np.testing.assert_allclose(result['total'],result['coherent']+result['residual'],atol=1e-13)
    np.testing.assert_allclose(result['coherent'],shifted['coherent'],atol=1e-13)
    assert np.all(result['phase_fraction']>.8)
    assert np.all(result['cv_score']>.75)


def test_rotating_mode_pair_preserves_summed_energies():
    t=np.arange(4000)/400
    a=np.random.default_rng(2).normal(size=(4000,2))
    a[:,0]+=2*np.cos(2*np.pi*2*t)
    q=np.array([[1.,1.],[-1.,1.]])/np.sqrt(2)
    x=phase_partition(t,a,2); y=phase_partition(t,a@q,2)
    for key in ['total','coherent','residual','cv_phase_error','cv_mean_error']:
        np.testing.assert_allclose(x[key].sum(),y[key].sum(),rtol=1e-12)
