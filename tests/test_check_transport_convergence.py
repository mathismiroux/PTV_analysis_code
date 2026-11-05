import numpy as np
from scripts.check_transport_convergence import mean_and_coverage,cancellation_metrics,selections

def test_mean_change_cancels_voxel_offsets_with_missing_samples():
    counts=np.array([[[2.,1.]],[[1.,2.]]])
    sums=np.zeros((3,2,1,2));sums[0]=np.array([[[2.,3.]],[[4.,10.]]])
    weights=np.array([[.25,.75]])
    delta,coverage=mean_and_coverage(counts,sums,weights,0,1,2)
    shifted=sums.copy();shifted[0]+=counts*np.array([50.,-9.])
    actual,actual_coverage=mean_and_coverage(counts,shifted,weights,0,1,2)
    np.testing.assert_allclose(actual,delta)
    np.testing.assert_allclose(coverage,[.625])
    np.testing.assert_allclose(actual_coverage,coverage)
    np.testing.assert_allclose(mean_and_coverage(counts,sums,weights,0,2,2)[0],0)

def test_spatial_and_phase_cancellation_are_distinct():
    q=np.array([3.,-2.,0.,0.])
    a=cancellation_metrics(q,np.array([1.,0.]))
    b=cancellation_metrics(q,np.array([3.,-2.]))
    assert a['net_to_gross']==b['net_to_gross']==.2
    assert a['within_phase_spatial_cancellation']==.8
    assert a['between_phase_cancellation']==0
    assert b['within_phase_spatial_cancellation']==0
    assert b['between_phase_cancellation']==.8

def test_selection_windows_cover_correct_endpoints():
    s=selections(20)
    assert ('prefix',0,20) in s
    assert ('rolling',15,20) in s
    assert ('first_half',0,10) in s and ('second_half',10,20) in s
    assert len([x for x in s if x[0]=='rolling'])==16
