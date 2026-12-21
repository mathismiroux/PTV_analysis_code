"""Synthetic checks of the physical and statistical null comparisons."""
import numpy as np
import pandas as pd
import pytest
from scripts.analyze_pairing_phase import objective,fit,score_test,pair_exposure
from scripts.analyze_pairing_kinematics import mutual_velocity,integrate_relative
from scripts.analyze_pairing_advection import rk4_step
from scripts.analyze_pairing_transport_followup import joint_bootstrap

def test_nonuniform_opportunity_does_not_create_phase_signal():
    # Most observable pairs occur near phase zero. Events proportional to this
    # exposure must not be diagnosed as a phase-dependent per-pair event rate.
    phase=np.r_[np.zeros(30),np.arange(8)/8]
    x=np.column_stack([np.cos(2*np.pi*phase),np.sin(2*np.pi*phase)])
    groups=[dict(cycle=c,xb=0,X=x,n=len(x),sum=x.sum(0)) for c in range(20)]
    beta,gain,gradient=fit(groups)
    np.testing.assert_allclose(beta,0,atol=1e-9)
    assert abs(gain)<1e-9
    assert score_test(groups,2)[1]==1

def test_conditional_likelihood_is_invariant_to_exposure_replication():
    x=np.array([[1.,0.],[0.,1.],[-1.,0.]])
    g=dict(cycle=0,xb=0,X=x,n=2,sum=np.array([1.,1.]))
    h={**g,'X':np.tile(x,(7,1))}
    a,da=objective(np.array([.4,-.2]),[g]);b,db=objective(np.array([.4,-.2]),[h])
    assert a==pytest.approx(b)
    np.testing.assert_allclose(da,db)

def test_negative_same_sign_pair_rotates_clockwise():
    r=np.array([[-.1,.1],[0,.1],[.1,.1]])
    v=mutual_velocity(r,-.2)
    assert np.all(v[:,0]>0)
    assert v[0,1]>0 and v[-1,1]<0
    angular_cross=r[:,0]*v[:,1]-r[:,1]*v[:,0]
    assert np.all(angular_cross<0)

def test_free_mean_shear_can_reproduce_overtaking_without_mutual_induction():
    pos=np.array([[0.,.1],[.02,0.]])
    def velocity(t,p):return np.column_stack([1+2*p[:,1],np.zeros(len(p))])
    for i in range(30):pos=rk4_step(pos,i*.005,.005,velocity)
    assert pos[0,0]>pos[1,0]
    np.testing.assert_allclose(pos[:,1],[.1,0.])

def test_velocity_nondimensionalization_in_time_integral():
    displacement=integrate_relative(np.array([0.,.15,.3]),np.ones((3,2)))
    np.testing.assert_allclose(displacement[-1],[1.,1.])

def test_pair_opportunities_do_not_bridge_detection_gaps():
    rows=[]
    for frame in [*range(10),*range(11,21)]:
        for track in [1,2]:rows.append(dict(frame=frame,track=track,sign=-1,x=track*.1,y=.5,peak_Q=100,gamma=-.1,boundary=False))
    assert pair_exposure(pd.DataFrame(rows)).empty

def test_joint_cycle_bootstrap_retains_constant_paired_difference():
    rows=[dict(event_id=c,event_cycle=c,control_cycle=k,difference=.003) for c in range(20) for k in range(20) if c!=k]
    mean,lo,hi,fraction=joint_bootstrap(pd.DataFrame(rows),reps=100)
    np.testing.assert_allclose([mean,lo,hi],.003)
    assert fraction==1
