import numpy as np
from scripts.pilot_vortex_tracking import detect,associate,coalescences

def test_order_exchange_requires_resolved_crossing():
    import pandas as pd
    from scripts.review_vortex_pilot import overtaking
    rows=[]
    for frame,x in enumerate(np.linspace(-.05,.05,8)):
        for track,position in [(1,x),(2,0.)]:
            rows.append(dict(threshold=10,track=track,frame=frame,x=position,y=track*.05,sign=1,time_star=frame*.02))
    d=pd.DataFrame(rows);s=pd.DataFrame([dict(threshold=10,track=t,review_candidate=True) for t in (1,2)])
    result=overtaking(d,s,{1,2})
    assert len(result)==1 and result.order_changes.iloc[0]==1
    assert result.both_threshold_persistent.iloc[0]
    d['x']*=.1
    assert overtaking(d,s,{1,2}).empty

def test_detector_signs_circulation_and_missing_boundary():
    x=y=np.arange(8,dtype=float)*.1;q=np.zeros((8,8));q[2:4,2:4]=10
    omega=np.ones_like(q)*2;valid=np.ones_like(q,dtype=bool);zero=np.zeros_like(q)
    components,_=detect(q,omega,zero,zero,valid,x,y,5,4)
    assert len(components)==1
    np.testing.assert_allclose(components[0]['gamma'],.08)
    assert not components[0]['boundary']
    valid[1,2]=False
    assert detect(q,omega,zero,zero,valid,x,y,5,4)[0][0]['boundary']

def test_association_uses_prediction_sign_and_rejects_ambiguity():
    a=dict(x=0.,y=0.,u=1.,v=0.,area=1.,sign=1)
    b=dict(a,x=.1)
    assert associate([a],[b],.1,.02,.01)==[(0,0)]
    assert associate([a],[dict(b,sign=-1)],.1,.02,.01)==[]
    assert associate([a],[b,dict(b,x=.105)],.1,.02,.01)==[]

def test_coalescence_is_only_same_sign_mask_topology():
    old=np.zeros((5,7),int);old[2,1:3]=1;old[2,4:6]=2
    new=np.zeros_like(old);new[2,1:6]=1
    a=dict(label=1,track=10,x=2.,y=2.,u=0.,v=0.,cells=2,sign=1,area=2.,gamma=2.,boundary=False)
    b=dict(a,label=2,track=11,x=4.)
    c=dict(a,label=1,cells=5,area=5.,gamma=5.)
    assert len(coalescences([a,b],[c],old,new,1,1,1))==1
    assert not coalescences([a,dict(b,sign=-1)],[c],old,new,1,1,1)
