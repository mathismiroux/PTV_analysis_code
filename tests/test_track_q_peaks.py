import numpy as np
from scripts.track_q_peaks import detect_peaks
from scripts.pilot_vortex_tracking import detect

def test_two_connected_q_peaks_keep_two_positions():
    x=y=np.arange(25)*.01;xx,yy=np.meshgrid(x,y)
    q=18*np.exp(-((xx-.08)**2+(yy-.12)**2)/.0005)+22*np.exp(-((xx-.16)**2+(yy-.12)**2)/.0005)
    q[11:14,8:17]=np.maximum(q[11:14,8:17],6)
    valid=np.ones(q.shape,bool);omega=np.ones_like(q);u=np.ones_like(q);v=np.zeros_like(q)
    old,_=detect(q,omega,u,v,valid,x,y,5,6)
    peaks,labels=detect_peaks(q,omega,u,v,valid,x,y,5,6,prominence=2,separation=.023)
    assert len(old)==1 and len(peaks)==2
    np.testing.assert_allclose(sorted(p['x'] for p in peaks),[.08,.16])
    assert set(np.unique(labels))=={0,1,2}

def test_small_basin_keeps_peak_but_not_circulation():
    x=y=np.arange(9)*.01;q=np.zeros((9,9));q[4,4]=12
    peaks,_=detect_peaks(q,np.ones_like(q),q,q,np.ones_like(q,bool),x,y,10,6)
    assert len(peaks)==1 and np.isnan(peaks[0]['gamma'])
    assert peaks[0]['x']==x[4] and not peaks[0]['boundary']

def test_prominence_and_separation_are_explicit_filters():
    x=y=np.arange(9)*.01;q=np.zeros((9,9));q[4,3]=12;q[4,4]=10;q[4,5]=11
    args=(q,np.ones_like(q),q,q,np.ones_like(q,bool),x,y,5,6)
    assert len(detect_peaks(*args,prominence=.5,separation=.01)[0])==2
    assert len(detect_peaks(*args,prominence=2,separation=.01)[0])==1
    assert len(detect_peaks(*args,prominence=.5,separation=.03)[0])==1
