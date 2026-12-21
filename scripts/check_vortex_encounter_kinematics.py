"""Descriptive, selection-conditioned convection and cross-plane peak visibility."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import OUT,load,boot_indices
from scripts.analyze_vortex_encounter_transport import events_and_rows

def main():
    rows=[];summary=[];checks=[]
    peaks=pd.read_csv(OUT/'instantaneous_peaks.csv.gz')
    for station in ['1D','1.625D']:
        for case in ['Static','SurgeLF']:
            a=load(case,station);e,d=events_and_rows(station,case);x=a['x'];xr=(x[0]+.1*np.ptp(x),x[-1]-.1*np.ptp(x))
            dd=d[(d.x>xr[0])&(d.x<xr[1])&(d.y>.35)&(d.y<.65)&~d.boundary]
            for track,g in dd.groupby('track'):
                g=g.sort_values('frame')
                for piece,p in g.groupby(g.frame.diff().ne(1).cumsum()):
                    if len(p)<16 or abs(p.x.iloc[-1]-p.x.iloc[0])<.04:continue
                    ts=p.time_star.to_numpy()*.3;xx=p.x.to_numpy()
                    coef=np.polyfit(ts,xx,1);res=xx-np.polyval(coef,ts)
                    rows.append(dict(station=station,case=case,track=track,piece=piece,n_frames=len(p),
                                     mid_time_s=ts.mean(),duration_s=ts[-1]-ts[0],Uc_Uinf=coef[0]*.3,
                                     x_fit_rms_D=np.sqrt(np.mean(res**2))))
            # Re-match both reviewed core positions to independent adjacent-plane detections.
            if station!='1D':continue
            pp=peaks[(peaks.station==station)&(peaks.case==case)&(peaks.Q>=60)]
            for eid,event in e.iterrows():
                for lag in [-.025,0.,.025]:
                    frame=2*int(round((event.crossing_time_s+lag)/.01))
                    original=d[(d.frame==frame)&d.track.isin([event.track_a,event.track_b])]
                    if len(original)!=2:continue
                    for iz in range(3):
                        p=pp[(pp.frame==frame)&(pp.plane==iz)]
                        candidates=[]
                        for _,core in original.iterrows():
                            dist=np.hypot(p.x_D-core.x,p.y_D-core.y)
                            eligible=p.index[(dist<=.025)&(p.sign==core.sign)]
                            candidates.append(set(eligible))
                        matched=any(ia!=ib for ia in candidates[0] for ib in candidates[1])
                        checks.append(dict(case=case,event_id=eid,lag_s=lag,plane=iz,two_peaks_matched=matched))
    df=pd.DataFrame(rows);df.to_csv(OUT/'selected_convection_segments.csv',index=False)
    for (station,case),g in df.groupby(['station','case']):
        cyc=np.minimum((g.mid_time_s.to_numpy()*2).astype(int),19)
        for length in [1,2,4]:
            counts=boot_indices(np.random.default_rng(6464),length=length,reps=5000)[:,cyc]
            vals=g.Uc_Uinf.to_numpy();boot=np.array([np.median(np.repeat(vals,n)) if n.sum() else np.nan for n in counts])
            lo,hi=np.nanquantile(boot,[.025,.975])
            summary.append(dict(station=station,case=case,block_cycles=length,n_segments=len(g),
                                 median_Uc_Uinf=np.median(vals),low=lo,high=hi))
    pd.DataFrame(summary).to_csv(OUT/'selected_convection_summary.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'encounter_three_plane_visibility.csv',index=False)
    # Check that the saved reviewed peaks describe the current E: files.
    provenance=[]
    for station in ['1D','1.625D']:
        for case in ['Static','SurgeLF']:
            a=load(case,station);e,d=events_and_rows(station,case);iz=int(np.argmin(abs(a['z'])))
            frame=d.frame.to_numpy().astype(int);iy=d.peak_iy.to_numpy().astype(int);ix=d.peak_ix.to_numpy().astype(int)
            q=a['qcri'][frame,iz,iy,ix];u=a['u'][frame,iz,iy,ix]
            np.testing.assert_allclose(q,d.peak_Q,rtol=2e-7,atol=1e-5)
            np.testing.assert_allclose(u,d.u,rtol=2e-7,atol=1e-7)
            provenance.append(dict(station=station,case=case,checked_detections=len(d),z_D=a['z'][iz],
                                   max_Q_difference=np.max(abs(q-d.peak_Q)),max_u_difference=np.max(abs(u-d.u))))
    pd.DataFrame(provenance).to_csv(OUT/'saved_detection_provenance_check.csv',index=False)
    print('Convection, plane visibility and source matching complete',flush=True)

if __name__=='__main__':main()
