"""Encounter/control differences on exactly matched space-time samples.

Controls are same-location observations shifted by whole 0.5 s cycles. They
preserve recording-relative forcing phase in surge; static uses the same shifts.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import OUT,load,valid,boot_indices,div
from scripts.analyze_vortex_encounter_transport import events_and_rows

def main():
    rows=[]
    for case in ['Static','SurgeLF']:
        a=load(case,'1D');events,_=events_and_rows('1D',case)
        xx,yy=np.meshgrid(a['x'],a['y']);nt=len(a['t'])
        for iz in range(3):
            ok=valid(a,iz);s=np.load(OUT/f'{case}_1D_plane{iz}_stats.npz')
            prod=(a['u'][:,iz]-s['u'])*(a['v'][:,iz]-s['v'])
            for eid,e in events.iterrows():
                k=int(round(e.crossing_time_s/.005));xc=e.crossing_x_D;yc=(e.crossing_y_a_D+e.crossing_y_b_D)/2
                for radius in [.06,.10,.15]:
                    disk=((xx-xc)**2+(yy-yc)**2<=radius**2)&s['common']
                    ideal=np.pi*radius**2/(np.median(np.diff(a['x']))*np.median(np.diff(a['y'])))
                    geometry=disk.sum()/ideal
                    p=prod[:,disk];good=ok[:,disk]
                    for half in [.025,.05,.1]:
                        ids=np.arange(k-round(half/.005),k+round(half/.005)+1)
                        if ids[0]<0 or ids[-1]>=nt:continue
                        if good[ids].mean()<.8:continue
                        controls=[]
                        for shift in range(1,20):
                            js=(ids+shift*100)%nt
                            joint=good[ids]&good[js]
                            if joint.mean()<.8:continue
                            ev=p[ids][joint];co=p[js][joint]
                            controls.append([ev.mean(),co.mean(),np.maximum(-ev,0).mean(),np.maximum(-co,0).mean(),
                                             np.maximum(ev,0).mean(),np.maximum(co,0).mean(),joint.mean()])
                        if len(controls)<10:continue
                        ev,co,ine,inc,oute,outc,joint=np.mean(controls,axis=0)
                        rows.append(dict(case=case,event_id=eid,plane=iz,time_s=e.crossing_time_s,radius_D=radius,
                                         half_window_s=half,geometry_fraction=geometry,n_controls=len(controls),
                                         matched_valid_fraction=joint,uv_event=ev,uv_control=co,uv_difference=ev-co,
                                         inward_difference=ine-inc,outward_difference=oute-outc))
            print('Matched support',case,iz,flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'event_matched_support.csv',index=False)
    # All three planes must retain an event: three planes are sensitivity, not replicates.
    keys=['case','event_id','radius_D','half_window_s']
    counts=df.groupby(keys).plane.transform('count')
    df=df[counts==3].groupby(keys,as_index=False).mean(numeric_only=True)
    summaries=[]
    for (case,radius,half),g in df.groupby(['case','radius_D','half_window_s']):
        for geometry in [0.,.9]:
            gg=g[g.geometry_fraction>=geometry]
            if len(gg)<3:continue
            cyc=np.minimum((gg.time_s.to_numpy()*2).astype(int),19)
            for length in [1,2,4]:
                cnt=boot_indices(np.random.default_rng(9677),length=length,reps=5000)[:,cyc]
                for var in ['uv_event','uv_control','uv_difference','inward_difference','outward_difference']:
                    vals=gg[var].to_numpy();draw=div(cnt@vals,cnt.sum(1))
                    lo,hi=np.nanquantile(draw,[.025,.975]);summaries.append(dict(case=case,radius_D=radius,
                        half_window_s=half,min_geometry=geometry,block_cycles=length,variable=var,
                        n_events=len(gg),estimate=vals.mean(),low=lo,high=hi))
    pd.DataFrame(summaries).to_csv(OUT/'event_matched_summary.csv',index=False)

if __name__=='__main__':main()
