"""Link existing reviewed encounters to simultaneous velocity, with phase-matched controls."""
from __future__ import annotations
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import ROOT,OUT,load,valid,div,boot_indices

SOURCES={
    '1D':ROOT/'outputs/figures/q_peak_1D_Q60_y030_10s_reviewed_20261021',
    '1.625D':ROOT/'outputs/figures/q_peak_1.625D_Q60_y030_10s',
}

def events_and_rows(station,case):
    source=SOURCES[station]
    d=pd.read_csv(source/f'{case}_detections.csv')
    if station=='1D':
        e=pd.read_csv(source/f'{case}_accepted_crossings.csv')
    else:
        e=pd.read_csv(ROOT/'outputs/figures/vortex_encounter_comparison_20261021/crossings_with_phase.csv')
        e=e[(e.station==station)&(e.case==case)].copy()
    return e,d

def event_statistics():
    results=[];boots=[];properties=[];exposures=[]
    for station in SOURCES:
        groups={}
        for case in ['Static','SurgeLF']:
            e,d=events_and_rows(station,case)
            groups[case]=e
            eligible_pair_frames=0
            for k,g in d.groupby('frame'):
                for sign,h in g.groupby('sign'):
                    eligible_pair_frames+=len(h)*(len(h)-1)//2
            results.append(dict(station=station,case=case,events=len(e),rate_per_s=len(e)/10,
                                median_x_D=e.crossing_x_D.median(),median_dy_D=e.crossing_abs_dy_D.median(),
                                all_same_sign_pair_seconds=eligible_pair_frames*.005,
                                events_per_all_pair_second=len(e)/(eligible_pair_frames*.005),
                                status='reviewed' if station=='1D' else 'unreviewed'))
            # Frame-conditioned descriptions avoid multiplying long tracks in the CI.
            for frame,g in d.groupby('frame'):
                distances=[]
                for _,h in g.groupby('sign'):
                    if len(h)>1:
                        ds=cdist(h[['x','y']],h[['x','y']]);np.fill_diagonal(ds,np.inf)
                        distances.extend(ds.min(1))
                measurable=g[~g.basin_boundary&g.gamma.notna()]
                properties.append(dict(station=station,case=case,frame=frame,time_s=frame*.005,n=len(g),
                                       median_Q=g.peak_Q.median(),median_abs_gamma=measurable.gamma.abs().median(),
                                       median_spacing_D=np.median(distances) if distances else np.nan,
                                       median_peak_u=g.u.median()))
            # Exposure is descriptive: all co-visible same-sign pairs, no distance gate.
            hist=np.histogram(e.crossing_time_s,bins=np.arange(0,10.5,.5))[0]
            for i,n in enumerate(hist):exposures.append(dict(station=station,case=case,cycle=i,events=n))
        for length in [1,2,4]:
            sampled={}
            for ci,case in enumerate(['Static','SurgeLF']):
                e=groups[case]
                counts=boot_indices(np.random.default_rng(8123+ci),length=length,reps=5000)
                eventcycle=np.minimum((e.crossing_time_s.to_numpy()*2).astype(int),19)
                weight=counts[:,eventcycle]
                rates=weight.sum(1)/10
                meds=[]
                for w in weight:
                    a=np.repeat(e.crossing_x_D.to_numpy(),w)
                    meds.append(np.median(a) if len(a) else np.nan)
                sampled[case]=(rates,np.array(meds))
                for var,vals in zip(['rate_per_s','median_x_D'],sampled[case]):
                    lo,hi=np.nanquantile(vals,[.025,.975]);boots.append(dict(station=station,case=case,
                        block_cycles=length,variable=var,low=lo,high=hi))
            for j,var in enumerate(['rate_per_s','median_x_D']):
                vals=sampled['SurgeLF'][j]-sampled['Static'][j]
                lo,hi=np.nanquantile(vals,[.025,.975]);boots.append(dict(station=station,case='SurgeLF-Static',
                    block_cycles=length,variable=var,low=lo,high=hi))
    for name,rows in [('encounters',results),('encounter_bootstrap',boots),('existing_peak_properties',properties),('event_cycles',exposures)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)

def local_transport():
    records=[];trajectories=[];summaries=[]
    # Only 1D has reviewed identities: no pooling with the unreviewed 1.625D screen.
    for case in ['Static','SurgeLF']:
        a=load(case,'1D');e,d=events_and_rows('1D',case)
        x,y,t=[a[k] for k in ['x','y','t']]
        xx,yy=np.meshgrid(x,y)
        for iz in range(3):
            ok=valid(a,iz);u,v=a['u'][:,iz],a['v'][:,iz]
            n=ok.sum(0)
            um=div(np.where(ok,u,0).sum(0,dtype=float),n)
            vm=div(np.where(ok,v,0).sum(0,dtype=float),n)
            prod=(u-um)*(v-vm)
            phase=np.arange(len(t))%100
            # Phase-exact means (100 bins) used only for the control check, not main partition.
            pu=np.array([np.nanmean(np.where(ok[phase==b],u[phase==b],np.nan),0) for b in range(100)])
            pv=np.array([np.nanmean(np.where(ok[phase==b],v[phase==b],np.nan),0) for b in range(100)])
            res=(u-pu[phase])*(v-pv[phase])
            for eid,event in e.iterrows():
                xc=event.crossing_x_D;yc=(event.crossing_y_a_D+event.crossing_y_b_D)/2
                k=int(round(event.crossing_time_s/.005))
                for radius in [.06,.10,.15]:
                    disk=((xx-xc)**2+(yy-yc)**2<=radius**2)&(n/len(t)>.5)
                    # Complete support required for each time sample; report losses explicitly.
                    local_valid=ok[:,disk].mean(1)>=.9
                    total=np.nanmean(np.where(ok[:,disk],prod[:,disk],np.nan),axis=1)
                    resid=np.nanmean(np.where(ok[:,disk],res[:,disk],np.nan),axis=1)
                    inward=np.nanmean(np.where(ok[:,disk],np.maximum(-prod[:,disk],0),np.nan),axis=1)
                    outward=np.nanmean(np.where(ok[:,disk],np.maximum(prod[:,disk],0),np.nan),axis=1)
                    for half in [.025,.05,.1]:
                        ids=np.arange(max(0,k-round(half/.005)),min(len(t),k+round(half/.005)+1))
                        if ids.size!=2*round(half/.005)+1:continue
                        # Shift the complete event window by integer cycles, preserving phase.
                        shifted=(ids[None,:]+np.arange(20)[:,None]*100)%len(t)
                        enough=np.all(local_valid[shifted],axis=1)
                        if not enough[0]:continue
                        r=dict(case=case,event_id=eid,plane=iz,time_s=event.crossing_time_s,
                               x_D=xc,y_D=yc,radius_D=radius,half_window_s=half,
                               disk_cells=int(disk.sum()),valid_control_cycles=int(enough[1:].sum()))
                        for name,ts in [('uv',total),('res',resid),('inward',inward),('outward',outward)]:
                            vals=np.mean(ts[shifted],axis=1)
                            r[name+'_event']=vals[0]
                            r[name+'_control']=np.mean(vals[1:][enough[1:]])
                            r[name+'_difference']=r[name+'_event']-r[name+'_control']
                        records.append(r)
                    if radius==.1:
                        for lag in range(-30,31):
                            kk=k+lag
                            if not 0<=kk<len(t) or not local_valid[kk]:continue
                            controls=(kk+np.arange(1,20)*100)%len(t)
                            controls=controls[local_valid[controls]]
                            trajectories.append(dict(case=case,event_id=eid,plane=iz,lag_s=lag*.005,
                                                     uv=total[kk],control_uv=np.mean(total[controls])))
            print('Event transport',case,'plane',iz,flush=True)
    df=pd.DataFrame(records);df.to_csv(OUT/'event_transport.csv',index=False)
    pd.DataFrame(trajectories).to_csv(OUT/'event_time_history.csv',index=False)
    # Average adjacent planes per event; resample contiguous cycle blocks, not individual events.
    grouped=df.groupby(['case','event_id','radius_D','half_window_s'],as_index=False).mean(numeric_only=True)
    for (case,radius,half),g in grouped.groupby(['case','radius_D','half_window_s']):
        cyc=np.minimum((g.time_s.to_numpy()*2).astype(int),19)
        for length in [1,2,4]:
            cnt=boot_indices(np.random.default_rng(6767),length=length,reps=5000)[:,cyc]
            for name in ['uv_event','uv_control','uv_difference','res_difference','inward_difference','outward_difference']:
                vals=g[name].to_numpy();draw=div(cnt@vals,cnt.sum(1))
                lo,hi=np.nanquantile(draw,[.025,.975])
                summaries.append(dict(case=case,radius_D=radius,half_window_s=half,block_cycles=length,
                                      variable=name,n_events=len(g),estimate=vals.mean(),low=lo,high=hi))
    pd.DataFrame(summaries).to_csv(OUT/'event_transport_summary.csv',index=False)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    event_statistics()
    local_transport()
