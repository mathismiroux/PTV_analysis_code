"""Signed transport following observed pair centroids; no trajectory extrapolation.

Reference windows occupy the same physical coordinates at integer-cycle shifts.
Both members of each comparison use identical valid pixels. Cycle resampling
weights events AND their reference windows; adjacent planes are averaged first.
"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_pairing_kinematics import oriented_history
from scripts.analyze_pairing_phase import OUT,DT
from scripts.analyze_vortex_momentum import load,valid,boot_indices
from scripts.analyze_vortex_encounter_transport import events_and_rows

def joint_bootstrap(g,block=2,reps=5000):
    weights=boot_indices(np.random.default_rng(4719),length=block,reps=reps)
    numerator=np.zeros(reps);denominator=np.zeros(reps);point=[]
    for eid,h in g.groupby('event_id'):
        cw=weights[:,h.control_cycle.to_numpy(int)]
        total=cw.sum(1);dif=h.difference.to_numpy()
        mean=np.divide(cw@dif,total,out=np.zeros(reps),where=total>0)
        ew=weights[:,int(h.event_cycle.iloc[0])]*(total>0)
        numerator+=ew*mean;denominator+=ew
        point.append(dif.mean())
    draw=np.divide(numerator,denominator,out=np.full(reps,np.nan),where=denominator>0)
    return np.mean(point),*np.nanquantile(draw,[.025,.975]),np.isfinite(draw).mean()

def main():
    rows=[];coverage=[]
    for case in ['Static','SurgeLF']:
        a=load(case,'1D');e,d=events_and_rows('1D',case)
        exposure=pd.read_csv(OUT/f'1D_{case}_pair_exposure.csv.gz')
        lookup={int(f):h for f,h in exposure.groupby('frame')}
        episode={int(k):h for k,h in exposure.groupby('episode')}
        ok=np.stack([valid(a,iz) for iz in range(3)],axis=1)
        n=ok.sum(0);u=a['u'];v=a['v']
        um=np.divide(np.where(ok,u,0).sum(0,dtype=float),n,out=np.zeros(n.shape),where=n>0)
        vm=np.divide(np.where(ok,v,0).sum(0,dtype=float),n,out=np.zeros(n.shape),where=n>0)
        flux=-(u-um)*(v-vm)
        xx,yy=np.meshgrid(a['x'],a['y'])
        for eid,event in e.reset_index(drop=True).iterrows():
            g=oriented_history(d,event).set_index('frame')
            for lag in [-.1,-.075,-.05,-.025,0.,.025,.05,.075,.1]:
                anchor=int(round((event.crossing_time_s+lag)/DT));frames=np.arange(anchor-2,anchor+3)
                supported=bool(np.isin(frames,g.index).all())
                for radius in [.06,.10]:
                    record=dict(case=case,event_id=eid,lag_s=lag,radius_D=radius,trajectory_supported=supported,
                                spatial_supported=False,phase_controls=0,nonexchange_controls=0)
                    if not supported:coverage.append(record);continue
                    gg=g.loc[frames];cx=gg.xc.to_numpy();cy=gg.yc.to_numpy()
                    inside=(cx-radius>=a['x'][0])&(cx+radius<=a['x'][-1])&(cy-radius>=a['y'][0])&(cy+radius<=a['y'][-1])
                    if not inside.all():coverage.append(record);continue
                    masks=[(xx-xc)**2+(yy-yc)**2<=radius**2 for xc,yc in zip(cx,cy)]
                    record['spatial_supported']=True
                    excluded=set(frames//100)
                    ref=g.loc[anchor];distance=np.hypot(ref.dx,ref.dy);minq=min(ref.peak_Q_trailing,ref.peak_Q_leading)
                    for shift in range(-19,20):
                        control=frames+shift*100
                        if not shift or control.min()<0 or control.max()>=len(a['t']) or set(control//100)&excluded:continue
                        ep=[];cp=[];complete=True
                        for ef,cf,disk in zip(frames,control,masks):
                            for iz in range(3):
                                common=ok[ef,iz,disk]&ok[cf,iz,disk]
                                if common.mean()<.9:complete=False;break
                                ep.append(float(np.mean(flux[ef,iz,disk][common])))
                                cp.append(float(np.mean(flux[cf,iz,disk][common])))
                            if not complete:break
                        if not complete:continue
                        controlanchor=anchor+shift*100;nonexchange=False
                        candidates=lookup.get(controlanchor,pd.DataFrame())
                        if len(candidates):
                            candidates=candidates[(abs(candidates.x-ref.xc)<=.06)&(abs(candidates.y-ref.yc)<=.04)&
                                (candidates.distance.between(.5*distance,2*distance))&
                                (candidates.min_Q.between(.5*minq,2*minq))&
                                (candidates.episode_start<=controlanchor-10)&(candidates.episode_end>=controlanchor+10)]
                            for _,candidate in candidates.iterrows():
                                hist=episode[int(candidate.episode)]
                                dx=hist.loc[hist.frame.between(controlanchor-10,controlanchor+10),'dx']
                                if dx.min()*dx.max()>0:nonexchange=True;break
                        rows.append(dict(case=case,event_id=eid,event_cycle=min(int(event.crossing_time_s*2),19),
                            lag_s=lag,radius_D=radius,control_cycle=controlanchor//100,nonexchange_control=nonexchange,
                            event_flux=np.mean(ep),control_flux=np.mean(cp),difference=np.mean(ep)-np.mean(cp)))
                        record['phase_controls']+=1;record['nonexchange_controls']+=int(nonexchange)
                    coverage.append(record)
            print('Moving transport',case,eid,flush=True)
        pd.DataFrame(rows).to_csv(OUT/'moving_transport_comparisons.csv',index=False)
        pd.DataFrame(coverage).to_csv(OUT/'moving_transport_coverage.csv',index=False)
    df=pd.DataFrame(rows);summary=[]
    for control in ['phase_location','nonexchange_pair']:
        selected=df if control=='phase_location' else df[df.nonexchange_control]
        selected=selected.groupby(['case','event_id','lag_s','radius_D']).filter(lambda h:len(h)>=3)
        for (case,lag,radius),g in selected.groupby(['case','lag_s','radius_D']):
            for block in [1,2,4]:
                point,lo,hi,fraction=joint_bootstrap(g,block)
                means=g.groupby('event_id')[['event_flux','control_flux']].mean().mean()
                summary.append(dict(control=control,case=case,lag_s=lag,radius_D=radius,block_cycles=block,
                    n_events=g.event_id.nunique(),estimate=point,low=lo,high=hi,finite_draw_fraction=fraction,
                    event_flux=means.event_flux,control_flux=means.control_flux))
    pd.DataFrame(summary).to_csv(OUT/'moving_transport_summary.csv',index=False)
    (OUT/'transport_specification.json').write_text(json.dumps(dict(
        lags_s=[-.1,-.075,-.05,-.025,0,.025,.05,.075,.1],samples_per_window=5,dt_s=DT,
        aperture_radii_D=[.06,.10],primary_radius_D=.10,primary_block_cycles=2,
        reference='full-record local mean; positive -u_prime*v_prime means downward fluctuating momentum flux',
        support='observed contiguous shared trajectory, full circular aperture inside grid, >=90% common valid pixels in every frame and plane',
        controls='same moving physical aperture at integer 0.5 s shifts, no cyclic wrapping, exclude all event-window cycles, >=3 reference windows per event',
        nonexchange='additional control anchor has a co-visible pair within 0.06D x and 0.04D y; separation and minimum Q within factor 2; unchanged dx sign across +/-50ms',
        uncertainty='joint circular block resampling of event and control anchor cycles, adjacent planes averaged; full-record mean held fixed',
        limitations=['Different lag points can contain different events; report n per lag.',
                     'Non-exchange matching is observational, broad, and anchored at the reference-window centre.',
                     'Window width is 5 samples spanning 20 ms; described as five-sample windows.',
                     'No extrapolation beyond shared visible tracks; no claim about later breakdown outside the volume.']),indent=2))

if __name__=='__main__':main()
