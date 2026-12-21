"""Record-level comparisons and visibility-balanced transport summaries."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_pairing_phase import OUT
from scripts.analyze_vortex_momentum import boot_indices
from scripts.analyze_pairing_transport_followup import joint_bootstrap

def main():
    paths=pd.read_csv(OUT/'free_advection_paths.csv');kinematics=pd.read_csv(OUT/'pair_kinematics.csv')
    bulges=[]
    for (case,eid,model),g in paths[paths.half_window_s==.05].groupby(['case','event_id','model']):
        row=dict(case=case,event_id=eid,model=model)
        for prefix in ['observed','predicted']:
            pre=g.loc[g.tau_s.between(-.045,-.025),prefix+'_dy_D'].mean()
            middle=g.loc[g.tau_s.between(-.01,.01),prefix+'_dy_D'].mean()
            post=g.loc[g.tau_s.between(.025,.045),prefix+'_dy_D'].mean()
            row[prefix+'_bulge_D']=middle-(pre+post)/2
        row['residual_bulge_D']=row['observed_bulge_D']-row['predicted_bulge_D']
        row['cycle']=int(kinematics[(kinematics.case==case)&(kinematics.event_id==eid)].event_time_s.iloc[0]*2)
        bulges.append(row)
    bulges=pd.DataFrame(bulges);bulges.to_csv(OUT/'relative_transverse_bulge.csv',index=False)
    bs=[]
    for (case,model),g in bulges.groupby(['case','model']):
        w=boot_indices(np.random.default_rng(346),length=2,reps=5000)[:,g.cycle.to_numpy(int)];n=w.sum(1)
        for key in ['observed_bulge_D','predicted_bulge_D','residual_bulge_D']:
            v=g[key].to_numpy();draw=np.divide(w@v,n,out=np.full(len(n),np.nan),where=n>0)
            lo,hi=np.nanquantile(draw,[.025,.975])
            bs.append(dict(case=case,model=model,variable=key,n=len(g),mean=v.mean(),low=lo,high=hi))
    pd.DataFrame(bs).to_csv(OUT/'relative_transverse_bulge_summary.csv',index=False)
    cycles=pd.read_csv(OUT/'cycle_counts.csv').query('station=="1D"')
    rows=[]
    for block in [1,2,4]:
        draws={};points={}
        for i,case in enumerate(['Static','SurgeLF']):
            g=cycles[cycles.case==case].sort_values('cycle');w=boot_indices(np.random.default_rng(6274+i),length=block,reps=10000)
            draws[case]=dict(count=w@g.raw_events.to_numpy()/20,rate=(w@g.eligible_events.to_numpy())/(w@g.pair_seconds.to_numpy()))
            points[case]=dict(count=g.raw_events.sum()/20,rate=g.eligible_events.sum()/g.pair_seconds.sum())
        for metric,vals,point in [
            ('excess_per_cycle',draws['SurgeLF']['count']-draws['Static']['count'],points['SurgeLF']['count']-points['Static']['count']),
            ('pair_exposure_rate_ratio',draws['SurgeLF']['rate']/draws['Static']['rate'],points['SurgeLF']['rate']/points['Static']['rate']),
            ('pair_exposure_rate_difference',draws['SurgeLF']['rate']-draws['Static']['rate'],points['SurgeLF']['rate']-points['Static']['rate'])]:
            lo,hi=np.quantile(vals,[.025,.975]);rows.append(dict(variable=metric,block_cycles=block,estimate=point,low=lo,high=hi))
    pd.DataFrame(rows).to_csv(OUT/'case_comparisons.csv',index=False)
    d=pd.read_csv(OUT/'moving_transport_comparisons.csv');summaries=[];contrasts=[]
    for control in ['phase_location','nonexchange_pair']:
        selected=d if control=='phase_location' else d[d.nonexchange_control]
        selected=selected.groupby(['case','event_id','lag_s','radius_D']).filter(lambda h:len(h)>=3)
        for (case,radius),g in selected.groupby(['case','radius_D']):
            # Intersection of events AND reference anchor cycles at -50, 0, +50 ms.
            h=g[g.lag_s.isin([-.05,0,.05])]
            keys=h.groupby(['event_id','control_cycle']).lag_s.nunique()
            keys=keys[keys==3].reset_index()[['event_id','control_cycle']]
            h=h.merge(keys,on=['event_id','control_cycle'])
            enough=h.groupby('event_id').control_cycle.nunique();h=h[h.event_id.isin(enough[enough>=3].index)]
            if h.empty:continue
            for block in [1,2,4]:
                for lag,j in h.groupby('lag_s'):
                    point,lo,hi,fraction=joint_bootstrap(j,block)
                    means=j.groupby('event_id')[['event_flux','control_flux']].mean().mean()
                    summaries.append(dict(case=case,control=control,radius_D=radius,lag_s=lag,block_cycles=block,
                        n_events=j.event_id.nunique(),n_event_cycles=j.event_cycle.nunique(),estimate=point,low=lo,high=hi,
                        finite_draw_fraction=fraction,event_flux=means.event_flux,control_flux=means.control_flux))
                wide=h.pivot(index=['event_id','event_cycle','control_cycle'],columns='lag_s',values='difference')
                paired=wide.reset_index();paired['difference']=paired[.05]-paired[-.05]
                point,lo,hi,fraction=joint_bootstrap(paired,block)
                contrasts.append(dict(case=case,control=control,radius_D=radius,block_cycles=block,n_events=paired.event_id.nunique(),
                    n_event_cycles=paired.event_cycle.nunique(),post_minus_pre=point,low=lo,high=hi,finite_draw_fraction=fraction))
    pd.DataFrame(summaries).to_csv(OUT/'balanced_transport_summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'balanced_transport_contrasts.csv',index=False)
    provenance=[]
    manifest=json.loads((OUT.parent/'vortex_momentum_20261123/source_manifest.json').read_text())
    for item in manifest:
        source=item['source'];p=Path(source['path']);exists=p.exists()
        provenance.append(dict(path=str(p),exists=exists,size_matches=exists and p.stat().st_size==source['bytes'],
            mtime_matches=exists and p.stat().st_mtime_ns==source['mtime_ns']))
    (OUT/'source_recheck.json').write_text(json.dumps(provenance,indent=2))
    assert all(r['size_matches'] and r['mtime_matches'] for r in provenance),'Source changed or missing'

if __name__=='__main__':main()
