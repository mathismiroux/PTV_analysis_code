"""Opportunity-adjusted encounter timing, with cycle-cluster uncertainty.

Primary specification: reviewed 1D pairs, same-sign co-visible histories >=16
frames, separation <=0.20D, convection-corrected phase, 0.20D x strata within
each 0.5s recording cycle, first circular harmonic, two-cycle score blocks.
Settings are fixed before inspecting model results; sensitivities are separate.
"""
from pathlib import Path
import sys,json,itertools
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import ROOT,boot_indices,OUT as PREVIOUS
from scripts.analyze_vortex_encounter_transport import events_and_rows

OUT=ROOT/'outputs/figures/vortex_pairing_followup_20261123'
DT=.005
SPEED={'Static':.777116,'SurgeLF':.796416}

def pair_exposure(d):
    rows=[]
    for frame,g in d.groupby('frame'):
        for sign,h in g.groupby('sign'):
            a=h[['track','x','y','peak_Q','gamma','boundary']].to_numpy()
            for i,j in itertools.combinations(range(len(a)),2):
                p,q=a[i],a[j]
                if p[0]>q[0]:p,q=q,p
                dx,dy=float(q[1]-p[1]),float(q[2]-p[2])
                rows.append((int(frame),int(p[0]),int(q[0]),float(sign),float((p[1]+q[1])/2),
                             float((p[2]+q[2])/2),dx,dy,np.hypot(dx,dy),
                             float(min(p[3],q[3])),bool(p[5] or q[5])))
    p=pd.DataFrame(rows,columns=['frame','track_a','track_b','sign','x','y','dx','dy','distance','min_Q','boundary'])
    p=p.sort_values(['track_a','track_b','frame']).reset_index(drop=True)
    new=p.track_a.ne(p.track_a.shift())|p.track_b.ne(p.track_b.shift())|p.frame.diff().ne(1)
    p['episode']=new.cumsum()
    p['episode_frames']=p.groupby('episode').frame.transform('count')
    p['episode_start']=p.groupby('episode').frame.transform('min')
    p['episode_end']=p.groupby('episode').frame.transform('max')
    p['time_s']=p.frame*DT;p['cycle']=p.frame//100
    return p[p.episode_frames>=16].copy()

def phase(t,x,speed,corrected=True):
    return np.mod(2*(np.asarray(t)-(.3*(np.asarray(x)-1)/speed if corrected else 0)),1)

def eligible_events(e,p,cutoff):
    out=[]
    for eid,event in e.reset_index(drop=True).iterrows():
        ia,ib=sorted([int(event.track_a),int(event.track_b)])
        choices=p[(p.track_a==ia)&(p.track_b==ib)]
        if choices.empty:continue
        nearest=choices.iloc[np.argmin(abs(choices.time_s-event.crossing_time_s))]
        if abs(nearest.time_s-event.crossing_time_s)>.0251 or nearest.distance>cutoff:continue
        out.append(dict(event_id=eid,track_a=ia,track_b=ib,time_s=event.crossing_time_s,
                        x=event.crossing_x_D,y=(event.crossing_y_a_D+event.crossing_y_b_D)/2,
                        cycle=min(int(np.floor(event.crossing_time_s*2+1e-7)),19),episode=int(nearest.episode)))
    return pd.DataFrame(out)

def conditional_groups(events,exposure,speed,corrected,xwidth):
    e=events.copy();p=exposure.copy()
    e['phi']=phase(e.time_s,e.x,speed,corrected);p['phi']=phase(p.time_s,p.x,speed,corrected)
    # Cycle/x stratum intercepts are conditioned out; no fit to total counts.
    e['xb']=np.floor((e.x-.5)/xwidth).astype(int)
    p['xb']=np.floor((p.x-.5)/xwidth).astype(int)
    groups=[]
    lookup=dict(tuple(p.groupby(['cycle','xb'])))
    for key,ee in e.groupby(['cycle','xb']):
        if key not in lookup:raise ValueError(f'Event without exposed stratum: {key}')
        pp=lookup[key]
        angle=2*np.pi*pp.phi.to_numpy();ea=2*np.pi*ee.phi.to_numpy()
        design=np.column_stack([np.cos(angle),np.sin(angle)])
        event_sum=np.array([np.cos(ea).sum(),np.sin(ea).sum()])
        groups.append(dict(cycle=int(key[0]),xb=int(key[1]),X=design,n=len(ee),sum=event_sum))
    return groups,e,p

def objective(beta,groups,cycle_weights=None):
    value=0.;gradient=np.zeros(2)
    for g in groups:
        weight=1. if cycle_weights is None else cycle_weights[g['cycle']]
        if weight==0:continue
        eta=g['X']@beta;logz=logsumexp(eta);prob=np.exp(eta-logz)
        value+=weight*(g['n']*(logz-np.log(len(eta)))-g['sum']@beta)
        gradient+=weight*(g['n']*(prob@g['X'])-g['sum'])
    return value,gradient

def fit(groups,weights=None):
    result=minimize(lambda b:objective(b,groups,weights),np.zeros(2),jac=True,method='BFGS',
                    options={'gtol':1e-7,'maxiter':200})
    if not np.isfinite(result.fun):raise ValueError('Non-finite likelihood')
    return result.x,float(-result.fun),float(np.linalg.norm(result.jac))

def score_test(groups,block=2):
    scores=np.zeros((20,2));info=np.zeros((2,2))
    for g in groups:
        x=g['X'];mu=x.mean(0)
        scores[g['cycle']]+=g['sum']-g['n']*mu
        info+=g['n']*((x-mu).T@(x-mu))/len(x)
    inv=np.linalg.pinv(info);observed=scores.sum(0)@inv@scores.sum(0)
    blocks=scores.reshape(20//block,block,2).sum(1)
    if len(blocks)<=10:
        signs=np.array(list(itertools.product([-1,1],repeat=len(blocks))))
    else:signs=np.random.default_rng(3210).choice([-1,1],(20000,len(blocks)))
    null=signs@blocks;stat=np.einsum('bi,ij,bj->b',null,inv,null)
    # Exact sign-flip enumeration for <=10 blocks; Monte Carlo correction otherwise.
    p=float(np.mean(stat>=observed-1e-12)) if len(blocks)<=10 else float((1+(stat>=observed).sum())/(len(stat)+1))
    return observed,p,scores

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    specifications=[('primary',.2,True,.2,None),('raw_phase',.2,False,.2,None),
                    ('distance012',.12,True,.2,None),('distance016',.16,True,.2,None),
                    ('distance025',.25,True,.2,None),('xbin010',.2,True,.1,None),
                    ('xbin040',.2,True,.4,None),('speed070',.2,True,.2,.7),('speed090',.2,True,.2,.9)]
    models=[];cycles=[];curves=[];rate_rows=[];predictions=[];bootrows=[]
    for station in ['1D','1.625D']:
        for ci,case in enumerate(['Static','SurgeLF']):
            e,d=events_and_rows(station,case);e=e.reset_index(drop=True)
            exposure=pair_exposure(d)
            exposure.to_csv(OUT/f'{station}_{case}_pair_exposure.csv.gz',index=False,compression='gzip')
            for name,cutoff,corrected,xwidth,speed_override in specifications:
                speed=(SPEED[case] if station=='1D' else {'Static':.664926,'SurgeLF':.684878}[case]) if speed_override is None else speed_override
                pp=exposure[exposure.distance<=cutoff].copy()
                ee=eligible_events(e,exposure,cutoff)
                groups,ee,pp=conditional_groups(ee,pp,speed,corrected,xwidth)
                beta,ll,gradient=fit(groups);amp=np.linalg.norm(beta)
                for block in [1,2,4]:
                    score,p,scores=score_test(groups,block)
                    models.append(dict(station=station,case=case,specification=name,block_cycles=block,
                        reviewed=station=='1D',events=len(ee),pair_seconds=len(pp)*DT,cutoff_D=cutoff,
                        corrected_phase=corrected,x_bin_D=xwidth,Uc_Uinf=speed,beta_cos=beta[0],beta_sin=beta[1],
                        peak_phase_deg=np.degrees(np.arctan2(beta[1],beta[0]))%360,
                        max_min_rate_ratio=np.exp(min(2*amp,50)),log_likelihood_gain=ll,
                        score_statistic=score,cluster_signflip_p=p,gradient_norm=gradient))
                if name!='primary':continue
                ee.to_csv(OUT/f'{station}_{case}_eligible_events.csv',index=False)
                for cycle in range(20):
                    cycles.append(dict(station=station,case=case,cycle=cycle,
                        raw_events=int(((e.crossing_time_s*2).astype(int).clip(0,19)==cycle).sum()),
                        eligible_events=int((ee.cycle==cycle).sum()),pair_seconds=int((pp.cycle==cycle).sum())*DT))
                for k in range(8):
                    a,b=k/8,(k+1)/8;ev=int(((ee.phi>=a)&(ee.phi<b)).sum());ex=int(((pp.phi>=a)&(pp.phi<b)).sum())*DT
                    curves.append(dict(station=station,case=case,phase_deg=(a+b)*180,events=ev,pair_seconds=ex,
                                       unstratified_rate=ev/ex if ex>0 else np.nan))
                for holdout in range(20):
                    weights=np.ones(20);weights[holdout]=0
                    coef,_,_=fit(groups,weights)
                    testgroups=[g for g in groups if g['cycle']==holdout]
                    predictions.append(dict(station=station,case=case,heldout_cycle=holdout,
                        heldout_events=int((ee.cycle==holdout).sum()),conditional_logscore_gain=-objective(coef,testgroups)[0]))
                # Descriptive event rate per eligible-pair exposure, with joint temporal block draws.
                n=np.bincount(ee.cycle,minlength=20);ex=np.bincount(pp.cycle,minlength=20)*DT
                for block in [1,2,4]:
                    counts=boot_indices(np.random.default_rng(8364+ci),length=block,reps=5000)
                    rates=(counts@n)/(counts@ex)
                    lo,hi=np.quantile(rates,[.025,.975])
                    rate_rows.append(dict(station=station,case=case,block_cycles=block,events=len(ee),pair_seconds=ex.sum(),
                        observed_per_record_second=len(ee)/10,per_pair_second=len(ee)/ex.sum(),low=lo,high=hi))
                # Bootstrap harmonic coefficients only for the reviewed station.
                if station=='1D':
                    counts=boot_indices(np.random.default_rng(4397+ci),length=2,reps=600)
                    for j,weights in enumerate(counts):
                        coef,_,gn=fit(groups,weights)
                        bootrows.append(dict(station=station,case=case,draw=j,beta_cos=coef[0],beta_sin=coef[1],gradient_norm=gn))
                print('Phase model',station,case,'n',len(ee),'primary beta',beta,flush=True)
            for filename,rows in [('phase_models',models),('cycle_counts',cycles),('phase_exposure_bins',curves),
                                   ('exposure_adjusted_rates',rate_rows),('phase_crossvalidation',predictions),('phase_coefficient_bootstrap',bootrows)]:
                pd.DataFrame(rows).to_csv(OUT/f'{filename}.csv',index=False)
    settings=dict(primary=dict(distance_D=.2,minimum_shared_frames=16,x_stratum_D=.2,
                               phase='2 Hz corrected to x/D=1 with pre-existing selected-track median speed',
                               conditioning='recording cycle and x stratum',harmonics=1,score_block_cycles=2),
                  notes=['Only 1D identities are reviewed. 1.625D remains an exploratory screen.',
                         'Conditional likelihood tests phase allocation, not total event production.',
                         'Whole-block sign flips assume approximately symmetric independent block scores; only five blocks at length four.',
                         'Pair exposure is detection-conditioned and excludes short co-visible episodes; it is not an unbiased vortex-population hazard.',
                         'No physical platform phase reference or cross-volume phase synchronization is assumed.'])
    (OUT/'phase_specification.json').write_text(json.dumps(settings,indent=2))

if __name__=='__main__':main()
