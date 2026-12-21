"""Reviewed-pair geometry, cross-plane support, and background-advection checks.

Quarter-turn and model-improvement screens are diagnostics, never certificates of
three-dimensional leapfrogging. No original detection/identity/review is edited.
"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter
from scipy.optimize import linear_sum_assignment
from skimage.morphology import h_maxima
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import load,valid,boot_indices
from scripts.analyze_vortex_encounter_transport import events_and_rows
from scripts.analyze_pairing_phase import OUT,DT

def oriented_history(d,event):
    a=d[d.track==event.track_a];b=d[d.track==event.track_b]
    g=a.merge(b,on='frame',suffixes=('_a','_b')).sort_values('frame').copy()
    t=g.time_star_a.to_numpy()*.3
    g=g[(t>=event.overlap_start_s-1e-7)&(t<=event.overlap_end_s+1e-7)].copy()
    g['time_s']=g.time_star_a*.3;g['tau']=g.time_s-event.crossing_time_s
    assert not (g.frame.diff().dropna()!=1).any(),'Gap in reviewed shared history'
    pre=g[(g.tau<0)&(abs(g.x_a-g.x_b)>.02)]
    if pre.empty:raise ValueError('No resolved pre-exchange ordering')
    trailing='a' if pre.iloc[-1].x_a<pre.iloc[-1].x_b else 'b'
    leading='b' if trailing=='a' else 'a'
    for role,suffix in [('trailing',trailing),('leading',leading)]:
        for field in ['x','y','peak_ix','peak_iy','sign','peak_Q']:
            g[f'{field}_{role}']=g[f'{field}_{suffix}']
    g['dx']=g.x_trailing-g.x_leading;g['dy']=g.y_trailing-g.y_leading
    g['xc']=(g.x_trailing+g.x_leading)/2;g['yc']=(g.y_trailing+g.y_leading)/2
    return g

def circulation_maps(om,good,x,y,radius):
    dx,dy=np.median(np.diff(x)),np.median(np.diff(y));r=int(np.ceil(radius/min(dx,dy)))
    jj,ii=np.mgrid[-r:r+1,-r:r+1];disk=(ii*dx)**2+(jj*dy)**2<=radius**2
    complete=ndimage.binary_erosion(good,structure=disk,border_value=0)
    gamma=ndimage.convolve(np.where(good,om,0.),disk.astype(float),mode='constant')*dx*dy
    return np.where(complete,gamma,np.nan)

def maxima(q,om,good,x,y):
    surface=np.where(good,q,0.)
    top=h_maxima(surface,2.)&good&(q>=40)
    labels,n=ndimage.label(top,structure=np.ones((3,3)));candidates=[]
    for label in range(1,n+1):
        iy,ix=np.where(labels==label);values=q[iy,ix];best=np.flatnonzero(values==values.max())
        k=best[np.argmin((iy[best]-iy.mean())**2+(ix[best]-ix.mean())**2)]
        candidates.append((iy[k],ix[k]))
    candidates.sort(key=lambda p:-q[p]);chosen=[]
    for iy,ix in candidates:
        if om[iy,ix]==0:continue
        if any(np.hypot(x[ix]-x[jx],y[iy]-y[jy])<.023 for jy,jx in chosen):continue
        chosen.append((iy,ix))
    return chosen

def build_background(a,iz):
    t=np.arange(len(a['t']))*DT
    design=np.column_stack([np.ones(len(t)),*[f(2*np.pi*2*k*t) for k in range(1,4) for f in [np.sin,np.cos]]])
    ok=valid(a,iz);u=a['u'][:,iz];v=a['v'][:,iz]
    grams=[];rhs=[];numbers=[]
    for c in range(20):
        sl=slice(c*100,(c+1)*100);d=design[sl];w=ok[sl].reshape(100,-1).astype(float)
        gram=np.einsum('ti,tj,tp->pij',d,d,w,optimize=True)
        y=np.stack([np.where(ok[sl],u[sl],0).reshape(100,-1),np.where(ok[sl],v[sl],0).reshape(100,-1)],axis=-1)
        r=np.einsum('ti,tpk->pik',d,y,optimize=True)
        grams.append(gram);rhs.append(r);numbers.append(w.sum(0))
    return dict(gram=np.array(grams),rhs=np.array(rhs),n=np.array(numbers),design=design,shape=u.shape[1:])

def backgrounds_along_pair(bg,g):
    # Exclude every complete 0.5s cycle intersecting the shared event window.
    excluded=np.unique((g.frame.to_numpy()//100).astype(int));keep=np.setdiff1d(np.arange(20),excluded)
    gram=bg['gram'][keep].sum(0);rhs=bg['rhs'][keep].sum(0);n=bg['n'][keep].sum(0)
    result={}
    for role in ['trailing','leading']:
        idx=np.ravel_multi_index((g[f'peak_iy_{role}'].astype(int),g[f'peak_ix_{role}'].astype(int)),bg['shape'])
        unique,inverse=np.unique(idx,return_inverse=True)
        enough=n[unique]>.5*len(keep)*100
        co=np.full((len(unique),7,2),np.nan)
        co[enough]=np.linalg.solve(gram[unique[enough]],rhs[unique[enough]])
        pred=np.einsum('ti,tik->tk',bg['design'][g.frame.astype(int)],co[inverse])
        means=rhs[unique,0,:]/n[unique,None]
        means[~enough]=np.nan
        result[role]=dict(harmonic=pred,mean=means[inverse])
    return result,excluded

def integrate_relative(t,velocity):
    return cumulative_trapezoid(velocity,t,axis=0,initial=0)/.3

def mutual_velocity(relative,gamma_sum):
    radius2=np.sum(relative**2,axis=1)
    return gamma_sum*np.column_stack([-relative[:,1],relative[:,0]])/(2*np.pi*radius2[:,None])

def kinematic_metrics(g,bg,gamma_trailing,gamma_leading):
    t=g.time_s.to_numpy();r=g[['dx','dy']].to_numpy();n=len(g)
    theta=np.unwrap(np.arctan2(r[:,1],r[:,0]));endpoint=min(3,max(1,n//6))
    sweep=np.degrees(np.median(theta[-endpoint:])-np.median(theta[:endpoint]))
    smooth=savgol_filter(theta,min(11,n if n%2 else n-1),2) if n>=5 else theta
    increments=np.diff(smooth);sign=float(np.sign(g.sign_trailing.iloc[0]))
    moving=abs(increments)>np.radians(.2)
    direction=float(np.mean(increments[moving]*sign>0)) if moving.any() else np.nan
    result=dict(samples=n,duration_s=t[-1]-t[0],start_tau_s=g.tau.iloc[0],end_tau_s=g.tau.iloc[-1],
        angular_sweep_deg=sweep,rotation_sign_agrees=bool(sweep*sign>0),rotation_direction_fraction=direction,
        separation_min_D=np.linalg.norm(r,axis=1).min(),separation_at_cross_D=np.linalg.norm(r,axis=1)[np.argmin(abs(g.tau))],
        dy_at_cross_D=r[np.argmin(abs(g.tau)),1],delta_y_trailing_D=g.y_trailing.iloc[-1]-g.y_trailing.iloc[0],
        delta_y_leading_D=g.y_leading.iloc[-1]-g.y_leading.iloc[0],delta_y_relative_D=r[-1,1]-r[0,1])
    complete=np.isfinite(gamma_trailing)&np.isfinite(gamma_leading)
    gamma_ok=complete.sum()>=5 and complete.mean()>=.5
    gs=float(np.median(gamma_trailing[complete])+np.median(gamma_leading[complete])) if gamma_ok else np.nan
    result.update(gamma_complete_fraction=complete.mean(),gamma_sum=gs)
    observed=r-r[0]
    output={}
    for model in ['mean','harmonic']:
        delta=bg['trailing'][model]-bg['leading'][model]
        if not np.isfinite(delta).all():
            for key in ['rmse_bg_D','rmse_bg_induction_D','induction_improvement','fraction_dx_bg','residual_endpoint_x_D','residual_endpoint_y_D']:
                result[f'{model}_{key}']=np.nan
            continue
        predicted=integrate_relative(t,delta)
        with_induction=predicted+integrate_relative(t,mutual_velocity(r,gs)) if gamma_ok else np.full_like(predicted,np.nan)
        rmse=np.sqrt(np.mean(np.sum((observed-predicted)**2,axis=1)))
        rmse2=np.sqrt(np.mean(np.sum((observed-with_induction)**2,axis=1)))
        result.update({f'{model}_rmse_bg_D':rmse,f'{model}_rmse_bg_induction_D':rmse2,
                       f'{model}_induction_improvement':1-rmse2/rmse if rmse else np.nan,
                       f'{model}_fraction_dx_bg':predicted[-1,0]/observed[-1,0] if observed[-1,0]!=0 else np.nan,
                       f'{model}_residual_endpoint_x_D':observed[-1,0]-predicted[-1,0],
                       f'{model}_residual_endpoint_y_D':observed[-1,1]-predicted[-1,1]})
        output[model]=predicted
    return result,output

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    metrics=[];paths=[];matches=[];classifications=[]
    for case in ['Static','SurgeLF']:
        e,d=events_and_rows('1D',case);a=load(case,'1D');x,y=a['x'],a['y'];central=int(np.argmin(abs(a['z'])))
        histories={i:oriented_history(d,event) for i,event in e.reset_index(drop=True).iterrows()}
        # Spatial checks on a common 100Hz subset, without cropping the native planes.
        needed=sorted(set(int(f) for g in histories.values() for f in g.loc[abs(g.tau)<=.15,'frame'] if f%2==0))
        peak_lookup={};gamma_lookup={}
        for iz in range(3):
            ok=valid(a,iz)&np.isfinite(a['qcri'][:,iz])&np.isfinite(a['vorz'][:,iz])
            for frame in needed:
                q=a['qcri'][frame,iz];om=a['vorz'][frame,iz];good=ok[frame]
                chosen=maxima(q,om,good,x,y)
                peak_lookup[(iz,frame)]=np.array([[x[ix],y[iy],q[iy,ix],np.sign(om[iy,ix]),iy,ix] for iy,ix in chosen]).reshape(-1,6)
            if iz==central:
                allframes=sorted(set(int(f) for g in histories.values() for f in g.loc[abs(g.tau)<=.15,'frame']))
                for frame in allframes:
                    gamma_lookup[frame]=circulation_maps(a['vorz'][frame,iz],ok[frame],x,y,.04)
            print('Cross-plane detections',case,iz,len(needed),flush=True)
        bg=build_background(a,central)
        for eid,event in e.reset_index(drop=True).iterrows():
            full=histories[eid];g=full[abs(full.tau)<=.15].copy()
            for frame in g.frame:
                row=g[g.frame==frame].iloc[0]
                if frame%2:continue
                refs=np.array([[row.x_trailing,row.y_trailing],[row.x_leading,row.y_leading]])
                for iz in range(3):
                    pp=peak_lookup[(iz,int(frame))]
                    for threshold in [40,60,80]:
                        eligible=pp[(pp[:,2]>=threshold)&(pp[:,3]==row.sign_trailing)]
                        yes=False;deviation=np.nan;dx=dy=np.nan
                        if len(eligible)>=2:
                            dist=np.linalg.norm(refs[:,None]-eligible[None,:,:2],axis=2)
                            ii,jj=linear_sum_assignment(dist)
                            yes=bool(np.all(dist[ii,jj]<=.025))
                            deviation=float(dist[ii,jj].max())
                            if yes:
                                delta=eligible[jj[0],:2]-eligible[jj[1],:2];dx,dy=delta
                        matches.append(dict(case=case,event_id=eid,frame=frame,tau_s=row.tau,plane=iz,threshold=threshold,
                                            two_distinct_peaks=yes,max_match_distance_D=deviation,dx_D=dx,dy_D=dy))
            for window in ['available','fixed100ms','fixed150ms']:
                half=.15 if window=='available' else (.05 if window=='fixed100ms' else .075)
                gg=g[abs(g.tau)<=half].copy()
                # No extrapolation or gap bridging for a complete fixed observation window.
                complete_window=(g.tau.min()<=-half+DT/2 and g.tau.max()>=half-DT/2) if window!='available' else True
                if len(gg)<6 or not complete_window:continue
                background,excluded=backgrounds_along_pair(bg,gg)
                gammas={}
                for role in ['trailing','leading']:
                    gammas[role]=np.array([gamma_lookup[int(rr.frame)][int(rr[f'peak_iy_{role}']),int(rr[f'peak_ix_{role}'])] for _,rr in gg.iterrows()])
                m,pred=kinematic_metrics(gg,background,gammas['trailing'],gammas['leading'])
                m.update(case=case,event_id=eid,window=window,event_time_s=event.crossing_time_s,event_x_D=event.crossing_x_D,
                         track_a=int(event.track_a),track_b=int(event.track_b),excluded_cycles=','.join(map(str,excluded)))
                metrics.append(m)
                if window=='available':
                    for j,(_,rr) in enumerate(gg.iterrows()):
                        record=dict(case=case,event_id=eid,frame=rr.frame,time_s=rr.time_s,tau_s=rr.tau,dx_D=rr.dx,dy_D=rr.dy,
                                    xc_D=rr.xc,yc_D=rr.yc,x_trailing_D=rr.x_trailing,y_trailing_D=rr.y_trailing,
                                    x_leading_D=rr.x_leading,y_leading_D=rr.y_leading)
                        for model in pred:
                            record[f'{model}_relative_x_D']=gg.dx.iloc[0]+pred[model][j,0]
                            record[f'{model}_relative_y_D']=gg.dy.iloc[0]+pred[model][j,1]
                        paths.append(record)
            print('Kinematics',case,eid,flush=True)
        pd.DataFrame(metrics).to_csv(OUT/'pair_kinematics.csv',index=False)
        pd.DataFrame(paths).to_csv(OUT/'relative_pair_trajectories.csv',index=False)
        pd.DataFrame(matches).to_csv(OUT/'three_plane_pair_matches.csv',index=False)
    mm=pd.DataFrame(metrics);match=pd.DataFrame(matches)
    for _,m in mm[mm.window=='available'].iterrows():
        selected=match[(match.case==m.case)&(match.event_id==m.event_id)&(abs(match.tau_s)<=.075)]
        fractions=selected.groupby(['threshold','plane']).two_distinct_peaks.mean()
        for threshold in [40,60,80]:
            q=fractions.loc[threshold] if threshold in fractions.index.get_level_values(0) else pd.Series(dtype=float)
            plane_support=q.min() if len(q)==3 else 0.
            for angle in [60,90,120]:
                rotation=(abs(m.angular_sweep_deg)>=angle and m.rotation_sign_agrees and m.rotation_direction_fraction>=.7)
                resolved=m['harmonic_rmse_bg_D']>=2*.010345
                improves=(m.mean_induction_improvement>=.2 and m.harmonic_induction_improvement>=.2)
                classifications.append(dict(case=m.case,event_id=m.event_id,threshold=threshold,angle_deg=angle,
                    three_plane_fraction=plane_support,three_plane_supported=plane_support>=.8,
                    directed_rotation=rotation,resolved_background_residual=resolved,
                    induction_benchmark_improves=improves,
                    stringent_pairing_screen=bool(plane_support>=.8 and rotation and resolved and improves)))
    pd.DataFrame(classifications).to_csv(OUT/'pairing_screen_sensitivity.csv',index=False)
    (OUT/'kinematics_specification.json').write_text(json.dumps(dict(
        primary_Q_export=60,matching_tolerance_D=.025,minimum_plane_match_fraction=.8,
        diagnostic_rotation_deg=90,diagnostic_direction_fraction=.7,resolved_motion_D=2*.010345,
        circulation_radius_D=.04,induction_model='constant median local disk circulation; 2D point-vortex sign and scale benchmark',
        backgrounds='mean and first three 2 Hz harmonics, excluding every complete cycle intersecting each comparison window',
        important=['The position reconstruction is integrated ALONG OBSERVED PATHS, not a freely predicted trajectory.',
                   'Mean/background flow already contains averaged vortex contributions; adding pair induction is a heuristic benchmark, not a closed decomposition.',
                   'The stringent screen is not a validated three-dimensional leapfrogging classifier.',
                   'Available-window rotation is censored by visibility; fixed100ms and fixed150ms are separate sensitivity samples.']),indent=2))

if __name__=='__main__':main()
