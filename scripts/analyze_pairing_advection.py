"""Free trajectory integration in backgrounds fitted to other recording cycles."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_pairing_kinematics import build_background,oriented_history
from scripts.analyze_pairing_phase import OUT,DT
from scripts.analyze_vortex_momentum import load,valid
from scripts.analyze_vortex_encounter_transport import events_and_rows

def rk4_step(position,t,dt,velocity):
    k1=velocity(t,position);k2=velocity(t+dt/2,position+dt*k1/2)
    k3=velocity(t+dt/2,position+dt*k2/2);k4=velocity(t+dt,position+dt*k3)
    return position+dt*(k1+2*k2+2*k3+k4)/6

def main():
    rows=[];paths=[]
    for case in ['Static','SurgeLF']:
        a=load(case,'1D');iz=int(np.argmin(abs(a['z'])));bg=build_background(a,iz)
        e,d=events_and_rows('1D',case);interpolators={}
        for eid,event in e.reset_index(drop=True).iterrows():
            history=oriented_history(d,event)
            for half in [.05,.075]:
                if history.tau.min()>-half+DT/2 or history.tau.max()<half-DT/2:continue
                g=history[abs(history.tau)<=half]
                excluded=tuple(sorted(set(g.frame//100)))
                if excluded not in interpolators:
                    keep=np.setdiff1d(np.arange(20),excluded)
                    gram=bg['gram'][keep].sum(0);rhs=bg['rhs'][keep].sum(0);n=bg['n'][keep].sum(0)
                    good=n>.5*len(keep)*100;coef=np.full((len(n),7,2),np.nan)
                    coef[good]=np.linalg.solve(gram[good],rhs[good])
                    mean=np.full((len(n),2),np.nan);mean[good]=rhs[good,0]/n[good,None]
                    interpolators[excluded]={
                        'mean':RegularGridInterpolator((a['y'],a['x']),mean.reshape(*bg['shape'],2),bounds_error=False,fill_value=np.nan),
                        'harmonic':RegularGridInterpolator((a['y'],a['x']),coef.reshape(*bg['shape'],7,2),bounds_error=False,fill_value=np.nan)}
                for model,interp in interpolators[excluded].items():
                    def velocity(t,pos):
                        field=interp(pos[:,::-1])
                        if model=='mean':return field/.3
                        design=np.array([1.,*[f(2*np.pi*2*k*t) for k in range(1,4) for f in [np.sin,np.cos]]])
                        return np.einsum('i,pij->pj',design,field)/.3
                    times=g.time_s.to_numpy()
                    pos=g[['x_trailing','y_trailing','x_leading','y_leading']].iloc[0].to_numpy().reshape(2,2)
                    prediction=[pos.copy()]
                    for j in range(1,len(g)):
                        pos=rk4_step(pos,times[j-1],times[j]-times[j-1],velocity)
                        prediction.append(pos.copy())
                    prediction=np.array(prediction);relative=prediction[:,0]-prediction[:,1]
                    observed=g[['dx','dy']].to_numpy();complete=bool(np.isfinite(prediction).all())
                    crossed=bool(complete and relative[0,0]<0 and np.any(relative[:,0]>0))
                    angle=np.unwrap(np.arctan2(relative[:,1],relative[:,0]))
                    rows.append(dict(case=case,event_id=eid,half_window_s=half,model=model,complete=complete,
                        predicted_exchange=crossed,relative_rmse_D=np.sqrt(np.mean(np.sum((relative-observed)**2,axis=1))),
                        predicted_rotation_deg=np.degrees(angle[-1]-angle[0]),
                        observed_exchange=bool(observed[0,0]<0 and np.any(observed[:,0]>0))))
                    for j,(_,rr) in enumerate(g.iterrows()):
                        paths.append(dict(case=case,event_id=eid,half_window_s=half,model=model,tau_s=rr.tau,
                            observed_dx_D=rr.dx,observed_dy_D=rr.dy,predicted_dx_D=relative[j,0],predicted_dy_D=relative[j,1]))
        print('Free advection',case,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'free_advection_summary.csv',index=False)
    pd.DataFrame(paths).to_csv(OUT/'free_advection_paths.csv',index=False)

if __name__=='__main__':main()
