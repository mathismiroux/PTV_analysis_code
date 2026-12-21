"""Separate low forcing harmonics from commensurate blade-passing content.

Fit intercept and sinusoidal harmonics jointly on valid observations at each voxel.
Projection and residual covariances close exactly on the observed support.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import OUT,load,valid,STATIONS,CASES,weights,avg

def harmonic_fit(u,v,ok,t,h):
    terms=[np.ones(len(t))]
    for k in range(1,h+1):terms.extend([np.sin(2*np.pi*2*k*t),np.cos(2*np.pi*2*k*t)])
    design=np.stack(terms,axis=1)
    sh=u.shape[1:];w=ok.reshape(len(t),-1).astype(float)
    uu=np.where(ok,u,0).reshape(len(t),-1);vv=np.where(ok,v,0).reshape(len(t),-1)
    gram=np.einsum('ti,tj,tp->pij',design,design,w,optimize=True)
    rhs=np.stack([design.T@uu,design.T@vv],axis=-1).transpose(1,0,2)
    supported=w.sum(0)>len(t)*.5
    coeff=np.full_like(rhs,np.nan)
    coeff[supported]=np.linalg.solve(gram[supported],rhs[supported])
    n=w.sum(0);um=np.divide(uu.sum(0),n,out=np.zeros_like(n),where=n>0);vm=np.divide(vv.sum(0),n,out=np.zeros_like(n),where=n>0)
    # The intercept is also estimated, so prediction means equal the sample means.
    cov=np.einsum('pi,pij,pj->p',coeff[:,:,0],gram,coeff[:,:,1])/n-um*vm
    return cov.reshape(sh)

def main():
    results=[];audit=[]
    for station in STATIONS:
        for case in CASES:
            a=load(case,station);x,y,t=[a[k] for k in ['x','y','t']]
            xr=(x[0]+.1*np.ptp(x),x[-1]-.1*np.ptp(x))
            for iz in range(3):
                stats=np.load(OUT/f'{case}_{station}_plane{iz}_stats.npz')
                ok=valid(a,iz);u,v=a['u'][:,iz],a['v'][:,iz]
                fields={}
                for nh in [1,3,6]:
                    field=harmonic_fit(u,v,ok,t,nh);fields[f'h{nh}']=field
                    for region,yr in {'upper':(.35,.65),'inner':(0.,.25)}.items():
                        w=weights(x,y,stats['common'],xr,yr)
                        results.append(dict(station=station,case=case,plane=iz,region=region,harmonics=nh,
                                            harmonic_uv=avg(field,w),total_uv=avg(stats['uv'],w),
                                            phase32_uv=avg(stats['coh'],w)))
                np.savez_compressed(OUT/f'{case}_{station}_plane{iz}_harmonics.npz',**fields)
                # Velocity derivatives must exclude all-zero missing vectors on every stencil node.
                uu=np.where(ok[::20],u[::20],np.nan).astype(float)
                vv=np.where(ok[::20],v[::20],np.nan).astype(float)
                calc=np.gradient(vv,x,axis=2)-np.gradient(uu,y,axis=1)
                om=a['vorz'][::20,iz]
                check=np.isfinite(calc)&np.isfinite(om)&ok[::20]&stats['common'][None]
                check[:,:2]=False;check[:,-2:]=False;check[:,:,:2]=False;check[:,:,-2:]=False
                aa,bb=calc[check],om[check]
                audit.append(dict(station=station,case=case,plane=iz,
                                  omega_correlation=np.corrcoef(aa,bb)[0,1],omega_slope=np.dot(aa,bb)/np.dot(aa,aa),
                                  valid_stencil_samples=int(check.sum())))
                print('Harmonic check',station,case,iz,flush=True)
        pd.DataFrame(results).to_csv(OUT/'harmonics.csv',index=False)
        pd.DataFrame(audit).to_csv(OUT/'valid_stencil_omega_audit.csv',index=False)

if __name__=='__main__':
    import warnings
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    main()
