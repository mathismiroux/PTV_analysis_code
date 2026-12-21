"""Independent field checks and temporal sampling sensitivity."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import OUT,CACHE,load,valid,moments,covariance,weights,avg,STATIONS,CASES

def main():
    audits=[];sensitivity=[];fluxes=[]
    for station in STATIONS:
        for case in CASES:
            a=load(case,station);x,y,z=[a[k] for k in ['x','y','z']]
            xr=(x[0]+.1*np.ptp(x),x[-1]-.1*np.ptp(x))
            oks=np.stack([valid(a,iz)[::20] for iz in range(3)],axis=1)
            velocity=[np.where(oks,a[k][::20],np.nan).astype(float) for k in 'uvw']
            grad=[[np.gradient(vel,coords,axis=axis)[:,1] for coords,axis in [(x,3),(y,2),(z,1)]] for vel in velocity]
            qc=-.5*sum(grad[i][j]*grad[j][i] for i in range(3) for j in range(3))
            qe=a['qcri'][::20,1]
            sel=np.isfinite(qc)&np.isfinite(qe)&oks[:,1]
            sel[:,:2]=False;sel[:,-2:]=False;sel[:,:,:2]=False;sel[:,:,-2:]=False
            aa,bb=np.maximum(qc[sel],0),qe[sel]
            positive=(aa>5)|(bb>5)
            audits.append(dict(station=station,case=case,Q_export_min=float(np.nanmin(qe)),
                               Q_export_max=float(np.nanmax(qe)),Q_positive_correlation=np.corrcoef(aa[positive],bb[positive])[0,1],
                               Q_positive_slope=np.dot(aa[positive],bb[positive])/np.dot(aa[positive],aa[positive]),
                               samples=int(positive.sum())))
            for iz in range(3):
                s=np.load(OUT/f'{case}_{station}_plane{iz}_stats.npz');ok=valid(a,iz)
                m=moments(a['u'][::2,iz],a['v'][::2,iz],ok[::2])
                um=m[1]/m[0];uv=covariance(m)
                for region,yr in {'upper':(.35,.65),'inner':(0.,.25)}.items():
                    w=weights(x,y,s['common'],xr,yr)
                    sensitivity.append(dict(station=station,case=case,plane=iz,region=region,
                        u_200Hz=avg(s['u'],w),u_100Hz=avg(um,w),uv_200Hz=avg(s['uv'],w),uv_100Hz=avg(uv,w)))
                # Exact vertical integral of -dR_uv/dy: boundary-flux difference.
                h=np.load(OUT/f'{case}_{station}_plane{iz}_harmonics.npz')
                for lower in [0.,.1,.15,.2]:
                    for upper in [.45,.5,.55,.6]:
                        def interp(field,level):
                            j=np.searchsorted(y,level)-1;f=(level-y[j])/(y[j+1]-y[j])
                            return (1-f)*field[j]+f*field[j+1],s['common'][j]&s['common'][j+1]
                        lo,ml=interp(s['uv'],lower);hi,mh=interp(s['uv'],upper)
                        good=ml&mh&(x>=xr[0])&(x<=xr[1])
                        hlo,_=interp(h['h3'],lower);hhi,_=interp(h['h3'],upper)
                        fluxes.append(dict(station=station,case=case,plane=iz,lower=lower,upper=upper,
                            boundary_support=float(good.sum()/((x>=xr[0])&(x<=xr[1])).sum()),
                            integrated_My=np.mean((lo-hi)[good]),
                            strip_mean_My=np.mean((lo-hi)[good])/(upper-lower),
                            integrated_harmonic_My=np.mean((hlo-hhi)[good])))
            print('Independent checks',station,case,flush=True)
    pd.DataFrame(audits).to_csv(OUT/'Q_gradient_audit.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(OUT/'temporal_stride_sensitivity.csv',index=False)
    pd.DataFrame(fluxes).to_csv(OUT/'vertical_flux_balance.csv',index=False)
    # Source provenance is from immutable raw inputs, not the earlier D: paths.
    provenance=[json.loads(p.read_text()) for p in sorted(CACHE.glob('*/manifest.json'))]
    (OUT/'source_manifest.json').write_text(json.dumps(provenance,indent=2))
    # Replace the invalid initial derivative check with the valid-stencil audit.
    original=pd.read_csv(OUT/'audit.csv').drop(columns=['omega_correlation','omega_slope'])
    corrected=pd.read_csv(OUT/'valid_stencil_omega_audit.csv')
    original.merge(corrected,on=['station','case','plane'],validate='one_to_one').to_csv(OUT/'audit.csv',index=False)

if __name__=='__main__':
    import warnings
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    main()
