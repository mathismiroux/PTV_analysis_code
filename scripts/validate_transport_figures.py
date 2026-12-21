"""Direct resampling and sign checks plus comparisons against original outputs."""
import json
import h5py
import numpy as np
import pandas as pd
from transport_figure_bootstrap import BASE,OUT,STATIONS,load,designs,calc,partition,diff_operator,PARTS

def synthetic():
    rng=np.random.default_rng(413)
    bins=np.tile(np.repeat(np.arange(4),4),6)
    u=rng.normal(size=(96,3,2))+np.sin(bins*np.pi/2)[:,None,None]
    u[::6,:,0]=np.nan
    cycle=np.arange(96)//16
    weights=np.array([[2,1,0,2,1,0]])
    counts=np.zeros((6,4,2));sums=np.zeros((3,6,4,2));products=np.zeros((2,6,2))
    for k,row in enumerate(u):
        valid=np.isfinite(row).all(0)
        counts[cycle[k],bins[k]]+=valid
        sums[:,cycle[k],bins[k]]+=np.where(valid,row,0.)
        products[:,cycle[k]]+=np.where(valid,row[0]*row[1:],0.)
    mean,total,coherent=partition((counts,sums,products),weights,np.zeros(2))
    idx=np.repeat(np.arange(96),weights.ravel()[cycle])
    for v in range(2):
        take=idx[np.isfinite(u[idx,0,v])]
        x=u[take,:,v]; phase=bins[take]
        mu=x.mean(0)
        np.testing.assert_allclose(mean[0,v],mu[0])
        deviations=x-mu
        conditional=np.stack([x[phase==p].mean(0) for p in phase])
        residual=x-conditional
        for j in (1,2):
            np.testing.assert_allclose(total[j-1,0,v],np.mean(deviations[:,0]*deviations[:,j]))
            np.testing.assert_allclose(total[j-1,0,v]-coherent[j-1,0,v],np.mean(residual[:,0]*residual[:,j]))
    coords=[np.arange(7.)/10]*3
    z,y,x=np.meshgrid(*coords,indexing='ij')
    for axis,source,slope in [(1,y,.7),(0,z,-.2)]:
        for step in (1,2):
            derivative=(diff_operator(coords,axis,step)@(16*slope*source).ravel()).reshape(x.shape)
            np.testing.assert_allclose(derivative[2:-2,2:-2]/1.2,-16*slope/1.2)
            np.testing.assert_allclose(derivative[2:-2,2:-2]/16/.8,-slope/.8)

def audit():
    synthetic()
    old15=pd.read_csv(BASE/'reynolds_shear_stresses/shear_profiles.csv')
    old16=pd.read_csv(BASE/'lf_volume_comparison/central_plane/downstream_integrals.csv')
    comparisons=[]
    for station in STATIONS:
        points=pd.read_csv(OUT/f'points_{station:g}.csv')
        old=old15[old15.station_D==station]
        for r in points[points.region!='centre'].itertuples():
            key=r.quantity.replace('Ruv','uv').replace('Ruw','uw')
            sel=old[(old.case==r.case)&(old.region==r.region)&np.isclose(old.x_D,r.x_D)]
            if len(sel):
                err=r.estimate-sel[key].iloc[0]
                assert abs(err)<1e-10
                comparisons.append(dict(station=station,figure=15,case=r.case,x=r.x_D,quantity=key,old=sel[key].iloc[0],change=err,same_support_error=err))
        data=load(station)
        lf={k:data[k] for k in ('SurgeLF','PitchLF')}
        for case,xb,region,step,coverage,ops,w in designs(lf,station):
            if region!='centre':continue
            _,maps,meta=lf[case]
            from pathlib import Path
            with h5py.File(Path(meta['source']).with_name('mean.nc')) as f:mean=f['u_mean'][:].reshape(1,-1)
            total,coh=[np.stack([maps[p+'_'+q].reshape(1,-1) for q in ('uv','uw')]) for p in ('total','coherent')]
            values=calc(ops,w,mean,total,coh)
            old=old16[(old16.station_D==station)&(old16.case==case)&(old16.stencil_step==step)&np.isclose(old16.x_D,xb)].iloc[0]
            for key,v in values.items():
                if '_G' not in key:continue
                previous=old[key.replace('Gperp','G')+'_interval_mean']
                err=v[0]-previous
                assert abs(err)<1e-7,(station,case,key,err)
                new=points[(points.region=='centre')&(points.case==case)&(points.step==step)&np.isclose(points.x_D,xb)&(points.quantity==key)].estimate
                comparisons.append(dict(station=station,figure=16,case=case,x=xb,quantity=key,step=step,old=previous,change=new.iloc[0]-previous if len(new) else np.nan,same_support_error=err))
        index=['station_D','case','x_D','region','step']
        wide=points.pivot(index=index,columns='quantity',values='estimate')
        for q in ('Ruv','Ruw','Cy','Cz','Cperp','Gy','Gz','Gperp'):
            error=wide['total_'+q]-wide['coherent_'+q]-wide['residual_'+q]
            assert error.abs().max()<1e-9
        for p in PARTS:
            for term in ('C','G'):
                diff=wide[f'{p}_{term}perp']-wide[f'{p}_{term}y']-wide[f'{p}_{term}z']
                assert diff.abs().max()<1e-10
    pd.DataFrame(comparisons).to_csv(OUT/'legacy_comparison.csv',index=False)
    print('Direct synthetic resampling, gradient signs/scaling, partition closure and prior-figure reproduction passed.')
if __name__=='__main__':audit()
