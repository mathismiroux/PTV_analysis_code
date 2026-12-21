"""Reproducible three-plane vortex/transport analysis, static versus LF surge.

Raw exports are read-only. Coordinates: x streamwise, y vertical, z lateral.
Run extract first; analyse uses reusable local NPY caches and never fills holes.
"""
from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import h5py
from scipy import ndimage
from scipy.spatial.distance import cdist
from skimage.morphology import h_maxima

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/figures/vortex_momentum_20261123'
CACHE = ROOT / 'artifacts/vortex_momentum_20261123/cache'
STATIONS = ['1D', '1.625D', '2.25D', '3.5D', '4.75D']
CASES = ['Static', 'SurgeLF']
THRESHOLDS = [20., 40., 60., 80.]

def fingerprint(p):
    s = p.stat()
    return dict(path=str(p.resolve()), bytes=s.st_size, mtime_ns=s.st_mtime_ns)

def extract(folder, stations):
    CACHE.mkdir(parents=True, exist_ok=True)
    for station in stations:
        for case in CASES:
            p, = folder.glob(f'{case}_{station}__*allvar*.nc')
            dest = CACHE / f'{case}_{station}'
            dest.mkdir(exist_ok=True)
            manifest = dict(source=fingerprint(p), stride=2, D_m=1.2, Uinf_ms=4.)
            if (dest/'manifest.json').exists():
                assert json.loads((dest/'manifest.json').read_text()) == manifest
                print('Cache verified', case, station, flush=True)
                continue
            with h5py.File(p) as f:
                for key in ['x','y','z','t']:
                    a = f[key][:].astype(float)
                    a = a[::2] if key == 't' else a/1200
                    np.save(dest/f'{key}.npy', a)
                for key, scale in [('u',.25),('v',.25),('w',.25),('qcri',.09),('vorz',.3)]:
                    arr = np.lib.format.open_memmap(dest/f'{key}.npy', mode='w+', dtype='float32',
                                                   shape=(2000,*f[key].shape[1:]))
                    for start in range(0,4000,200):
                        a = f[key][start:start+200][::2]
                        for attr in ['_FillValue','missing_value']:
                            for value in np.asarray(f[key].attrs.get(attr,[])).ravel():
                                a[a == value] = np.nan
                        arr[start//2:start//2+len(a)] = a*scale
                    arr.flush()
                    del arr
                    print('Cached', case, station, key, flush=True)
            (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))

def load(case, station):
    d = CACHE/f'{case}_{station}'
    return {k:np.load(d/f'{k}.npy', mmap_mode='r') for k in ['u','v','w','qcri','vorz','x','y','z','t']}

def valid(a, iz):
    return (np.isfinite(a['u'][:,iz]) & np.isfinite(a['v'][:,iz]) & np.isfinite(a['w'][:,iz])
            & ((a['u'][:,iz]!=0)|(a['v'][:,iz]!=0)|(a['w'][:,iz]!=0)))

def div(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=b>0)

def moments(u,v,ok):
    return np.stack([ok.sum(0), np.where(ok,u,0).sum(0,dtype=float),
                     np.where(ok,v,0).sum(0,dtype=float), np.where(ok,u*v,0).sum(0,dtype=float)])

def covariance(m):
    return div(m[3],m[0])-div(m[1],m[0])*div(m[2],m[0])

def weights(x,y,mask, xr, yr):
    def edges(a):
        return np.r_[a[0]-(a[1]-a[0])/2,(a[1:]+a[:-1])/2,a[-1]+(a[-1]-a[-2])/2]
    xe, ye = edges(x), edges(y)
    wx = np.maximum(0,np.minimum(xe[1:],xr[1])-np.maximum(xe[:-1],xr[0]))
    wy = np.maximum(0,np.minimum(ye[1:],yr[1])-np.maximum(ye[:-1],yr[0]))
    w = mask*wy[:,None]*wx[None,:]
    return w

def avg(a,w):
    sel=w>0
    return float(np.sum(a[sel]*w[sel])/w.sum()) if w.sum()>0 and np.all(np.isfinite(a[sel])) else np.nan

def boot_indices(rng,n=20,length=2,reps=1000):
    starts=rng.integers(0,n,(reps,int(np.ceil(n/length))))
    inds=((starts[:,:,None]+np.arange(length))%n).reshape(reps,-1)[:,:n]
    return np.array([np.bincount(row,minlength=n) for row in inds])

def bootstrap_stats(blocks, w, counts):
    # Refit local means for every draw; never treat pixels or planes as replicates.
    sel=w>0
    b=blocks[:,:,sel]
    ww=w[sel]/w.sum()
    vals=[]
    for c in np.array_split(counts,20):
        m=np.einsum('rb,bkp->krp',c,b,optimize=True)
        vals.append(np.stack([(div(m[1],m[0])*ww).sum(1),(covariance(m)*ww).sum(1)],axis=1))
    return np.concatenate(vals)

def analyse(stations):
    OUT.mkdir(parents=True,exist_ok=True)
    tables, cond, profiles, audits, boot_rows = [],[],[],[],[]
    for station in stations:
        all_data={c:load(c,station) for c in CASES}
        for key in ['x','y','z','t']:
            np.testing.assert_array_equal(all_data['Static'][key],all_data['SurgeLF'][key])
        x,y,z,t=[all_data['Static'][k] for k in ['x','y','z','t']]
        xr=(float(x[0]+.1*np.ptp(x)),float(x[-1]-.1*np.ptp(x)))
        plane_stats={}
        for iz in range(3):
            oks={c:valid(all_data[c],iz) for c in CASES}
            common=(oks['Static'].mean(0)>.5)&(oks['SurgeLF'].mean(0)>.5)
            # Fixed phase indices on the exact acquisition clock (avoid float bin jitter).
            phase=((np.arange(len(t))*2 % 200)*32//200).astype(int)
            cycle=np.arange(len(t))//100
            phaseok=np.ones_like(common)
            for c in CASES:
                phaseok &= np.array([oks[c][phase==b].sum(0) for b in range(32)]).min(0)>=3
            common &= phaseok
            for case,a in all_data.items():
                ok=oks[case]
                u,v=a['u'][:,iz],a['v'][:,iz]
                q,om=a['qcri'][:,iz],a['vorz'][:,iz]
                assert not np.allclose(q/.09,om/.3,equal_nan=True), 'Q aliases omega'
                m=moments(u,v,ok); um,vm=div(m[1],m[0]),div(m[2],m[0])
                total=covariance(m)
                pm=np.stack([moments(u[phase==b],v[phase==b],ok[phase==b]) for b in range(32)])
                pu,pv=div(pm[:,1],pm[:,0]),div(pm[:,2],pm[:,0])
                coh=np.nansum(pm[:,0]*(pu-um)*(pv-vm),0)/m[0]
                res=np.nansum(pm[:,0]*np.array([covariance(mm) for mm in pm]),0)/m[0]
                closure=np.nanmax(abs((coh+res-total)[common]))
                assert closure<1e-6
                blocks=np.stack([moments(u[cycle==b],v[cycle==b],ok[cycle==b]) for b in range(20)])
                prod=np.where(ok,(u-um)*(v-vm),np.nan)
                residual=np.where(ok,(u-pu[phase])*(v-pv[phase]),np.nan)
                fields=dict(u=um,v=vm,uv=total,coh=coh,res=res,valid=ok.mean(0),common=common,
                            qfinite=(ok&np.isfinite(q)).sum(0)/m[0])
                # Validate exported omega scale/sign against resolved finite differences.
                uu=np.where(ok[::20],u[::20],np.nan).astype(float)
                vv=np.where(ok[::20],v[::20],np.nan).astype(float)
                calc=np.gradient(vv,x,axis=2)-np.gradient(uu,y,axis=1)
                omtest=om[::20]
                check=np.isfinite(calc)&np.isfinite(omtest)&common[None]
                check[:,:2]=False;check[:,-2:]=False;check[:,:,:2]=False;check[:,:,-2:]=False
                aa,bb=calc[check],omtest[check]
                audits.append(dict(station=station,case=case,plane=iz,z_D=z[iz],closure_max=closure,
                                   omega_correlation=np.corrcoef(aa,bb)[0,1],
                                   omega_slope=np.dot(aa,bb)/np.dot(aa,aa),
                                   grid_dx_D=np.median(np.diff(x)),grid_dy_D=np.median(np.diff(y))))
                np.savez_compressed(OUT/f'{case}_{station}_plane{iz}_stats.npz',x=x,y=y,z=z[iz],blocks=blocks,**fields)
                plane_stats[(case,iz)]=(fields,blocks)
                regions={'upper':(.35,.65),'inner':(0.,.25),'tip':(.45,.65),'upper_narrow':(.4,.6)}
                condition_maps={}
                for region,yr in regions.items():
                    for validity in [.5,.9]:
                        mask=common & (oks['Static'].mean(0)>validity)&(oks['SurgeLF'].mean(0)>validity)
                        w=weights(x,y,mask,xr,yr)
                        coverage=w.sum()/((xr[1]-xr[0])*(yr[1]-yr[0]))
                        row=dict(station=station,case=case,plane=iz,z_D=z[iz],region=region,validity=validity,
                                 x_D=avg(np.broadcast_to(x,common.shape),w),coverage=coverage)
                        row.update({key:avg(fields[key],w) for key in ['u','uv','coh','res']})
                        tables.append(row)
                    w=weights(x,y,common,xr,yr)
                    # Thresholding partitions signed covariance, with unchanged denominator.
                    qok=ok&np.isfinite(q)
                    for threshold in [0.,*THRESHOLDS]:
                        core=qok&(q>=threshold)
                        for radius in [0.,.04,.08] if threshold==60 else [0.]:
                            if (threshold,radius) not in condition_maps:
                                if radius:
                                    rr=int(np.ceil(radius/min(np.diff(x).mean(),np.diff(y).mean())))
                                    yy,xx=np.mgrid[-rr:rr+1,-rr:rr+1]
                                    disk=(xx*np.diff(x).mean())**2+(yy*np.diff(y).mean())**2<=radius**2
                                    selected=ndimage.binary_dilation(core,structure=disk[None])&qok
                                else:selected=core
                                occ=selected.sum(0)/m[0]
                                contrib=np.nansum(np.where(selected,prod,0),0)/m[0]
                                resc=np.nansum(np.where(selected,residual,0),0)/m[0]
                                inward=np.nansum(np.where(selected,np.maximum(-prod,0),0),0)/m[0]
                                outward=np.nansum(np.where(selected,np.maximum(prod,0),0),0)/m[0]
                                condition_maps[(threshold,radius)]=(occ,contrib,resc,inward,outward)
                            occ,contrib,resc,inward,outward=condition_maps[(threshold,radius)]
                            cond.append(dict(station=station,case=case,plane=iz,region=region,threshold=threshold,
                                             radius_D=radius,occupancy=avg(occ,w),uv_contribution=avg(contrib,w),
                                             res_contribution=avg(resc,w),inward=avg(inward,w),outward=avg(outward,w),
                                             uv_total=avg(total,w),res_total=avg(res,w),
                                             q_availability=avg(qok.sum(0)/m[0],w)))
                # Profiles at the central 0.1D slab; fixed common support, no derivative filling.
                center=float(station[:-1]);wx=weights(x,y,common,(center-.05,center+.05),(y[0],y[-1]))
                for iy, yy in enumerate(y):
                    ww=wx[iy]
                    for key in ['u','uv','coh','res','valid']:
                        val=avg(fields[key][iy],ww)
                        profiles.append(dict(station=station,case=case,plane=iz,y_D=yy,variable=key,value=val,
                                             coverage=ww.sum()/(.1*np.median(np.diff(y)))))
                print('Analysed', station,case,'plane',iz, 'closure',closure,flush=True)
        # Jointly resample all three planes using identical temporal block draws.
        for region,yr in {'upper':(.35,.65),'inner':(0.,.25)}.items():
            case_samples={}
            for ci,case in enumerate(CASES):
                fs=[plane_stats[(case,iz)][0] for iz in range(3)]
                b=np.concatenate([plane_stats[(case,iz)][1].reshape(20,4,-1) for iz in range(3)],2)
                ws=np.concatenate([weights(x,y,f['common'],xr,yr).ravel() for f in fs])
                for length in [1,2,4]:
                    counts=boot_indices(np.random.default_rng(20261123+ci),length=length,reps=1000)
                    draws=bootstrap_stats(b,ws,counts)
                    case_samples[(case,length)]=draws
                    for j,name in enumerate(['u','uv']):
                        lo,hi=np.quantile(draws[:,j],[.025,.975])
                        boot_rows.append(dict(station=station,case=case,region=region,block_cycles=length,
                                              variable=name,low=lo,high=hi))
            for length in [1,2,4]:
                delta=case_samples[('SurgeLF',length)]-case_samples[('Static',length)]
                for j,name in enumerate(['u','uv']):
                    lo,hi=np.quantile(delta[:,j],[.025,.975])
                    boot_rows.append(dict(station=station,case='SurgeLF-Static',region=region,block_cycles=length,
                                          variable=name,low=lo,high=hi))
        for name,rows in [('regional',tables),('conditional',cond),('profiles',profiles),('audit',audits),('bootstrap',boot_rows)]:
            pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['extract','analyse'])
    p.add_argument('--folder',type=Path,default=Path('E:/binning64voxel75overlap_z0'))
    p.add_argument('--stations',nargs='+',default=STATIONS)
    args=p.parse_args()
    if args.action=='extract':extract(args.folder,args.stations)
    else:analyse(args.stations)

if __name__=='__main__':
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    main()
