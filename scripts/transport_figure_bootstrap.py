"""Extend the >50% pipeline with matched central-plane and regional block draws."""
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
from scipy import sparse
import h5py
from threadpoolctl import threadpool_limits
from transport_figure_inputs import BASE,OUT,STATIONS,CASES,load,stress
from scripts.reynolds_stress_robustness import interpolation_matrix,cycle_statistics,moving_block_counts
from scripts.compare_transport_mean_shear import centred_gradient,mean_fields,PARTS
from scripts.compare_stress_gradients import gradient_fields
from scripts.plot_integrated_stress_gradients import integrate

SEED=20261202
D=1.2
U=4.
DURATIONS=(1.,2.,3.)
def diff_operator(coords,axis,step):
    c=coords[axis]
    shape=tuple(map(len,coords))
    idx=np.arange(np.prod(shape)).reshape(shape)
    centre=np.arange(step,len(c)-step)
    hm=c[centre]-c[centre-step]
    hp=c[centre+step]-c[centre]
    result=sparse.csr_matrix((idx.size,idx.size))
    for delta,coef in zip((-step,0,step),(-hp/(hm*(hm+hp)),(hp-hm)/(hp*hm),hm/(hp*(hm+hp)))):
        row=np.take(idx,centre,axis=axis)
        col=np.take(idx,centre+delta,axis=axis)
        reshape=[1,1,1]
        reshape[axis]=-1
        val=np.broadcast_to(-coef.reshape(reshape),row.shape)
        result+=sparse.csr_matrix((val.ravel(),(row.ravel(),col.ravel())),shape=result.shape)
    result.eliminate_zeros()
    return result

def region_weights(coords,xb,bounds):
    edges=list(map(stress.cell_edges,coords))
    return (stress.clipped_widths(edges[0],bounds['z'])[:,None,None]*
            stress.clipped_widths(edges[1],bounds['y'])[None,:,None]*
            stress.clipped_widths(edges[2],(xb-.05,xb+.05))[None,None,:])

def plane_weights(coords,xb):
    z,y,x=coords
    zmat=interpolation_matrix(coords,[np.array([0.]),y,x])
    wy=stress.clipped_widths(stress.cell_edges(y),(0,.5))
    wx=stress.clipped_widths(stress.cell_edges(x),(xb-.05,xb+.05))
    return zmat,wy[:,None]*wx

def designs(data,station):
    sc,fields,mask,bins=stress.align_station(data,'Static' if 'Static' in data else 'SurgeLF')
    gc,gfields,base,gbins=stress.align_station(data,'SurgeLF')
    means,support,*_=mean_fields(data,gc)
    base &= np.logical_and.reduce(list(support.values()))
    gm=base.copy()
    for case in data:
        for step in (1,2):
            _,finite=gradient_fields(gfields[case],means[case],gc,base,step)
            gm &= finite
    operators={(k,step):diff_operator(gc,axis,step) for k,axis in [('y',1),('z',0)] for step in (1,2)}
    for case,(native,maps,meta) in data.items():
        si=interpolation_matrix(native,sc)
        gi=interpolation_matrix(native,gc)
        for b in sorted(set(bins)|set(gbins)):
            xb=(b+.5)*.1
            if b in bins:
                for region in ('upper_band','core'):
                    bounds=stress.REGIONS[region]
                    w=region_weights(sc,xb,bounds)*mask
                    covered=w.sum()
                    if covered:
                        w=sparse.csr_matrix(w.reshape(1,-1)/covered)@si
                        yield case,xb,region,0,covered/(.1*np.diff(bounds['y'])[0]*.4),[w],None
            if b in gbins:
                project,w=plane_weights(gc,xb)
                good=(project@gm.ravel().astype(float))>=1-1e-14
                weights=(project.T@(good*w.ravel()))/.05
                keep=np.flatnonzero(weights)
                if len(keep):
                    for step in (1,2):
                        ops=[gi[keep],operators['y',step][keep]@gi,operators['z',step][keep]@gi]
                        yield case,xb,'centre',step,weights.sum(),ops,weights[keep]

def calc(ops,w,mean,total,coherent):
    results={}
    for part,stress_pair in zip(PARTS,(total,coherent,total-coherent)):
        if w is None:
            for j,name in enumerate(('Ruv','Ruw')):
                results[part+'_'+name]=(ops[0]@stress_pair[j].T)[0]/U**2
        else:
            local=(ops[0]@mean.T)/U
            m=[]
            g=[]
            for j,name in enumerate(('y','z')):
                derivative=ops[j+1]@stress_pair[j].T/U**2
                m.append(w@derivative*U**2/D)
                g.append(w@np.divide(derivative,local,out=np.full_like(derivative,np.nan),where=local>0))
                results[part+'_C'+name]=m[-1]
                results[part+'_G'+name]=g[-1]
            results[part+'_Cperp']=sum(m)
            results[part+'_Gperp']=sum(g)
    return results

def partition(stats,mult,offset):
    counts,sums,products=stats
    nc,nb,nv=counts.shape
    c=(mult@counts.reshape(nc,-1)).reshape(-1,nb,nv)
    n=c.sum(1)
    n[n==0]=np.nan
    s=[(mult@a.reshape(nc,-1)).reshape(-1,nb,nv) for a in sums]
    mean=[a.sum(1)/n for a in s]
    total=[]; coherent=[]
    for j in range(2):
        product=mean[0]*mean[j+1]
        total.append(mult@products[j]/n-product)
        between=np.divide(s[0]*s[j+1],c,out=np.zeros_like(c),where=c>0)
        coherent.append(between.sum(1)/n-product)
    if nb==1:
        coherent=np.full_like(coherent,np.nan)
    return mean[0]+offset,np.array(total),np.array(coherent)

def run(station):
    data=load(station)
    items=list(designs(data,station))
    points=[]
    for ci,case in enumerate(CASES):
        group=[item for item in items if item[0]==case]
        selected_x=min([a[1] for a in group],key=lambda x:(round(abs(x-station),8),x))
        coords,maps,meta=data[case]
        source=Path(meta['source'])
        with h5py.File(source.with_name('mean.nc')) as f:
            mean=f['u_mean'][:].ravel()
        total,coh=[np.stack([maps[p+'_'+q].reshape(1,-1) for q in ('uv','uw')]) for p in ('total','coherent')]
        selected_items=[]
        for _,xb,region,step,coverage,ops,w in group:
            identity=dict(station_D=station,case=case,x_D=xb,region=region,step=step,coverage=coverage)
            vals=calc(ops,w,mean[None,:],total,coh)
            for key,val in vals.items():
                if case!='Static' or key.startswith('total'):
                    points.append(dict(**identity,quantity=key,estimate=float(val[0])))
            if np.isclose(xb,selected_x):
                selected_items.append((identity,ops,w,vals))
        path=OUT/f'draws_{case}_{station:g}.npz'
        if path.exists():continue
        start=time.perf_counter()
        selected=np.unique(np.concatenate([op.indices for _,ops,_,_ in selected_items for op in ops]))
        # Reuse the identical earlier cycle statistics when their native selection covers every required donor.
        old=BASE/'reynolds_shear_stresses/robustness/cycles'/f'{case}_{station:g}D.h5'
        stats=None
        if old.exists():
            with h5py.File(old) as f:
                oldids=f['selected'][:]
                prov=json.loads(f.attrs['provenance_json'])
                actual=stress.fingerprint(source)
                if all(actual[k]==prov['source'][k] for k in ('bytes','mtime_ns')) and all(prov['metadata'][k]==meta[k] for k in meta if k!='source') and np.isin(selected,oldids).all():
                    index=np.searchsorted(oldids,selected)
                    stats=tuple(f[k][:][...,index] for k in ('counts','sums','products'))
        if stats is None:
            stats=cycle_statistics(source,meta,selected,OUT/'cycles'/f'{case}_{station:g}D.h5')
        nc=len(stats[0])
        with h5py.File(source) as f:
            first=f['u'][0].ravel()[selected]
            valid=np.ones(len(selected),bool)
            for k in 'uvw':
                a=f[k][0].ravel()[selected]
                valid &= np.isfinite(a)
                for attr in ('missing_value','_FillValue'):
                    for v in np.asarray(f[k].attrs.get(attr,[])).ravel():valid &= a!=v
        offset=np.where(valid,first,0)
        reduced=[(ident,[o[:,selected] for o in ops],w,v) for ident,ops,w,v in selected_items]
        unit=meta['frequency_hz'] or 10.
        records={}
        labels=[]
        for duration in (0.,*DURATIONS):
            seed=[SEED,round(station*1000),ci,int(duration)]
            mult=(moving_block_counts(nc,round(unit*duration),1000 if duration==1 else 250,np.random.SeedSequence(seed)) if duration else np.ones((1,nc)))
            chunks=[]
            for k in range(0,len(mult),8):
                mu,tot,co=partition(stats,mult[k:k+8],offset)
                if not duration:
                    np.testing.assert_allclose(mu[0],mean[selected],atol=2e-6)
                    np.testing.assert_allclose(tot,total[:,:,selected],atol=2e-10)
                    np.testing.assert_allclose(co,coh[:,:,selected],atol=2e-10)
                cols=[]; labels=[]
                for ident,ops,w,point in reduced:
                    vals=calc(ops,w,mu,tot,co)
                    for key,v in vals.items():
                        if case=='Static' and not key.startswith('total'):continue
                        if not duration:np.testing.assert_allclose(v,point[key],atol=1e-7)
                        labels.append(dict(**ident,quantity=key))
                        cols.append(v)
                chunks.append(np.stack(cols,axis=1))
            records[f's{int(duration)}']=np.concatenate(chunks)
        tmp=path.with_suffix('.partial.npz')
        np.savez_compressed(tmp,labels=json.dumps(labels),elapsed=time.perf_counter()-start,native_cells=len(selected),**records)
        tmp.replace(path)
        print(case,station,'seconds',round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(points).to_csv(OUT/f'points_{station:g}.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stations',type=float,nargs='+',default=STATIONS)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        for station in args.stations:run(station)
