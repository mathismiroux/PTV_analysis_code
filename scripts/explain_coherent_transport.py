"""Local coherent velocity components and phase maps from saved cycle results."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.compare_phase_transport import load_result,phase_transport
from scripts.reynolds_stress_robustness import interpolation_matrix,load_station
from scripts.compare_transport_mean_shear import mean_fields
from scripts.plot_reynolds_shear_stresses import cell_edges,clipped_widths,fingerprint

SELECTIONS=('full','first_half','second_half')

def coherent_fields(counts,sums,start,stop):
    c=counts[start:stop].sum(axis=0);s=sums[:,start:stop].sum(axis=1)
    valid=np.all(c>0,axis=0)
    mean=np.divide(s.sum(axis=1),c.sum(axis=0)[None,:],out=np.zeros_like(s[:,0]),where=c.sum(axis=0)[None,:]>0)
    fluct=(np.divide(s,c[None],out=np.zeros_like(s),where=c[None]>0)-mean[:,None])/4
    fluct[:,:,~valid]=np.nan
    occupancy=np.divide(c,c.sum(axis=0),out=np.zeros_like(c),where=c.sum(axis=0)>0)
    return fluct,occupancy,valid

def regional(args,station):
    rows,summary,sources=[],[],[]
    for case in ('SurgeLF','PitchLF'):
        counts,sums,weights,designs,expected,meta,src,_=load_result(args.input_folder,case,station,
            ['five_case','SurgeLF_PitchLF'],['core','core_narrow'])
        sources.extend(src);n=len(counts)
        for selection,(start,stop) in zip(SELECTIONS,[(0,n),(0,n//2),(n//2,n)]):
            f,occupancy,valid=coherent_fields(counts,sums,start,stop)
            if not valid.all():raise ValueError('Incomplete phase support in a half-record')
            mult=np.zeros((1,n));mult[0,start:stop]=1
            reference=phase_transport(counts,sums,weights,mult)
            for g,design in enumerate(designs):
                identity={k:v for k,v in design.items() if k!='cases'}
                identity.update(case=case,selection=selection)
                w=weights[g];u,v=f[:2];product=u*v
                u2=float(w @ (occupancy*u*u).sum(axis=0));v2=float(w @ (occupancy*v*v).sum(axis=0))
                net=float(w @ (occupancy*product).sum(axis=0))
                np.testing.assert_allclose(net,reference['contribution'][0,g,:,0].sum(),atol=2e-12)
                if selection=='full':np.testing.assert_allclose(net,expected[g,1,0],atol=2e-12)
                q=reference['quadrants'][0,g,:,0]
                summary.append(dict(identity,u_rms=np.sqrt(u2),v_rms=np.sqrt(v2),
                    signed_alignment=net/np.sqrt(u2*v2) if u2*v2>0 else np.nan,net=net,
                    positive=q[0]+q[2],negative=q[1]+q[3],Q1=q[0],Q2=q[1],Q3=q[2],Q4=q[3]))
                for b in range(len(u)):
                    rows.append(dict(identity,phase_degrees=(b+.5)*360/len(u),u_mean=u[b]@w,v_mean=v[b]@w,
                        u_rms=np.sqrt(u[b]**2@w),v_rms=np.sqrt(v[b]**2@w),local_product_mean=product[b]@w,
                        product_of_means=(u[b]@w)*(v[b]@w)))
    return rows,summary,sources

def map_station(args,station):
    context=args.context_folder/f'context_{station:g}D.h5'
    with h5py.File(context) as f:
        coords=[f[a+'_D'][:] for a in 'zyx'];mask=f['SurgeLF_PitchLF/stress_support'][:].astype(bool)
        centre=float(f.attrs['x_D'])
    loaded=load_station(args.input_folder.parent,station)
    means,mean_masks,sources,checks=mean_fields(loaded,coords);sources.append(fingerprint(context))
    shape=tuple(map(len,coords));wx=clipped_widths(cell_edges(coords[2]),(centre-.05,centre+.05))
    # Display only the original core: the same bounds as the regional comparison.
    iz=np.flatnonzero((coords[0]>=-.2)&(coords[0]<=.2));iy=np.flatnonzero((coords[1]>=0)&(coords[1]<=.25))
    masks=[mask,mean_masks['SurgeLF'],mean_masks['PitchLF']];mapped={}
    for case in ('SurgeLF','PitchLF'):
        path=args.input_folder/'cycles'/f'{case}_{station:g}D.h5'
        with h5py.File(path) as f:
            counts=f['counts'][:];sums=f['sums'][:];selected=f['selected'][:]
            meta=json.loads(f.attrs['provenance_json'])['metadata']
        if meta!=loaded[case][2]:raise ValueError('Cycle/native estimator mismatch')
        sources.append(fingerprint(path))
        matrix=interpolation_matrix(loaded[case][0],coords)[:,selected]
        complete=np.isclose(np.asarray(matrix.sum(axis=1)).ravel(),1,atol=1e-12,rtol=0)
        masks.append(complete.reshape(shape));mapped[case]={};n=len(counts)
        for selection,(start,stop) in zip(SELECTIONS,[(0,n),(0,n//2),(n//2,n)]):
            f,_,valid=coherent_fields(counts,sums,start,stop)
            bad=np.asarray(matrix @ (~valid).astype(float)).ravel()>0
            masks.append((~bad).reshape(shape))
            # Form the local nonlinear product before interpolation and slab averaging.
            native={'u':f[0],'v':f[1],'w':f[2],'uv':f[0]*f[1]}
            mapped[case][selection]={k:(matrix @ np.nan_to_num(v).T).T.reshape((32,)+shape) for k,v in native.items()}
    fixed=np.logical_and.reduce(masks)
    measure=fixed*wx[None,None,:];denom=measure.sum(axis=2)
    shown=denom>=.05 # same map display requirement: at least half the 0.1D slab
    def collapse(values):
        total=np.sum(np.where(fixed,values,0)*wx,axis=-1)
        return np.divide(total,denom,out=np.full_like(total,np.nan),where=shown)[...,iz[:,None],iy]
    path=args.output_folder/f'phase_maps_{station:g}D.h5'
    with h5py.File(path,'w') as out:
        out['z_D']=coords[0][iz];out['y_D']=coords[1][iy];out['slab_coverage']=denom[np.ix_(iz,iy)]/.1
        out.attrs['x_D']=centre;out.attrs['mask']='saved LF-pair stress support, intersected with cached-voxel and full/half phase support'
        for case in mapped:
            group=out.create_group(case);group['mean_deficit']=collapse(1-means[case])
            for selection,fields in mapped[case].items():
                for k,v in fields.items():group[f'{selection}/{k}']=collapse(v)
    plot_maps(path,args.output_folder)
    return sources,checks

def plot_maps(path,out):
    phases=[0,8,16,24]
    with h5py.File(path) as f:
        z,y=f['z_D'][:],f['y_D'][:];zz,yy=np.meshgrid(z,y,indexing='ij')
        cases=('SurgeLF','PitchLF');lims={}
        for key in ('u','uv'):
            lims[key]=max(np.nanmax(np.abs(f[f'{c}/{s}/{key}'][:])) for c in cases for s in SELECTIONS)
        for case in cases:
            deficit=f[f'{case}/mean_deficit'][:]
            for selection in SELECTIONS:
                fig,axes=plt.subplots(3,4,figsize=(13,8),layout='constrained')
                for col,b in enumerate(phases):
                    ax=axes[0,col]
                    im=ax.pcolormesh(z,y,deficit.T,vmin=0,vmax=1,cmap='viridis',shading='nearest')
                    v=f[f'{case}/{selection}/v'][b];w=f[f'{case}/{selection}/w'][b]
                    q=ax.quiver(zz[::2,::2],yy[::2,::2],w[::2,::2],v[::2,::2],color='white',scale=1.5)
                    if col==0:ax.quiverkey(q,.15,.08,.05,'0.05 U∞',labelpos='E',coordinates='axes',labelcolor='white')
                    ax.set_title(f'Recording phase {(b+.5)*360/32:g}°')
                    for row,key in [(1,'u'),(2,'uv')]:
                        value=f[f'{case}/{selection}/{key}'][b]
                        m=axes[row,col].pcolormesh(z,y,value.T,cmap='RdBu_r',vmin=-lims[key],vmax=lims[key],shading='nearest')
                        if np.nanmax(deficit)>np.nanmin(deficit):
                            axes[row,col].contour(z,y,deficit.T,levels=[.3,.5,.7],colors='k',linewidths=.5)
                        if col==3:fig.colorbar(m,ax=axes[row,:],label='ũ / U∞' if key=='u' else 'local ũṽ / U∞²')
                fig.colorbar(im,ax=axes[0,:],label='Full-record mean deficit / U∞')
                for ax in axes.flat:ax.set_xlabel('z/D');ax.set_ylabel('y/D');ax.set_aspect('equal')
                fig.suptitle(f'{case} · {selection} · x/D={f.attrs["x_D"]:g}\nCore only; arrows = (w̃,ṽ). Fixed support and colour scales; phases are not aligned to platform motion.')
                for ext in ('png','pdf'):fig.savefig(out/f'maps_{path.stem}_{case}_{selection}.{ext}',dpi=160)
                plt.close(fig)

def plot_components(rows,out):
    for (station,region),sub in rows[rows['mask']=='SurgeLF_PitchLF'].groupby(['station_D','region']):
        fig,axes=plt.subplots(3,2,figsize=(11,8),layout='constrained')
        for col,case in enumerate(('SurgeLF','PitchLF')):
            for selection,color in [('full','black'),('first_half','#2459aa'),('second_half','#bb5500')]:
                g=sub[(sub.case==case)&(sub.selection==selection)]
                for row,key in enumerate(('u_mean','v_mean','local_product_mean')):
                    ax=axes[row,col];ax.plot(g.phase_degrees,g[key],color=color,label=selection)
                    ax.axhline(0,color='gray',lw=.6);ax.set_xlabel('Recording phase (degrees)')
                    ax.set_title(f'{case}: '+['spatial mean ũ/U∞','spatial mean ṽ/U∞','spatial mean of local ũṽ/U∞²'][row])
        axes[0,0].legend();fig.suptitle(f'{station:g}D · {region} · saved LF-pair mask\nProducts formed locally; curves are not products of spatial means. Phase is recording-relative.')
        for ext in ('png','pdf'):fig.savefig(out/f'components_{station:g}D_{region}.{ext}',dpi=160)
        plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-folder',type=Path,default=Path('outputs/figures/reynolds_shear_stresses/robustness'))
    p.add_argument('--context-folder',type=Path,default=Path('outputs/figures/transport_robustness_audit/shear'))
    p.add_argument('--output-folder',type=Path,default=Path('outputs/figures/coherent_transport_mechanism'))
    p.add_argument('--stations',type=float,nargs='+',default=[2.25,3.5])
    p.add_argument('--map-stations',type=float,nargs='*',default=[3.5])
    p.add_argument('--plot-only',action='store_true')
    args=p.parse_args();args.output_folder.mkdir(parents=True,exist_ok=True)
    if args.plot_only:
        plot_components(pd.read_csv(args.output_folder/'phase_components.csv'),args.output_folder)
        for path in args.output_folder.glob('phase_maps_*D.h5'):plot_maps(path,args.output_folder)
        return
    rows,summary,sources,checks=[],[],[],[]
    with threadpool_limits(limits=1):
        for station in args.stations:
            r,s,src=regional(args,station);rows+=r;summary+=s;sources+=src
            print(f'{station:g}D: regional component/quadrant closure verified',flush=True)
        for station in args.map_stations:
            src,c=map_station(args,station);sources+=src;checks+=c
            print(f'{station:g}D: fixed-support full/half maps complete',flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(args.output_folder/'phase_components.csv',index=False)
    pd.DataFrame(summary).to_csv(args.output_folder/'component_summary.csv',index=False)
    plot_components(frame,args.output_folder)
    (args.output_folder/'manifest.json').write_text(json.dumps(dict(sources=sources,mean_checks=checks,
        stations=args.stations,map_stations=args.map_stations,
        map_phase_bins=[0,8,16,24],limitations=['No platform-calibrated phase or cross-case physical lag',
        'Maps show only the observed core; cannot establish whole-wake displacement',
        'Vectors on yz maps are w,v; u is a separate scalar',
        'Signed alignment uses local phase/space averages, not correlation of regional velocity means',
        'No new confidence intervals; half fits are descriptive',
        'Full-record mean deficit is a fixed background for all half-record maps']),indent=2))
    print(f'Completed: {args.output_folder}',flush=True)

if __name__=='__main__':main()
