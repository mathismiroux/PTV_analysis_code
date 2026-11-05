"""Track local Q maxima from existing plane caches; keep basins separate from identity."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
from functools import partial
import h5py,numpy as np,pandas as pd
from scipy import ndimage
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.pilot_vortex_tracking import track,summarize,sensitivity
from scripts.review_vortex_pilot import overtaking
from scripts.plot_reynolds_shear_stresses import cell_edges,fingerprint

def detect_peaks(q,omega,u,v,valid,x,y,threshold,min_cells,prominence=2.,separation=.023):
    """Topographically prominent Q peaks; watershed used only for basin measurements."""
    surface=np.where(valid,q,0.)
    tops=h_maxima(surface,prominence)&valid&(q>=threshold)
    plateaus,n=ndimage.label(tops,structure=np.ones((3,3)))
    candidates=[]
    for label in range(1,n+1):
        iy,ix=np.where(plateaus==label);values=q[iy,ix];best=np.flatnonzero(values==values.max())
        j=best[np.argmin((iy[best]-iy.mean())**2+(ix[best]-ix.mean())**2)]
        candidates.append((int(iy[j]),int(ix[j])))
    candidates.sort(key=lambda a:(-q[a],a[0],a[1]))
    chosen=[]
    for iy,ix in candidates:
        if omega[iy,ix]==0:continue
        if any(np.hypot(x[ix]-x[jx],y[iy]-y[jy])<separation for jy,jx in chosen):continue
        chosen.append((iy,ix))
    labels=np.zeros(q.shape,int);found=[]
    area=np.diff(cell_edges(y))[:,None]*np.diff(cell_edges(x))[None,:]
    edge=ndimage.binary_dilation(~valid,structure=np.ones((3,3)));edge[[0,-1],:]=True;edge[:,[0,-1]]=True
    for sign in (-1,1):
        markers=np.zeros(q.shape,int)
        for i,(iy,ix) in enumerate(chosen,1):
            if np.sign(omega[iy,ix])==sign:markers[iy,ix]=i
        if not markers.any():continue
        mask=valid&(q>=threshold)&(omega*sign>0)
        basins=watershed(-surface,markers,mask=mask,connectivity=np.ones((3,3)))
        for i,(iy,ix) in enumerate(chosen,1):
            if markers[iy,ix]!=i:continue
            pix=basins==i
            # Basin size does not veto a genuine maximum: small basins get undefined circulation.
            enough=int(pix.sum())>=min_cells
            label=len(found)+1;labels[pix]=label
            found.append(dict(label=label,sign=sign,x=float(x[ix]),y=float(y[iy]),
                cells=int(pix.sum()),area=float(area[pix].sum()),peak_Q=float(q[iy,ix]),
                gamma=float(np.sum(omega[pix]*area[pix])) if enough else np.nan,
                u=float(u[iy,ix]),v=float(v[iy,ix]),boundary=bool(edge[iy,ix]),
                basin_boundary=bool(edge[pix].any()),basin_measurable=enough,peak_iy=iy,peak_ix=ix))
    return found,labels

def render_comparison(fields,x,y,t,old,new,summary,out,case,station,animate,stable):
    baseline=new[new.threshold==10];previous=old[old.threshold==10]
    histories={identity:g.sort_values('frame') for identity,g in baseline.groupby('track')}
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained');extent=[x[0],x[-1],y[0],y[-1]]
    ims=[];dots=[];texts=[]
    for ax,label in zip(axes,['Previous: connected-region centroids','New: local Q peaks']):
        im=ax.imshow(fields['qcri'][0],origin='lower',extent=extent,vmin=0,vmax=50,cmap='magma',aspect='equal');ims.append(im)
        dots.append(ax.scatter([],[],s=18,facecolors='none',edgecolors='cyan'))
        ax.set(xlabel='x/D',ylabel='y/D',title=label)
    fig.colorbar(ims[0],ax=axes,label='Exported Q*');title=fig.suptitle('')
    trails=LineCollection([],linewidths=1.2,zorder=3)
    axes[1].add_collection(trails)
    highlight=axes[1].scatter([],[],s=32,facecolors='none',edgecolors='lime',zorder=4)
    axes[1].legend(handles=[
        Line2D([],[],color='cyan',label='Other active tracks'),
        Line2D([],[],color='lime',label='Threshold-persistent tracks')],
        loc='upper right',fontsize=7)
    def update(k):
        nonlocal texts
        valid=np.isfinite(fields['u'][k])&np.isfinite(fields['v'][k])&np.isfinite(fields['w'][k])&np.any(np.stack([fields[a][k] for a in 'uvw'])!=0,axis=0)
        for im in ims:im.set_data(np.where(valid,fields['qcri'][k],np.nan))
        for dots_,df in zip(dots,[previous,baseline]):dots_.set_offsets(df[df.frame==k][['x','y']].to_numpy())
        for item in texts:item.remove()
        h=baseline[baseline.frame==k]
        persistent=h.track.isin(stable)
        highlight.set_offsets(h.loc[persistent,['x','y']].to_numpy())
        texts=[axes[1].text(a.x,a.y,str(int(a.track)),color='lime' if a.track in stable else 'cyan',fontsize=6)
               for _,a in h.iterrows()]
        segments=[];colors=[]
        for identity in h.track:
            hist=histories[identity]
            hist=hist[hist.frame.between(k-25,k)]
            segments.append(hist[['x','y']].to_numpy())
            colors.append('lime' if identity in stable else 'cyan')
        trails.set_segments(segments);trails.set_colors(colors)
        title.set_text(f'{case} · {station} · t={t[k]*.3:.3f}s · Q*≥10\n'
                       f'All active peak tracks: {len(h)} ({persistent.sum()} persistent); IDs + 125 ms trails\n'
                       'New tracks start as circles; candidate identities, not confirmed vortices.')
        return []
    update(len(t)//2);fig.savefig(out/f'{case}_comparison.png',dpi=160)
    if animate:
        animation=FuncAnimation(fig,update,frames=np.arange(0,len(t),max(1,len(t)//100)),interval=50)
        animation.save(out/f'{case}_comparison.gif',writer=PillowWriter(fps=20))
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stations',nargs='+',default=['1D','1.625D','2.25D','3.5D'])
    p.add_argument('--cache-root',type=Path,default=Path('outputs/figures'))
    p.add_argument('--output-folder',type=Path,default=Path('outputs/figures/q_peak_tracking'))
    p.add_argument('--prominence',type=float,default=2.)
    p.add_argument('--separation',type=float,default=.023)
    p.add_argument('--no-animation',action='store_true')
    p.add_argument('--render-only',action='store_true',help='Regenerate figures from saved detections and persistent tracks.')
    args=p.parse_args()
    if args.prominence<=0 or args.separation<=0:p.error('Prominence and separation must be positive')
    for station in args.stations:
        source=args.cache_root/('vortex_tracking_pilot' if station=='3.5D' else 'vortex_tracking_'+station)
        out=args.output_folder/station;out.mkdir(parents=True,exist_ok=True);report=[];sources=[]
        for case in ('Static','SurgeLF'):
            cache=source/f'{case}_plane.h5';sources.append(fingerprint(cache))
            with h5py.File(cache) as f:
                fields={k:f[k][:] for k in ['u','v','w','qcri','vorz']};x=f['x'][:];y=f['y'][:];t=f['t'][:]
                source_provenance=json.loads(f.attrs['provenance'])
                if not args.render_only and fingerprint(Path(source_provenance['source']['path']))!=source_provenance['source']:raise ValueError('Stale plane cache')
            if args.render_only:
                d=pd.read_csv(out/f'{case}_detections.csv')
                s=pd.read_csv(out/f'{case}_tracks.csv')
                stable=set(pd.read_csv(out/f'{case}_persistent_tracks.csv').track)
                old=pd.read_csv(source/f'{case}_detections.csv')
                render_comparison(fields,x,y,t,old,d,s,out,case,station,not args.no_animation,stable)
                print(f'Rendered {station} {case}',flush=True)
                continue
            frames=[]
            for threshold in [5.,10.,20.]:
                rows,_=track(fields,x,y,t,threshold,6,detector=partial(detect_peaks,prominence=args.prominence,separation=args.separation),region_tracking=False)
                frames.append(rows);print(f'{station} {case} Q*={threshold:g}: {rows.track.nunique()} peak segments',flush=True)
            d=pd.concat(frames,ignore_index=True);s=summarize(d,16)
            m=sensitivity(d,s,10,[5,10,20]);fractions=m.groupby('base_track').same_track_fraction.min();stable=set(fractions[fractions>=.7].index)
            for name,df in [('detections',d),('tracks',s),('threshold_sensitivity',m),('persistent_tracks',s[(s.threshold==10)&s.track.isin(stable)]),('overtaking',overtaking(d,s,stable))]:df.to_csv(out/f'{case}_{name}.csv',index=False)
            old=pd.read_csv(source/f'{case}_detections.csv');oldsummary=pd.read_csv(source/f'{case}_tracks.csv')
            render_comparison(fields,x,y,t,old,d,s,out,case,station,not args.no_animation,stable)
            report.append(dict(case=case,old_detections=int((old.threshold==10).sum()),peak_detections=int((d.threshold==10).sum()),
                old_review_tracks=int(((oldsummary.threshold==10)&oldsummary.review_candidate).sum()),peak_review_tracks=int(((s.threshold==10)&s.review_candidate).sum()),
                threshold_persistent_peak_tracks=len(stable)))
        if args.render_only:continue
        (out/'manifest.json').write_text(json.dumps(dict(station=station,sources=sources,summary=report,prominence=args.prominence,separation_D=args.separation,
            changes=['Local grid maxima, not region centroids; no smoothing',
            'H-maxima prominence and fixed spatial separation suppress weak/duplicate maxima',
            'Association keeps prediction/sign/distance/ambiguity rules; removes basin-area gate',
            'Boundary flag refers to peak neighbourhood; basin boundary separately recorded',
            'Watershed basin circulation only if >=6 cells; basin size does not veto peak detection',
            'No component-coalescence or physical merging inference']),indent=2))
        print(f'Completed {station}',flush=True)

if __name__=='__main__':main()
