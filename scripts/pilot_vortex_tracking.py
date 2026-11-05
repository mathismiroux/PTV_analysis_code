"""Conservative 2D vortex-candidate tracking using original exported Q and omega_z."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy import ndimage
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.plot_reynolds_shear_stresses import fingerprint,cell_edges

def detect(q,omega,u,v,valid,x,y,threshold,min_cells):
    """Sign-separated Q components. Hole/domain contact is retained as a flag."""
    edge=ndimage.binary_dilation(~valid,structure=np.ones((3,3)))
    edge[[0,-1],:]=True;edge[:,[0,-1]]=True
    labels=np.zeros(q.shape,int);found=[]
    area=np.diff(cell_edges(y))[:,None]*np.diff(cell_edges(x))[None,:]
    for sign in (-1,1):
        lab,n=ndimage.label(valid&(q>=threshold)&(omega*sign>0),structure=np.ones((3,3)))
        for label in range(1,n+1):
            pix=lab==label
            if pix.sum()<min_cells:continue
            iy,ix=np.where(pix);weight=q[pix]*area[pix];weight/=weight.sum()
            identity=len(found)+1;labels[pix]=identity
            found.append(dict(label=identity,sign=sign,x=float(x[ix]@weight),y=float(y[iy]@weight),
                cells=int(pix.sum()),area=float(area[pix].sum()),peak_Q=float(q[pix].max()),
                gamma=float(np.sum(omega[pix]*area[pix])),
                u=float(u[pix]@weight),v=float(v[pix]@weight),boundary=bool(edge[pix].any())))
    return found,labels

def associate(previous,current,dt,gate,margin,area_gate=True):
    """Mutual nearest predicted centres, sign/area gating, no gap bridging."""
    if not previous or not current:return []
    pred=np.array([[a['x']+a['u']*dt,a['y']+a['v']*dt] for a in previous])
    pos=np.array([[a['x'],a['y']] for a in current]);cost=cdist(pred,pos)
    for i,a in enumerate(previous):
        for j,b in enumerate(current):
            if a['sign']!=b['sign'] or (area_gate and not .25<=b['area']/a['area']<=4):cost[i,j]=np.inf
    pairs=[]
    for i in range(len(previous)):
        j=int(np.argmin(cost[i]));d=cost[i,j]
        if not np.isfinite(d) or d>gate or np.argmin(cost[:,j])!=i:continue
        alt_row=np.delete(cost[i],j);alt_col=np.delete(cost[:,j],i)
        if (len(alt_row) and np.min(alt_row)-d<margin) or (len(alt_col) and np.min(alt_col)-d<margin):continue
        pairs.append((i,j))
    return pairs

def coalescences(previous,current,oldlabels,newlabels,dt,dx,dy):
    """Topology-screen only: two advected parent masks overlap one child."""
    parents={}
    for a in previous:
        iy,ix=np.where(oldlabels==a['label'])
        ix=np.rint(ix+a['u']*dt/dx).astype(int);iy=np.rint(iy+a['v']*dt/dy).astype(int)
        inside=(ix>=0)&(ix<newlabels.shape[1])&(iy>=0)&(iy<newlabels.shape[0])
        ids,n=np.unique(newlabels[iy[inside],ix[inside]],return_counts=True)
        for label,count in zip(ids,n):
            if label and count>=.25*a['cells']:parents.setdefault(int(label),[]).append(a)
    events=[]
    for child in current:
        p=[a for a in parents.get(child['label'],[]) if a['sign']==child['sign']]
        if len(p)==2:
            separation=float(np.hypot(p[0]['x']-p[1]['x'],p[0]['y']-p[1]['y']))
            events.append(dict(x=child['x'],y=child['y'],sign=child['sign'],parent1=p[0]['track'],parent2=p[1]['track'],
                child_label=child['label'],separation=separation,
                boundary=bool(child['boundary'] or any(a['boundary'] for a in p)),
                area_ratio=child['area']/sum(a['area'] for a in p),
                gamma_ratio=child['gamma']/sum(a['gamma'] for a in p) if sum(a['gamma'] for a in p) else np.nan,
                classification='Q-component coalescence candidate; not verified vortex merging'))
    return events

def track(fields,x,y,t,threshold,min_cells,detector=detect,region_tracking=True):
    rows,events=[],[];previous=[];oldlabels=None;next_id=1
    dx=np.median(np.diff(x));dy=np.median(np.diff(y))
    for k in range(len(t)):
        u,v,w=fields['u'][k],fields['v'][k],fields['w'][k]
        valid=np.isfinite(u)&np.isfinite(v)&np.isfinite(w)&((u!=0)|(v!=0)|(w!=0))&np.isfinite(fields['qcri'][k])&np.isfinite(fields['vorz'][k])
        current,labels=detector(fields['qcri'][k],fields['vorz'][k],u,v,valid,x,y,threshold,min_cells)
        dt=t[k]-t[k-1] if k else 0
        # Velocities are U/Uinf, while time is t Uinf/D and positions x/D.
        pairs=associate(previous,current,dt,2*dt+.5*max(dx,dy),.25*max(dx,dy),area_gate=region_tracking) if k else []
        for i,j in pairs:current[j]['track']=previous[i]['track']
        for a in current:
            if 'track' not in a:a['track']=next_id;next_id+=1
            a.update(frame=k,time_star=float(t[k]),threshold=threshold)
            rows.append(a.copy())
        if k and region_tracking:
            for e in coalescences(previous,current,oldlabels,labels,dt,dx,dy):events.append(dict(e,frame=k,time_star=t[k],threshold=threshold))
        previous,oldlabels=current,labels
    return pd.DataFrame(rows),events

def summarize(rows,minimum):
    output=[]
    for identity,g in rows.groupby(['threshold','track']):
        g=g.sort_values('time_star');duration=g.time_star.iloc[-1]-g.time_star.iloc[0]
        speed=np.polyfit(g.time_star,g.x,1)[0] if len(g)>1 else np.nan
        displacement=g.x.iloc[-1]-g.x.iloc[0]
        output.append(dict(threshold=identity[0],track=identity[1],n_frames=len(g),duration_star=duration,
            first_frame=int(g.frame.iloc[0]),last_frame=int(g.frame.iloc[-1]),sign=int(g.sign.iloc[0]),
            displacement_D=displacement,convection_Uinf=speed,gamma_median=g.gamma.median() if g.gamma.notna().any() else np.nan,
            gamma_min=g.gamma.min(),gamma_max=g.gamma.max(),boundary_fraction=g.boundary.mean(),
            review_candidate=bool(len(g)>=minimum and abs(displacement)>=.04 and not g.boundary.any())))
    return pd.DataFrame(output)

def sensitivity(rows,summary,base,thresholds):
    output=[]
    for _,a in summary[(summary.threshold==base)&summary.review_candidate].iterrows():
        g=rows[(rows.threshold==base)&(rows.track==a.track)]
        for threshold in thresholds:
            if threshold==base:continue
            other=rows[rows.threshold==threshold];matches=[]
            for _,r in g.iterrows():
                h=other[(other.frame==r.frame)&(other.sign==r.sign)]
                if len(h):
                    dist=np.hypot(h.x-r.x,h.y-r.y);j=dist.idxmin()
                    if dist.loc[j]<=.025:matches.append(int(h.loc[j,'track']))
            if matches:
                ids,counts=np.unique(matches,return_counts=True);best=int(ids[counts.argmax()]);fraction=counts.max()/len(g)
            else:best=-1;fraction=0
            match=summary[(summary.threshold==threshold)&(summary.track==best)]
            output.append(dict(base_track=int(a.track),threshold=threshold,matched_track=best,same_track_fraction=fraction,
                matched_convection_Uinf=match.convection_Uinf.iloc[0] if len(match) else np.nan,
                matched_gamma_median=match.gamma_median.iloc[0] if len(match) else np.nan))
    return pd.DataFrame(output,columns=['base_track','threshold','matched_track','same_track_fraction','matched_convection_Uinf','matched_gamma_median'])

def render(fields,x,y,t,rows,summary,case,args):
    out=args.output_folder;base=args.thresholds[len(args.thresholds)//2]
    selected=summary[(summary.threshold==base)&summary.review_candidate].sort_values('n_frames',ascending=False).head(6)
    ids=selected.track.astype(int).tolist();g=rows[(rows.threshold==base)&rows.track.isin(ids)]
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for identity,h in g.groupby('track'):
        axes[0].plot(h.x,h.y,label=f'{identity}');axes[1].plot(h.time_star,h.x,label=f'{identity}');axes[2].plot(h.time_star,h.gamma,label=f'{identity}')
    axes[0].set(xlabel='x/D',ylabel='y/D',title='Review-candidate trajectories')
    if ids:axes[0].legend(fontsize=8)
    else:
        for ax in axes:ax.text(.5,.5,'No tracks pass this selection',ha='center',transform=ax.transAxes)
    axes[1].set(xlabel='t U∞/D',ylabel='x/D',title='Position histories');axes[2].set(xlabel='t U∞/D',ylabel='Γcore / (U∞ D)',title='Q-component circulation')
    label=getattr(args,'review_label','interior long')
    fig.suptitle(f'{case}: up to six {label} tracks; Q* ≥ {base:g}; not independently validated vortex identities')
    for ext in ('png','pdf'):fig.savefig(out/f'{case}_trajectories.{ext}',dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained');extent=[x[0],x[-1],y[0],y[-1]]
    im=ax.imshow(fields['qcri'][0],origin='lower',extent=extent,vmin=0,vmax=50,cmap='magma',aspect='equal')
    fig.colorbar(im,ax=ax,label='Exported Q D²/U∞²')
    yy,xx=np.meshgrid(y,x,indexing='ij');step=6
    q=ax.quiver(xx[::step,::step],yy[::step,::step],fields['u'][0,::step,::step],fields['v'][0,::step,::step],color='white',scale=15)
    dots=ax.scatter([],[],s=50,facecolors='none',edgecolors='cyan');lines=[ax.plot([],[],lw=1.5)[0] for _ in ids];texts=[]
    ax.set(xlabel='x/D',ylabel='y/D');title=ax.set_title('')
    def update(k):
        nonlocal texts
        valid=np.any(np.stack([fields[a][k] for a in 'uvw'])!=0,axis=0)
        im.set_data(np.where(valid,fields['qcri'][k],np.nan));q.set_UVC(fields['u'][k,::step,::step],fields['v'][k,::step,::step])
        h=g[g.frame==k];dots.set_offsets(h[['x','y']].to_numpy())
        for text in texts:text.remove()
        texts=[ax.text(r.x,r.y,str(int(r.track)),color='cyan',fontsize=8) for _,r in h.iterrows()]
        for line,identity in zip(lines,ids):
            hist=g[(g.track==identity)&(g.frame<=k)&(g.frame>=k-30)];line.set_data(hist.x,hist.y)
        title.set_text(f'{case} · t={t[k]*1.2/4:.3f}s · Q*≥{base:g}\nCyan IDs: review candidates; arrows: (u,v); z/D={args.actual_z:g}')
        return []
    frames=np.arange(0,len(t),max(1,len(t)//100))
    animation=FuncAnimation(fig,update,frames=frames,interval=50)
    animation.save(out/f'{case}_tracking.gif',writer=PillowWriter(fps=20));plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path('D:/binning64voxel75overlap_z0'))
    p.add_argument('--output-folder',type=Path,default=Path('outputs/figures/vortex_tracking_pilot'))
    p.add_argument('--cases',nargs='+',default=['Static','SurgeLF'])
    p.add_argument('--station',default='3.5D');p.add_argument('--duration',type=float,default=2.)
    p.add_argument('--start',type=float,default=0.);p.add_argument('--stride',type=int,default=2)
    p.add_argument('--thresholds',type=float,nargs='+',default=[5.,10.,20.])
    p.add_argument('--min-cells',type=int,default=6);p.add_argument('--min-track-frames',type=int,default=16)
    args=p.parse_args();args.output_folder.mkdir(parents=True,exist_ok=True);sources=[];summaries=[]
    for case in args.cases:
        paths=list(args.folder.glob(f'{case}_{args.station}__*allvar*.nc'))
        if len(paths)!=1:raise ValueError(f'Expected one original export for {case}: {paths}')
        path=paths[0];sources.append(fingerprint(path));cache=args.output_folder/f'{case}_plane.h5'
        provenance=dict(source=fingerprint(path),start=args.start,duration=args.duration,stride=args.stride)
        if cache.exists():
            with h5py.File(cache) as f:
                if json.loads(f.attrs['provenance'])!=provenance:raise ValueError('Use another output folder for different time selection')
                fields={k:f[k][:] for k in ['u','v','w','qcri','vorz']};x=f['x'][:];y=f['y'][:];t=f['t'][:];args.actual_z=float(f.attrs['z_D'])
        else:
            with h5py.File(path) as f:
                times=f['t'][:];selected=np.flatnonzero((times>=args.start)&(times<args.start+args.duration))[::args.stride]
                if len(selected)<2:raise ValueError('Insufficient selected frames')
                iz=int(np.argmin(abs(f['z'][:])));args.actual_z=float(f['z'][iz]/1200)
                x=f['x'][:].astype(float)/1200;y=f['y'][:].astype(float)/1200;t=times[selected].astype(float)*4/1.2
                fields={}
                for key in ['u','v','w','qcri','vorz']:
                    # Sequential block reads are faster than strided HDF5 reads here.
                    fields[key]=f[key][int(selected[0]):int(selected[-1])+1,iz][::args.stride].astype(float)
                    for attr in ('_FillValue','missing_value'):
                        for value in np.asarray(f[key].attrs.get(attr,[])).ravel():fields[key][fields[key]==value]=np.nan
                    print(f'{case}: read {key}',flush=True)
                if np.array_equal(fields['qcri'],fields['vorz'],equal_nan=True):raise ValueError('Q aliases vorticity')
                for key in 'uvw':fields[key]/=4
                fields['qcri']*=1.2**2/4**2;fields['vorz']*=1.2/4
            with h5py.File(cache,'w') as f:
                f.attrs['provenance']=json.dumps(provenance);f.attrs['z_D']=args.actual_z
                for key,value in dict(fields,x=x,y=y,t=t).items():f.create_dataset(key,data=value,compression='gzip')
        collected=[];events=[]
        for threshold in args.thresholds:
            rows,e=track(fields,x,y,t,threshold,args.min_cells);collected.append(rows);events+=e
            print(f'{case}: Q*={threshold:g}, {rows.track.nunique()} track segments',flush=True)
        rows=pd.concat(collected,ignore_index=True);summary=summarize(rows,args.min_track_frames)
        rows.to_csv(args.output_folder/f'{case}_detections.csv',index=False);summary.to_csv(args.output_folder/f'{case}_tracks.csv',index=False)
        pd.DataFrame(events,columns=['x','y','sign','parent1','parent2','child_label','separation','boundary','area_ratio','gamma_ratio','classification','frame','time_star','threshold']).to_csv(args.output_folder/f'{case}_coalescences.csv',index=False)
        sensitivity(rows,summary,args.thresholds[len(args.thresholds)//2],args.thresholds).to_csv(args.output_folder/f'{case}_threshold_sensitivity.csv',index=False)
        render(fields,x,y,t,rows,summary,case,args)
        summaries.append(dict(case=case,z_D=args.actual_z,frames=len(t),review_candidates=int(summary.review_candidate.sum()),coalescence_candidates=len(events)))
    (args.output_folder/'manifest.json').write_text(json.dumps(dict(sources=sources,settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},summary=summaries,
        limitations=['2D intersections, not 3D vortex tubes; out-of-plane motion can end tracks',
        'Exported Q/vorticity units assumed s^-2/s^-1; coordinates mm, velocities m/s',
        'Circulation integrated only over threshold-dependent Q component; not total vortex circulation',
        'No gap bridging; ambiguous associations are broken',
        'Coalescences are detection-topology candidates, not confirmed merging',
        'Review candidates have minimum duration/displacement and no missing/domain contact',
        'Pilot covers first two seconds by default; no case-wide statistical conclusions']),indent=2))
    print(f'Completed: {args.output_folder}',flush=True)

if __name__=='__main__':main()
