"""Review saved pilot tracks, threshold dependence, spacing and coalescence flags."""
from __future__ import annotations
import argparse,json,sys
import shutil
from itertools import combinations
from pathlib import Path
import h5py,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.pilot_vortex_tracking import render

def overtaking(d,summary,stable):
    """Same order-exchange check used in the 3.5D pilot; not a leapfrogging test."""
    ids=summary[(summary.threshold==10)&summary.review_candidate].track
    d=d[d.threshold==10];rows=[]
    for a,b in combinations(ids,2):
        g=d[d.track==a].merge(d[d.track==b],on='frame',suffixes=('_a','_b')).sort_values('frame')
        if len(g)<8:continue
        dx=(g.x_a-g.x_b).to_numpy();dy=(g.y_a-g.y_b).to_numpy()
        resolved=dx[abs(dx)>.02]
        changes=int(np.count_nonzero(np.diff(np.sign(resolved)))) if len(resolved)>1 else 0
        if not changes:continue
        rows.append(dict(track_a=int(a),track_b=int(b),same_sign=bool(g.sign_a.iloc[0]==g.sign_b.iloc[0]),
            overlap_frames=len(g),first_frame=int(g.frame.min()),last_frame=int(g.frame.max()),
            first_seconds=float(g.time_star_a.iloc[0]*.3),last_seconds=float(g.time_star_a.iloc[-1]*.3),
            order_changes=changes,min_dx=float(dx.min()),max_dx=float(dx.max()),
            min_abs_dy=float(abs(dy).min()),max_abs_dy=float(abs(dy).max()),
            both_threshold_persistent=bool(a in stable and b in stable)))
    return pd.DataFrame(rows,columns=['track_a','track_b','same_sign','overlap_frames','first_frame','last_frame',
        'first_seconds','last_seconds','order_changes','min_dx','max_dx','min_abs_dy','max_abs_dy','both_threshold_persistent'])

def screen_events(detections,events,base=10.):
    rows=[];d=detections[detections.threshold==base]
    for _,e in events[events.threshold==base].iterrows():
        frame=int(e.frame);a=d[(d.track==e.parent1)&d.frame.between(frame-4,frame-1)]
        b=d[(d.track==e.parent2)&d.frame.between(frame-4,frame-1)]
        pairs=a.merge(b,on='frame',suffixes=('_a','_b')).sort_values('frame')
        shrink=False;history=len(pairs)
        if history>=3:
            distance=np.hypot(pairs.x_a-pairs.x_b,pairs.y_a-pairs.y_b)
            shrink=bool(distance.iloc[-1]<distance.iloc[0])
        c=d[(d.frame==frame)&(d.label==e.child_label)]
        persistent=False;child=-1
        if len(c):
            child=int(c.track.iloc[0]);future=d[(d.track==child)&d.frame.between(frame,frame+4)]
            persistent=bool(len(future)==5 and not future.boundary.any())
        corroboration=0
        for threshold in (5.,20.):
            h=events[(events.threshold==threshold)&(events.sign==e.sign)&((events.frame-frame).abs()<=3)]
            if len(h) and (np.hypot(h.x-e.x,h.y-e.y)<.03).any():corroboration+=1
        passed=bool(history>=3 and shrink and persistent and not e.boundary and .5<=e.area_ratio<=2 and .5<=e.gamma_ratio<=2)
        rows.append(dict(e,child_track=child,parent_history_frames=history,parents_approach=shrink,
            child_persists_five_frames=persistent,other_thresholds_with_nearby_event=corroboration,
            passes_temporal_geometry_screen=passed))
    return pd.DataFrame(rows)

def spacing(d,summary,stable,base=10.):
    ids=summary[(summary.threshold==base)&summary.review_candidate].track
    g=d[(d.threshold==base)&d.track.isin(ids)];rows=[]
    for (frame,sign),h in g.groupby(['frame','sign']):
        h=h.sort_values('x')
        for _,a in h.iterrows():
            candidates=h[(h.x>a.x)&((h.y-a.y).abs()<=.05)]
            if len(candidates):
                b=candidates.iloc[0]
                rows.append(dict(frame=frame,time_star=a.time_star,sign=sign,upstream_track=int(a.track),
                    downstream_track=int(b.track),streamwise_spacing_D=b.x-a.x,lateral_offset_D=b.y-a.y,
                    both_threshold_persistent=bool(a.track in stable and b.track in stable)))
    return pd.DataFrame(rows,columns=['frame','time_star','sign','upstream_track','downstream_track','streamwise_spacing_D','lateral_offset_D','both_threshold_persistent'])

def sheets(case,folder,fields,x,y,t,d,summary,stable,events):
    candidates=summary[(summary.threshold==10)&summary.track.isin(stable)].sort_values('n_frames',ascending=False).head(2)
    dx=float(np.median(np.diff(x)));dy=float(np.median(np.diff(y)))
    for _,candidate in candidates.iterrows():
        identity=int(candidate.track);g=d[(d.threshold==10)&(d.track==identity)].sort_values('frame')
        frames=g.frame.to_numpy()[np.linspace(0,len(g)-1,5).astype(int)]
        fig,axes=plt.subplots(2,5,figsize=(15,7),layout='constrained')
        for col,frame in enumerate(frames):
            ax=axes[0,col]
            a=g[g.frame==frame].iloc[0];ix=np.flatnonzero(abs(x-a.x)<.1);iy=np.flatnonzero(abs(y-a.y)<.1)
            q=fields['qcri'][frame][np.ix_(iy,ix)]
            im=ax.pcolormesh(x[ix],y[iy],q,cmap='magma',vmin=0,vmax=50,shading='nearest')
            ax.contour(x[ix],y[iy],q,levels=[5,10,20],colors=['lime','white','cyan'],linewidths=.8)
            ax.plot(a.x,a.y,'r+',ms=10);ax.plot(g[g.frame<=frame].x,g[g.frame<=frame].y,'r-',lw=1)
            ax.set(xlim=(x[ix[0]],x[ix[-1]]),ylim=(y[iy[0]],y[iy[-1]]),xlabel='x/D',ylabel='y/D',title=f't={t[frame]*.3:.3f}s')
            ax.set_aspect('equal')
            ax=axes[1,col]
            om=fields['vorz'][frame][np.ix_(iy,ix)]
            vplot=ax.pcolormesh(x[ix],y[iy],om,cmap='RdBu_r',vmin=-15,vmax=15,shading='nearest')
            ax.contour(x[ix],y[iy],q,levels=[10],colors='black',linewidths=.8)
            ax.plot(a.x,a.y,'k+',ms=10);ax.set(xlabel='x/D',ylabel='y/D');ax.set_aspect('equal')
        fig.colorbar(im,ax=axes[0,:],label='Q*');fig.colorbar(vplot,ax=axes[1,:],label='Exported ωz D/U∞')
        fig.suptitle(f'{case}, track {identity}: threshold-persistent component candidate\nTop contours Q*=5 (green), 10 (white), 20 (cyan); bottom: signed vorticity with Q*=10 contour.')
        fig.savefig(folder/f'{case}_track_{identity}_review.png',dpi=160);plt.close(fig)
    if len(events):
        ranked=events.sort_values(['passes_temporal_geometry_screen','other_thresholds_with_nearby_event','parent_history_frames'],ascending=False)
        e=ranked.iloc[0];frame=int(e.frame);frames=np.clip(frame+np.array([-4,-2,-1,0,2,4]),0,len(t)-1)
        ix=np.flatnonzero(abs(x-e.x)<.12);iy=np.flatnonzero(abs(y-e.y)<.12)
        fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
        for ax,k in zip(axes.flat,frames):
            q=fields['qcri'][k][np.ix_(iy,ix)];im=ax.pcolormesh(x[ix],y[iy],q,cmap='magma',vmin=0,vmax=50,shading='nearest')
            ax.contour(x[ix],y[iy],q,levels=[5,10,20],colors=['lime','white','cyan'],linewidths=.8)
            h=d[(d.threshold==10)&(d.frame==k)&d.track.isin([e.parent1,e.parent2,e.child_track])]
            for _,a in h.iterrows():ax.plot(a.x,a.y,'r+');ax.text(a.x,a.y,str(int(a.track)),color='red')
            ax.set(xlabel='x/D',ylabel='y/D',title=f't={t[k]*.3:.3f}s');ax.set_aspect('equal')
        fig.colorbar(im,ax=axes,label='Q*');fig.suptitle(f'{case}: component-coalescence review at frame {frame}; NOT confirmed merging\nContours 5/10/20; nearby event at {int(e.other_thresholds_with_nearby_event)} other thresholds; temporal/geometry screen={e.passes_temporal_geometry_screen}')
        fig.savefig(folder/f'{case}_coalescence_review.png',dpi=160);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--folder',type=Path,default=Path('outputs/figures/vortex_tracking_pilot'))
    args=parser.parse_args();folder=args.folder;report=[]
    for case in ('Static','SurgeLF'):
        d=pd.read_csv(folder/f'{case}_detections.csv');s=pd.read_csv(folder/f'{case}_tracks.csv')
        m=pd.read_csv(folder/f'{case}_threshold_sensitivity.csv');e=pd.read_csv(folder/f'{case}_coalescences.csv')
        fractions=m.groupby('base_track').same_track_fraction.min();stable=set(fractions[fractions>=.7].index)
        selected=s[(s.threshold==10)&s.track.isin(stable)].copy();selected['worst_threshold_match']=selected.track.map(fractions)
        selected.to_csv(folder/f'{case}_persistent_tracks.csv',index=False)
        spacing(d,s,stable).to_csv(folder/f'{case}_spacing.csv',index=False)
        overtaking(d,s,stable).to_csv(folder/f'{case}_overtaking.csv',index=False)
        screened=screen_events(d,e);screened.to_csv(folder/f'{case}_coalescence_screen.csv',index=False)
        matched=[]
        for _,a in selected.iterrows():
            ref=d[(d.threshold==10)&(d.track==a.track)]
            for _,match in m[m.base_track==a.track].iterrows():
                other=d[(d.threshold==match.threshold)&(d.track==match.matched_track)]
                common=ref.merge(other,on='frame',suffixes=('_base','_other'))
                common=common[np.hypot(common.x_base-common.x_other,common.y_base-common.y_other)<=.025]
                if len(common)<3:continue
                matched.append(dict(base_track=int(a.track),threshold=match.threshold,frames=len(common),
                    speed_base=np.polyfit(common.time_star_base,common.x_base,1)[0],
                    speed_other=np.polyfit(common.time_star_other,common.x_other,1)[0],
                    gamma_base=common.gamma_base.median(),gamma_other=common.gamma_other.median()))
        pd.DataFrame(matched).to_csv(folder/f'{case}_matched_measurements.csv',index=False)
        with h5py.File(folder/f'{case}_plane.h5') as f:
            fields={k:f[k][:] for k in ['u','v','w','qcri','vorz']};x=f['x'][:];y=f['y'][:];t=f['t'][:]
        sheets(case,folder,fields,x,y,t,d,s,stable,screened)
        # Preserve the first-stage animations for reviewing tracks rejected by sensitivity.
        for name in ('tracking.gif','trajectories.png','trajectories.pdf'):
            original=folder/f'{case}_{name}'
            archive=folder/f'{case}_candidates_{name}'
            if original.exists() and not archive.exists():shutil.copy2(original,archive)
        animation_summary=s.copy();animation_summary['review_candidate']=animation_summary.review_candidate&animation_summary.track.isin(stable)
        with h5py.File(folder/f'{case}_plane.h5') as f:actual_z=float(f.attrs['z_D'])
        render(fields,x,y,t,d,animation_summary,case,argparse.Namespace(output_folder=folder,thresholds=[5.,10.,20.],actual_z=actual_z,review_label='threshold-persistent'))
        report.append(dict(case=case,baseline_review_tracks=int(((s.threshold==10)&s.review_candidate).sum()),
            threshold_persistent_tracks=len(selected),baseline_coalescence_flags=len(screened),
            passing_screen=int(screened.passes_temporal_geometry_screen.sum()),
            passing_screen_and_both_thresholds=int((screened.passes_temporal_geometry_screen&(screened.other_thresholds_with_nearby_event==2)).sum())))
    (folder/'review_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
