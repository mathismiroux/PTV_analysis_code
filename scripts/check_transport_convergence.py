"""Convergence and half-record coherent cancellation from existing cycle caches."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.compare_phase_transport import load_result, phase_transport
from scripts.reynolds_stress_robustness import resampled_partition

def selections(n):
    if n%2 or n<6: raise ValueError('Expected an even record of at least six cycles')
    result=[('prefix',0,k) for k in range(2,n+1)]
    result += [('rolling',k,k+5) for k in range(n-4)]
    result += [('first_half',0,n//2),('second_half',n//2,n),('full',0,n)]
    return result

def mean_and_coverage(counts,sums,weights,start,stop,samples_per_cycle):
    """Voxel offsets cancel before fixed-weight spatial averaging."""
    n=counts[start:stop].sum(axis=(0,1)); full=counts.sum(axis=(0,1))
    if np.any(n<=0): return np.full(len(weights),np.nan), np.full(len(weights),np.nan)
    change=sums[0,start:stop].sum(axis=(0,1))/n-sums[0].sum(axis=(0,1))/full
    return weights @ change/4, weights @ (n/((stop-start)*samples_per_cycle))

def cancellation_metrics(quadrants,contributions):
    positive=float(quadrants[[0,2]].sum());negative=float(quadrants[[1,3]].sum())
    gross=positive-negative;net=positive+negative
    phase_gross=float(np.abs(contributions).sum())
    return dict(positive=positive,negative=negative,net=net,gross=gross,
        net_to_gross=abs(net)/gross if gross else np.nan,
        phase_gross=phase_gross,
        within_phase_spatial_cancellation=(gross-phase_gross)/gross if gross else np.nan,
        between_phase_cancellation=(phase_gross-abs(net))/gross if gross else np.nan)

def analyse(args):
    rows,summary,curves,sources=[],[],[],[]
    for station in args.stations:
        for case in ('SurgeLF','PitchLF'):
            loaded=load_result(args.input_folder,case,station,['five_case','SurgeLF_PitchLF'],['core','core_narrow'])
            counts,sums,weights,designs,expected,meta,src,selected=loaded
            sources.extend(src)
            with h5py.File(args.input_folder/'cycles'/f'{case}_{station:g}D.h5') as f:
                products=f['products'][:][:,:,selected]
            nc=len(counts);freq=meta['frequency_hz']
            samples_per_cycle=meta['snapshots']/nc
            if not np.isclose(samples_per_cycle*freq,400):
                raise ValueError('Unexpected sampling frequency in cycle metadata')
            point=resampled_partition(counts,sums,products,np.ones((1,nc)),weights,True)[0]
            np.testing.assert_allclose(point,expected,rtol=1e-8,atol=2e-12)
            for kind,start,stop in selections(nc):
                mult=np.zeros((1,nc));mult[0,start:stop]=1
                missing=np.any(counts[start:stop].sum(axis=0)<=0,axis=0)
                affected=weights[:,missing].sum(axis=1)
                changes,fractions=mean_and_coverage(counts,sums,weights,start,stop,samples_per_cycle)
                for g,design in enumerate(designs):
                    identity={k:v for k,v in design.items() if k!='cases'}
                    identity.update(case=case,selection=kind,start_cycle=start,end_cycle=stop,
                                    start_seconds=start/freq,end_seconds=stop/freq)
                    good=affected[g]==0
                    values=np.full((3,2),np.nan)
                    if good:
                        keep=weights[g]>0;w=weights[g:g+1,keep]
                        c=counts[:,:,keep];s=sums[:,:,:,keep];p=products[:,:,keep]
                        values=resampled_partition(c,s,p,mult,w,True)[0,0]
                        np.testing.assert_allclose(values[0],values[1]+values[2],atol=2e-12)
                        if kind in ('first_half','second_half','full'):
                            phase=phase_transport(c,s,w,mult)
                            for j,pair in enumerate(('uv','uw')):
                                contribution=phase['contribution'][0,0,:,j]
                                metrics=cancellation_metrics(phase['quadrants'][0,0,:,j],contribution)
                                np.testing.assert_allclose(metrics['net'],values[1,j],atol=2e-12)
                                assert metrics['phase_gross']<=metrics['gross']+1e-12
                                summary.append(dict(identity,pair=pair,**metrics))
                                for b,value in enumerate(phase['coherent'][0,0,:,j]):
                                    curves.append(dict(identity,pair=pair,phase_degrees=(b+.5)*360/len(contribution),
                                                       coherent=value,weighted_contribution=contribution[b]))
                    for pi,part in enumerate(('total','coherent','residual')):
                        for j,pair in enumerate(('uv','uw')):
                            rows.append(dict(identity,quantity=part+'_'+pair,estimate=values[pi,j],full_record=point[g,pi,j],
                                mean_U_change_over_Uinf=changes[g],valid_vector_fraction=fractions[g],
                                missing_phase_weight=affected[g],window_valid=good))
            print(f'{case} {station:g}D: cumulative/window fits and cancellation checked',flush=True)
    return pd.DataFrame(rows),pd.DataFrame(summary),pd.DataFrame(curves),sources

def plot_results(data,summary,curves,args):
    out=args.output_folder
    for station in args.stations:
        for kind in ('prefix','rolling'):
            fig,axes=plt.subplots(2,5,figsize=(17,7),layout='constrained')
            for row,region in enumerate(('core','core_narrow')):
                for case,color in [('SurgeLF','#2459aa'),('PitchLF','#bb5500')]:
                    g=data[(data.station_D==station)&(data.region==region)&(data['mask']=='SurgeLF_PitchLF')&(data.case==case)&(data.selection==kind)]
                    for col,part in enumerate(('total','coherent','residual')):
                        h=g[g.quantity==part+'_uv'];x=h.end_seconds if kind=='prefix' else (h.start_seconds+h.end_seconds)/2
                        axes[row,col].plot(x,h.estimate*1000,'o-',ms=3,color=color,label=case)
                        axes[row,col].axhline(h.full_record.iloc[0]*1000,color=color,ls=':',lw=1)
                        axes[row,col].set_title(f'{region}: {part} uv × 1000')
                    h=g[g.quantity=='total_uv'];x=h.end_seconds if kind=='prefix' else (h.start_seconds+h.end_seconds)/2
                    axes[row,3].plot(x,h.mean_U_change_over_Uinf,'o-',ms=3,color=color)
                    axes[row,4].plot(x,h.valid_vector_fraction*100,'o-',ms=3,color=color)
                axes[row,3].set_title(f'{region}: Δmean U / U∞')
                axes[row,4].set_title(f'{region}: valid vectors (%)')
                for ax in axes[row]: ax.set_xlabel('Record end (s)' if kind=='prefix' else 'Window centre (s)');ax.grid(alpha=.2)
            axes[0,0].legend()
            fig.suptitle(f'{station:g}D · '+('Cumulative estimates from record start' if kind=='prefix' else 'Overlapping 5-cycle windows')+'\nSaved LF-pair masks; velocity change relative to full-record mean; dotted stress lines = full record.')
            for ext in ('png','pdf'):fig.savefig(out/f'{kind}_{station:g}D.{ext}',dpi=160)
            plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
        for row,region in enumerate(('core','core_narrow')):
            for col,case in enumerate(('SurgeLF','PitchLF')):
                ax=axes[row,col]
                for kind,color in [('full','black'),('first_half','#2459aa'),('second_half','#bb5500')]:
                    g=curves[(curves.station_D==station)&(curves.region==region)&(curves['mask']=='SurgeLF_PitchLF')&(curves.case==case)&(curves.pair=='uv')&(curves.selection==kind)]
                    ax.plot(g.phase_degrees,g.coherent*1000,label=kind,color=color)
                ax.axhline(0,color='gray',lw=.8);ax.set_title(f'{case} · {region}');ax.set_xlabel('Recording phase (degrees)');ax.set_ylabel('Coherent uv / U∞² × 1000')
        axes[0,0].legend();fig.suptitle(f'{station:g}D · full-record and half-record phase curves\nPhase is not calibrated to platform motion; each half refits its own means.')
        for ext in ('png','pdf'):fig.savefig(out/f'half_phase_curves_{station:g}D.{ext}',dpi=160)
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for ax,region in zip(axes,('core','core_narrow')):
            g=summary[(summary.station_D==station)&(summary.region==region)&(summary['mask']=='SurgeLF_PitchLF')&(summary.pair=='uv')]
            x=np.arange(len(g));ax.bar(x,g.positive*1000,label='Positive');ax.bar(x,g.negative*1000,label='Negative')
            ax.plot(x,g.net*1000,'ko',label='Net');ax.set_xticks(x,[f'{r.case}\n{r.selection}' for _,r in g.iterrows()],rotation=35,ha='right',fontsize=8)
            ax.axhline(0,color='gray',lw=.8);ax.set_title(region);ax.set_ylabel('Coherent uv contribution / U∞² × 1000')
        axes[0].legend();fig.suptitle(f'{station:g}D · locally classified positive and negative contributions\nCount-weighted contributions; no instantaneous turbulent quadrant interpretation.')
        for ext in ('png','pdf'):fig.savefig(out/f'cancellation_{station:g}D.{ext}',dpi=160)
        plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-folder',type=Path,default=Path('outputs/figures/reynolds_shear_stresses/robustness'))
    p.add_argument('--output-folder',type=Path,default=Path('outputs/figures/transport_convergence'))
    p.add_argument('--stations',type=float,nargs='+',default=[2.25,3.5])
    args=p.parse_args();args.output_folder.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):data,summary,curves,sources=analyse(args)
    for name,df in [('convergence',data),('cancellation',summary),('half_phase_curves',curves)]:df.to_csv(args.output_folder/f'{name}.csv',index=False)
    plot_results(data,summary,curves,args)
    (args.output_folder/'manifest.json').write_text(json.dumps(dict(sources=sources,stations=args.stations,
        sampling_hz=400,velocity_scale=4,regions=['core','core_narrow'],masks=['five_case','SurgeLF_PitchLF'],
        limitations=['Overlapping windows and nested prefixes are dependent',
        'Convergence to the same record endpoint does not establish population convergence',
        'Half-record phase fits can differ in bias and sampling variability',
        'Mean velocity is a change relative to full-record mean; fixed cached offsets cancel locally',
        'Valid-vector fraction does not measure interpolation bias; interpolated vectors remain included',
        'Cancellation splits absolute local contributions within phases and signed phase contributions across phases',
        'Phase origin is recording-relative, not calibrated platform motion']),indent=2))
    print(f'Completed: {args.output_folder}',flush=True)

if __name__=='__main__':main()
