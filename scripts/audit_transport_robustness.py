"""Audit LF transport contrasts using existing masks, draws and cycle statistics."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reynolds_stress_robustness import resampled_partition
from scripts.plot_reynolds_shear_stresses import fingerprint

PARTS = ('total', 'coherent', 'residual')

def windows(n, length):
    """Disjoint complete windows; refuse silently discarded cycles."""
    if length < 1 or n % length:
        raise ValueError('Window length must divide the record cycle count')
    return np.repeat(np.eye(n // length), length, axis=1)

def temporal_windows(folder, stations, regions, masks, lengths):
    rows, sources = [], []
    for station in stations:
        for case in ('SurgeLF', 'PitchLF'):
            cp = folder/'cycles'/f'{case}_{station:g}D.h5'
            dp = folder/'draws'/f'{case}_{station:g}D.h5'
            sources.extend([fingerprint(cp), fingerprint(dp)])
            with h5py.File(cp) as c, h5py.File(dp) as d:
                provenance = json.loads(c.attrs['provenance_json'])
                if fingerprint(Path(provenance['source']['path'])) != provenance['source']:
                    raise ValueError(f'Stale source: {cp}')
                design_meta = json.loads(d.attrs['provenance_json'])
                if design_meta['source'] != provenance['source']:
                    raise ValueError('Cycle and draw sources disagree')
                designs = design_meta['design']
                indices = [i for i, v in enumerate(designs) if v['region'] in regions and v['mask'] in masks]
                weights = d['weights'][:][indices]
                active = np.any(weights != 0, axis=0)
                weights = weights[:, active]
                np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-12)
                stats = (c['counts'][:][:, :, active], c['sums'][:][:, :, :, active], c['products'][:][:, :, active])
                n = len(stats[0])
                frequency = provenance['metadata']['frequency_hz']
                point = resampled_partition(*stats, np.ones((1,n)), weights, True)[0]
                np.testing.assert_allclose(point, d['point'][:][indices], atol=2e-12, rtol=1e-8)
                for length in lengths:
                    selection = windows(n, length)
                    # Retain the same phase partition and spatial support in every window.
                    values = np.full((len(selection),len(indices),3,2),np.nan)
                    missing = []
                    for b,select in enumerate(selection):
                        bad = np.any(stats[0][select > 0].sum(axis=0) <= 0,axis=0)
                        missing.append(weights[:,bad].sum(axis=1))
                        good = missing[-1] == 0
                        if np.any(good):
                            keep = np.any(weights[good] != 0,axis=0)
                            local = (stats[0][:,:,keep],stats[1][:,:,:,keep],stats[2][:,:,keep])
                            values[b,good] = resampled_partition(*local,select[None,:],weights[good][:,keep],True)[0]
                    np.testing.assert_allclose(values[:,:,0], values[:,:,1]+values[:,:,2], atol=2e-12)
                    for j, i in enumerate(indices):
                        identity = {k:v for k,v in designs[i].items() if k != 'cases'}
                        for b in range(len(selection)):
                            for pi, part in enumerate(PARTS):
                                for qi, pair in enumerate(('uv','uw')):
                                    rows.append(dict(identity, case=case, window_cycles=length,
                                        window_index=b, start_seconds=b*length/frequency,
                                        end_seconds=(b+1)*length/frequency, quantity=f'{part}_{pair}',
                                        estimate=values[b,j,pi,qi], full_record=point[j,pi,qi],
                                        missing_phase_weight=missing[b][j],window_valid=bool(missing[b][j]==0)))
            print(f'{case} {station:g}D: saved weights reused; full-record and partition closure verified', flush=True)
    return pd.DataFrame(rows), sources

def summarize_blocks(df):
    rows=[]
    keys=['station_D','region','mask','quantity','window_cycles']
    for identity,g in df.groupby(keys):
        a=g[g.case=='PitchLF']; b=g[g.case=='SurgeLF']
        delta=a.estimate.to_numpy()[:,None]-b.estimate.to_numpy()[None,:]
        rows.append(dict(zip(keys,identity), minimum_difference=delta.min(), maximum_difference=delta.max(),
            complete_windows=bool(np.isfinite(delta).all()),
            pitch_valid_windows=int(a.estimate.notna().sum()),surge_valid_windows=int(b.estimate.notna().sum()),
            all_window_pairs_same_direction=bool(delta.min()>0 or delta.max()<0),
            pitch_min=a.estimate.min(),pitch_max=a.estimate.max(),surge_min=b.estimate.min(),surge_max=b.estimate.max()))
    return pd.DataFrame(rows)

def render(uncertainty, blocks, out, stations):
    for station in stations:
        fig, axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
        for row,region in enumerate(('core','core_narrow')):
            for col,part in enumerate(PARTS):
                ax=axes[row,col]
                q=uncertainty[(uncertainty.station_D==station)&(uncertainty.region==region)&(uncertainty.quantity==part+'_uv')]
                for k,(_,r) in enumerate(q.iterrows()):
                    color='#2459aa' if r['mask']=='five_case' else '#bb5500'
                    ax.plot([r.low95*1000,r.high95*1000],[k,k],color=color)
                    ax.plot(r.estimate*1000,k,'o',color=color)
                ax.set_yticks(range(len(q)),[f"{r['mask']} / {int(r.block_cycles)} cycles" for _,r in q.iterrows()],fontsize=8)
                ax.axvline(0,color='gray',lw=.8); ax.set_title(f'{region}: {part}')
                ax.set_xlabel('PitchLF − SurgeLF, uv / U∞² × 1000')
        fig.suptitle(f'{station:g}D: existing pointwise 95% block-bootstrap intervals\nEach mask compares identical locations; intervals do not cover missing area.')
        for ext in ('png','pdf'): fig.savefig(out/f'contrast_intervals_{station:g}D.{ext}',dpi=170)
        plt.close(fig)
        fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
        for row,region in enumerate(('core','core_narrow')):
            for col,part in enumerate(PARTS):
                ax=axes[row,col]
                for case,color in [('SurgeLF','#2459aa'),('PitchLF','#bb5500')]:
                    g=blocks[(blocks.station_D==station)&(blocks.region==region)&(blocks['mask']=='SurgeLF_PitchLF')&(blocks.quantity==part+'_uv')&(blocks.window_cycles==5)&(blocks.case==case)]
                    ax.plot((g.start_seconds+g.end_seconds)/2,g.estimate*1000,'o-',color=color,label=case)
                    ax.axhline(g.full_record.iloc[0]*1000,color=color,ls=':',lw=1)
                ax.axhline(0,color='gray',lw=.8);ax.set_title(f'{region}: {part}')
                ax.set_xlabel('Time within each separate record (s)');ax.set_ylabel('uv / U∞² × 1000')
        axes[0,0].legend()
        fig.suptitle(f'{station:g}D: four disjoint 5-cycle windows per case; phase means refitted\nDotted lines: full-record estimates. Separate records are not paired or synchronized.')
        for ext in ('png','pdf'): fig.savefig(out/f'record_windows_{station:g}D.{ext}',dpi=170)
        plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-folder',type=Path,default=Path('outputs/figures/reynolds_shear_stresses/robustness'))
    p.add_argument('--output-folder',type=Path,default=Path('outputs/figures/transport_robustness_audit'))
    p.add_argument('--stations',type=float,nargs='+',default=[2.25,3.5])
    p.add_argument('--shear-folder',type=Path,default=Path('outputs/figures/transport_robustness_audit/shear'))
    args=p.parse_args();out=args.output_folder;out.mkdir(parents=True,exist_ok=True)
    regions=['core','core_narrow','upper_lower','upper_band'];masks=['five_case','SurgeLF_PitchLF']
    with threadpool_limits(limits=1):
        blocks,sources=temporal_windows(args.input_folder,args.stations,regions,masks,[5,10])
    blocks.to_csv(out/'record_windows.csv',index=False)
    summarize_blocks(blocks).to_csv(out/'window_contrasts.csv',index=False)
    up=args.input_folder/'uncertainty.csv';sources.append(fingerprint(up));u=pd.read_csv(up)
    u=u[u.station_D.isin(args.stations)&u.region.isin(regions)&u['mask'].isin(masks)&(u.comparison=='PitchLF minus SurgeLF')].copy()
    u.to_csv(out/'contrast_intervals.csv',index=False)
    summary=[]
    for identity,g in u.groupby(['station_D','region','mask','quantity']):
        if set(g.block_cycles)!={1,2,4}: raise ValueError('Missing block-length result')
        summary.append(dict(zip(['station_D','region','mask','quantity'],identity),estimate=g.estimate.iloc[0],
            coverage_fraction=g.coverage_fraction.iloc[0],lowest_endpoint=g.low95.min(),highest_endpoint=g.high95.max(),
            all_lengths_exclude_zero_same_direction=bool((g.low95>0).all() or (g.high95<0).all())))
    pd.DataFrame(summary).to_csv(out/'block_length_summary.csv',index=False)
    sp=args.shear_folder/'region_summary.csv'
    if not sp.exists():
        raise FileNotFoundError(f'Run compare_transport_mean_shear.py with core core_narrow upper_lower upper_band first: {sp}')
    sources.extend([fingerprint(sp),fingerprint(args.shear_folder/'manifest.json')])
    shear=pd.read_csv(sp)
    centres=blocks[['station_D','x_D']].drop_duplicates()
    shear=shear.merge(centres.rename(columns={'x_D':'selected_x'}),on='station_D')
    shear=shear[np.isclose(shear.x_D,shear.selected_x)&shear.case.isin(['SurgeLF','PitchLF'])&shear['mask'].isin(masks)&shear.region.isin(regions)]
    shear.to_csv(out/'shear_selected_slabs.csv',index=False)
    signs=[]
    for identity,g in shear.groupby(['station_D','case','region']):
        if len(g)!=4: raise ValueError('Expected both masks and both stencil widths')
        for part in PARTS:
            v=g[part+'_P']
            signs.append(dict(zip(['station_D','case','region'],identity),partition=part,
                minimum_P=v.min(),maximum_P=v.max(),minimum_coverage=g.coverage_fraction.min(),
                maximum_coverage=g.coverage_fraction.max(),same_sign_masks_stencils=bool((v>0).all() or (v<0).all())))
    pd.DataFrame(signs).to_csv(out/'shear_sign_sensitivity.csv',index=False)
    render(u,blocks,out,args.stations)
    (out/'manifest.json').write_text(json.dumps(dict(sources=sources,stations=args.stations,regions=regions,masks=masks,
        window_cycles=[5,10],contrast='PitchLF minus SurgeLF',
        limitations=['Non-overlapping windows are not established independent replicates',
        'All-pairs window difference range is a sensitivity diagnostic, not a confidence interval',
        'Each short window refits the phase means; phase-fit bias can change with window length',
        'Windows with an empty phase bin at any weighted voxel are undefined; saved masks remain unchanged',
        'Existing bootstrap intervals are pointwise; no multiple-comparison correction or missing-area uncertainty',
        'Mean-shear stencil agreement is not temporal uncertainty of the stress-gradient product']),indent=2))
    print(f'Completed: {out}',flush=True)

if __name__=='__main__': main()
