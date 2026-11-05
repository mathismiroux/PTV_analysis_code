"""Compare mode occupancy, forcing response and Static-like subspaces."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.plot_modal_phase_energy import phase_partition, write_csv, save, COLORS, LABELS

CASES=('Static','SurgeLF','SurgeHF','PitchLF','PitchHF')
MOVING=CASES[1:]


def energy_set(values, fraction=.9):
    values=np.asarray(values,float)
    if np.any(values<0) or not 0<fraction<=1:
        raise ValueError('Require nonnegative energies and a valid fraction')
    if values.sum()<=0:
        return np.array([],dtype=int)
    order=np.argsort(-values,kind='stable')
    target=fraction*values.sum()-1e-12*values.sum()
    n=min(len(order),int(np.searchsorted(np.cumsum(values[order]),target))+1)
    return order[:n]


def overlap(a,b):
    """Overlap of normalized modal-energy distributions, 0..1, not coherence."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.sum()<=0 or b.sum()<=0:
        return float('nan')
    return float(np.minimum(a/a.sum(),b/b.sum()).sum())


def covariance(a,weights=None):
    a=np.asarray(a,float)
    if weights is None:
        a=a-a.mean(axis=0)
        return a.T@a/len(a)
    weights=np.asarray(weights,float); weights=weights/weights.sum()
    a=a-np.sum(a*weights[:,None],axis=0)
    return (a*weights[:,None]).T@a


def subspace(reference_cov, target_cov, fraction=.9):
    ev,u=np.linalg.eigh(reference_cov)
    order=np.argsort(ev)[::-1]; ev=np.maximum(ev[order],0); u=u[:,order]
    chosen=energy_set(ev,fraction)
    v=u[:,:len(chosen)]
    retained=float(np.trace(v.T@target_cov@v))
    return v,retained/np.trace(target_cov) if np.trace(target_cov)>0 else float('nan')


def ids(indices):
    return ','.join(str(int(i)+1) for i in indices)


def run(root,out):
    root,out=Path(root).resolve(),Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if (out/'analysis.h5').exists():
        raise FileExistsError('Choose a new output directory')
    stations=(1.,1.625,2.25,3.5,4.75)
    data={}; modal=[]; summaries=[]; pairs=[]; static_rows=[]; selections=[]
    with h5py.File(out/'analysis.h5','w') as dst:
        for s in stations:
            volume=root/f'volume_{s:g}D'
            with h5py.File(volume/'pod.h5') as f:
                pooled=json.loads(f.attrs['metadata_json'])
                total_pool=pooled['total_fluctuation_energy']
                d={}
                for case in CASES:
                    g=f['cases'][case]
                    a=g['temporal_coefficients'][:]; t=g['t'][:]
                    cm=json.loads(g.attrs['metadata_json'])
                    c=covariance(a); energy=np.diag(c)/2
                    np.testing.assert_allclose(energy,g['modal_variance'][:]/2,rtol=1e-8,atol=1e-12)
                    r=dict(energy=energy,cov=c,full=cm['total_fluctuation_energy'])
                    with h5py.File(volume/f'cases/{case}/spectra/modal_spectra.h5') as spec:
                        freq=spec['frequency'][:]; psd=spec['rectangular'][:]; df=freq[1]-freq[0]
                        np.testing.assert_allclose(psd.sum(axis=0)*df/2,energy,rtol=1e-8,atol=1e-12)
                        r['band']={hz:.5*psd[(freq>=hz-.2-df*1e-5)&(freq<=hz+.2+df*1e-5)].sum(axis=0)*df for hz in (2,5)}
                    if case!='Static':
                        hz=2 if case.endswith('LF') else 5
                        r['hz']=hz; part=phase_partition(t,a,hz)
                        r['phase']=part['coherent']
                        r['phase_cov']=covariance(part['phase_means'],part['phase_counts'])
                        np.testing.assert_allclose(np.diag(r['phase_cov'])/2,r['phase'],atol=1e-12)
                        r['cv']=1-part['cv_phase_error'].sum()/part['cv_mean_error'].sum()
                        r['cv_modes']=part['cv_score']
                        theta=2*np.pi*hz*t
                        beta=np.linalg.lstsq(np.column_stack([np.ones(len(t)),np.cos(theta),np.sin(theta)]),a,rcond=None)[0]
                        r['harmonic']=beta[1]-1j*beta[2]
                    d[case]=r
                for case in CASES:
                    r=d[case]; static=d['Static']
                    for j,e in enumerate(r['energy']):
                        modal.append(dict(station_D=s,case=case,mode=j+1,energy=float(e),
                            fraction_full_case=float(e/r['full']),fraction_saved_case=float(e/r['energy'].sum()),
                            energy_over_static=float(e/static['energy'][j]),
                            difference_over_pooled_total=float((e-static['energy'][j])/total_pool),
                            band_2Hz_energy=float(r['band'][2][j]),band_5Hz_energy=float(r['band'][5][j]),
                            phase_energy=float(r['phase'][j]) if case!='Static' else None,
                            phase_cv_score=float(r['cv_modes'][j]) if case!='Static' else None))
                    group=dst.create_group(f'{s:g}D/{case}')
                    for key in ('energy','cov'):
                        group[key]=r[key]
                    if case!='Static':
                        for key in ('phase','phase_cov','harmonic','cv_modes'):
                            group[key]=r[key]
                    if case=='Static': continue
                    hz=r['hz']; phase_set=energy_set(r['phase']); band_set=energy_set(r['band'][hz])
                    positive=np.maximum(r['band'][hz]-static['band'][hz],0)
                    summaries.append(dict(station_D=s,case=case,total_full=r['full'],
                        saved_fraction=float(r['energy'].sum()/r['full']),
                        phase_fraction_full=float(r['phase'].sum()/r['full']),phase_cv_score=float(r['cv']),
                        forcing_band_fraction_full=float(r['band'][hz].sum()/r['full']),
                        forcing_band_energy=float(r['band'][hz].sum()),static_same_band_energy=float(static['band'][hz].sum()),
                        band_excess_signed=float((r['band'][hz]-static['band'][hz]).sum()),
                        top5_phase_modes=ids(np.argsort(-r['phase'])[:5]),
                        phase90_modes=ids(phase_set),phase90_count=len(phase_set),
                        band90_modes=ids(band_set),band90_count=len(band_set),
                        excess_band90_modes=ids(energy_set(positive)),
                        total_distribution_overlap_static=overlap(r['energy'],static['energy'])))
                    for target in (.8,.9,.95):
                        v,share=subspace(static['cov'],r['cov'],target)
                        phase_share=float(np.trace(v.T@r['phase_cov']@v)/np.trace(r['phase_cov']))
                        stat_set=energy_set(static['energy'],target)
                        static_rows.append(dict(station_D=s,case=case,static_resolved_target=target,
                            static_subspace_dimension=v.shape[1],
                            moving_resolved_fraction_in_static_subspace=share,
                            moving_full_fraction_in_static_subspace=share*r['energy'].sum()/r['full'],
                            moving_phase_fraction_in_static_subspace=phase_share,
                            static_mode_set_dimension=len(stat_set),static_mode_set=ids(stat_set),
                            moving_resolved_fraction_in_static_mode_set=float(r['energy'][stat_set].sum()/r['energy'].sum())))
                        if target==.9 and case==MOVING[0]:
                            dst[f'{s:g}D/static90_subspace_coefficients']=v
                for suffix in ('LF','HF'):
                    a,b=d['Surge'+suffix],d['Pitch'+suffix]; hz=a['hz']
                    phase_common=np.intersect1d(energy_set(a['phase']),energy_set(b['phase']))
                    band_common=np.intersect1d(energy_set(a['band'][hz]),energy_set(b['band'][hz]))
                    ha,hb=a['harmonic'],b['harmonic']
                    similarity=float(abs(np.vdot(ha,hb))/np.linalg.norm(ha)/np.linalg.norm(hb))
                    pairs.append(dict(station_D=s,frequency=suffix,
                        total_modal_distribution_overlap=overlap(a['energy'],b['energy']),
                        forcing_band_distribution_overlap=overlap(a['band'][hz],b['band'][hz]),
                        phase_distribution_overlap=overlap(a['phase'],b['phase']),
                        positive_excess_band_overlap=overlap(np.maximum(a['band'][hz]-d['Static']['band'][hz],0),
                                                           np.maximum(b['band'][hz]-d['Static']['band'][hz],0)),
                        harmonic_spatial_similarity=similarity,
                        common_phase90_modes=ids(phase_common),common_band90_modes=ids(band_common),
                        surge_phase_share_common=float(a['phase'][phase_common].sum()/a['phase'].sum()),
                        pitch_phase_share_common=float(b['phase'][phase_common].sum()/b['phase'].sum()),
                        surge_phase_cv=a['cv'],pitch_phase_cv=b['cv']))
                # Show strongest shared-frequency excess modes and Static energetic modes.
                chosen={}
                for suffix in ('LF','HF'):
                    hz=2 if suffix=='LF' else 5
                    a=np.maximum(d['Surge'+suffix]['band'][hz]-d['Static']['band'][hz],0)
                    b=np.maximum(d['Pitch'+suffix]['band'][hz]-d['Static']['band'][hz],0)
                    joint=np.minimum(a,b)
                    for i in np.argsort(-joint)[:2]: chosen.setdefault(int(i),[]).append(suffix+' joint excess-band rank')
                for i in np.argsort(-d['Static']['energy'])[:2]: chosen.setdefault(int(i),[]).append('Static strongest')
                plot_modes(f,s,chosen,out)
                selections.extend(dict(station_D=s,mode=i+1,selection='; '.join(tags)) for i,tags in chosen.items())
                d['pooled_total']=total_pool
                data[s]=d
    for name,table in [('modal_activity',modal),('case_summary',summaries),('surge_pitch_similarity',pairs),
                       ('static_subspace_capture',static_rows),('selected_modes',selections)]:
        write_csv(out/f'{name}.csv',table)
    plot_results(data,stations,static_rows,pairs,out)
    (out/'manifest.json').write_text(json.dumps(dict(source=str(root),stations=list(stations),
        saved_modes=100,band_half_width_hz=.2,static_subspace_targets=[.8,.9,.95],
        phase_bins=32,normalization='physical modal energies, common pooled total per volume for difference plots',
        restriction='All mode/subspace comparisons within a volume. Separate bases downstream.',
        static_interpretation='Spatial covariance overlap, not a causal fraction inherited from Static.',
        band_interpretation='Frequency-band energy includes broadband background and leakage; phase and held-out-cycle diagnostics are separate.',
        reference='https://wes.copernicus.org/preprints/wes-2026-141/wes-2026-141.pdf'),indent=2))
    print(json.dumps(pairs,indent=2))


def plot_modes(f,s,chosen,out):
    indices=list(chosen)
    z=f['z'][:]; iz=int(np.argmin(abs(z)))
    arrays=np.array([[f['mode_'+c][i,iz]*np.sqrt(f['eigenvalue'][i]) for c in 'uvw'] for i in indices])
    limit=float(np.nanmax(abs(arrays)))
    fig,axes=plt.subplots(len(indices),3,figsize=(10,2.2*len(indices)),squeeze=False,layout='constrained')
    for row,i in enumerate(indices):
        for j,c in enumerate('uvw'):
            ax=axes[row,j]
            im=ax.pcolormesh(f['x'][:]/1200,f['y'][:]/1200,arrays[row,j],shading='auto',cmap='RdBu_r',vmin=-limit,vmax=limit,rasterized=True)
            ax.set(aspect='equal',xlabel='x/D',title=f'Mode {i+1}: {c}')
            ax.set_facecolor('#eee')
        axes[row,0].set_ylabel(' / '.join(chosen[i])+'\ny/D',fontsize=8)
    fig.colorbar(im,ax=axes,label='Shared mode × pooled coefficient RMS (m/s)',shrink=.6)
    fig.suptitle(f'{s:g}D: selected shared modes; nearest z/D=0. HF rank alone does not establish forcing coherence.')
    save(fig,out,f'selected_modes_{s:g}D')


def plot_results(data,stations,static_rows,pairs,out):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    for band in (False,True):
        fig,axes=plt.subplots(2,5,figsize=(18,7),layout='constrained')
        for col,s in enumerate(stations):
            d=data[s]
            for row,family in enumerate(('Surge','Pitch')):
                ax=axes[row,col]
                for case in ('Static',family+'LF',family+'HF'):
                    if not band:
                        values=d[case]['energy']
                        ax.plot(np.arange(1,26),100*values[:25]/d['pooled_total'],label=LABELS[case],color=COLORS[case])
                    else:
                        for hz in ((2,5) if case=='Static' else (d[case]['hz'],)):
                            ax.plot(np.arange(1,26),100*d[case]['band'][hz][:25]/d['pooled_total'],
                                label=f'{LABELS[case]} ({hz} Hz)',color=COLORS[case],ls='--' if case=='Static' and hz==5 else '-')
                ax.set(title=f'{s:g}D — {family}',xlabel='Shared mode within this volume',yscale='log')
                ax.grid(alpha=.2); ax.legend(fontsize=7)
                if col==0: ax.set_ylabel(('Band' if band else 'Modal')+' energy / pooled total (%)')
        fig.suptitle('Forcing-frequency band ±0.2 Hz; includes background and leakage' if band else 'Modal activity: same energy denominator for all cases within each volume')
        save(fig,out,'03_forcing_band_activity' if band else '01_modal_activity')
    delta=np.array([[(data[s][c]['energy']-data[s]['Static']['energy'])[:30]/data[s]['pooled_total']*100 for c in MOVING] for s in stations])
    limit=float(np.max(abs(delta)))
    fig,axes=plt.subplots(5,1,figsize=(14,10),layout='constrained')
    for i,s in enumerate(stations):
        im=axes[i].imshow(delta[i],aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit,extent=(.5,30.5,3.5,-.5))
        axes[i].set(yticks=range(4),yticklabels=[LABELS[c] for c in MOVING],title=f'{s:g}D: independent basis',xlabel='Shared mode within this volume')
    fig.colorbar(im,ax=axes,label='Moving − Static modal energy / pooled total (percentage points)',shrink=.8)
    save(fig,out,'02_energy_change_from_static')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for suffix,ax in zip(('LF','HF'),axes):
        selected=[r for r in pairs if r['frequency']==suffix]
        for key,label in [('total_modal_distribution_overlap','Total-energy distribution'),('forcing_band_distribution_overlap','Forcing-band distribution'),('phase_distribution_overlap','Phase-energy distribution'),('harmonic_spatial_similarity','Complex harmonic spatial similarity')]:
            ax.plot(stations,[r[key] for r in selected],'o-',label=label)
        ax.set(title=f'Surge vs Pitch: {suffix}',xlabel='Volume station x/D',ylabel='Similarity (0–1)',ylim=(0,1.03),xticks=stations)
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('Similarity does not establish forcing coherence; inspect absolute response and prediction scores')
    save(fig,out,'04_surge_pitch_similarity')
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,key,title in [(axes[0],'moving_resolved_fraction_in_static_subspace','Moving resolved energy'),
                         (axes[1],'moving_phase_fraction_in_static_subspace','Moving resolved phase-locked energy')]:
        values=np.array([[next(r[key] for r in static_rows if r['station_D']==s and r['case']==c and r['static_resolved_target']==.9) for s in stations] for c in MOVING])*100
        im=ax.imshow(values,vmin=0,vmax=100,cmap='viridis',aspect='auto')
        for i in range(4):
            for j in range(5):
                label=f'{values[i,j]:.1f}%'
                if key=='moving_phase_fraction_in_static_subspace':
                    label+=f'\nCV={data[stations[j]][MOVING[i]]["cv"]:.2f}'
                ax.text(j,i,label,ha='center',va='center',fontsize=9,color='white' if values[i,j]<55 else 'black')
        dims=[next(r['static_subspace_dimension'] for r in static_rows if r['station_D']==s and r['static_resolved_target']==.9) for s in stations]
        ax.set(xticks=range(5),xticklabels=[f'{s:g}D\nk={int(k)}' for s,k in zip(stations,dims)],yticks=range(4),yticklabels=[LABELS[c] for c in MOVING],title=title)
    fig.colorbar(im,ax=axes,label='Fraction lying in Static-90% subspace (%)',shrink=.8)
    fig.suptitle('Static covariance eigenvectors within the 100-mode span; structural overlap, not causal inheritance')
    save(fig,out,'05_static_subspace_overlap')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();run(args.root,args.output)
