"""Audit saved pooled POD and render the final manuscript figures.

Run from repository root:
python scripts/finalize_pooled_pod_section.py --output artifacts/pod_final_review_20261122
No raw velocity processing or POD fitting is repeated. Existing outputs are protected.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_modal_phase_energy import CASES, COLORS, LABELS, phase_partition
from scripts.compare_pod_pair import fit_pair
from scripts.plot_lf_pair_structure import component_moments, phase_interpolate
from ptv_flow.pod_spectra import calculate_spectra

STATIONS = (1., 2.25, 3.5, 4.75)
MOVING = ('SurgeLF', 'PitchLF', 'SurgeHF', 'PitchHF')


def csv_write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=h.hexdigest())


def independent_partition(t, a, frequency):
    """Independent group-by implementation and explicit held-cycle prediction."""
    bins = np.floor((t*frequency % 1)*32).astype(int)
    cycles = np.floor(t*frequency).astype(int)
    mean = a.mean(0)
    means = np.stack([a[bins == b].mean(0) for b in range(32)])
    counts = np.bincount(bins, minlength=32)
    coherent = ((means-mean)**2 * (counts/len(t))[:, None]).sum(0)/2
    residual = sum(((a[bins == b]-means[b])**2).sum(0) for b in range(32))/len(t)/2
    pe, be = np.zeros(a.shape[1]), np.zeros(a.shape[1])
    for cycle in np.unique(cycles):
        held = cycles == cycle
        training = np.stack([a[(bins == b) & ~held].mean(0) for b in range(32)])
        pe += ((a[held]-training[bins[held]])**2).sum(0)
        be += ((a[held]-a[~held].mean(0))**2).sum(0)
    return coherent, residual, 1-pe.sum()/be.sum(), counts


def load_and_audit(root, old, out):
    data, rows, checks, provenance = {}, [], [], []
    old_rows = list(csv.DictReader((old/'supporting/modal_phase_energy.csv').open()))
    old_modes = {(float(r['station_D']), r['case'], int(r['mode'])): r for r in old_rows}
    old_pairs = {(float(r['station_D']), r['case']): r for r in
                 csv.DictReader((old/'supporting/pair_summary.csv').open())}
    for station in STATIONS:
        path = root/f'volume_{station:g}D/pod.h5'
        print(f'Auditing {station:g}D', flush=True)
        provenance.append(fingerprint(path))
        with h5py.File(path) as f:
            meta = json.loads(f.attrs['metadata_json'])
            assert set(f['cases']) == set(CASES)
            assert meta['settings']['min_valid_fraction'] == .5
            assert meta['saved_modes'] == 100
            weights, support = f['spatial_weight'][:], f['support'][:].astype(bool)
            np.testing.assert_allclose(weights.sum(), 1, atol=1e-12)
            assert np.array_equal(weights > 0, support)
            gram = np.zeros((100, 100))
            first = []
            for comp in 'uvw':
                m = f['mode_'+comp][:]
                ms = m[:, support]
                assert np.isfinite(ms).all()
                gram += (ms*weights[support]) @ ms.T
                first.append(m[:2])
            np.testing.assert_allclose(gram, np.eye(100), atol=1e-8)
            modes = np.stack(first)
            coords = {c: f[c][:]/1200 for c in 'xyz'}
            residual = f['relative_eigen_residual'][:]
            variances, fulls = [], []
            for case in CASES:
                g = f['cases/'+case]
                cm = json.loads(g.attrs['metadata_json'])
                a, t = g['temporal_coefficients'][:], g['t'][:]
                assert a.shape == (4000, 100)
                assert cm['case_weight'] == .2
                assert np.nanmin(g['valid_fraction'][:][support]) >= .5
                energy = np.var(a, axis=0, ddof=0)/2
                full = cm['total_fluctuation_energy']
                np.testing.assert_allclose(energy, g['modal_variance'][:]/2, rtol=1e-8, atol=1e-12)
                np.testing.assert_allclose(energy/full, g['energy_fraction'][:], rtol=1e-8, atol=1e-12)
                np.testing.assert_allclose(energy.sum()+cm['residual_energy'], full, rtol=2e-7)
                np.testing.assert_allclose(a.T@a/len(a), g['coefficient_covariance'][:], atol=1e-12)
                for j in range(100):
                    np.testing.assert_allclose(energy[j], float(old_modes[station,case,j+1]['energy']), rtol=1e-10, atol=1e-13)
                spectra = calculate_spectra(t, a)
                spath = path.parent/f'cases/{case}/spectra/modal_spectra.h5'
                with h5py.File(spath) as sf:
                    np.testing.assert_allclose(spectra['welch'], sf['welch'][:], rtol=1e-10, atol=1e-13)
                    np.testing.assert_allclose(spectra['frequency'], sf['frequency'][:], rtol=1e-12)
                df = spectra['frequency'][1]-spectra['frequency'][0]
                np.testing.assert_allclose(spectra['rectangular'].sum(0)*df, energy*2, rtol=1e-10, atol=1e-12)
                d = dict(a=a,t=t,energy=energy,full=full,spectra=spectra,
                         modes=modes,weights=weights,coords=coords,meta=meta)
                row = dict(station_D=station, case=case, pair_total_pct=100*energy[:2].sum()/full,
                           saved_total_pct=100*energy.sum()/full, coherent100_full_pct='',
                           pair_coherent_resolved_pct='',pair34_coherent_resolved_pct='',cv100='',
                           top_coherent_modes='',phase_difference_deg='',r2_mode1='',r2_mode2='',
                           pair_u_pct='',pair_v_pct='',pair_w_pct='')
                closure = 0.
                if case != 'Static':
                    freq = 2 if case.endswith('LF') else 5
                    partition = phase_partition(t,a,freq)
                    coh,res,cv,counts = independent_partition(t,a,freq)
                    np.testing.assert_allclose(coh,partition['coherent'],rtol=1e-10,atol=1e-13)
                    np.testing.assert_allclose(res,partition['residual'],rtol=1e-10,atol=1e-13)
                    np.testing.assert_allclose(energy,coh+res,rtol=1e-10,atol=1e-13)
                    np.testing.assert_allclose(cv,1-partition['cv_phase_error'].sum()/partition['cv_mean_error'].sum(),atol=1e-12)
                    for j in range(100):
                        np.testing.assert_allclose(coh[j],float(old_modes[station,case,j+1]['coherent_energy']),rtol=1e-10,atol=1e-13)
                    closure=float(np.max(abs(energy-coh-res)))
                    d.update(partition)
                    d['phase_centered'] = partition['phase_means']-a.mean(0)
                    row.update(coherent100_full_pct=100*coh.sum()/full,
                               pair_coherent_resolved_pct=100*coh[:2].sum()/coh.sum(),
                               pair34_coherent_resolved_pct=100*coh[2:4].sum()/coh.sum(),cv100=cv,
                               top_coherent_modes=','.join(str(j+1) for j in np.argsort(coh)[::-1][:5]))
                    if case.endswith('LF'):
                        beta,var,r2,phase,delta = fit_pair(t,a[:,:2],2.)
                        theta=2*np.pi*2*t
                        fit=np.column_stack((np.ones(len(t)),np.cos(theta),np.sin(theta)))@beta
                        # Verify the stated explained variance independently.
                        np.testing.assert_allclose(r2,1-((a[:,:2]-fit)**2).sum(0)/((a[:,:2]-a[:,:2].mean(0))**2).sum(0),atol=1e-12)
                        pc=d['phase_centered'][:,:2]
                        cov=(pc.T*(counts/len(t)))@pc
                        moment=component_moments(modes,weights,cov)
                        np.testing.assert_allclose(np.trace(moment)/2,coh[:2].sum(),rtol=1e-10)
                        shares=np.diag(moment)/np.trace(moment)*100
                        d.update(beta=beta,var=var,r2=r2,delta=delta)
                        row.update(phase_difference_deg=delta,r2_mode1=r2[0],r2_mode2=r2[1],
                                   pair_u_pct=shares[0],pair_v_pct=shares[1],pair_w_pct=shares[2])
                        if (station,case) in old_pairs:
                            op=old_pairs[station,case]
                            for key,value in [('phase_difference_degrees',delta),('mode1_harmonic_r2',r2[0]),('mode2_harmonic_r2',r2[1])]:
                                np.testing.assert_allclose(value,float(op[key]),atol=1e-10)
                            for comp,value in zip('uvw',shares):
                                np.testing.assert_allclose(value/100,float(op[f'coherent_{comp}_share']),atol=1e-10)
                data[station,case]=d
                rows.append(row)
                variances.append(2*energy); fulls.append(full)
                checks.append(dict(station_D=station,case=case,source=cm['source'],raw_source_available=Path(cm['source']).exists(),
                                   weighted_gram_max_error=float(abs(gram-np.eye(100)).max()),
                                   coefficient_mean_max=float(abs(a.mean(0)).max()),phase_closure_error=closure,
                                   max_residual_first4=float(residual[:4].max()),max_residual_first20=float(residual[:20].max()),
                                   max_residual_all100=float(residual.max()),spatial_coverage=meta['spatial_coverage'],
                                   min_valid_fraction=float(np.nanmin(g['valid_fraction'][:][support])),
                                   welch_segments=spectra['welch_segments'],welch_segment_samples=spectra['welch_segment_samples']))
            np.testing.assert_allclose(np.mean(variances,0),f['eigenvalue'][:],rtol=1e-8,atol=1e-12)
            np.testing.assert_allclose(np.mean(fulls),meta['total_fluctuation_energy'],rtol=1e-7)
    csv_write(out/'verified_values.csv',rows)
    (out/'verification.json').write_text(json.dumps(dict(checks=checks,sources=provenance),indent=2))
    return data,rows


def save(fig, out, name):
    for ext in ('pdf','png'):
        fig.savefig(out/f'{name}.{ext}',dpi=240,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


def render(data, out):
    plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,
                        'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
                        'axes.spines.top':False,'axes.spines.right':False,
                        'pdf.fonttype':42,'lines.linewidth':1.3})
    fig=plt.figure(figsize=(7.2,7.0),layout='constrained')
    gs=fig.add_gridspec(3,4,height_ratios=[1,1,1.15])
    for col,s in enumerate(STATIONS):
        ax=fig.add_subplot(gs[0,col]); ps=fig.add_subplot(gs[1,col])
        for c in CASES:
            d=data[s,c]
            ax.plot(np.arange(1,101),100*np.cumsum(d['energy'])/d['full'],color=COLORS[c])
            ps.semilogy(d['spectra']['welch_frequency'],d['spectra']['welch'][:,:2].sum(1)/2,color=COLORS[c])
        ax.set(xscale='log',xlim=(1,100),ylim=(0,100),title=f'({chr(97+col)}) {s:g}D',xlabel='Number of modes')
        ax.set_xticks([1,2,10,100],['1','2','10','100'])
        ps.set(xlim=(0,8),ylim=(1e-6,1),title=f'({chr(101+col)}) Modes 1–2',xlabel='Frequency (Hz)')
        ps.set_xticks([0,2,5,8])
        for hz in (2,5): ps.axvline(hz,color='.5',ls=':',lw=.7)
        if col==0:
            ax.set_ylabel('Cumulative / full energy (%)')
            ps.set_ylabel('Energy PSD\n(m² s⁻² Hz⁻¹)')
        else:
            ax.set_yticklabels([]);ps.set_yticklabels([])
        ax.grid(alpha=.15);ps.grid(alpha=.15)
    ax=fig.add_subplot(gs[2,:2])
    for c in ('SurgeHF','PitchHF'):
        d=data[1.,c]
        for pair,style in (([0,1],'--'),([2,3],'-')):
            ax.semilogy(d['spectra']['welch_frequency'],d['spectra']['welch'][:,pair].sum(1)/2,
                        color=COLORS[c],ls=style,label=f'{LABELS[c]}, {pair[0]+1}–{pair[1]+1}')
    ax.axvline(5,color='.5',ls=':',lw=.8)
    ax.set(xlim=(0,8),ylim=(1e-6,1),xlabel='Frequency (Hz)',ylabel='Energy PSD (m² s⁻² Hz⁻¹)',title='(i) 1D: HF pair comparison')
    ax.legend(frameon=False,loc='lower left',fontsize=6.5,ncol=2)
    ax.grid(alpha=.15)
    ax=fig.add_subplot(gs[2,2:])
    for k,c in enumerate(MOVING):
        d=data[1.,c]
        ax.bar(np.arange(1,7)+(k-1.5)*.18,100*d['coherent'][:6]/d['full'],width=.18,color=COLORS[c])
    ax.set(xticks=np.arange(1,7),xlabel='Shared mode',ylabel='Coherent / full energy (%)',title='(j) 1D: coherent contribution by mode')
    ax.grid(axis='y',alpha=.15)
    fig.legend([Line2D([],[],color=COLORS[c]) for c in CASES],[LABELS[c] for c in CASES],
               loc='outside upper center',ncol=5,frameon=False)
    save(fig,out,'figure_A_energy_frequency')

    fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained')
    for c in MOVING:
        ds=[data[s,c] for s in STATIONS]
        if c.endswith('LF'):
            axs[0].plot(STATIONS,[100*d['coherent'][:2].sum()/d['coherent'].sum() for d in ds],'-o',ms=3,color=COLORS[c],label=LABELS[c])
        axs[1].plot(STATIONS,[100*d['coherent'].sum()/d['full'] for d in ds],'-o',ms=3,color=COLORS[c],label=LABELS[c])
    axs[0].set(title='(a) LF leading-pair concentration',ylabel='Pair / resolved coherent energy (%)',ylim=(0,100))
    axs[1].set(title='(b) Resolved coherent contribution',ylabel='Coherent / full energy (%)',ylim=(0,50))
    for ax in axs:
        ax.set(xlabel='Volume station x/D',xticks=STATIONS)
        ax.legend(frameon=False,fontsize=7,ncol=2);ax.grid(alpha=.15)
    save(fig,out,'figure_B_coherent_energy')

    fig=plt.figure(figsize=(7.2,7.2),layout='constrained')
    gs=fig.add_gridspec(4,4,height_ratios=[1,1,.9,.9])
    theta=np.linspace(0,2*np.pi,361)
    for k,(s,c) in enumerate([(s,c) for s in (2.25,3.5) for c in ('SurgeLF','PitchLF')]):
        d=data[s,c];ax=fig.add_subplot(gs[k//2,2*(k%2):2*(k%2)+2])
        for j,color in enumerate(('#0072B2','#D55E00')):
            ax.plot((np.arange(32)+.5)*360/32,d['phase_centered'][:,j]/np.sqrt(d['var'][j]),color=color)
            fitted=d['beta'][0,j]-d['a'][:,j].mean()+np.cos(theta)*d['beta'][1,j]+np.sin(theta)*d['beta'][2,j]
            ax.plot(np.degrees(theta),fitted/np.sqrt(d['var'][j]),ls='--',color=color)
        ax.set(title=f'({chr(97+k)}) {LABELS[c]}, {s:g}D; Δφ = {d["delta"]:.1f}°',
               xlabel='Recording phase (°)',ylabel='Coefficient / RMS',xlim=(0,360),ylim=(-1.65,1.65),xticks=[0,90,180,270,360])
        ax.grid(alpha=.15)
    handles=[Line2D([],[],color=col,ls=ls) for col,ls in [('#0072B2','-'),('#0072B2','--'),('#D55E00','-'),('#D55E00','--')]]
    fig.legend(handles,['Mode 1: phase mean','Mode 1: harmonic fit','Mode 2: phase mean','Mode 2: harmonic fit'],
               ncol=2,loc='outside upper center',frameon=False)
    recons={}
    with h5py.File(out/'reconstructions.h5','w') as dst:
        for c in ('SurgeLF','PitchLF'):
            d=data[2.25,c]
            # One declared recording-phase convention; no case-specific phase alignment.
            coef=phase_interpolate(d['phase_centered'][:,:2],[0.,90.])
            fields=np.einsum('pm,cmzyx->pczyx',coef,d['modes'])
            iz=int(np.argmin(abs(d['coords']['z'])))
            fields[:,:,~(d['weights']>0)]=np.nan
            recons[c]=fields[:,:2,iz]
            g=dst.create_group(c)
            g['fields']=fields;g['coefficients']=coef;g['support']=d['weights']>0
            for axis in 'xyz':g[axis+'_D']=d['coords'][axis]
            g['phase_degrees']=[0.,90.]
            g.attrs['z_slice_D']=d['coords']['z'][iz]
            g.attrs['phase_convention']='2*pi*2*t; zero offset for both records; no physical synchronisation inferred'
    vmax=max(float(np.nanmax(abs(r))) for r in recons.values())
    vmax=np.ceil(vmax*10)/10
    bottom=[]
    for row,c in enumerate(('SurgeLF','PitchLF')):
        d=data[2.25,c];xy=d['coords']
        for col,(phase,component) in enumerate(((0,0),(0,1),(1,0),(1,1))):
            ax=fig.add_subplot(gs[2+row,col]);bottom.append(ax)
            art=ax.pcolormesh(xy['x'],xy['y'],recons[c][phase,component],cmap='RdBu_r',vmin=-vmax,vmax=vmax,shading='auto',rasterized=True)
            ax.set(aspect='equal',xlabel='x/D',title=f'({chr(101+row*4+col)}) {"uv"[component]}, {phase*90}°',ylim=(-.1,.7))
            ax.set_facecolor('#e3e3e3')
            ax.set_xticks([2,2.5])
            if col==0:ax.set_ylabel(f'{LABELS[c]}\ny/D')
            else:ax.set_yticklabels([])
    fig.colorbar(art,ax=bottom,orientation='horizontal',fraction=.07,pad=.03,label='Phase-conditioned pair fluctuation (m s⁻¹)',shrink=.8)
    save(fig,out,'figure_C_pair_organisation')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('outputs/pooled_pod_valid50_modes100'))
    p.add_argument('--previous',type=Path,default=Path('outputs/pooled_pod_figures_10_13'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    data,rows=load_and_audit(args.root,args.previous,args.output)
    render(data,args.output)
    provenance={'script':fingerprint(Path(__file__)), 'stations':STATIONS,
                'dependencies':[fingerprint(Path(q)) for q in ('scripts/plot_modal_phase_energy.py','scripts/compare_pod_pair.py',
                 'scripts/plot_lf_pair_structure.py','ptv_flow/pod_spectra.py','ptv_flow/pooled_pod.py')],
                'purpose':'Recompute derived statistics from saved POD; preserve all prior outputs; no new POD fit'}
    (args.output/'reproduction.json').write_text(json.dumps(provenance,indent=2))
    print(f'Verified {len(rows)} case/station datasets; figures saved to {args.output}',flush=True)


if __name__=='__main__':
    main()
