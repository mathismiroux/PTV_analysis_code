"""Compare common-support POD energy, spectra, and coefficient phase partitions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CASES = ('Static', 'SurgeLF', 'SurgeHF', 'PitchLF', 'PitchHF')
COLORS = dict(zip(CASES, ('black', '#2f6bff', '#ff2f6b', '#00a676', '#f28e2b')))
LABELS = dict(zip(CASES, ('Static', 'Surge LF', 'Surge HF', 'Pitch LF', 'Pitch HF')))


def phase_partition(t, a, frequency, bins=32):
    """Count-weighted ANOVA on complete saved coefficients, without refilling gaps."""
    t, a = np.asarray(t, float), np.asarray(a, float)
    if a.ndim != 2 or t.shape != (len(a),) or not np.isfinite(a).all() or not np.isfinite(t).all():
        raise ValueError('Require finite time and coefficient arrays')
    if frequency <= 0 or bins < 2 or np.any(np.diff(t) <= 0):
        raise ValueError('Invalid phase settings or times')
    cycles = np.floor(t * frequency).astype(int)
    phase_bin = np.minimum((np.mod(t * frequency, 1) * bins).astype(int), bins-1)
    counts = np.bincount(phase_bin, minlength=bins)
    if np.any(counts == 0):
        raise ValueError('Empty phase bin')
    sums = np.zeros((bins, a.shape[1]))
    np.add.at(sums, phase_bin, a)
    means = sums / counts[:, None]
    centered = a-a.mean(axis=0)
    coherent = means[phase_bin]-a.mean(axis=0)
    residual = a-means[phase_bin]
    total = np.mean(centered**2, axis=0)/2
    coh = np.mean(coherent**2, axis=0)/2
    res = np.mean(residual**2, axis=0)/2
    if not np.allclose(total, coh+res, rtol=1e-10, atol=1e-13):
        raise ValueError('Phase energy closure failed')
    phase_error = np.zeros(a.shape[1]); mean_error = phase_error.copy()
    for cycle in np.unique(cycles):
        held = cycles == cycle
        hc = np.bincount(phase_bin[held], minlength=bins)
        hs = np.zeros_like(sums); np.add.at(hs, phase_bin[held], a[held])
        if np.any(counts-hc == 0):
            raise ValueError('Empty training phase bin')
        prediction = ((sums-hs)/(counts-hc)[:, None])[phase_bin[held]]
        baseline = a[~held].mean(axis=0)
        phase_error += np.sum((a[held]-prediction)**2, axis=0)
        mean_error += np.sum((a[held]-baseline)**2, axis=0)
    return dict(total=total, coherent=coh, residual=res,
                phase_fraction=np.divide(coh,total,out=np.zeros_like(coh),where=total>0),
                cv_score=1-np.divide(phase_error,mean_error,out=np.full_like(mean_error,np.nan),where=mean_error>0),
                phase_means=means, phase_counts=counts,
                cv_phase_error=phase_error/len(t), cv_mean_error=mean_error/len(t))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def save(fig, output, name):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(output/f'{name}.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def run(root, output, stations=(1., 2.25, 3.5, 4.75), bins=32,
        pod_subfolder='pod_common_valid80_modes100', spectra_subfolder='modal_spectra_common100'):
    if output.exists():
        raise FileExistsError(output)
    data = {}; mode_rows = []; capture_rows = []; checks = []
    for station in stations:
        reference = None
        reference_policy = None
        for case in CASES:
            source = root/f'{case}_{station:g}D'/pod_subfolder/'pod.h5'
            with h5py.File(source) as f:
                meta = json.loads(f.attrs['metadata_json'])
                t = f['t'][:]; a = f['temporal_coefficients'][:].astype(float)
                fractions = f['energy_fraction'][:]
                support = [f[k][:] for k in ('x','y','z','support','spatial_weight')]
                eigen = f['eigenvalue'][:]
                numerical_residual = f['relative_eigen_residual'][:]
            if reference is None:
                reference = support
                reference_policy = {k:meta[k] for k in ('min_valid_fraction','missing_policy','exclude_filled','zero_invalid','spatial_weighting','time_weighting')}
            elif any(not np.array_equal(x,y) for x,y in zip(reference,support)):
                raise ValueError(f'Nonidentical support or weights: {source}')
            if any(meta[k] != v for k,v in reference_policy.items()):
                raise ValueError(f'Incompatible POD policy: {source}')
            if meta['time_weighting'] != 'equal snapshot weights' or a.shape[1] != 100:
                raise ValueError(f'Unexpected POD convention: {source}')
            total = np.var(a, axis=0)/2
            if not np.allclose(total, eigen/2, rtol=2e-5, atol=1e-10):
                raise ValueError(f'Coefficient variance disagrees with eigenvalues: {source}')
            with h5py.File(source.parent/spectra_subfolder/'modal_spectra.h5') as f:
                spectral_meta = json.loads(f.attrs['metadata_json'])
                if not np.allclose(f['variance'][:]/2,total,rtol=2e-5,atol=1e-10):
                    raise ValueError('Saved spectra mismatch')
                freq = f['welch_frequency'][:]; psd = f['welch'][:]
            d = dict(fractions=fractions, total=total, full=meta['total_fluctuation_energy'],
                     frequency=freq, psd=psd, metadata=meta)
            frequency = None if case == 'Static' else (2. if case.endswith('LF') else 5.)
            if frequency is not None:
                d.update(phase_partition(t,a,frequency,bins))
                for n in (2,5,10,100):
                    capture_rows.append(dict(case=case,station_D=station,modes=n,
                        coherent_energy=float(d['coherent'][:n].sum()),
                        fraction_of_resolved_coherent=float(d['coherent'][:n].sum()/d['coherent'].sum()),
                        fraction_of_full_pod_energy=float(d['coherent'][:n].sum()/d['full']),
                        resolved_cv_score=float(1-d['cv_phase_error'][:n].sum()/d['cv_mean_error'][:n].sum())))
            for j in range(len(total)):
                mode_rows.append(dict(case=case,station_D=station,mode=j+1,
                    energy=float(total[j]),fraction_of_full_pod=float(fractions[j]),
                    cumulative_fraction=float(fractions[:j+1].sum()),
                    coherent_energy=float(d['coherent'][j]) if frequency else None,
                    residual_energy=float(d['residual'][j]) if frequency else None,
                    phase_fraction=float(d['phase_fraction'][j]) if frequency else None,
                    cv_predictive_score=float(d['cv_score'][j]) if frequency else None,
                    relative_eigen_residual=float(numerical_residual[j])))
            checks.append(dict(case=case,station_D=station,source=str(source),
                source_size=source.stat().st_size,source_mtime_ns=source.stat().st_mtime_ns,
                support_voxels=int(support[3].sum()),spatial_coverage=meta['spatial_coverage'],
                saved_fraction=float(fractions.sum()),samples=len(t),frequency_hz=frequency,
                phase_offset=0,welch_segments=spectral_meta['welch_segments'],
                welch_bin_spacing_hz=spectral_meta['welch_bin_spacing_hz'],
                max_energy_closure_error=float(np.max(np.abs(d['total']-d['coherent']-d['residual']))) if frequency else None))
            data[station,case] = d
    output.mkdir(parents=True)
    write_csv(output/'modal_phase_energy.csv',mode_rows)
    write_csv(output/'coherent_capture.csv',capture_rows)
    (output/'manifest.json').write_text(json.dumps(dict(phase_bins=bins,checks=checks,
        pod_subfolder=pod_subfolder,spectra_subfolder=spectra_subfolder,
        convention='Original common support and mean-filled POD coefficients; equal snapshot and observed phase-count weights; no new imputation; 100 saved modes only'),indent=2))
    with h5py.File(output/'phase_coefficients.h5','w') as f:
        for (station,case),d in data.items():
            if case != 'Static':
                g=f.create_group(f'{case}_{station:g}D')
                for k in ('phase_means','phase_counts','total','coherent','residual','cv_phase_error','cv_mean_error'):
                    g[k]=d[k]
    plot(data,output,stations)


def plot(data, output, stations):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axs=plt.subplots(2,len(stations),figsize=(4*len(stations),6.6),layout='constrained')
    for col,station in enumerate(stations):
        for case in CASES:
            d=data[station,case]
            axs[0,col].plot(np.arange(1,101),100*np.cumsum(d['fractions']),color=COLORS[case],label=LABELS[case])
            # Sum of leading-pair coefficient PSDs: basis-rotation invariant within the pair.
            axs[1,col].semilogy(d['frequency'],.5*d['psd'][:,:2].sum(axis=1),color=COLORS[case])
        axs[0,col].set(xscale='log',xlim=(1,100),ylim=(0,100),xlabel='Number of modes',title=f'{station:g}D volume')
        axs[0,col].set_xticks([1,2,5,10,20,50,100],labels=['1','2','5','10','20','50','100'])
        axs[1,col].set(xlim=(0,8.5),ylim=(1e-6,1),xlabel='Frequency (Hz)')
        for x in (2,5):
            axs[1,col].axvline(x,color='.6',ls=':',lw=.8)
            axs[1,col].text(x,.7,f'{x} Hz',ha='center',fontsize=8,color='.4')
        for row in range(2): axs[row,col].grid(alpha=.18)
    axs[0,0].set_ylabel('Cumulative / total POD energy (%)')
    axs[1,0].set_ylabel('Modes 1–2 energy PSD\n(m² s⁻² Hz⁻¹)')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=5,frameon=False)
    save(fig,output,'01_modal_energy_frequency')
    moving=('SurgeLF','PitchLF','SurgeHF','PitchHF')
    fig,axs=plt.subplots(4,len(stations),figsize=(4*len(stations),7),layout='constrained',sharex=True,sharey=True)
    for row,case in enumerate(moving):
        for col,station in enumerate(stations):
            vals=100*data[station,case]['phase_fraction']
            ax=axs[row,col]
            artist=ax.pcolormesh(np.arange(.5,101),[0,1],vals[None,:],vmin=0,vmax=100,cmap='viridis',rasterized=True)
            ax.set_xscale('log')
            ax.set_xlim(.5,100.5)
            ax.set_yticks([])
            ax.set_xticks([1,2,5,10,20,50,100],labels=['1','2','5','10','20','50','100'])
            if row==0: ax.set_title(f'{station:g}D volume')
            if col==0: ax.set_ylabel(LABELS[case])
            if row==3: ax.set_xlabel('POD mode (log scale)')
    fig.colorbar(artist,ax=axs,label='Phase-locked / individual-mode energy (%)',shrink=.8)
    save(fig,output,'02_phase_fraction_by_mode')
    fig,axs=plt.subplots(2,4,figsize=(13,6.2),layout='constrained',sharex=True,sharey='row')
    styles=[(2,'#0072B2','o'),(5,'#D55E00','s'),(10,'#009E73','^'),(100,'.35','d')]
    coherent_limit=max(40.,5*np.ceil(max(100*data[s,c]['coherent'].sum()/data[s,c]['full']
        for s in stations for c in moving)/5))
    for col,case in enumerate(moving):
        for n,color,marker in styles:
            values=[data[s,case] for s in stations]
            label=f'Modes 1–{n}' if n<100 else 'All 100 saved'
            axs[0,col].plot(stations,[100*d['coherent'][:n].sum()/d['coherent'].sum() for d in values],color=color,marker=marker,label=label)
            axs[1,col].plot(stations,[100*d['coherent'][:n].sum()/d['full'] for d in values],color=color,marker=marker)
        axs[0,col].set(title=LABELS[case],ylim=(0,104))
        axs[1,col].set(xlabel='Volume station x/D',ylim=(0,coherent_limit),xticks=stations)
        for row in range(2): axs[row,col].grid(alpha=.2)
    axs[0,0].set_ylabel('Captured / resolved\nphase-locked energy (%)')
    axs[1,0].set_ylabel('Captured phase-locked /\ntotal POD energy (%)')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
    save(fig,output,'03_coherent_energy_capture')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase-bins',type=int,default=32)
    parser.add_argument('--pod-subfolder',default='pod_common_valid80_modes100')
    parser.add_argument('--spectra-subfolder',default='modal_spectra_common100')
    args=parser.parse_args()
    run(args.root,args.output,bins=args.phase_bins,pod_subfolder=args.pod_subfolder,
        spectra_subfolder=args.spectra_subfolder)
