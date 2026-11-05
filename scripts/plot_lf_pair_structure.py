"""Spatial organization of LF POD pairs, on the existing common support."""
from pathlib import Path
import argparse
import json
import sys

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_pod_pair import fit_pair, weighted_gram
from scripts.plot_modal_phase_energy import phase_partition, write_csv, save


def component_moments(modes, weights, coefficient_covariance):
    """Spatially average local component products, including pair cross terms."""
    keep = weights > 0
    m = modes[:, :, keep]
    return np.einsum('civ,djv,ij,v->cd', m, m, coefficient_covariance, weights[keep])


def harmonic_fields(modes, beta):
    return np.einsum('km,cmzyx->kczyx', beta[1:], modes)


def phase_interpolate(means, degrees):
    n = len(means)
    centers = (np.arange(n)+.5)*360/n
    return np.column_stack([np.interp(degrees, centers, means[:,j], period=360) for j in range(means.shape[1])])


def load(root, station, case, pod_subfolder='pod_common_valid80_modes100', *, source_path=None):
    source=Path(source_path) if source_path is not None else root/f'{case}_{station:g}D'/pod_subfolder/'pod.h5'
    with h5py.File(source) as f:
        modes=np.stack([f['mode_'+c][:2].astype(float) for c in 'uvw'])
        weights=f['spatial_weight'][:].astype(float)
        coords={c:f[c][:].astype(float)/1200 for c in 'xyz'}
        t=f['t'][:].astype(float); a=f['temporal_coefficients'][:].astype(float)
        fractions=f['energy_fraction'][:]
        meta=json.loads(f.attrs['metadata_json'])
    gram,cgram=weighted_gram(modes,weights)
    if not np.allclose(gram,np.eye(2),atol=2e-5):
        raise ValueError('Spatial pair is not orthonormal')
    beta,var,r2,phases,delta=fit_pair(t,a[:,:2],2.)
    partition=phase_partition(t,a,2.)
    phase_means=partition['phase_means'][:,:2]-a[:,:2].mean(axis=0)
    cov=np.einsum('pi,pj,p->ij',phase_means,phase_means,partition['phase_counts']/len(t))
    moments=component_moments(modes,weights,cov)
    if not np.isclose(np.trace(moments)/2,partition['coherent'][:2].sum(),rtol=2e-5):
        raise ValueError('Spatial reconstruction and coefficient energy disagree')
    # Two harmonic spatial fields, with their volume-weighted rank test.
    harmonic=harmonic_fields(modes,beta)
    harmonic_gram=beta[1:]@gram@beta[1:].T
    eig=np.linalg.eigvalsh(harmonic_gram)
    phase2=np.arange(0,360,90.)
    pc=phase_interpolate(phase_means,phase2)
    recon=np.einsum('pm,cmzyx->pczyx',pc,modes)
    iz=int(np.argmin(abs(coords['z']))); iy=int(np.argmin(abs(coords['y']-.2)))
    halves=[]
    for selection in (t<t[0]+5,t>=t[0]+5):
        _,_,rr,_,dd=fit_pair(t[selection],a[selection,:2],2.)
        halves.append(dict(phase_difference_degrees=dd,quadrature_error_degrees=abs(abs(dd)-90),r2=rr.tolist()))
    stat=dict(case=case,station_D=station,
        pair_total_fraction=float(fractions[:2].sum()),
        pair_coherent_capture=float(partition['coherent'][:2].sum()/partition['coherent'].sum()),
        pair_coherent_full_energy_fraction=float(partition['coherent'][:2].sum()/meta['total_fluctuation_energy']),
        mode1_harmonic_r2=float(r2[0]),mode2_harmonic_r2=float(r2[1]),
        phase_difference_degrees=delta,quadrature_error_degrees=abs(abs(delta)-90),
        harmonic_spatial_axis_ratio=float(np.sqrt(max(eig[0],0)/eig[1])),
        spatial_gram_error=float(np.max(abs(gram-np.eye(2)))),
        coherent_u_share=float(moments[0,0]/np.trace(moments)),
        coherent_v_share=float(moments[1,1]/np.trace(moments)),
        coherent_w_share=float(moments[2,2]/np.trace(moments)),
        coherent_uv_alignment=float(moments[0,1]/np.sqrt(moments[0,0]*moments[1,1])),
        coherent_uw_alignment=float(moments[0,2]/np.sqrt(moments[0,0]*moments[2,2])),
        z_slice_D=float(coords['z'][iz]),y_slice_D=float(coords['y'][iy]),
        xy_slice_coverage=float(np.mean(weights[iz]>0)),xz_slice_coverage=float(np.mean(weights[:,iy]>0)),
        spatial_coverage=meta.get('spatial_coverage',float(np.mean(weights>0))))
    return dict(source=source,modes=modes,weights=weights,coords=coords,t=t,a=a[:,:2],
                beta=beta,var=var,phase_means=phase_means,phase_counts=partition['phase_counts'],
                harmonic=harmonic,recon=recon,iz=iz,iy=iy,stat=stat,halves=halves,
                moments=moments,metadata=meta)


def maps(ax,x,y,field,limit,label=None):
    art=ax.pcolormesh(x,y,field,shading='auto',cmap='RdBu_r',vmin=-limit,vmax=limit,rasterized=True)
    ax.set_aspect('equal'); ax.set_facecolor('#eeeeee')
    ax.set_xlabel('x/D')
    if label: ax.set_ylabel(label)
    return art


def figures(data,out,pitch_only=False,*,primary_only=False,shared_basis=False):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    # Modes scaled by their original coefficient RMS, so colors have velocity units.
    scaled=[d['modes']*np.sqrt(d['var'])[None,:,None,None,None] for d in data]
    limit=max(np.nanmax(abs(m)) for m in scaled)
    supported_y=np.concatenate([d['coords']['y'][np.any(d['weights'][d['iz']]>0,axis=1)] for d in data])
    ylimits=(supported_y.min()-.02,supported_y.max()+.02)
    if pitch_only:
        selected=[i for i,d in enumerate(data) if d['stat']['case']=='PitchLF']
        data=[data[i] for i in selected]
        scaled=[scaled[i] for i in selected]
    for plane in (('xy',) if pitch_only or primary_only else ('xy','xz')):
        fig,axs=plt.subplots(len(data),6,squeeze=False,
            figsize=(16,max(3.9,len(data)*(1.75 if plane=='xy' else 2.5))),layout='constrained')
        for row,(d,m) in enumerate(zip(data,scaled)):
            c=d['coords']; fields=m[:,:,d['iz']] if plane=='xy' else m[:,:,:,d['iy'],:]
            vertical=c['y'] if plane=='xy' else c['z']
            for mode in range(2):
                for ic,component in enumerate('uvw'):
                    col=mode*3+ic
                    art=maps(axs[row,col],c['x'],vertical,fields[ic,mode],limit)
                    if plane=='xy': axs[row,col].set_ylim(ylimits)
                    if row==0: axs[row,col].set_title(f'Mode {mode+1}: {component}')
            axs[row,0].set_ylabel(f"{d['stat']['case']} {d['stat']['station_D']:g}D\n{'y/D' if plane=='xy' else 'z/D'}")
        fig.colorbar(art,ax=axs,label='Mode × coefficient RMS (m/s)',shrink=.7)
        fig.suptitle('Shared POD modes × case coefficient RMS; same shapes within each volume. Grey: unsupported.'
                     if shared_basis else 'Original POD modes; arbitrary signs retained. Grey denotes unsupported cells.')
        save(fig,out,f'01_modes_{plane}')
    fig,axs=plt.subplots(2,len(data),squeeze=False,
        figsize=(max(8,3.5*len(data)),6.6),layout='constrained')
    theta=np.linspace(0,2*np.pi,181)
    for col,d in enumerate(data):
        centers=(np.arange(32)+.5)*360/32
        normalized=d['phase_means']/np.sqrt(d['var'])
        fitted=(np.cos(theta)[:,None]*d['beta'][1]+np.sin(theta)[:,None]*d['beta'][2])/np.sqrt(d['var'])
        for j,color in enumerate(('#0072B2','#D55E00')):
            axs[0,col].plot(centers,normalized[:,j],color=color,label=f'Mode {j+1}: phase mean')
            axs[0,col].plot(np.degrees(theta),fitted[:,j],color=color,ls='--',lw=1,label=f'Mode {j+1}: 2 Hz fit')
        original=(d['a']-d['a'].mean(axis=0))/np.sqrt(d['var'])
        axs[1,col].scatter(original[:,0],original[:,1],s=2,color='.7',alpha=.15,rasterized=True)
        axs[1,col].plot(normalized[:,0],normalized[:,1],color='black',lw=1)
        art=axs[1,col].scatter(fitted[:,0],fitted[:,1],c=np.degrees(theta),cmap='twilight',vmin=0,vmax=360,s=8)
        axs[0,col].set(title=f"{d['stat']['case']} {d['stat']['station_D']:g}D",xlabel='Recording phase (°)',ylim=(-2,2),xticks=[0,90,180,270,360])
        axs[1,col].set(xlabel='Mode 1 / RMS',aspect='equal',xlim=(-4,4),ylim=(-4,4))
        axs[1,col].text(.03,.97,f"Δphase = {d['stat']['phase_difference_degrees']:.1f}°",transform=axs[1,col].transAxes,va='top')
    axs[0,0].set_ylabel('Coefficient / RMS');axs[1,0].set_ylabel('Mode 2 / RMS')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=2 if pitch_only else 4,frameon=False)
    fig.colorbar(art,ax=axs[1,:],label='2 Hz fitted cycle phase (°)',shrink=.8)
    save(fig,out,'02_coefficient_relationship')
    if pitch_only or primary_only:
        return
    rlimit=max(np.nanmax(abs(d['recon'][:,:,d['iz']])) for d in data)
    for station in sorted({d['stat']['station_D'] for d in data}):
        selected=[d for d in data if d['stat']['station_D']==station]
        fig,axs=plt.subplots(6,4,figsize=(12,8.5),layout='constrained')
        for case_index,d in enumerate(selected):
            c=d['coords']
            for ic,component in enumerate('uvw'):
                row=case_index*3+ic
                for phase in range(4):
                    art=maps(axs[row,phase],c['x'],c['y'],d['recon'][phase,ic,d['iz']],rlimit)
                    axs[row,phase].set_ylim(ylimits)
                    if row==0: axs[row,phase].set_title(f'Recording phase {phase*90}°')
                axs[row,0].set_ylabel(f"{d['stat']['case']}: {component}\ny/D")
        fig.colorbar(art,ax=axs,label='Phase-conditioned pair fluctuation (m/s)',shrink=.6)
        fig.suptitle(f'{station:g}D volume: modes 1–2; nearest z/D = 0 plane; mean flow omitted')
        save(fig,out,f'03_phase_reconstruction_{station:g}D')
    # Streamwise harmonic phase map: independent evidence about spatial phase variation.
    fig,axs=plt.subplots(len(data),2,squeeze=False,figsize=(10,1.9*len(data)),layout='constrained')
    ampmax=max(np.nanmax(np.hypot(d['harmonic'][0,0,d['iz']],d['harmonic'][1,0,d['iz']])) for d in data)
    for row,d in enumerate(data):
        c=d['coords']; q=d['harmonic'][:,0,d['iz']]
        amplitude=np.hypot(q[0],q[1]); phase=np.degrees(np.arctan2(-q[1],q[0]))
        phase=np.where(amplitude>=.1*np.nanmax(amplitude),phase,np.nan)
        art1=axs[row,0].pcolormesh(c['x'],c['y'],amplitude,vmin=0,vmax=ampmax,cmap='viridis',shading='auto',rasterized=True)
        art2=axs[row,1].pcolormesh(c['x'],c['y'],phase,vmin=-180,vmax=180,cmap='twilight',shading='auto',rasterized=True)
        for ax in axs[row]: ax.set(aspect='equal',xlabel='x/D',ylim=ylimits); ax.set_facecolor('#eeeeee')
        axs[row,0].set_ylabel(f"{d['stat']['case']} {d['stat']['station_D']:g}D\ny/D")
    axs[0,0].set_title('Pair streamwise fundamental amplitude')
    axs[0,1].set_title('Pair streamwise fundamental phase')
    fig.colorbar(art1,ax=axs[:,0],label='Amplitude (m/s)',shrink=.65)
    fig.colorbar(art2,ax=axs[:,1],label='Recording-reference phase (°)',shrink=.65)
    save(fig,out,'04_spatial_harmonic_phase')
    fig,axs=plt.subplots(1,2,figsize=(max(11,2.6*len(data)),4.5),layout='constrained')
    labels=[f"{d['stat']['case']}\n{d['stat']['station_D']:g}D" for d in data]
    positions=np.arange(len(data))
    bottom=np.zeros(len(data))
    for component,color in zip('uvw',('#0072B2','#D55E00','#009E73')):
        values=100*np.array([d['stat'][f'coherent_{component}_share'] for d in data])
        axs[0].bar(positions,values,bottom=bottom,color=color,label=component)
        bottom+=values
    axs[0].set(xticks=positions,xticklabels=labels,ylim=(0,100),ylabel="Share of pair's coherent energy (%)")
    axs[0].legend(ncol=3,frameon=False)
    axs[1].bar(positions,[d['stat']['coherent_uv_alignment'] for d in data],
        color=['#2f6bff' if d['stat']['case']=='SurgeLF' else '#00a676' for d in data])
    axs[1].axhline(0,color='.5',lw=.8)
    axs[1].set(xticks=positions,xticklabels=labels,ylim=(-1,1),ylabel='Signed coherent u–v alignment')
    fig.suptitle('Volume-weighted quantities for the phase-conditioned pair, on retained 3D support')
    save(fig,out,'05_component_organization')


def run(root,out,pod_subfolder='pod_common_valid80_modes100',stations=(1.,2.25,3.5)):
    if out.exists(): raise FileExistsError(out)
    data=[load(root,s,c,pod_subfolder) for s in stations for c in ('SurgeLF','PitchLF')]
    pairs=list(zip(data[::2],data[1::2]))
    for a,b in pairs:
        if not np.array_equal(a['weights'],b['weights']) or any(not np.array_equal(a['coords'][k],b['coords'][k]) for k in 'xyz'):
            raise ValueError('Different support between cases')
    comparisons=[]
    for a,b in pairs:
        supported=a['weights']>0
        cross=np.einsum('civ,cjv,v->ij',a['modes'][:,:,supported],b['modes'][:,:,supported],a['weights'][supported])
        singular=np.linalg.svd(cross,compute_uv=False)
        comparisons.append(dict(station_D=a['stat']['station_D'],
            subspace_cosines=singular.tolist(),principal_angles_degrees=np.degrees(np.arccos(np.clip(singular,0,1))).tolist()))
    out.mkdir(parents=True)
    write_csv(out/'pair_summary.csv',[d['stat'] for d in data])
    manifest=[]
    with h5py.File(out/'pair_reconstructions.h5','w') as f:
        for d in data:
            name=f"{d['stat']['case']}_{d['stat']['station_D']:g}D"
            g=f.create_group(name)
            for key in ('modes','weights','phase_means','phase_counts','harmonic','recon','moments','beta'):
                g.create_dataset(key,data=d[key],compression='gzip')
            for key in 'xyz': g[key+'_D']=d['coords'][key]
            g['reconstruction_phase_degrees']=[0,90,180,270]
            manifest.append(dict(source=str(d['source']),stat=d['stat'],recording_halves=d['halves'],metadata=d['metadata']))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (out/'spatial_subspace_comparison.json').write_text(json.dumps(comparisons,indent=2),encoding='utf-8')
    figures(data,out)
    print(json.dumps([d['stat'] for d in data],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pod-subfolder',default='pod_common_valid80_modes100')
    p.add_argument('--stations',type=float,nargs='+',default=(1.,2.25,3.5),
                   help='Downstream stations in x/D (default: 1 2.25 3.5)')
    p.add_argument('--pitch-only',action='store_true',
                   help='Export only PitchLF XY modes and coefficient relationships; use all selected datasets for scales')
    args=p.parse_args()
    if args.pitch_only:
        if args.output.exists():
            raise FileExistsError(f'Choose a new output directory: {args.output}')
        data=[load(args.root,s,c,args.pod_subfolder) for s in args.stations for c in ('SurgeLF','PitchLF')]
        args.output.mkdir(parents=True)
        figures(data,args.output,pitch_only=True)
        (args.output/'manifest.json').write_text(json.dumps(dict(
            sources=[str(d['source']) for d in data],displayed_cases=['PitchLF'],
            stations_D=list(args.stations),scale_reference='All selected surge and pitch datasets'),indent=2),encoding='utf-8')
    else:
        run(args.root,args.output,args.pod_subfolder,stations=args.stations)
