"""Recreate manuscript figures 10–13 using the per-volume pooled POD."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
from scripts.plot_modal_phase_energy import CASES, phase_partition, plot, write_csv
from scripts.plot_lf_pair_structure import load, figures


def run(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    support = output/'supporting'
    support.mkdir(exist_ok=False)
    stations=(1.,2.25,3.5,4.75)
    data, rows, captures, checks = {}, [], [], []
    with h5py.File(support/'phase_coefficients.h5','w') as dst:
        for station in stations:
            volume=root/f'volume_{station:g}D'
            with h5py.File(volume/'pod.h5') as shared:
                meta=json.loads(shared.attrs['metadata_json'])
                residual=shared['relative_eigen_residual'][:]
                for case in CASES:
                    g=shared['cases'][case]
                    cm=json.loads(g.attrs['metadata_json'])
                    t,a=g['t'][:],g['temporal_coefficients'][:]
                    fractions=g['energy_fraction'][:]
                    energy=np.var(a,axis=0)/2
                    # Per-case modal variances are not pooled eigenvalues.
                    np.testing.assert_allclose(energy,g['modal_variance'][:]/2,rtol=1e-8,atol=1e-12)
                    np.testing.assert_allclose(energy/cm['total_fluctuation_energy'],fractions,rtol=1e-8,atol=1e-12)
                    spectra=volume/'cases'/case/'spectra/modal_spectra.h5'
                    with h5py.File(spectra) as f:
                        np.testing.assert_allclose(f['variance'][:]/2,energy,rtol=1e-8,atol=1e-12)
                        freq,psd=f['welch_frequency'][:],f['welch'][:]
                    d=dict(fractions=fractions,total=energy,full=cm['total_fluctuation_energy'],
                           frequency=freq,psd=psd,metadata=cm)
                    if case!='Static':
                        d.update(phase_partition(t,a,2. if case.endswith('LF') else 5.))
                        for n in (2,5,10,100):
                            captures.append(dict(case=case,station_D=station,modes=n,
                                coherent_energy=float(d['coherent'][:n].sum()),
                                fraction_of_resolved_coherent=float(d['coherent'][:n].sum()/d['coherent'].sum()),
                                fraction_of_full_pod_energy=float(d['coherent'][:n].sum()/d['full']),
                                resolved_cv_score=float(1-d['cv_phase_error'][:n].sum()/d['cv_mean_error'][:n].sum())))
                        phase=dst.create_group(f'{case}_{station:g}D')
                        for key in ('phase_means','phase_counts','coherent','residual','cv_phase_error','cv_mean_error'):
                            phase[key]=d[key]
                    for j,e in enumerate(energy):
                        rows.append(dict(case=case,station_D=station,mode=j+1,energy=float(e),
                            fraction_of_full_pod=float(fractions[j]),cumulative_fraction=float(fractions[:j+1].sum()),
                            coherent_energy=float(d['coherent'][j]) if case!='Static' else None,
                            phase_fraction=float(d['phase_fraction'][j]) if case!='Static' else None,
                            cv_score=float(d['cv_score'][j]) if case!='Static' else None,
                            pooled_eigenpair_residual=float(residual[j])))
                    checks.append(dict(case=case,station_D=station,source=str(volume/'pod.h5'),
                        spatial_coverage=meta['spatial_coverage'],saved_fraction=float(fractions.sum()),
                        phase_energy_closure=float(np.max(abs(d['total']-d['coherent']-d['residual']))) if case!='Static' else None))
                    data[station,case]=d
    write_csv(support/'modal_phase_energy.csv',rows)
    write_csv(support/'coherent_capture.csv',captures)
    plot(data,support,stations)
    pair=[load(root,s,c,source_path=root/f'volume_{s:g}D/cases/{c}/pod.h5')
          for s in (1.,2.25,3.5) for c in ('SurgeLF','PitchLF')]
    for a,b in zip(pair[::2],pair[1::2]):
        np.testing.assert_array_equal(a['modes'],b['modes'])
    figures(pair,support,primary_only=True,shared_basis=True)
    write_csv(support/'pair_summary.csv',[d['stat'] for d in pair])
    with h5py.File(support/'pair_data.h5','w') as f:
        for d in pair:
            g=f.create_group(f'{d["stat"]["case"]}_{d["stat"]["station_D"]:g}D')
            for k in ('modes','weights','phase_means','phase_counts','beta','var','a','t'):
                g.create_dataset(k,data=d[k],compression='gzip')
            g.attrs['statistics_json']=json.dumps(d['stat'])
    names={'01_modal_energy_frequency':'fig10_modal_energy_frequency',
           '03_coherent_energy_capture':'fig11_coherent_energy_capture',
           '01_modes_xy':'fig12_pod_modes',
           '02_coefficient_relationship':'fig13_phase_relationship'}
    for old,new in names.items():
        for ext in ('png','pdf','svg'):
            shutil.copyfile(support/f'{old}.{ext}',output/f'{new}.{ext}')
    (output/'manifest.json').write_text(json.dumps(dict(source_root=str(root),
        figure_sources=names,checks=checks,stations_energy=list(stations),stations_pair=[1,2.25,3.5],
        basis='One shared basis across Static and four moving cases per volume',
        phase='32 bins, zero recording phase offset, LF=2Hz and HF=5Hz; count weighted',
        coherent_denominator='coherent energy resolved by the 100 saved modes, not full-field coherent energy',
        spatial_maps='shared modes scaled by each case coefficient RMS; case shape equality is imposed',
        source_run_manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()),indent=2))
    print(json.dumps(dict(output=str(output),figures=4,formats=['png','pdf','svg']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    run(args.root,args.output)
