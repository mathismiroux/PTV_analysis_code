"""Separate uncertainty sensitivity: freeze the 30%-selected mask but do not
reapply the 30% cutoff in bootstrap draws. Still require observations at EVERY
fixed cell/phase. Does not change the primary evaluation or published estimator.
Uses cached cycle statistics; run after bootstrap_deficit_modulation.py.
"""
from pathlib import Path
import argparse
import json
import sys
import time
import h5py
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.bootstrap_deficit_modulation import multiplicities,evaluate,weights_for,interval_row
from scripts.audit_phase_spatial_support import read_volume


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    p.add_argument('--follow',action='store_true',help='Process completed immutable caches while the primary run continues')
    args=p.parse_args();out=args.folder
    if (out/'threshold_sensitivity_key_locations.csv').exists():raise FileExistsError('Sensitivity exists')
    m=json.loads((out/'manifest.json').read_text())
    if len(m['volumes'])!=16 and not args.follow:raise ValueError('Primary run not complete')
    rows=[];contrasts=[]
    for vi in range(16):
        while vi>=len(m['volumes']):
            time.sleep(5)
            try:m=json.loads((out/'manifest.json').read_text())
            except json.JSONDecodeError:continue
        meta=m['volumes'][vi]
        case,station=meta['case'],meta['volume'];label=case+'_'+station
        v=read_volume(Path(meta['phase_file']['path']))
        x=v['coords']['x']/1200
        target={'1D':1.,'2.25D':2.5,'3.5D':3.23,'4.75D':5.12}[station]
        chosen=int(np.argmin(abs(x-target)))
        saved=np.load(out/(label+'_bootstrap.npz'))
        with h5py.File(out/(label+'_cycle_statistics.h5')) as f:
            flat=f['selected_flat'][:];sums=f['sums'][:];counts=f['counts'][:].astype(float);totals=f['phase_totals'][:]
        cells,positions=np.unravel_index(flat,v['fixed'].shape)
        draws={l:multiplicities(len(sums),l,m['replicates'],m['seed']+vi*101+l) for l in [1,2,4]}
        tasks=[('own_support',chosen,v['fixed'][:,chosen])]
        if label=='SurgeLF_4.75D':
            common=np.zeros(len(v['bins']),bool);common[saved['common_cells']]=True
            supported=np.flatnonzero(saved['valid_x'])
            tasks += [('common_support',int(i),common) for i in supported]
            common_curves={l:np.full((m['replicates'],32,len(x)),np.nan) for l in draws}
        for support,xi,mask in tasks:
            weights=weights_for(mask,v['bins'])
            if weights is None:continue
            ids=np.flatnonzero((positions==xi)&mask[cells]);ww=weights[cells[ids]]
            ss=sums[:,:,ids];cc=counts[:,:,ids]
            original=np.ptp(evaluate(ss,cc,totals,np.ones((1,len(sums))),ww,0,v['uinf'])[0])
            reference=saved['original_common' if support=='common_support' else 'original'][:,xi]
            np.testing.assert_allclose(original,np.ptp(reference),atol=1e-12,rtol=0)
            for l,draw in draws.items():
                curves=np.concatenate([evaluate(ss,cc,totals,draw[i:i+100],ww,0,v['uinf'])
                                       for i in range(0,len(draw),100)])
                rows.append(dict(case=case,volume=station,support=support,x_over_D=x[xi],block_cycles=l,
                                 **interval_row(np.ptp(curves,axis=1),original)))
                if support=='common_support':common_curves[l][:,:,xi]=curves
        if label=='SurgeLF_4.75D':
            first,last=supported[0],supported[-1];near=supported[np.argmin(abs(x[supported]-4.6))]
            base=np.ptp(saved['original_common'],axis=0)
            for l,curves in common_curves.items():
                pp=np.ptp(curves,axis=1)
                for name,a,b in [('first_supported_to_last',first,last),('near_4p6_to_last',near,last)]:
                    contrasts.append(dict(comparison=name,block_cycles=l,x_start=x[a],x_end=x[b],
                        **interval_row(pp[:,b]-pp[:,a],base[b]-base[a])))
                xx=x[supported]-x[supported].mean()
                contrasts.append(dict(comparison='slope_all_supported_x',block_cycles=l,x_start=x[first],x_end=x[last],
                    **interval_row(pp[:,supported]@xx/(xx@xx),base[supported]@xx/(xx@xx))))
            np.savez_compressed(out/'threshold_sensitivity_surge_common_curves.npz',x_over_D=x,
                                **{f'curves_L{l}':a for l,a in common_curves.items()})
        print('Threshold sensitivity '+label,flush=True)
    pd.DataFrame(rows).to_csv(out/'threshold_sensitivity_key_locations.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'threshold_sensitivity_downstream_contrasts.csv',index=False)
    (out/'THRESHOLD_SENSITIVITY.txt').write_text(
        'SEPARATE SENSITIVITY, not replacement for primary 30%-reapplied results.\n'
        'Fixed support is selected once using original 30% valid-sample criterion.\n'
        'Resampled means require positive counts in every cell/phase, but do not reapply 30%.\n'
        'Same cycles, weights and underlying full-record amplitudes as primary evaluation.\n'
        'This conditions on the selected support and permits weakly sampled phase means.\n'
        'Success-conditioned quantiles remain labelled; never interpret these as a cure for sparse sampling.\n',encoding='utf-8')


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
