"""Cycle/block bootstrap of Figure 9 on frozen spatial support; read-only inputs.

Every draw resamples whole cycles jointly across all cells/x in one acquisition.
The original 30% phase-bin sampling requirement is reapplied WITHOUT reselecting
cells. A failed cell makes the corresponding full-radius draw unavailable.
Conditional quantiles of surviving draws are explicitly not unconditional CIs.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_phase_spatial_support import read_volume, integrate, WEIGHTS, CASES, STATIONS


def multiplicities(n, length, repetitions, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n-length+1, (repetitions, int(np.ceil(n/length))))
    ids = (starts[..., None]+np.arange(length)).reshape(repetitions, -1)[:, :n]
    result = np.zeros((repetitions, n), dtype=float)
    np.add.at(result, (np.arange(repetitions)[:, None], ids), 1)
    assert np.all(result.sum(axis=1) == n)
    return result


def fingerprint(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def cycle_statistics(raw, phase_path, v, out):
    with h5py.File(phase_path) as f:
        frequency = float(f.attrs['frequency_hz'])
        assert f.attrs['phase_source'] == 'frequency'
        assert f.attrs['zero_mask'] == 'vector' and f.attrs['invalid_samples'] == 'nan'
    select = v['selected']
    slices = tuple(slice(int(select[k][0]), int(select[k][-1])+1) for k in 'zyx')
    selected_flat = np.flatnonzero(v['fixed'].ravel())
    with h5py.File(raw, 'r') as f:
        for key in 'zyx':
            np.testing.assert_array_equal(f[key][:], v['original_coords'][key])
        t = f['t'][:].astype(float)
        dt = np.median(np.diff(t))
        unwrapped = frequency*t + v['phase_offset']/(2*np.pi)
        # Only cycle IDs use tolerance for float32 time coordinates. Phase-bin
        # arithmetic is EXACTLY production arithmetic, without this tolerance.
        near = abs(unwrapped-np.rint(unwrapped)) < 1e-5
        cycle = np.floor(np.where(near, np.rint(unwrapped), unwrapped)).astype(int)
        ids, cycle = np.unique(cycle, return_inverse=True)
        nc = len(ids)
        if not np.all(np.diff(ids) == 1):
            raise ValueError('Missing whole cycles: explicit handling required')
        if not np.all(abs(np.bincount(cycle)-1/(frequency*dt)) < 1.01):
            raise ValueError('Partial cycles: explicit handling required')
        phase = (2*np.pi*frequency*t + v['phase_offset']) % (2*np.pi)
        pb = np.floor((phase % (2*np.pi))/(2*np.pi/32)).astype(int)
        totals = np.bincount(cycle*32+pb, minlength=nc*32).reshape(nc,32)
        np.testing.assert_array_equal(totals.sum(axis=0), v['samples'])
        sums = np.zeros((nc*32, len(selected_flat)), dtype=float)
        counts = np.zeros(sums.shape, dtype=np.uint16)
        for start in range(0, len(t), 250):
            stop = min(start+250, len(t))
            slab = (slice(start,stop),)+slices
            u = f['u'][slab].reshape(stop-start,-1)[:,selected_flat].astype(float)
            valid = np.isfinite(u)
            for component in 'vw':
                valid &= np.isfinite(f[component][slab].reshape(stop-start,-1)[:,selected_flat])
            groups = csr_matrix((np.ones(stop-start),
                (cycle[start:stop]*32+pb[start:stop], np.arange(stop-start))),
                shape=(nc*32, stop-start))
            sums += groups @ np.where(valid,u,0.)
            counts += (groups @ valid.astype(float)).astype(np.uint16)
        sums = sums.reshape(nc,32,-1)
        counts = counts.reshape(nc,32,-1)
    full_counts = counts.sum(axis=0)
    np.testing.assert_array_equal(full_counts,v['counts'].reshape(32,-1)[:,selected_flat])
    reproduced = sums.sum(axis=0)/full_counts
    saved = (1-v['data'].reshape(32,-1)[:,selected_flat])*v['uinf']
    err = float(np.max(abs(reproduced-saved)))
    np.testing.assert_allclose(reproduced,saved,atol=3e-7,rtol=0)
    cache = out/(phase_path.parent.name+'_cycle_statistics.h5')
    with h5py.File(cache,'w') as f:
        for name,value in dict(sums=sums,counts=counts,phase_totals=totals,
                               selected_flat=selected_flat,cycle_ids=ids).items():
            f.create_dataset(name,data=value,compression='gzip',compression_opts=1)
        f.attrs['source_fingerprint'] = json.dumps(fingerprint(raw))
    return sums,counts,totals,selected_flat,dict(
        cycles=nc,frequency_hz=frequency,raw=fingerprint(raw),phase_file=fingerprint(phase_path),
        maximum_cell_mean_reproduction_error=err,cache=str(cache),time_step=dt)


def weights_for(mask, bins):
    weights = np.zeros(len(mask))
    for j,w in enumerate(WEIGHTS):
        chosen = mask & (bins==j)
        if not chosen.any():
            return None
        weights[chosen] = w/chosen.sum()
    np.testing.assert_allclose(weights.sum(),1.)
    return weights


def evaluate(sums,counts,totals,draws,weights,threshold,uinf):
    """Returns phase curves; all frozen cells must satisfy sampling in each draw."""
    shape = sums.shape[1:]
    cs = (draws @ counts.reshape(len(counts),-1)).reshape(len(draws),*shape)
    ss = (draws @ sums.reshape(len(sums),-1)).reshape(cs.shape)
    expected = draws @ totals
    valid = (cs>0) & (cs>=np.ceil(threshold*expected)[:,:,None])
    means = np.divide(ss,cs,out=np.zeros_like(ss),where=cs>0)
    curve = 1 - (means @ weights)/uinf
    # No dropped cells, bin renormalisation, zero filling or nan-skipping extrema.
    curve[~valid.all(axis=(1,2))] = np.nan
    return curve


def interval_row(values, original):
    good = np.isfinite(values)
    n = int(good.sum())
    result = dict(estimate=float(original),successful=n,replicates=len(values),
                  success_fraction=float(good.mean()),
                  interval_status='all_draws_available' if good.all() else
                  ('conditional_on_success' if n else 'unavailable'))
    for name,q in [('conditional_p025',.025),('conditional_median',.5),('conditional_p975',.975)]:
        result[name]=float(np.quantile(values[good],q)) if n>=2 else np.nan
    result['conditional_standard_error']=float(np.std(values[good],ddof=1)) if n>=2 else np.nan
    # Only label as an approximate interval when EVERY generated draw is defined.
    result['lower95']=result['conditional_p025'] if good.all() else np.nan
    result['upper95']=result['conditional_p975'] if good.all() else np.nan
    return result


def self_test():
    n=8
    draws=multiplicities(n,2,40,123)
    phases=np.arange(32)*2*np.pi/32
    signal=2+np.cos(phases)
    sums=np.broadcast_to(signal[None,:,None],(n,32,2)).copy()
    counts=np.ones_like(sums)
    totals=np.ones((n,32))
    result=evaluate(sums,counts,totals,draws,np.array([.3,.7]),.3,4)
    np.testing.assert_allclose(np.ptp(result,axis=1),.5,atol=1e-14)
    counts[:,:,0]=0
    assert np.isnan(evaluate(sums,counts,totals,draws,np.array([.3,.7]),.3,4)).all()
    assert weights_for(np.array([True]),np.array([0])) is None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=ROOT/'outputs/phase_support_audit_20261121_094644')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--replicates',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=21112026)
    args=parser.parse_args()
    self_test()
    if args.replicates<2:raise ValueError('At least two replicates required')
    out=(args.output or ROOT/'outputs'/('deficit_cycle_uncertainty_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    audit=json.loads((args.audit/'audit_manifest.json').read_text())
    raw_root=Path(audit['raw_root'])
    manifest=dict(seed=args.seed,replicates=args.replicates,blocks=[1,2,4],audit=str(args.audit),
                  output=str(out),volumes=[],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  interval_policy='Percentile intervals only if all draws available; other quantiles conditional on success',
                  sampling='Non-circular moving blocks of full cycles, truncated to original cycle count; same indices across space',
                  support='Frozen from full-record 30%-valid phase means. Reapply 30% per bin in every draw; never drop cells.',
                  limitations=['Conditional on existing interpolation and measured support; not full-disk uncertainty',
                      'Pointwise approximate intervals, not simultaneous bands or null tests of coherence',
                      'Small cycle count; block-length sensitivity; no stationarity guarantee',
                      'Downstream contrasts exploratory; records/volumes never joined'])
    rows=[]; contrasts=[]; reproductions=[]
    # Final surge first, so the main question is evaluated before the full map.
    order=[('SurgeLF','4.75D')]+[(c,s) for c in CASES for s in STATIONS if (c,s)!=('SurgeLF','4.75D')]
    for vi,(case,station) in enumerate(order):
        label=case+'_'+station
        phase_path=raw_root/label/('phase_average_'+('2' if case.endswith('LF') else '5')+'Hz.nc')
        print('Reading '+label,flush=True)
        v=read_volume(phase_path)
        sums,counts,totals,flat,meta=cycle_statistics(phase_path.parent/'interpolated_velocity.nc',phase_path,v,out)
        print(f'  reproduced cell means; {len(sums)} complete cycles',flush=True)
        X=len(v['coords']['x']); x=v['coords']['x']/1200
        cells,positions=np.unravel_index(flat,v['fixed'].shape)
        valid_x=np.array([weights_for(v['fixed'][:,i],v['bins']) is not None for i in range(X)])
        common=v['fixed'][:,valid_x].all(axis=1)
        common_weights=weights_for(common,v['bins']) if case=='SurgeLF' and station=='4.75D' else None
        draws={l:multiplicities(len(sums),l,args.replicates,args.seed+vi*101+l) for l in (1,2,4)}
        curves={l:np.full((args.replicates,32,X),np.nan) for l in draws}
        downstream={l:np.full((args.replicates,32,X),np.nan) for l in draws} if common_weights is not None else None
        original=np.full((32,X),np.nan); original_common=original.copy()
        for xi in range(X):
            if not valid_x[xi]:continue
            ids=np.flatnonzero(positions==xi)
            local_cells=cells[ids]
            weights=weights_for(v['fixed'][:,xi],v['bins'])[local_cells]
            ss=sums[:,:,ids];cc=counts[:,:,ids]
            base=evaluate(ss,cc,totals,np.ones((1,len(sums))),weights,v['stored_threshold'],v['uinf'])[0]
            old,_=integrate(v['data'][:,:,xi],np.broadcast_to(v['fixed'][:,xi],v['data'][:,:,xi].shape),v['bins'])
            np.testing.assert_allclose(base,old,atol=1e-7,rtol=0)
            original[:,xi]=base
            reproductions.append(dict(case=case,volume=station,x_over_D=x[xi],waveform_max_error=float(np.max(abs(base-old)))))
            if downstream is not None:
                keep=common[local_cells]
                cw=common_weights[local_cells[keep]]
                original_common[:,xi]=evaluate(ss[:,:,keep],cc[:,:,keep],totals,np.ones((1,len(sums))),cw,v['stored_threshold'],v['uinf'])[0]
            for length,mult in draws.items():
                for start in range(0,args.replicates,100):
                    stop=min(start+100,args.replicates)
                    curves[length][start:stop,:,xi]=evaluate(ss,cc,totals,mult[start:stop],weights,v['stored_threshold'],v['uinf'])
                    if downstream is not None:
                        downstream[length][start:stop,:,xi]=evaluate(ss[:,:,keep],cc[:,:,keep],totals,mult[start:stop],cw,v['stored_threshold'],v['uinf'])
                pp=np.ptp(curves[length][:,:,xi],axis=1)
                rows.append(dict(case=case,volume=station,x_over_D=x[xi],block_cycles=length,
                                 cycles=len(sums),fixed_cells=len(ids),**interval_row(pp,np.ptp(base))))
            if xi%8==0:print(f'  processed plane {xi+1}/{X}',flush=True)
        payload=dict(x_over_D=x,phase_degrees=v['phase'],original=original,valid_x=valid_x)
        payload.update({f'curves_L{l}':a for l,a in curves.items()})
        if downstream is not None:
            payload['original_common']=original_common
            payload['common_cells']=np.flatnonzero(common)
            payload.update({f'common_curves_L{l}':a for l,a in downstream.items()})
            supported=np.flatnonzero(valid_x)
            first,last=supported[0],supported[-1]
            near46=supported[np.argmin(abs(x[supported]-4.6))]
            for length,bs in downstream.items():
                pp=np.ptp(bs,axis=1); observed=np.ptp(original_common,axis=0)
                for name,a,b in [('first_supported_to_last',first,last),('near_4p6_to_last',near46,last)]:
                    contrasts.append(dict(comparison=name,block_cycles=length,x_start=x[a],x_end=x[b],
                        common_cells=int(common.sum()),**interval_row(pp[:,b]-pp[:,a],observed[b]-observed[a])))
                xx=x[supported]-x[supported].mean()
                slope=pp[:,supported] @ xx / (xx@xx)
                contrasts.append(dict(comparison='slope_all_supported_x',block_cycles=length,x_start=x[first],x_end=x[last],
                    common_cells=int(common.sum()),**interval_row(slope,observed[supported]@xx/(xx@xx))))
        np.savez_compressed(out/(label+'_bootstrap.npz'),**payload)
        manifest['volumes'].append(dict(case=case,volume=station,**meta))
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        pd.DataFrame(rows).to_csv(out/'amplitude_intervals.csv',index=False)
        pd.DataFrame(contrasts).to_csv(out/'surge_final_downstream_contrasts.csv',index=False)
        pd.DataFrame(reproductions).to_csv(out/'reproduction.csv',index=False)
        print(f'Completed {label}; successful draws '+str({l:int(np.isfinite(curves[l]).all(axis=1).sum()) for l in draws}),flush=True)
    print('COMPLETE '+str(out),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
