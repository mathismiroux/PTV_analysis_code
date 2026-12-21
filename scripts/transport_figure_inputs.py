"""Resolve the original native stress inputs after the data-drive relocation."""
from pathlib import Path
import json
import sys
import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import plot_reynolds_shear_stresses as stress
from scripts.rerun_transport_valid50 import ensure_reference

BASE=Path('outputs/figures/transport_valid_gt50')
OUT=Path('outputs/figures/transport_20261202')
ROOT=Path('E:/binning64voxel50overlap/outputs/interpolation_x5_t2_t-x-y-z_N10')
STATIONS=(1.,2.25,3.5,4.75,1.625)
CASES=tuple(stress.CASES)

def load(station):
    data={}
    audit=[]
    for case in CASES:
        label=f'{case}_{station:g}D'
        source=ROOT/label/'interpolated_velocity.nc'
        cache=BASE/'reynolds_shear_stresses/native'/f'{label}.h5'
        if not cache.exists():
            cache=OUT/'native'/f'{label}.h5'
            if not cache.exists():
                template=source.parent/'pod_energy_valid90/forcing_response/energy_maps.h5'
                with h5py.File(template) as f:
                    meta=json.loads(f.attrs['metadata_json'])
                reference=OUT/'references'/label/'forcing_response'
                ensure_reference(dict(label=label,meta=meta,source=source,reference=reference))
                cache.parent.mkdir(parents=True,exist_ok=True)
                stress.native_statistics(source,reference/'energy_maps.h5',cache)
        with h5py.File(cache) as f:
            provenance=json.loads(f.attrs['provenance_json'])
            actual=stress.fingerprint(source)
            assert all(actual[k]==provenance['source'][k] for k in ('bytes','mtime_ns'))
            assert stress.fingerprint(Path(provenance['reference']['path']))==provenance['reference']
            coords=[f[a+'_D'][:] for a in 'zyx']
            maps={k:f[k][:] for k in ('support','valid_fraction',*[p+'_'+q for p in ('total','coherent','residual') for q in ('uv','uw')])}
            meta=json.loads(f.attrs['metadata_json'])
        with h5py.File(source) as f:
            t=f['t'][:].astype(float)
            assert len(t)==meta['snapshots'] and np.all(np.diff(t)>0)
            for a,c,origin in zip('zyx',coords,(meta['rotor_z'],meta['rotor_y'],0)):
                np.testing.assert_allclose((f[a][:].astype(float)-origin)/meta['rotor_diameter'],c)
        meta['source']=str(source)
        assert meta['frequency_hz']==(None if case=='Static' else 5. if 'HF' in case else 2.)
        phase_file=None
        if meta['frequency_hz']:
            phase_file=source.parent/f"phase_average_{meta['frequency_hz']:g}Hz.nc"
            with h5py.File(phase_file) as phase_check:
                np.testing.assert_allclose(phase_check.attrs['frequency_hz'],meta['frequency_hz'])
        data[case]=coords,maps,meta
        audit.append(dict(**actual,case=case,station=station,frequency=meta['frequency_hz'],frequency_source=meta['frequency_source'],snapshots=len(t),dt=float(np.median(np.diff(t))),start=t[0],end=t[-1],native=str(cache),phase_offset=meta['phase_offset'],min_phase_samples=meta['min_phase_samples'],min_valid_fraction=meta['min_valid_fraction'],zero_invalid=meta['zero_invalid'],exclude_filled=meta['exclude_filled']))
        audit[-1]['phase_frequency_check']=str(phase_file) if phase_file else None
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/f'inputs_{station:g}.json').write_text(json.dumps(audit,indent=2))
    return data

if __name__=='__main__':
    load(1.625)
