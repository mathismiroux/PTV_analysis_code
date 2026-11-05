"""Rerun the full-volume stress/transport workflow with >50% temporal validity.

Uses the existing native-cache metadata as the estimator/geometry template.
Raw files and previous results are read-only; expanded caches live separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ptv_flow.forcing_response import run_forcing_response
from scripts.plot_reynolds_shear_stresses import fingerprint

STAGES = ('references', 'stresses', 'energy', 'robustness', 'phase', 'shear',
          'audit', 'convergence', 'mechanism', 'gradients', 'comparison')
RUN = 'forcing_valid_gt50'
# The underlying estimator uses >=. nextafter implements the requested strict >.
THRESHOLD = float(np.nextafter(.5, 1.))


def reference_settings(meta):
    return dict(min_valid_fraction=THRESHOLD, frequency_hz=meta['frequency_hz'],
                phase_bins=meta['phase_bins'], phase_offset=meta['phase_offset'],
                min_phase_samples=meta['min_phase_samples'],
                rotor_diameter=meta['rotor_diameter'], rotor_y=meta['rotor_y'],
                rotor_z=meta['rotor_z'], y_bounds_d=meta['y_bounds_D'],
                z_bounds_d=meta['z_bounds_D'], slab_width_d=meta['slab_width_D'],
                slab_origin_d=meta['slab_origin_D'],
                exclude_filled=meta['exclude_filled'], zero_invalid=meta['zero_invalid'])


def plan(args):
    """Use precisely the cases/stations that were previously compared."""
    items = []
    for template in sorted((args.previous/'native').glob('*.h5')):
        with h5py.File(template) as f:
            meta = json.loads(f.attrs['metadata_json'])
        label = template.stem
        source = args.root/label/'interpolated_velocity.nc'
        items.append(dict(label=label, template=template, meta=meta, source=source,
                          reference=args.output_folder/'references'/label/RUN/'forcing_response'))
    expected = {f'{case}_{station:g}D' for case in ('Static', 'SurgeLF', 'SurgeHF', 'PitchLF', 'PitchHF')
                for station in (1., 2.25, 3.5, 4.75)}
    if {item['label'] for item in items} != expected:
        raise ValueError('Expected the previous 20 full-volume native caches (five cases, four stations)')
    return items


def ensure_reference(item):
    source, output = item['source'], item['reference']
    settings = reference_settings(item['meta'])
    provenance = dict(source=fingerprint(source), settings=settings)
    target = output/'energy_maps.h5'
    if output.exists():
        if not target.is_file():
            raise ValueError(f'Incomplete reference directory; inspect before retrying: {output}')
        with h5py.File(target) as f:
            saved = json.loads(f.attrs.get('coverage_rerun_provenance_json', '{}'))
        if saved != provenance:
            raise ValueError(f'Incomplete or stale reference; choose a new output directory: {target}')
        print(f"Reusing checked reference: {item['label']}", flush=True)
        return
    print(f"Generating >50% reference: {item['label']}", flush=True)
    run_forcing_response(source, output, **settings)
    with h5py.File(target, 'a') as f:
        f.attrs['coverage_rerun_provenance_json'] = json.dumps(provenance)


def compare_coverage(previous, current, output):
    rows = []
    for path in sorted((current/'native').glob('*.h5')):
        with h5py.File(previous/'native'/path.name) as old, h5py.File(path) as new:
            for axis in 'zyx':
                np.testing.assert_array_equal(old[axis+'_D'][:], new[axis+'_D'][:])
            before, after = old['support'][:].astype(bool), new['support'][:].astype(bool)
            if np.any(before & ~after):
                raise ValueError(f'Threshold relaxation unexpectedly lost old support: {path}')
            rows.append(dict(case_station=path.stem,
                previous_threshold=json.loads(old.attrs['metadata_json'])['min_valid_fraction'],
                new_threshold_strictly_greater_than=.5,
                previous_voxels=int(before.sum()), new_voxels=int(after.sum()),
                added_voxels=int((after & ~before).sum()), total_voxels=before.size))
    pd.DataFrame(rows).to_csv(output/'native_coverage_comparison.csv', index=False)
    before = pd.read_csv(previous/'shear_profiles.csv')
    after = pd.read_csv(current/'shear_profiles.csv')
    keys = ['case', 'station_D', 'region', 'x_D']
    merged = before.merge(after, on=keys, how='outer', suffixes=('_previous', '_gt50'), validate='one_to_one')
    for key in ('coverage_fraction', 'total_uv', 'coherent_uv', 'residual_uv',
                'total_uw', 'coherent_uw', 'residual_uw'):
        if key+'_gt50' in merged and key+'_previous' in merged:
            merged[key+'_change'] = merged[key+'_gt50']-merged[key+'_previous']
    merged.to_csv(output/'stress_profile_comparison.csv', index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(r'D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10'))
    p.add_argument('--previous', type=Path, default=REPO/'outputs/figures/reynolds_shear_stresses')
    p.add_argument('--output-folder', type=Path, default=REPO/'outputs/figures/transport_valid_gt50')
    p.add_argument('--replicates', type=int, default=1000)
    p.add_argument('--stages', nargs='+', choices=STAGES, default=list(STAGES),
                   help='Selected stages run in dependency order; prerequisite products must exist')
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args(argv)
    if args.replicates < 1:
        p.error('Require at least one bootstrap replicate')
    args.root, args.previous, args.output_folder = (v.resolve() for v in
                                                 (args.root, args.previous, args.output_folder))
    if args.output_folder == args.previous or args.previous in args.output_folder.parents:
        p.error('Choose an output folder separate from the previous stress results')
    items = plan(args)
    missing = [str(item['source']) for item in items if not item['source'].is_file()]
    if 'shear' in args.stages or 'gradients' in args.stages:
        missing += [str(item['source'].with_name('mean.nc')) for item in items
                    if 'gradients' in args.stages or item['label'].endswith(('_2.25D', '_3.5D'))
                    if not item['source'].with_name('mean.nc').is_file()]
    if missing:
        p.exit(2, f'Cannot expand coverage: {len(missing)} required input files are unavailable.\n'
                  +'\n'.join(missing)+'\nReconnect the data drive or supply --root with its current location.\n')
    print(f'Preflight passed: {len(items)} full-volume records; strict temporal coverage >0.5.', flush=True)
    if args.preflight_only:
        return
    out = args.output_folder
    out.mkdir(parents=True, exist_ok=True)
    stress, robust = out/'reynolds_shear_stresses', out/'reynolds_shear_stresses/robustness'
    phase, shear = out/'phase_transport', out/'transport_mean_shear'
    def command(script, *arguments):
        cmd = [sys.executable, '-u', str(REPO/'scripts'/script), *map(str, arguments)]
        print(subprocess.list2cmdline(cmd), flush=True)
        with (out/'run.log').open('a', encoding='utf-8') as log:
            log.write('\n'+subprocess.list2cmdline(cmd)+'\n')
            log.flush()
            with subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding='utf-8', errors='replace') as process:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if process.wait():
                    raise RuntimeError(f'Stage failed: {script}; see {out / "run.log"}')
    commands = {
        'stresses': ('plot_reynolds_shear_stresses.py', out/'references', '--pod-run', RUN, '--output-folder', stress),
        'energy': ('plot_case_energy.py', out/'references', '--pod-run', RUN, '--output-folder', out/'case_energy'),
        'robustness': ('reynolds_stress_robustness.py', '--input-folder', stress, '--output-folder', robust,
                       '--replicates', args.replicates),
        'phase': ('compare_phase_transport.py', '--input-folder', robust, '--output-folder', phase,
                  '--products-folder', phase/'phase_products', '--replicates', args.replicates,
                  '--regions', 'upper_band', 'upper_lower', 'core', 'core_narrow'),
        'shear': ('compare_transport_mean_shear.py', '--input-folder', stress, '--output-folder', shear,
                  '--regions', 'upper_band', 'upper_lower', 'core', 'core_narrow'),
        'audit': ('audit_transport_robustness.py', '--input-folder', robust, '--output-folder', out/'transport_robustness_audit',
                  '--shear-folder', shear),
        'convergence': ('check_transport_convergence.py', '--input-folder', robust, '--output-folder', out/'transport_convergence'),
        'mechanism': ('explain_coherent_transport.py', '--input-folder', robust, '--context-folder', shear,
                      '--output-folder', out/'coherent_transport_mechanism'),
        'gradients': ('compare_stress_gradients.py', '--input-folder', stress,
                      '--output-folder', out/'stress_gradients'),
    }
    status = dict(temporal_coverage_rule='valid u,v,w sample fraction > 0.5',
                  effective_min_valid_fraction=THRESHOLD, root=str(args.root),
                  selected_stages=args.stages, completed_stages=[])
    for stage in STAGES:
        if stage not in args.stages:
            continue
        if stage == 'references':
            for item in items:
                ensure_reference(item)
        elif stage == 'comparison':
            compare_coverage(args.previous, stress, out)
        elif stage == 'energy' and (out/'case_energy').exists():
            # This legacy plotting script deliberately refuses existing outputs.
            # Verify that its saved references belong to this run before reuse.
            manifest_path = out/'case_energy/manifest.json'
            if not manifest_path.is_file() or not (out/'case_energy/case_energy.csv').is_file():
                raise ValueError(f'Incomplete energy figures; inspect {out / "case_energy"}')
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            expected = {str((item['reference']/'energy_maps.h5').resolve()) for item in items}
            saved = {path for volume in manifest['volumes'] for path in volume['sources'].values()}
            if manifest['pod_run'] != RUN or expected != saved:
                raise ValueError('Saved energy figures use different references; choose a new output folder')
            print('Reusing completed energy figures for the checked references.', flush=True)
        else:
            command(*commands[stage])
            if stage == 'robustness':
                command('plot_reynolds_stress_robustness.py', '--folder', robust)
        status['completed_stages'].append(stage)
        (out/'run_status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
    print(f'Completed selected stages: {out}', flush=True)


if __name__ == '__main__':
    main()
