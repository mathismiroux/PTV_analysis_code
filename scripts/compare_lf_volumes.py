"""Extend existing >50% stress caches to 1.625D and compare LF volumes."""
from pathlib import Path
import argparse,json,subprocess,sys
import h5py

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.rerun_transport_valid50 import ensure_reference,RUN
from scripts.plot_reynolds_shear_stresses import native_statistics


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--root',type=Path,default=Path(r'D:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10'))
 p.add_argument('--base',type=Path,default=Path('outputs/figures/transport_valid_gt50'))
 p.add_argument('--skip-preparation',action='store_true',help='Plot from previously prepared caches')
 args=p.parse_args()
 if not args.skip_preparation:
  for case in ('SurgeLF','PitchLF'):
   label=f'{case}_1.625D'
   template=args.root/label/'pod_energy_valid90/forcing_response/energy_maps.h5'
   with h5py.File(template) as f: meta=json.loads(f.attrs['metadata_json'])
   item=dict(label=label,meta=meta,source=args.root/label/'interpolated_velocity.nc',reference=args.base/'references'/label/RUN/'forcing_response')
   ensure_reference(item)
   print(f'Preparing native covariance cache: {label}',flush=True)
   native_statistics(item['source'],item['reference']/'energy_maps.h5',args.base/'reynolds_shear_stresses/native'/f'{label}.h5')
 out=args.base/'lf_volume_comparison'
 def run(script,*extra):
  subprocess.run([sys.executable,str(REPO/'scripts'/script),*map(str,extra)],check=True,cwd=REPO)
 run('compare_stress_gradients.py','--input-folder',args.base/'reynolds_shear_stresses','--output-folder',out/'gradients','--stations',1,1.625,2.25,3.5,4.75,'--map-stations',1.625,2.25,'--masks','SurgeLF_PitchLF','--load-cases','SurgeLF','PitchLF','--reference-case','SurgeLF')
 common=['--input-folder',out/'gradients','--mask','SurgeLF_PitchLF','--cases','SurgeLF','PitchLF','--stations',1,1.625,2.25,3.5,4.75]
 run('plot_integrated_stress_gradients.py',*common,'--output-folder',out/'central_plane')
 run('plot_integrated_stress_gradients.py',*common,'--z-half-width',.2,'--output-folder',out/'lateral_band')
 run('diagnose_lf_volume_gradients.py','--base',args.base)
 run('audit_lf_volume_overlap.py',args.base)
 print(f'Completed LF volume comparison: {out}',flush=True)

if __name__=='__main__': main()
