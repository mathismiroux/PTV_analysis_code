"""Audit overlapping 1.625D and 2.25D LF recordings on one common grid/mask."""
from pathlib import Path
import json,sys
import h5py,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.reynolds_stress_robustness import load_station
from scripts.plot_reynolds_shear_stresses import align_station,cell_edges,clipped_widths,save_figure,fingerprint
from scripts.compare_transport_mean_shear import mean_fields
from scripts.compare_stress_gradients import gradient_fields
from scripts.common_mask_slab_velocity import align_axis
from scripts.plot_integrated_stress_gradients import integrate


def main():
 base=Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs/figures/transport_valid_gt50')
 out=base/'lf_volume_comparison/diagnostics';out.mkdir(parents=True,exist_ok=True)
 loaded={}
 for station in (1.625,2.25):
  for case,v in load_station(base/'reynolds_shear_stresses',station,('SurgeLF','PitchLF')).items(): loaded[f'{case}_{station:g}D']=v
 coords,aligned,_,_=align_station(loaded,'SurgeLF_2.25D')
 means,supports,sources,checks=mean_fields(loaded,coords)
 common=np.logical_and.reduce(list(supports.values()))
 fields={};valid=[]
 for case in loaded:
  for step in (1,2):
   a,m=gradient_fields(aligned[case],means[case],coords,common,step);fields[case,step]=a;valid.append(m)
 common &= np.logical_and.reduce(valid)
 z,y,x=coords
 pm=align_axis(np.zeros(common.shape),common,z,np.array([0.]),0)[1][0]
 wx=clipped_widths(cell_edges(x),(1.9,2.0));wy=clipped_widths(cell_edges(y),(0,.5));w=wy[:,None]*wx[None,:]
 rows,profiles=[],[]
 for case in loaded:
  for step in (1,2):
   vals=dict(fields[case,step],U=means[case],**{k:aligned[case][k]/16 for k in ('coherent_uv','coherent_uu','coherent_vv')})
   vals={k:align_axis(v,common,z,np.array([0.]),0)[0][0] for k,v in vals.items()}
   row=dict(case=case,stencil_step=step)
   for k,a in vals.items():
    integral,interval,supported,coverage=integrate(a,pm,w,.05)
    row[k]=supported if k in ('U','coherent_uv','coherent_uu','coherent_vv') else interval
    row['coverage_fraction']=coverage
   rows.append(row)
   for iy,yv in enumerate(y):
    active=pm[iy]&(wx>0); ww=wx[active]
    pr=dict(case=case,stencil_step=step,y_D=yv,axial_coverage=ww.sum()/.1)
    for k,a in vals.items():pr[k]=float(np.sum(a[iy,active]*ww)/ww.sum()) if len(ww) else np.nan
    profiles.append(pr)
 frame=pd.DataFrame(rows);pr=pd.DataFrame(profiles)
 frame.to_csv(out/'overlap_common_grid.csv',index=False);pr.to_csv(out/'overlap_common_grid_profiles.csv',index=False)
 fig,axes=plt.subplots(2,3,figsize=(12,8),sharey=True,layout='constrained')
 for i,c in enumerate(('SurgeLF','PitchLF')):
  for st,ls in ((1.625,'-'),(2.25,'--')):
   sub=pr[(pr.case==f'{c}_{st:g}D')&(pr.stencil_step==1)];good=sub.axial_coverage>=.9
   for j,k in enumerate(('coherent_uv','coherent_Gy','coherent_Gz')):
    axes[i,j].plot(sub[k].where(good),sub.y_D,ls,label=f'{st:g}D volume')
    axes[i,j].set(xlabel=k,ylabel=c+' y/D',ylim=(0,.52));axes[i,j].axvline(0,color='.6',lw=.7);axes[i,j].grid(alpha=.2)
 axes[0,0].legend(fontsize=8)
 fig.suptitle('Overlap audit: 1.9<x/D<2.0, z/D=0\nSame grid and derivative support; profiles shown with at least 90% axial coverage')
 save_figure(fig,out,'overlap_common_grid')
 (out/'overlap_manifest.json').write_text(json.dumps(dict(sources=sources,mean_checks=checks,reference_grid='SurgeLF_2.25D restricted to geometric overlap',support='Intersection across both LF cases, both volumes, both stencils and all partitions',x_bounds=[1.9,2.0],y_bounds=[0,.5],z_plane=0),indent=2))
 print(frame[['case','stencil_step','coverage_fraction','coherent_Gy','coherent_Gz','coherent_G','U']].to_string(index=False))

if __name__=='__main__': main()
