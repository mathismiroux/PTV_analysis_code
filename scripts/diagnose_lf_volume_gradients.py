"""Compare LF volumes and diagnose the PitchLF 2.25D gradient decrease.

Reads existing gradient/stress caches. A second reduction uses identical y
support at every x in each acquisition; no missing interval is reconstructed.
"""
from pathlib import Path
import argparse
import h5py,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common_mask_slab_velocity import align_axis
from scripts.plot_reynolds_shear_stresses import cell_edges,clipped_widths,align_station,save_figure
from scripts.reynolds_stress_robustness import load_station


def project(a,mask,z): return align_axis(a,mask,z,np.array([0.]),0)[0][0]


def analyse(station,base):
 folder=base/'lf_volume_comparison'
 table=pd.read_csv(folder/'gradients/region_summary.csv')
 centres=sorted(table[table.station_D==station].x_D.unique())
 with h5py.File(folder/f'gradients/gradients_{station:g}D.h5') as f:
  z,y,x=[f[a+'_D'][:] for a in 'zyx']
  g=f['SurgeLF_PitchLF']; mask=g['gradient_support'][:].astype(bool)
  pm=align_axis(np.zeros(mask.shape),mask,z,np.array([0.]),0)[1][0]
  fields={(c,s):{k:project(v[:],mask,z) for k,v in g[f'step{s}/{c}'].items()} for c in ('SurgeLF','PitchLF') for s in (1,2)}
 loaded=load_station(base/'reynolds_shear_stresses',station,('SurgeLF','PitchLF'))
 coords,aligned,_,_=align_station(loaded,'SurgeLF')
 for a,b in zip(coords,(z,y,x)): np.testing.assert_array_equal(a,b)
 cov={c:{k:project(aligned[c][k]/16,np.isfinite(aligned[c]['coherent_uv']),z) for k in ('coherent_uv','coherent_uu','coherent_vv')} for c in loaded}
 xe=cell_edges(x); wy=clipped_widths(cell_edges(y),(0,.5))
 active_x=clipped_widths(xe,(centres[0]-.05,centres[-1]+.05))>0
 fixed=np.all(pm[:,active_x],axis=1)
 rows,profiles=[],[]
 for c in loaded:
  for step in (1,2):
   values=fields[c,step]
   for centre in centres:
    wx=clipped_widths(xe,(centre-.05,centre+.05)); active=wx>0
    original=wy[:,None]*wx[None,:]*pm
    fw=wy[:,None]*wx[None,:]*pm*fixed[:,None]
    row=dict(station_D=station,case=c,stencil_step=step,x_D=centre,coverage_fraction=original.sum()/.05,fixed_coverage_fraction=fw.sum()/.05)
    for key,a in values.items():
     for name,w in [('observed',original),('fixed',fw)]:
      good=w>0
      row[key+'_'+name]=float(np.sum(a[good]*w[good])/.05) if np.all(np.isfinite(a[good])) else np.nan
    row['U_fixed_supported']=row['U_fixed']/row['fixed_coverage_fraction'] if row['fixed_coverage_fraction'] else np.nan
    upper=clipped_widths(cell_edges(y),(.35,.45))[:,None]*wx[None,:]*pm*fixed[:,None]
    for k,a in cov[c].items():
     good=upper>0
     row[k+'_upper']=float(np.sum(a[good]*upper[good])/upper.sum()) if upper.sum() and np.all(np.isfinite(a[good])) else np.nan
    row['alignment_upper']=row['coherent_uv_upper']/np.sqrt(row['coherent_uu_upper']*row['coherent_vv_upper'])
    rows.append(row)
    for iy,yv in enumerate(y):
     good=active & pm[iy]
     pr=dict(station_D=station,case=c,stencil_step=step,x_D=centre,y_D=yv,axial_coverage=float(np.sum(wx*pm[iy])/.1),fixed_y=bool(fixed[iy]))
     for k,a in dict(values,**cov[c]).items():
      pr[k]=float(np.sum(a[iy,good]*wx[good])/np.sum(wx[good])) if good.any() else np.nan
     profiles.append(pr)
 return rows,profiles


def render_volumes(frame,out):
 colors=plt.cm.tab10.colors
 fig,axes=plt.subplots(3,2,figsize=(11,10),sharex=True,sharey='row',layout='constrained')
 for j,c in enumerate(('SurgeLF','PitchLF')):
  for i,key in enumerate(('total_Gy','coherent_Gy','coherent_Gz')):
   ax=axes[i,j]
   for n,(station,sub) in enumerate(frame[(frame.case==c)&(frame.stencil_step==1)].groupby('station_D')):
    sub=sub.sort_values('x_D')
    ax.plot(sub.x_D,sub[key+'_observed'],'o-',color=colors[n],ms=4,label=f'{station:g}D volume')
   ax.axhline(0,color='.6',lw=.7);ax.grid(alpha=.2)
   ax.set(ylabel=key+' (observed integral / 0.5)',xlabel='x/D' if i==2 else '',title=c if i==0 else '')
 axes[0,1].legend(fontsize=8,ncol=2)
 fig.suptitle('LF volumes: z/D=0, 0<y/D<0.5; common surge/pitch support\nSeparate acquisitions shown separately; no gap filling')
 save_figure(fig,out,'lf_volumes_comparison')


def render_pitch(frame,profiles,out):
 sub=frame[(frame.case=='PitchLF')&(frame.station_D==2.25)&(frame.stencil_step==1)].sort_values('x_D')
 fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
 ax=axes[0,0]
 for key,color in [('coherent_Gy','red'),('residual_Gy','gray')]:
  ax.plot(sub.x_D,sub[key+'_observed'],'o-',color=color,label=key+' original support')
  ax.plot(sub.x_D,sub[key+'_fixed'],'--',color=color,label=key+' fixed y support')
 ax.set(ylabel='Observed integral / 0.5',xlabel='x/D',title='Vertical contribution and fixed support');ax.legend(fontsize=7)
 ax=axes[0,1]
 for key,label in [('coherent_Gy_fixed','Coherent Gy'),('coherent_My_fixed','Coherent My'),('U_fixed_supported','Mean U/Uinf')]:
  ax.plot(sub.x_D,sub[key]/sub[key].iloc[0],'o-',label=label)
 ax.set(xlabel='x/D',ylabel='Value / first-slab value',title='Gradient decrease versus U normalization');ax.legend(fontsize=8)
 ax=axes[0,2]
 ax.plot(sub.x_D,sub.coverage_fraction,'o-',label='Original support')
 ax.plot(sub.x_D,sub.fixed_coverage_fraction,'--',label='Fixed downstream support')
 ax.set(xlabel='x/D',ylabel='Supported height / 0.5D',ylim=(0,1.04),title='Coverage');ax.legend(fontsize=8)
 for xv in (sub.x_D.iloc[0],sub.x_D.iloc[len(sub)//2],sub.x_D.iloc[-1]):
  pr=profiles[(profiles.case=='PitchLF')&(profiles.station_D==2.25)&(profiles.stencil_step==1)&np.isclose(profiles.x_D,xv)]
  good=(pr.axial_coverage>=.999)&pr.y_D.between(0,.55)
  for ax,key in ((axes[1,0],'coherent_uv'),(axes[1,1],'coherent_Gy')):
   ax.plot(pr[key].where(good),pr.y_D,label=f'x/D={xv:g}')
 axes[1,0].set(xlabel='Coherent Ruv / Uinf²',ylabel='y/D',title='Underlying coherent shear stress')
 axes[1,1].set(xlabel='Coherent Gy',ylabel='y/D',title='Local vertical contribution')
 for ax in axes[1,:2]:ax.axvline(0,color='.6',lw=.7);ax.legend(fontsize=8)
 ax=axes[1,2]
 for key,label in [('coherent_uu_upper','Coherent u variance'),('coherent_vv_upper','Coherent v variance'),('alignment_upper','Signed normalized covariance')]:
  ax.plot(sub.x_D,sub[key]/sub[key].iloc[0],'o-',label=label)
 ax.set(xlabel='x/D',ylabel='Value / first-slab value',title='Upper strip: 0.35<y/D<0.45');ax.legend(fontsize=7)
 for ax in axes.ravel(): ax.grid(alpha=.18)
 fig.suptitle('Pitch LF, 2.25D volume: why the vertically integrated term decreases\nFixed support is the y intersection over all retained x planes; normalization still uses requested 0.5D')
 save_figure(fig,out,'pitch_2.25D_decline_diagnostics')


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--base',type=Path,default=Path('outputs/figures/transport_valid_gt50'))
 args=p.parse_args();out=args.base/'lf_volume_comparison/diagnostics';out.mkdir(parents=True,exist_ok=True)
 rows,profiles=[],[]
 for st in (1,1.625,2.25,3.5,4.75):
  r,p=analyse(st,args.base);rows.extend(r);profiles.extend(p)
 frame=pd.DataFrame(rows);pr=pd.DataFrame(profiles)
 frame.to_csv(out/'fixed_support_comparison.csv',index=False);pr.to_csv(out/'central_profiles.csv',index=False)
 render_volumes(frame,out);render_pitch(frame,pr,out)
 print('Saved diagnostics:',out,flush=True)

if __name__=='__main__':main()
