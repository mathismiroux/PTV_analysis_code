from pathlib import Path
import sys,csv
import numpy as np,h5py,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,'scripts')
from plot_7hp_turbine_deficits import load_samples
import openpyxl
root=Path(r'E:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10')
out=Path('artifacts/ojf_sensitivity');out.mkdir(parents=True,exist_ok=True)
w=openpyxl.load_workbook('7HP_data/testdiary7HP.xlsx',data_only=True);cases=[r for r in list(w['PD'].values)[1:] if r[1]=='wtm1' and r[7]=='yes' and r[8]==1 and r[9]]
fig,axes=plt.subplots(1,2,figsize=(11,6),sharey=True,layout='constrained')
for ax,(case,motion,xpos) in zip(axes,[('Static_4.75D','static',4.75),('SurgeLF_4.75D','surge_lf',4.75)]):
 with h5py.File(root/case/'mean.nc') as f:
  x,y,z=[f[k][:] for k in ['x','y','z']];ix=np.argmin(abs(x-xpos*1200));iz=np.argmin(abs(z));u=f['u_mean'][iz,:,ix].astype(float);cnt=f['vector_count'][iz,:,ix];u[(cnt<2000)|(u==0)]=np.nan; xused=x[ix]/1200;zused=z[iz]/1200
 for xx in ([3,4] if xpos==3.5 else [4,5]):
  r=next(r for r in cases if r[2]==xx and r[4]==motion);ids=[int(v) for v in r[9:11] if v is not None];s,_=load_samples([Path('7HP_data/Data7HPpost')/f'post_rec{i}.txt' for i in ids],column=4,sign=-1);yy=(np.array(list(s))-100)/1200;v=np.array([np.mean(a) for a in s.values()]);ax.plot(1-v/4,yy,'o--',label=f'7HP x/D={xx}')
  if xx==int(xpos): lo=(yy,v)
  else: hi=(yy,v)
 yy=lo[0]; vv=(1-(xpos-int(xpos)))*lo[1]+(xpos-int(xpos))*np.interp(yy,hi[0],hi[1]);valid=np.isfinite(u)&(y/1200>=0)&(y/1200<=.5); yp=y[valid]/1200;up=u[valid];keep=(yy>=yp.min())&(yy<=yp.max()); target=vv[keep]/4; pv=np.interp(yy[keep],yp,up); a=np.sum(pv*target)/np.sum(pv*pv);best=1/a
 ax.plot(1-vv/4,yy,'k.-',label='7HP interpolated in x')
 for U in [3.6,4.0,4.4,best]:ax.plot(1-up/U,yp,label=f'PTV Uref={U:.2f} m/s'+(' (fit)' if U==best else ''))
 ax.set(title=f'{case}: PTV x/D={xused:.3f}, z/D={zused:.3f}',xlabel='Streamwise deficit');ax.axhline(.5,color='k',ls=':');ax.grid(alpha=.3);ax.legend(fontsize=8);print(case,'best',best,'heights',yy[keep], 'RMSE',np.sqrt(np.mean((1-pv/best-(1-target))**2)),'x',xused,'z',zused)
axes[0].set_ylabel('Height above hub / D');axes[0].set_ylim(0,.7);fig.suptitle('Reference-speed sensitivity: PTV centre-plane and 7HP profiles');fig.savefig(out/'static_comparison.png',dpi=180);fig.savefig(out/'static_comparison.pdf');

