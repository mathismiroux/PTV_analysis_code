from pathlib import Path
import sys,json
import numpy as np,h5py,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl
sys.path.insert(0,"scripts")
from plot_7hp_turbine_deficits import load_samples
root=Path(r"E:\binning64voxel50overlap\outputs\interpolation_x5_t2_t-x-y-z_N10")
out=Path("artifacts/ojf_sensitivity");out.mkdir(parents=True,exist_ok=True)
w=openpyxl.load_workbook("7HP_data/testdiary7HP.xlsx",data_only=True)
cases=[r for r in list(w["PD"].values)[1:] if r[1]=="wtm1" and r[7]=="yes" and r[8]==1 and r[9]]
configs=[("Static","static"),("SurgeLF","surge_lf"),("SurgeHF","surge_hf"),("PitchLF","pitch_lf"),("PitchHF","pitch_hf")]
fig,axes=plt.subplots(2,5,figsize=(19,8),sharey=True,sharex=True,layout="constrained")
audit=[]
for row,xpos in enumerate([3.5,4.75]):
 for col,(case,motion) in enumerate(configs):
  ax=axes[row,col]
  with h5py.File(root/f"{case}_{xpos:g}D"/"mean.nc") as f:
   x,y,z=[f[k][:] for k in ["x","y","z"]];ix=np.argmin(abs(x-xpos*1200));iz=np.argmin(abs(z));u=f["u_mean"][iz,:,ix].astype(float);cnt=f["vector_count"][iz,:,ix];u[(cnt<2000)|(u==0)]=np.nan; xused=float(x[ix]/1200); zused=float(z[iz]/1200)
  profiles=[]
  for xx in [int(xpos),int(xpos)+1]:
   record=next(r for r in cases if r[2]==xx and r[4]==motion)
   ids=[int(v) for v in record[9:11] if v is not None]
   samples,_=load_samples([Path("7HP_data/Data7HPpost")/f"post_rec{i}.txt" for i in ids],column=4,sign=-1)
   yy=(np.array(list(samples))-100)/1200; v=np.array([np.mean(a) for a in samples.values()]);order=np.argsort(yy);yy=yy[order];v=v[order];profiles.append((yy,v,ids))
   ax.plot(1-v/4,yy,marker=".",ls="--",lw=1,label=f"7HP {xx}D")
  yy=profiles[0][0]; vv=(1-(xpos-int(xpos)))*profiles[0][1]+(xpos-int(xpos))*np.interp(yy,profiles[1][0],profiles[1][1])
  valid=np.isfinite(u)&(y/1200>=0)&(y/1200<=.5);yp=y[valid]/1200;up=u[valid];keep=(yy>=yp.min())&(yy<=yp.max()); pv=np.interp(yy[keep],yp,up); ref=vv[keep]/4
  best=np.sum(pv*pv)/np.sum(pv*ref); dptv=1-pv/4; d7=1-ref; diff=dptv-d7
  ax.plot(1-vv/4,yy,"k.-",lw=1.5,label="7HP interpolated")
  ax.plot(1-up/4,yp,color="crimson",lw=2,label="PTV: 4 m/s")
  ax.plot(1-up/best,yp,color="darkgreen",lw=1.5,label=f"PTV fit: {best:.2f} m/s")
  ax.axhline(.5,color=".3",ls=":");ax.grid(alpha=.25);ax.set_title(f"{case}, {xpos:g}D\nfit {best:.2f} m/s; mean difference {diff.mean():+.3f}",fontsize=10);ax.set_ylim(0,.52);ax.set_xlim(0,.72)
  if row==1: ax.set_xlabel("streamwise deficit")
  if col==0:ax.set_ylabel("height above hub / D")
  if row==0 and col==0:ax.legend(fontsize=7,loc="lower left")
  audit.append(dict(case=case,volume=xpos,ptv_x=xused,ptv_z=zused,fit_speed_m_s=float(best),mean_deficit_difference=float(diff.mean()),rmse_at_4=float(np.sqrt(np.mean(diff**2))),rmse_fit=float(np.sqrt(np.mean((1-pv/best-d7)**2))),heights=yy[keep].tolist(),ptv_deficits=dptv.tolist(),probe_deficits=d7.tolist(),recordings=[a[2] for a in profiles]))
fig.suptitle("PTV centre-plane vs 7HP: all cases (7HP reference 4 m/s)")
fig.savefig(out/"all_cases_comparison.png",dpi=180);fig.savefig(out/"all_cases_comparison.pdf")
(out/"all_cases_audit.json").write_text(json.dumps(audit,indent=2))
for a in audit:print(a["volume"],a["case"],round(a["fit_speed_m_s"],3),round(a["mean_deficit_difference"],4),round(a["rmse_at_4"],4),round(a["rmse_fit"],4))
