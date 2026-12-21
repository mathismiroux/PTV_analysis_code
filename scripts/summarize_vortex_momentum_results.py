"""Build publication tables and uncertainty summaries from saved calculations."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import OUT,STATIONS,CASES,boot_indices,div,weights,avg

def main():
    r=pd.read_csv(OUT/'regional.csv')
    rows=[]
    for keys,g in r.groupby(['station','case','region','validity']):
        row=dict(zip(['station','case','region','validity'],keys))
        row['coverage']=g.coverage.mean()
        for col in ['u','uv','coh','res','x_D']:
            row[col]=np.average(g[col],weights=g.coverage) if g.coverage.sum()>0 else np.nan
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'pooled_regions.csv',index=False)
    h=pd.read_csv(OUT/'harmonics.csv').merge(r[r.validity==.5][['station','case','region','plane','coverage']],
        on=['station','case','region','plane'],validate='many_to_one')
    rows=[]
    for keys,g in h.groupby(['station','case','region','harmonics']):
        row=dict(zip(['station','case','region','harmonics'],keys))
        for col in ['harmonic_uv','total_uv','phase32_uv']:row[col]=np.average(g[col],weights=g.coverage)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'pooled_harmonics.csv',index=False)
    # Per-frame summaries, then joint temporal resampling of all planes.
    p=pd.read_csv(OUT/'peak_frame_statistics.csv')
    cols=['n','median_Q','median_abs_gamma','median_spacing_D','median_local_u']
    p=p.groupby(['station','case','threshold','frame'],as_index=False)[cols].mean()
    p['cycle']=p.frame//100
    rows=[];ratio=[]
    for station in STATIONS:
        for threshold in [20,40,60,80]:
            for length in [1,2,4]:
                draws={};estimates={}
                for ci,case in enumerate(CASES):
                    g=p[(p.station==station)&(p.case==case)&(p.threshold==threshold)]
                    counts=boot_indices(np.random.default_rng(935+ci),length=length,reps=5000)
                    for col in cols:
                        sums=g.groupby('cycle')[col].sum().reindex(range(20),fill_value=0).to_numpy()
                        ns=g.groupby('cycle')[col].count().reindex(range(20),fill_value=0).to_numpy()
                        boot=div(counts@sums,counts@ns)
                        draws[(case,col)]=boot;estimates[(case,col)]=g[col].mean()
                        lo,hi=np.nanquantile(boot,[.025,.975])
                        rows.append(dict(station=station,case=case,threshold=threshold,block_cycles=length,
                                         variable=col,estimate=g[col].mean(),low=lo,high=hi,frames=int(ns.sum())))
                for col in cols:
                    a,b=draws[('SurgeLF',col)],draws[('Static',col)]
                    rat=a/b;delta=a-b
                    lo,hi=np.nanquantile(rat,[.025,.975]);dl,dh=np.nanquantile(delta,[.025,.975])
                    ratio.append(dict(station=station,threshold=threshold,block_cycles=length,variable=col,
                        ratio=estimates[('SurgeLF',col)]/estimates[('Static',col)],low=lo,high=hi,
                        difference=estimates[('SurgeLF',col)]-estimates[('Static',col)],diff_low=dl,diff_high=dh))
    pd.DataFrame(rows).to_csv(OUT/'peak_bootstrap.csv',index=False)
    pd.DataFrame(ratio).to_csv(OUT/'peak_case_ratios.csv',index=False)
    # Temporal-validity thresholds on a fixed common mask at each threshold.
    support=[]
    for station in STATIONS:
        for iz in range(3):
            ss={c:np.load(OUT/f'{c}_{station}_plane{iz}_stats.npz') for c in CASES}
            x,y=ss['Static']['x'],ss['Static']['y'];xr=(x[0]+.1*np.ptp(x),x[-1]-.1*np.ptp(x))
            for cutoff in [.5,.6,.7,.8,.9]:
                mask=ss['Static']['common']&(ss['Static']['valid']>cutoff)&(ss['SurgeLF']['valid']>cutoff)
                for region,yr in {'upper':(.35,.65),'inner':(0.,.25)}.items():
                    w=weights(x,y,mask,xr,yr)
                    for case in CASES:
                        support.append(dict(station=station,plane=iz,case=case,cutoff=cutoff,region=region,
                            coverage=w.sum()/((xr[1]-xr[0])*(yr[1]-yr[0])),u=avg(ss[case]['u'],w),uv=avg(ss[case]['uv'],w)))
    pd.DataFrame(support).to_csv(OUT/'support_sensitivity.csv',index=False)
    print('Publication tables complete',flush=True)

if __name__=='__main__':main()
