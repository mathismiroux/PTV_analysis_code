"""Apply the transport common mask to saved peak centres without re-detection.

This is an optional migration for an existing ensemble. New ensemble runs already
apply this mask. Repeating the restriction is idempotent.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import OUT,STATIONS,CASES

def main():
    df=pd.read_csv(OUT/'instantaneous_peaks.csv.gz');kept=[];audit=[];summaries=[]
    for station in STATIONS:
        for case in CASES:
            for iz in range(3):
                g=df[(df.station==station)&(df.case==case)&(df.plane==iz)].copy()
                s=np.load(OUT/f'{case}_{station}_plane{iz}_stats.npz');x,y=s['x'],s['y']
                ix=np.argmin(abs(g.x_D.to_numpy()[:,None]-x[None]),axis=1)
                iy=np.argmin(abs(g.y_D.to_numpy()[:,None]-y[None]),axis=1)
                use=s['common'][iy,ix]
                audit.append(dict(station=station,case=case,plane=iz,geometric_peaks=len(g),common_support_peaks=int(use.sum())))
                g=g[use];kept.append(g)
                columns=['Q','gamma_disk','local_u','sign','x_D','y_D']
                grouped={k:v[columns].to_numpy() for k,v in g.groupby('frame')}
                for frame in range(0,2000,2):
                    h=grouped.get(frame,np.empty((0,6)))
                    for threshold in [20,40,60,80]:
                        p=h[h[:,0]>=threshold];distances=[]
                        for sign in [-1,1]:
                            z=p[p[:,3]==sign]
                            if len(z)>1:
                                dd=cdist(z[:,4:],z[:,4:]);np.fill_diagonal(dd,np.inf)
                                distances.extend(dd.min(1))
                        gamma=np.abs(p[:,1]);gamma=gamma[np.isfinite(gamma)]
                        summaries.append(dict(station=station,case=case,plane=iz,frame=frame,time_s=frame*.005,
                            threshold=threshold,n=len(p),median_Q=np.median(p[:,0]) if len(p) else np.nan,
                            median_abs_gamma=np.median(gamma) if len(gamma) else np.nan,
                            median_spacing_D=np.median(distances) if distances else np.nan,
                            median_local_u=np.median(p[:,2]) if len(p) else np.nan))
                print('Common support',station,case,iz,flush=True)
    pd.concat(kept,ignore_index=True).to_csv(OUT/'instantaneous_peaks.csv.gz',index=False,compression='gzip')
    pd.DataFrame(summaries).to_csv(OUT/'peak_frame_statistics.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'peak_support_audit.csv',index=False)
    print('Common peak-centre support applied',flush=True)

if __name__=='__main__':main()
