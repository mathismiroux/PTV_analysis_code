"""Threshold/plane sensitivity of Eulerian Q maxima and fixed-aperture circulation.

No peak count is interpreted as a number of independent vortices or a merger rate.
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial.distance import cdist
from skimage.morphology import h_maxima
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import OUT,load,valid,STATIONS,CASES

def measure_case(a, station, case, common_masks):
    summaries=[];allpeaks=[]
    x,y=a['x'],a['y'];dx,dy=np.median(np.diff(x)),np.median(np.diff(y))
    xr=(x[0]+.1*np.ptp(x),x[-1]-.1*np.ptp(x))
    yy,xx=np.meshgrid(y,x,indexing='ij');radius=.04
    rr=int(np.ceil(radius/min(dx,dy)));jj,ii=np.mgrid[-rr:rr+1,-rr:rr+1]
    disk=(ii*dx)**2+(jj*dy)**2<=radius**2
    for iz in range(3):
        common=common_masks[iz]
        ok=valid(a,iz)&np.isfinite(a['qcri'][:,iz])&np.isfinite(a['vorz'][:,iz])
        for frame in range(0,len(a['t']),2):
            q=a['qcri'][frame,iz];om=a['vorz'][frame,iz]
            good=ok[frame];surface=np.where(good,q,0.)
            tops=h_maxima(surface,2.)&good&(q>=20)
            labs,n=ndimage.label(tops,structure=np.ones((3,3)))
            candidates=[]
            for lab in range(1,n+1):
                iy,ix=np.where(labs==lab);best=np.argmax(q[iy,ix]);candidates.append((iy[best],ix[best]))
            candidates.sort(key=lambda p:-q[p]);chosen=[]
            for iy,ix in candidates:
                if om[iy,ix]==0:continue
                if any(np.hypot(x[ix]-x[jx],y[iy]-y[jy])<.023 for jy,jx in chosen):continue
                chosen.append((iy,ix))
            # Full disk validity and signed integral; no threshold-dependent basin.
            complete=ndimage.binary_erosion(good,structure=disk,border_value=0)
            gam=ndimage.convolve(np.where(good,om,0.),disk.astype(float),mode='constant')*dx*dy
            peaks=[]
            for iy,ix in chosen:
                if not (xr[0]<x[ix]<xr[1] and .35<y[iy]<.65 and common[iy,ix]):continue
                peaks.append(dict(station=station,case=case,plane=iz,frame=frame,time_s=frame*.005,
                                  x_D=x[ix],y_D=y[iy],sign=np.sign(om[iy,ix]),Q=q[iy,ix],
                                  gamma_disk=gam[iy,ix] if complete[iy,ix] else np.nan,
                                  local_u=a['u'][frame,iz,iy,ix]))
            allpeaks.extend(peaks)
            for threshold in [20,40,60,80]:
                selected=[p for p in peaks if p['Q']>=threshold]
                distances=[]
                for sign in [-1,1]:
                    coords=np.array([[p['x_D'],p['y_D']] for p in selected if p['sign']==sign])
                    if len(coords)>1:
                        dd=cdist(coords,coords);np.fill_diagonal(dd,np.inf);distances.extend(dd.min(1))
                summaries.append(dict(station=station,case=case,plane=iz,frame=frame,time_s=frame*.005,
                    threshold=threshold,n=len(selected),median_Q=np.median([p['Q'] for p in selected]) if selected else np.nan,
                    median_abs_gamma=np.nanmedian([abs(p['gamma_disk']) for p in selected]) if selected else np.nan,
                    median_spacing_D=np.median(distances) if distances else np.nan,
                    median_local_u=np.median([p['local_u'] for p in selected]) if selected else np.nan))
        print('Peaks',station,case,iz,flush=True)
    return summaries, allpeaks

def main():
    summaries=[];allpeaks=[]
    for station in STATIONS:
        for case in CASES:
            a=load(case,station)
            common_masks=[np.load(OUT/f'{case}_{station}_plane{iz}_stats.npz')['common'] for iz in range(3)]
            summaries_case, peaks_case=measure_case(a,station,case,common_masks)
            summaries.extend(summaries_case)
            allpeaks.extend(peaks_case)
        pd.DataFrame(summaries).to_csv(OUT/'peak_frame_statistics.csv',index=False)
        pd.DataFrame(allpeaks).to_csv(OUT/'instantaneous_peaks.csv.gz',index=False,compression='gzip')

if __name__=='__main__':
    import warnings
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    main()
