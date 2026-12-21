"""Assemble matched contrasts and render manuscript figures from saved tables."""
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from transport_figure_inputs import OUT,BASE,STATIONS,CASES,stress
from transport_figure_bootstrap import SEED,DURATIONS
PAIRS=[(c,'Static') for c in CASES if c!='Static']+[('SurgeLF','SurgeHF'),('PitchLF','PitchHF'),('PitchLF','SurgeLF'),('PitchHF','SurgeHF')]
ID=['region','step','x_D','quantity']

def interval(v,identity):
    valid=np.isfinite(v)
    n=valid.sum()
    lo,hi=np.nanpercentile(v,[2.5,97.5]) if n==len(v) else (np.nan,np.nan)
    first=np.percentile(v[:len(v)//2],[2.5,97.5]) if valid.all() else [np.nan]*2
    return dict(**identity,attempted=len(v),successful=n,low95=lo,high95=hi,half_draw_low=first[0],half_draw_high=first[1],
        invalid_reason='' if valid.all() else 'empty native voxel or nonpositive resampled local denominator on fixed support')

def tables():
    points=pd.concat([pd.read_csv(OUT/f'points_{s:g}.csv') for s in STATIONS],ignore_index=True)
    points['x_D']=points.x_D.round(8)
    contrasts=[];intervals=[];bench=[]
    for station,g in points.groupby('station_D'):
        lookup={}; draws={}
        for case in CASES:
            p=OUT/f'draws_{case}_{station:g}.npz'
            with np.load(p) as f:
                labels=pd.DataFrame(json.loads(str(f['labels'])))
                labels['x_D']=labels.x_D.round(8)
                ids=labels.set_index(ID).index
                estim=g[g.case==case].set_index(ID).loc[ids].estimate
                np.testing.assert_allclose(f['s0'][0],estim,atol=1e-7)
                lookup[case]=dict(zip(ids,range(len(ids))))
                draws[case]={duration:f[f's{int(duration)}'] for duration in DURATIONS}
                bench.append(dict(station_D=station,case=case,elapsed_seconds=float(f['elapsed']),native_voxels=int(f['native_cells'])))
            for key,idx in lookup[case].items():
                ident=dict(zip(ID,key))
                for duration in DURATIONS:
                    intervals.append(interval(draws[case][duration][:,idx],dict(**ident,station_D=station,series=case,block_s=duration)))
        for a,b in PAIRS:
            left=g[g.case==a].set_index(ID);right=g[g.case==b].set_index(ID)
            common=left.index.intersection(right.index)
            np.testing.assert_allclose(left.loc[common,'coverage'],right.loc[common,'coverage'])
            d=left.loc[common,['coverage','estimate']].copy()
            d['estimate']-=right.loc[common,'estimate']
            label=a+' minus '+b
            contrasts.append(d.reset_index().assign(station_D=station,series=label))
            for key in lookup[a].keys() & lookup[b].keys():
                for duration in DURATIONS:
                    diff=draws[a][duration][:,lookup[a][key]]-draws[b][duration][:,lookup[b][key]]
                    intervals.append(interval(diff,dict(**dict(zip(ID,key)),station_D=station,series=label,block_s=duration)))
    intervals=pd.DataFrame(intervals)
    interval_primary=intervals[intervals.block_s==1].drop(columns='block_s')
    def finish(frame,name):
        frame.merge(interval_primary,on=ID+['station_D','series'],how='left',validate='one_to_one').to_csv(OUT/name,index=False)
    finish(points.rename(columns={'case':'series'}),'estimates.csv')
    finish(pd.concat(contrasts),'contrasts.csv')
    intervals.to_csv(OUT/'intervals_by_duration.csv',index=False)
    pd.DataFrame(bench).to_csv(OUT/'benchmark.csv',index=False)

def bars(ax,g,color):
    v=g.dropna(subset=['low95','high95'])
    ax.vlines(v.x_D,v.low95,v.high95,color=color,lw=1.2,zorder=5)
    for k in ('low95','high95'):ax.plot(v.x_D,v[k],ls='none',marker='_',ms=5,color=color,zorder=5)

def figure15(points):
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True,layout='constrained')
    for row,region in enumerate(('upper_band','core')):
        for col,part in enumerate(('total','coherent','residual')):
            ax=axes[row,col]
            d=points[(points.region==region)&(points.quantity==part+'_Ruv')&(points.station_D!=1.625)]
            for (case,station),g in d.groupby(['series','station_D']):
                g=g.sort_values('x_D')
                stress.supported_curve(ax,g.rename(columns={'coverage':'coverage_fraction'}).to_dict('records'),g.estimate,case)
                bars(ax,g[g.coverage>=.1],stress._case_style(CASES.index(case))['color'])
            ax.set_title(part.capitalize());ax.axhline(0,color='.6',lw=.7);ax.grid(alpha=.15)
            if col==0:ax.set_ylabel(region.replace('_',' ')+'\n'+r'$R_{uv}/U_\infty^2$')
            if row==1:ax.set_xlabel('$x/D$')
    stress.legend(fig)
    fig.supxlabel('Capped bars show 95% block intervals at the selected slab in each acquisition. Open symbols and dotted segments indicate 10–50% coverage.',fontsize=9)
    fig.savefig(OUT/'Figure15.png',dpi=300);plt.close(fig)

COLORS={'total_Gperp':'black','total_Gy':'blue','total_Gz':'#7878ff','coherent_Gy':'red','residual_Gy':'#738288','coherent_Gz':'#fb4597','residual_Gz':'#969fa6'}
SPECS=[('total_Gperp','total_Gy','total_Gz'),('total_Gy','coherent_Gy','residual_Gy'),('total_Gz','coherent_Gz','residual_Gz')]
def figure16(points):
    d=points[(points.region=='centre')&(points.coverage>=.5)&points.quantity.isin(COLORS)].copy()
    # Mask low coverage within segments so unsupported interior points do not create a connecting line.
    allpoints=points[(points.region=='centre')&points.quantity.isin(COLORS)].copy()
    allpoints.loc[allpoints.coverage<.5,['estimate','low95','high95']]=np.nan
    for freq in ['LF','HF']:
        fig,axes=plt.subplots(3,2,figsize=(11.9,10),sharex=True,sharey='row')
        for col,motion in enumerate(('Surge','Pitch')):
            for row,terms in enumerate(SPECS):
                ax=axes[row,col]
                selected=allpoints[(allpoints.series==motion+freq)&allpoints.quantity.isin(terms)]
                for (term,station),g in selected.groupby(['quantity','station_D']):
                    g=g.sort_values('x_D');wide=g.pivot(index='x_D',columns='step',values='estimate')
                    ax.fill_between(wide.index.to_numpy(),wide.min(axis=1).to_numpy(),wide.max(axis=1).to_numpy(),color=COLORS[term],alpha=.10)
                    s=g[g.step==1];marker={'total':'o','coherent':'*','residual':'s'}[term.split('_')[0]]
                    ax.plot(s.x_D,s.estimate,ls=':' if station==1.625 else '-',color=COLORS[term],lw=1)
                    for good,fill in [(s.coverage>=.8,COLORS[term]),(s.coverage<.8,'white')]:
                        ax.plot(s.x_D[good],s.estimate[good],ls='none',marker=marker,ms=3,mfc=fill,color=COLORS[term])
                    bars(ax,s,COLORS[term])
                ref=terms[0]
                for station,g in allpoints[(allpoints.series=='Static')&(allpoints.quantity==ref)&(allpoints.step==1)].groupby('station_D'):
                    g=g.sort_values('x_D');ax.plot(g.x_D,g.estimate,'--',color='.4',lw=.9);bars(ax,g,'.4')
                ax.set_title((motion+' '+freq) if row==0 else '')
                ax.text(.01,1.015,f'({chr(97+2*row+col)})',transform=ax.transAxes,fontsize=10)
                # Same axis ranges in the two frequency companions.
                pool=d[d.quantity.isin(terms)]
                low=np.nanmin(pool[['estimate','low95']]);high=np.nanmax(pool[['estimate','high95']]);pad=(high-low)*.08
                ax.set_ylim(low-pad,high+pad)
                ax.grid(alpha=.15);ax.axhline(0,color='.55',lw=.6)
                if col==0:ax.set_ylabel(['Total transverse terms','Vertical terms','Lateral terms'][row]+'\nIntegral / requested height')
                if row==2:ax.set_xlabel('$x/D$')
                if col==1:
                    labels=[t.replace('Gperp','G⊥').replace('_',' ') for t in terms]
                    handles=[Line2D([],[],color=COLORS[t],label=l) for t,l in zip(terms,labels)]
                    handles.append(Line2D([],[],color='.4',ls='--',label='Static '+ref.split('_')[-1].replace('perp','⊥')))
                    ax.legend(handles=handles,loc='center left',bbox_to_anchor=(1,.5),fontsize=9)
        fig.subplots_adjust(left=.085,right=.83,bottom=.14,top=.93,wspace=.14,hspace=.29)
        fig.text(.085,.035,'z/D = 0, 0 < y/D < 0.5. Capped bars: 95% block intervals. Shading: stencil range. Dotted moving curves: 1.625D.\nOpen moving symbols: 50–80% coverage. Separate records use independent time blocks.',fontsize=9)
        fig.savefig(OUT/('Figure16.png' if freq=='LF' else 'Figure16_HF.png'),dpi=300);plt.close(fig)

def supplement(d):
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,layout='constrained')
    for col,motion in enumerate(('Surge','Pitch')):
        for row,part in enumerate(('total','coherent')):
            ax=axes[row,col]
            for label,color in [(motion+'LF minus Static','#2374b5'),(motion+'HF minus Static','#bb5542'),(motion+'LF minus '+motion+'HF','#3a8760')]:
                sub=d[(d.series==label)&(d.quantity==part+'_Gperp')&(d.step==1)]
                for _,g in sub.groupby('station_D'):
                    g=g.sort_values('x_D').copy();g.loc[g.coverage<.5,['estimate','low95','high95']]=np.nan
                    ax.plot(g.x_D,g.estimate,'o-',ms=2,color=color,lw=1);bars(ax,g,color)
                if len(sub):ax.plot([],[],color=color,label=label)
            ax.axhline(0,color='.5',lw=.7);ax.grid(alpha=.15);ax.legend(fontsize=8);ax.set_title(motion+' • '+part+' transverse contribution')
            if col==0:ax.set_ylabel('Difference in integrated G⊥ / height')
            if row==1:ax.set_xlabel('$x/D$')
    fig.savefig(OUT/'FigureS_contrasts.png',dpi=300);plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--plot-only',action='store_true')
    if not parser.parse_args().plot_only:tables()
    points=pd.read_csv(OUT/'estimates.csv');figure15(points);figure16(points)
    supplement(pd.read_csv(OUT/'contrasts.csv'))
