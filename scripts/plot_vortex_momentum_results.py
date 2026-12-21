"""Three main manuscript figures and two supplementary sensitivity figures."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import OUT,load,STATIONS,CASES,valid
from scripts.analyze_vortex_encounter_transport import events_and_rows

COL={'Static':'#0072B2','SurgeLF':'#D55E00'}
LABEL={'Static':'Static','SurgeLF':'LF surge'}
X=np.array([1,1.625,2.25,3.5,4.75])
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,
                     'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})

def read(name):return pd.read_csv(OUT/f'{name}.csv')
def save(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def ordered(df):return df.set_index('station').loc[STATIONS]
def error(ax,x,y,lo,hi,**kw):
    ax.errorbar(x,y,yerr=np.maximum(0,np.vstack([np.asarray(y)-lo,hi-np.asarray(y)])),capsize=3,**kw)
def panel(ax,label,title):
    ax.set_title(f'({label}) {title}',loc='left',pad=9);ax.grid(alpha=.18)

def main1():
    r=read('pooled_regions');r=r[r.validity==.5];b=read('bootstrap');b=b[b.block_cycles==2]
    h=read('pooled_harmonics');h=h[(h.harmonics==3)&(h.region=='upper')]
    fig,axes=plt.subplots(2,1,figsize=(7.3,6.0),layout='constrained',sharex=True)
    ax=axes[0]
    for region,color,offset,label in [('inner','#222222',-.035,'Inner wake: $0<y/D<0.25$'),
                                      ('upper','#8B70A8',.035,'Upper band: $0.35<y/D<0.65$')]:
        rr=r[r.region==region];delta=ordered(rr[rr.case=='SurgeLF']).u-ordered(rr[rr.case=='Static']).u
        bb=ordered(b[(b.region==region)&(b.case=='SurgeLF-Static')&(b.variable=='u')])
        error(ax,X+offset,delta.values,bb.low.values,bb.high.values,color=color,fmt='o',label=label)
    ax.axhline(0,color='.4',lw=.8);ax.set_ylabel(r'$(\overline{u}_{\rm surge}-\overline{u}_{\rm static})/U_\infty$')
    panel(ax,'a','Mean velocity advantage');ax.legend(loc='upper left')
    ax=axes[1]
    for case,offset in [('Static',-.035),('SurgeLF',.035)]:
        rr=ordered(r[(r.region=='upper')&(r.case==case)]);bb=ordered(b[(b.region=='upper')&(b.case==case)&(b.variable=='uv')])
        error(ax,X+offset,-rr.uv.values*1000,-bb.high.values*1000,-bb.low.values*1000,
              fmt='o',color=COL[case],label=LABEL[case]+': total')
        hh=ordered(h[h.case==case])
        ax.plot(X,-hh.harmonic_uv.values*1000,'s--',color=COL[case],mfc='white',ms=5,lw=1,
                label=LABEL[case]+': 2, 4 and 6 Hz')
    ax.axhline(0,color='.4',lw=.8);ax.set(xlabel='Measurement station $x/D$',
        ylabel=r'Downward flux $-\langle u^\prime v^\prime\rangle/U_\infty^2\ (\times10^{-3})$',xticks=X)
    panel(ax,'b','Upper-wake transport and forcing harmonics');ax.legend(ncol=2,loc='upper left')
    save(fig,'fig1_transport_and_recovery')

def main2():
    fig,axes=plt.subplots(2,2,figsize=(7.4,6.4),layout='constrained')
    selected=[]
    for col,case in enumerate(CASES):
        a=load(case,'1D');e,d=events_and_rows('1D',case)
        event=e.sort_values(['overlap_frames','crossing_time_s'],ascending=[False,True]).iloc[0]
        selected.append(dict(case=case,track_a=int(event.track_a),track_b=int(event.track_b),
                             time_s=event.crossing_time_s,rule='longest shared history, earliest tie'))
        k=int(round(event.crossing_time_s/.005));iz=int(np.argmin(abs(a['z'])))
        xc=event.crossing_x_D;yc=(event.crossing_y_a_D+event.crossing_y_b_D)/2
        q=np.where(valid(a,iz)[k],a['qcri'][k,iz],np.nan)
        ax=axes[0,col];im=ax.pcolormesh(a['x'],a['y'],q,cmap='Greys',vmin=0,vmax=500,rasterized=True,shading='auto')
        ax.contour(a['x'],a['y'],q,levels=[60],colors=['.35'],linewidths=.7)
        for identity,color in [(event.track_a,'#009E73'),(event.track_b,'#CC79A7')]:
            g=d[(d.track==identity)&(abs(d.time_star*.3-event.crossing_time_s)<=.1)].sort_values('frame')
            for _,piece in g.groupby(g.frame.diff().ne(1).cumsum()):
                before=piece[piece.frame<=k];after=piece[piece.frame>=k]
                ax.plot(before.x,before.y,'-',color=color,lw=1.6)
                ax.plot(after.x,after.y,'--',color=color,lw=1.6)
            nearest=g.iloc[np.argmin(abs(g.frame-k))];ax.scatter(nearest.x,nearest.y,s=32,facecolors='none',edgecolors=color,lw=1.5)
        ax.set(xlim=(max(a['x'][0],xc-.15),min(a['x'][-1],xc+.15)),ylim=(yc-.12,yc+.12),
               xlabel='$x/D$',ylabel='$y/D$',aspect='equal')
        panel(ax,chr(97+col),f'{LABEL[case]} encounter, $t={event.crossing_time_s:.3f}$ s')
        ax.grid(False)
    fig.colorbar(im,ax=list(axes[0]),label=r'Exported $Q_e^*$ (display capped at 500)',shrink=.8)
    e=read('encounters');eb=read('encounter_bootstrap')
    ax=axes[1,0]
    for j,case in enumerate(CASES):
        row=e[(e.station=='1D')&(e.case==case)].iloc[0]
        bb=eb[(eb.station=='1D')&(eb.case==case)&(eb.variable=='rate_per_s')&(eb.block_cycles==2)].iloc[0]
        ax.bar(j,row.rate_per_s,color=COL[case],width=.55,alpha=.85)
        error(ax,[j],[row.rate_per_s],np.array([bb.low]),np.array([bb.high]),fmt='none',ecolor='black')
        ax.text(j,.15,f'$n={row.events}$',ha='center',color='white',fontweight='bold')
    ax.set(xticks=[0,1],xticklabels=['Static','LF surge'],ylabel='Reviewed exchanges per recording second',ylim=(0,4.7))
    panel(ax,'c','More reviewed exchanges at 1D')
    ax=axes[1,1]
    for case in CASES:
        ee,_=events_and_rows('1D',case);xx=np.sort(ee.crossing_x_D)
        ax.step(xx,np.arange(1,len(xx)+1)/len(xx),where='post',color=COL[case],label=LABEL[case])
    ax.set(xlabel='Exchange position $x/D$',ylabel='Cumulative fraction',ylim=(0,1.04));ax.legend(loc='upper left')
    panel(ax,'d','An upstream shift is unresolved')
    ax.text(.04,.14,'Median shift: $-0.054D$\n'+r'95% interval: $[-0.163,\,+0.103]D$',
            transform=ax.transAxes,fontsize=7.5,bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
    save(fig,'fig2_reviewed_vortex_encounters')
    import json
    (OUT/'main_figure_examples.json').write_text(json.dumps(selected,indent=2))

def main3():
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.3),layout='constrained')
    p=read('peak_case_ratios');p=p[(p.threshold==60)&(p.block_cycles==2)]
    ax=axes[0]
    for var,marker,color,offset,label in [('median_abs_gamma','o','#222222',-.025,'Local circulation'),
                                        ('median_Q','s','#7B61A8',.025,'Peak exported Q')]:
        g=p[(p.variable==var)&p.station.isin(STATIONS[:3])].set_index('station').loc[STATIONS[:3]]
        error(ax,X[:3]+offset,g.ratio.values,g.low.values,g.high.values,fmt=marker,color=color,label=label)
    ax.axhline(1,color='.5',lw=.9);ax.set(xlabel='Measurement station $x/D$',ylabel='LF surge / static',xticks=X[:3],ylim=(.92,1.32))
    panel(ax,'a','Peak intensity and circulation differ');ax.legend(loc='upper left',fontsize=7.5)
    e=read('event_matched_summary');e=e[(e.half_window_s==.05)&(e.block_cycles==2)&(e.min_geometry==0)&(e.variable=='uv_difference')]
    ax=axes[1]
    for case,offset in [('Static',-.002),('SurgeLF',.002)]:
        g=e[e.case==case].sort_values('radius_D')
        error(ax,g.radius_D.values+offset,-g.estimate.values*1000,-g.high.values*1000,-g.low.values*1000,
              fmt='o-',lw=1,color=COL[case],label=f'{LABEL[case]} ($n={int(g.n_events.iloc[0])}$)')
    ax.axhline(0,color='.4',lw=.9);ax.set(xlabel='Sampling radius $r/D$',
        ylabel='Extra downward flux at exchanges\n'+r'$-\Delta\langle u^\prime v^\prime\rangle/U_\infty^2\ (\times10^{-3})$',xticks=[.06,.1,.15])
    panel(ax,'b','No resolved net excess at encounters');ax.legend(loc='lower right',fontsize=7.5)
    save(fig,'fig3_strength_and_event_transport')

def supplement1():
    fig,axes=plt.subplots(2,2,figsize=(7.4,6.3),layout='constrained')
    s=read('support_sensitivity');s=s[s.region=='upper']
    for station,color in zip(STATIONS,plt.cm.viridis(np.linspace(.05,.9,5))):
        g=s[s.station==station].groupby(['case','cutoff'])[['uv','coverage']].mean()
        a=g.loc['Static'];b=g.loc['SurgeLF'];cut=a.index.to_numpy()
        axes[0,0].plot(cut,a.coverage*100,'o-',color=color,label=station)
        axes[0,1].plot(cut,-(b.uv-a.uv)*1000,'o-',color=color)
    axes[0,0].set(xlabel='Minimum temporal validity',ylabel='Upper-band spatial coverage (%)');axes[0,0].legend(ncol=2,fontsize=7)
    axes[0,1].axhline(0,color='.5',lw=.8);axes[0,1].set(xlabel='Minimum temporal validity',ylabel='Extra downward flux ($\times10^{-3}$)')
    panel(axes[0,0],'a','Coverage lost under stricter masks');panel(axes[0,1],'b','Case contrast on each common mask')
    h=read('pooled_harmonics');h=h[(h.case=='SurgeLF')&(h.region=='upper')]
    for nh,color in [(1,'#222222'),(3,'#D55E00'),(6,'#009E73')]:
        g=ordered(h[h.harmonics==nh]);axes[1,0].plot(X,-g.harmonic_uv*1000,'o-',color=color,label=f'{nh} harmonic'+('s' if nh>1 else ''))
    g=ordered(h[h.harmonics==3]);axes[1,0].plot(X,-g.phase32_uv*1000,'x--',color='#7B61A8',label='32 phase bins')
    axes[1,0].set(xlabel='Station $x/D$',ylabel='Organized downward flux ($\times10^{-3}$)',xticks=X);axes[1,0].legend(fontsize=7)
    panel(axes[1,0],'c','Low harmonics retain the transport signal')
    r=read('regional');r=r[(r.validity==.5)&(r.region=='upper')]
    for iz,marker in [(0,'o'),(1,'s'),(2,'^')]:
        a=ordered(r[(r.case=='Static')&(r.plane==iz)]);b=ordered(r[(r.case=='SurgeLF')&(r.plane==iz)])
        axes[1,1].plot(X,-(b.uv-a.uv)*1000,marker+'-',label=f'Plane {iz+1}',lw=1)
    axes[1,1].axhline(0,color='.5',lw=.8);axes[1,1].set(xlabel='Station $x/D$',ylabel='Extra downward flux ($\times10^{-3}$)',xticks=X)
    axes[1,1].legend(fontsize=7);panel(axes[1,1],'d','Agreement across adjacent planes')
    save(fig,'figS1_transport_sensitivity')

def supplement2():
    fig,axes=plt.subplots(2,2,figsize=(7.4,6.3),layout='constrained')
    p=read('peak_case_ratios');p=p[p.block_cycles==2]
    for threshold,color in zip([20,40,60,80],['#555555','#0072B2','#D55E00','#009E73']):
        for ax,var in zip(axes[0],['median_abs_gamma','median_spacing_D']):
            g=ordered(p[(p.threshold==threshold)&(p.variable==var)])
            ax.plot(X,g.ratio,'o-',lw=1,color=color,label=fr'$Q_e^*\geq {threshold}$')
            ax.axhline(1,color='.7',lw=.5)
            ax.set(xlabel='Station $x/D$',ylabel='LF surge / static',xticks=X)
    axes[0,0].legend(fontsize=7,ncol=2)
    panel(axes[0,0],'a','Fixed-aperture circulation sensitivity');panel(axes[0,1],'b','Nearest-peak spacing sensitivity')
    c=read('conditional');c=c[(c.region=='upper')&(c.threshold==60)]
    for case in CASES:
        g=c[(c.case==case)&(c.radius_D==0)].groupby('station').mean(numeric_only=True).loc[STATIONS]
        axes[1,0].plot(X,g.occupancy*100,'o--',color=COL[case],label=LABEL[case]+': occupancy')
        axes[1,0].plot(X,g.uv_contribution/g.uv_total*100,'s-',color=COL[case],label=LABEL[case]+': flux share')
    axes[1,0].set(xlabel='Station $x/D$',ylabel='High-Q cores: fraction (%)',xticks=X);axes[1,0].legend(fontsize=6.5)
    panel(axes[1,0],'c','Flux sampled within high-Q cores')
    e=read('event_matched_summary');e=e[(e.case=='SurgeLF')&(e.block_cycles==2)&(e.min_geometry==0)&(e.variable=='uv_difference')]
    for half,color,off in [(.025,'#0072B2',-.002),(.05,'#D55E00',0),(.1,'#009E73',.002)]:
        g=e[e.half_window_s==half].sort_values('radius_D')
        error(axes[1,1],g.radius_D.values+off,-g.estimate.values*1000,-g.high.values*1000,-g.low.values*1000,
              fmt='o-',color=color,lw=1,label=fr'$\pm {half*1000:g}$ ms')
    axes[1,1].axhline(0,color='.5',lw=.8);axes[1,1].set(xlabel='Sampling radius $r/D$',ylabel='Extra downward flux ($\times10^{-3}$)',xticks=[.06,.1,.15])
    axes[1,1].legend(fontsize=7);panel(axes[1,1],'d','Surge encounter-window sensitivity')
    save(fig,'figS2_vortex_conditioning_sensitivity')

if __name__=='__main__':
    main1();main2();main3();supplement1();supplement2()
    print('Three main and two supplementary figures saved',flush=True)
