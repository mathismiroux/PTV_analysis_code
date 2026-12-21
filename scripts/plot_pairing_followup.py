"""Three manuscript figures, two supplements and a reviewed trajectory atlas."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_pairing_phase import OUT

OLD=OUT.parent/'vortex_momentum_20261123'
COL={'Static':'#0072B2','SurgeLF':'#D55E00'}
LABEL={'Static':'Static','SurgeLF':'LF surge'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
    'axes.labelsize':9,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})

def read(name,old=False):return pd.read_csv((OLD if old else OUT)/f'{name}.csv')
def panel(ax,letter,title):
    ax.set_title(f'({letter}) {title}',loc='left',pad=10);ax.grid(alpha=.15)
def save(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def error(ax,x,g,scale=1,**kw):
    v=g.estimate.to_numpy()*scale;lo=g.low.to_numpy()*scale;hi=g.high.to_numpy()*scale
    ax.errorbar(x,v,yerr=np.maximum(0,np.array([v-lo,hi-v])),capsize=3,**kw)
def ensemble(g,columns,grid):
    # Interpolate only within each continuously observed piece, never extrapolate.
    values={k:[] for k in columns}
    for _,h in g.groupby('event_id'):
        h=h.sort_values('tau_s')
        for k in columns:values[k].append(np.interp(grid,h.tau_s,h[k],left=np.nan,right=np.nan))
    return {k:np.nanmedian(v,axis=0) for k,v in values.items()}

def geometry():
    p=read('relative_pair_trajectories');m=read('pair_kinematics');free=read('free_advection_paths')
    summary=read('free_advection_summary');grid=np.linspace(-.045,.045,19)
    fig,axes=plt.subplots(2,2,figsize=(9.5,7.1),layout='constrained')
    ax=axes[0,0]
    for case in COL:
        for _,g in p[p.case==case].groupby('event_id'):
            ax.plot(g.dx_D,g.dy_D,color=COL[case],alpha=.28,lw=.8)
        h=m[(m.case==case)&(m.window=='available')]
        ax.scatter(np.zeros(len(h)),h.dy_at_cross_D,color=COL[case],s=14,alpha=.6,label=f'{LABEL[case]}: {len(h)} pairs')
    ax.axvline(0,color='.25',lw=.7);ax.axhline(0,color='.25',lw=.7)
    ax.set(xlabel=r'$(x_T-x_L)/D$',ylabel=r'$(y_T-y_L)/D$',xlim=(-.2,.2),ylim=(-.015,.16))
    ax.text(.03,.95,'T: initially trailing; L: initially leading\nAll 47 pass above: $y_T-y_L>0$',transform=ax.transAxes,va='top',fontsize=8)
    ax.legend(loc='lower right');panel(ax,'a','Repeated upper-side overtaking')
    ax=axes[0,1]
    for case in COL:
        ids=m[(m.case==case)&(m.window=='fixed100ms')].event_id
        q=p[(p.case==case)&p.event_id.isin(ids)].copy()
        for eid,g in q.groupby('event_id'):
            for role in ['trailing','leading']:
                q.loc[g.index,f'dy_{role}']=g[f'y_{role}_D']-np.interp(0,g.tau_s,g[f'y_{role}_D'])
        ens=ensemble(q,['dy_trailing','dy_leading'],grid)
        for role,style in [('trailing','-'),('leading','--')]:
            ax.plot(grid*1000,ens['dy_'+role],style,color=COL[case],label=f'{LABEL[case]}, {role} ($n={len(ids)}$)')
    ax.axhline(0,color='.5',lw=.7);ax.axvline(0,color='.5',lw=.7)
    ax.set(xlabel='Time from exchange (ms)',ylabel=r'Median $[y(t)-y(0)]/D$');ax.legend(fontsize=7)
    panel(ax,'b','Passing above does not require rising')
    ax=axes[1,0]
    for case in COL:
        g=free[(free.case==case)&(free.half_window_s==.05)]
        for model,style in [('mean','--'),('harmonic',':')]:
            h=g[g.model==model];ens=ensemble(h,['observed_dx_D','predicted_dx_D'],grid)
            if model=='mean':ax.plot(grid*1000,ens['observed_dx_D'],color=COL[case],lw=2,label=LABEL[case])
            ax.plot(grid*1000,ens['predicted_dx_D'],style,color=COL[case],lw=1.4)
    ax.axhline(0,color='.5',lw=.7);ax.axvline(0,color='.5',lw=.7)
    ax.set(xlabel='Time from observed exchange (ms)',ylabel=r'Median $(x_T-x_L)/D$')
    ax.legend(handles=[Line2D([],[],color='k',label='Observed'),Line2D([],[],color='k',ls='--',label='Mean advection'),
        Line2D([],[],color='k',ls=':',label='2, 4, 6 Hz background')],fontsize=7,loc='upper left')
    panel(ax,'c','Free advection predicts the order exchange')
    ax=axes[1,1]
    for case in COL:
        g=free[(free.case==case)&(free.half_window_s==.05)&(free.model=='mean')]
        obs=[];pred=[]
        for _,h in g.groupby('event_id'):
            for dest,x,y in [(obs,h.observed_dx_D,h.observed_dy_D),(pred,h.predicted_dx_D,h.predicted_dy_D)]:
                angle=np.unwrap(np.arctan2(y,x));dest.append(-np.degrees(angle[-1]-angle[0]))
        ax.scatter(obs,pred,color=COL[case],label=f'{LABEL[case]} ($n={len(obs)}$)',s=28)
    ax.plot([0,140],[0,140],color='.5',lw=.8,ls='--');ax.set(xlim=(0,140),ylim=(0,140),
        xlabel='Observed clockwise rotation (degrees)',ylabel='Mean-advection rotation (degrees)')
    ax.text(.04,.96,'Predicted exchanges, 100 ms windows:\nMean: 19/21; harmonic: 21/21',transform=ax.transAxes,va='top',fontsize=8)
    ax.legend(loc='lower right');panel(ax,'d','Rotation is not specific to mutual induction')
    save(fig,'fig1_pair_geometry_and_advection')

def timing():
    cycles=read('cycle_counts').query('station=="1D"');rates=read('exposure_adjusted_rates').query('station=="1D" and block_cycles==2')
    bins=read('phase_exposure_bins').query('station=="1D" and case=="SurgeLF"')
    model=read('phase_models').query('station=="1D" and case=="SurgeLF" and specification=="primary" and block_cycles==2').iloc[0]
    boot=read('phase_coefficient_bootstrap').query('case=="SurgeLF"')
    fig,axes=plt.subplots(2,2,figsize=(9.5,6.9),layout='constrained')
    ax=axes[0,0]
    for case,offset in [('Static',-.19),('SurgeLF',.19)]:
        g=cycles[cycles.case==case].sort_values('cycle')
        ax.bar(g.cycle+1+offset,g.raw_events,width=.36,color=COL[case],label=f'{LABEL[case]}: {g.raw_events.sum()} events')
    ax.set(xlabel='Recording-relative 0.5 s interval',ylabel='Reviewed exchanges',xticks=[1,5,10,15,20],yticks=range(5),ylim=(0,5.6))
    ax.text(.03,.96,'19 extra events / 20 cycles = 0.95\n95% block interval: [0.40, 1.45] per cycle',transform=ax.transAxes,va='top',fontsize=8)
    ax.legend(loc='upper right',fontsize=7);panel(ax,'a','More encounters, not one in every cycle')
    ax=axes[0,1]
    for i,case in enumerate(COL):
        g=rates[rates.case==case].iloc[0]
        ax.bar(i,g.per_pair_second,color=COL[case],width=.55,alpha=.85)
        ax.errorbar(i,g.per_pair_second,yerr=[[g.per_pair_second-g.low],[g.high-g.per_pair_second]],fmt='none',ecolor='k',capsize=4)
        ax.text(i,.07,f'{g.pair_seconds:.3f}\npair-seconds',ha='center',color='white',fontsize=8)
    ax.set(xticks=[0,1],xticklabels=['Static','LF surge'],ylabel='Exchanges per eligible pair-second',ylim=(0,2.15))
    ax.text(.04,.96,'Rate ratio 2.33 [1.38, 4.30]',transform=ax.transAxes,va='top')
    panel(ax,'b','The increase survives opportunity correction')
    ax=axes[1,0]
    ax.bar(bins.phase_deg-7,bins.events/bins.events.sum(),width=14,color=COL['SurgeLF'],label='Events')
    ax.bar(bins.phase_deg+7,bins.pair_seconds/bins.pair_seconds.sum(),width=14,color='.65',label='Pair exposure')
    ax.set(xlabel='Convection-corrected recording phase (degrees)',ylabel='Fraction of total',xticks=[0,90,180,270,360],xlim=(0,360))
    ax.legend();panel(ax,'c','Phase-dependent visibility must be accounted for')
    ax=axes[1,1];phase=np.linspace(0,2*np.pi,181);design=np.array([np.cos(phase),np.sin(phase)])
    coef=np.array([model.beta_cos,model.beta_sin]);fit=np.exp(coef@design);fit/=fit.mean()
    draws=np.exp(boot[['beta_cos','beta_sin']].to_numpy()@design);draws/=draws.mean(1)[:,None]
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    ax.fill_between(np.degrees(phase),lo,hi,color=COL['SurgeLF'],alpha=.2)
    ax.plot(np.degrees(phase),fit,color=COL['SurgeLF'],lw=2);ax.axhline(1,color='.3',ls='--',lw=.9)
    ax.set(xlabel='Convection-corrected recording phase (degrees)',ylabel='Relative conditional event rate',xticks=[0,90,180,270,360],xlim=(0,360),ylim=(0,max(3.3,hi.max()+.2)))
    ax.text(.04,.96,f'LF surge; cycle and position adjusted\nBlock-score $p={model.cluster_signflip_p:.3f}$\nHeld-out log-score gain: +0.59 total',transform=ax.transAxes,va='top',fontsize=8)
    panel(ax,'d','Phase locking remains unresolved')
    save(fig,'fig2_encounter_rate_and_phase')

def transport():
    r=read('pooled_regions',True).query('validity==0.5');b=read('bootstrap',True).query('block_cycles==2')
    h=read('pooled_harmonics',True).query('harmonics==3 and region=="upper"')
    stations=['1D','1.625D','2.25D','3.5D','4.75D'];xx=np.array([1,1.625,2.25,3.5,4.75])
    order=lambda g:g.set_index('station').loc[stations]
    fig,axes=plt.subplots(2,2,figsize=(9.5,7),layout='constrained')
    ax=axes[0,0]
    for case,off in [('Static',-.025),('SurgeLF',.025)]:
        rr=order(r[(r.case==case)&(r.region=='upper')]);bb=order(b[(b.case==case)&(b.region=='upper')&(b.variable=='uv')])
        point=-rr.uv.to_numpy()*1000;lo=-bb.high.to_numpy()*1000;hi=-bb.low.to_numpy()*1000
        ax.errorbar(xx+off,point,yerr=np.maximum(0,[point-lo,hi-point]),fmt='o-',color=COL[case],lw=1,capsize=3,label=LABEL[case])
        ax.plot(xx,-order(h[h.case==case]).harmonic_uv*1000,'s--',mfc='white',color=COL[case],lw=.9,ms=4)
    ax.text(.03,.97,'Circles: total; squares: 2, 4, 6 Hz',transform=ax.transAxes,va='top',fontsize=8)
    ax.set(xlabel='Measurement station $x/D$',ylabel=r'Upper-band downward flux ($\times10^{-3}U_\infty^2$)',xticks=xx)
    ax.legend(loc='lower right');panel(ax,'a','Organized transport is enhanced upstream')
    ax=axes[0,1]
    point=(order(r[(r.case=='SurgeLF')&(r.region=='inner')]).u-order(r[(r.case=='Static')&(r.region=='inner')]).u).to_numpy()
    bb=order(b[(b.case=='SurgeLF-Static')&(b.region=='inner')&(b.variable=='u')])
    ax.errorbar(xx,point,yerr=np.maximum(0,[point-bb.low.to_numpy(),bb.high.to_numpy()-point]),fmt='o-',color='.2',capsize=3,lw=1)
    ax.axhline(0,color='.5',lw=.7);ax.set(xlabel='Measurement station $x/D$',ylabel=r'Inner-wake $(\overline{u}_{\rm surge}-\overline{u}_{\rm static})/U_\infty$',xticks=xx)
    ax.text(.03,.96,r'Inner region: $0<y/D<0.25$',transform=ax.transAxes,va='top',fontsize=8)
    panel(ax,'b','Smaller mean deficit downstream')
    ax=axes[1,0]
    g=read('balanced_transport_summary').query('case=="SurgeLF" and control=="phase_location" and radius_D==0.1 and block_cycles==2').sort_values('lag_s')
    error(ax,g.lag_s.to_numpy()*1000,g,1000,fmt='o-',color=COL['SurgeLF'],lw=1.5)
    ax.axhline(0,color='.4',lw=.8);ax.axvline(0,color='.7',lw=.7)
    ax.set(xlabel='Time from exchange (ms)',ylabel=r'Moving-patch excess flux ($\times10^{-3}U_\infty^2$)',xticks=[-50,0,50],ylim=(-5,5.2))
    ax.text(.03,.97,'LF surge: same 10 events and controls\nFull aperture $r=0.10D$; five samples per point',transform=ax.transAxes,va='top',fontsize=8)
    panel(ax,'c','Local flux decreases through the encounter')
    ax=axes[1,1]
    e=read('event_matched_summary',True).query('half_window_s==0.05 and block_cycles==2 and min_geometry==0 and variable=="uv_difference"')
    for case,off in [('Static',-.0015),('SurgeLF',.0015)]:
        g=e[e.case==case].sort_values('radius_D').copy()
        estimate=-g.estimate.copy();low=-g.high.copy();high=-g.low.copy()
        g['estimate']=estimate;g['low']=low;g['high']=high
        error(ax,g.radius_D.to_numpy()+off,g,1000,fmt='o-',color=COL[case],lw=1,label=f'{LABEL[case]} ($n={int(g.n_events.iloc[0])}$)')
    ax.axhline(0,color='.4',lw=.8);ax.set(xlabel='Fixed-patch radius $r/D$',ylabel=r'Window-mean excess flux ($\times10^{-3}U_\infty^2$)',xticks=[.06,.10,.15])
    ax.legend();panel(ax,'d',r'No resolved additional net flux over $\pm50$ ms')
    save(fig,'fig3_transport_context_and_encounters')

def supplements():
    m=read('pair_kinematics');s=read('pairing_screen_sensitivity');f=read('phase_models')
    fig,axes=plt.subplots(2,2,figsize=(9.5,7),layout='constrained')
    for case in COL:
        counts=s[(s.case==case)&(s.angle_deg==90)].groupby('threshold').three_plane_supported.sum()
        axes[0,0].plot(counts.index,counts,'o-',color=COL[case],label=LABEL[case])
        g=m[(m.case==case)&(m.window=='available')]
        axes[0,1].scatter(g.duration_s*1000,-g.angular_sweep_deg,color=COL[case],s=24,label=LABEL[case])
        z=f[(f.case==case)&(f.station=='1D')&(f.block_cycles==2)]
        axes[1,0].plot(np.arange(len(z)),z.cluster_signflip_p,'o-',color=COL[case],label=LABEL[case])
    axes[0,0].set(xlabel=r'Exported peak threshold $Q_e^*$',ylabel='Pairs supported across all three planes',xticks=[40,60,80]);axes[0,0].legend()
    panel(axes[0,0],'a','Spatial support is stable near the original threshold')
    axes[0,1].set(xlabel='Available shared window (ms)',ylabel='Clockwise angular sweep (degrees)');axes[0,1].axhline(90,color='.5',ls='--',lw=.8)
    panel(axes[0,1],'b','Angular sweep depends on observation duration')
    names=['Primary','No convection','Distance .12D','Distance .16D','Distance .25D','x bin .10D','x bin .40D','Speed .70','Speed .90']
    axes[1,0].set(xticks=range(9),xticklabels=names,ylabel='Two-cycle block-score p-value');axes[1,0].tick_params(axis='x',rotation=55,labelsize=7)
    axes[1,0].axhline(.05,color='.5',ls='--',lw=.8);panel(axes[1,0],'c','Opportunity-adjusted phase sensitivity')
    ax=axes[1,1];bulge=read('relative_transverse_bulge_summary')
    for i,case in enumerate(COL):
        for model,off,marker in [('mean',-.08,'o'),('harmonic',.08,'s')]:
            row=bulge[(bulge.case==case)&(bulge.model==model)&(bulge.variable=='residual_bulge_D')].iloc[0]
            ax.errorbar(i+off,row['mean']*1000,yerr=[[(row['mean']-row.low)*1000],[(row.high-row['mean'])*1000]],fmt=marker,color=COL[case],capsize=3,mfc='white' if model=='harmonic' else COL[case])
    ax.axhline(0,color='.5',lw=.8);ax.axhline(10.345,color='.6',ls=':',lw=.8)
    ax.set(xticks=[0,1],xticklabels=['Static (n=5)','LF surge (n=16)'],ylabel=r'Residual transverse bulge ($10^{-3}D$)',ylim=(-1,15))
    ax.text(.03,.96,'Filled: mean background; open: harmonic\nDotted: one native grid increment',transform=ax.transAxes,va='top',fontsize=8)
    panel(ax,'d','Small transverse excursions remain unexplained')
    save(fig,'figS1_geometry_and_phase_sensitivity')
    fig,axes=plt.subplots(2,2,figsize=(9.5,7),layout='constrained')
    t=read('moving_transport_summary');bal=read('balanced_transport_summary')
    for j,radius in enumerate([.06,.10]):
        ax=axes[0,j]
        for case in COL:
            g=t[(t.case==case)&(t.radius_D==radius)&(t.control=='phase_location')&(t.block_cycles==2)].sort_values('lag_s')
            # Small/censored samples are shown as points without interval claims.
            ax.plot(g.lag_s*1000,g.estimate*1000,'o-',color=COL[case],lw=1,label=LABEL[case])
            good=g[(g.n_events>=8)&(g.finite_draw_fraction>=.99)]
            error(ax,good.lag_s.to_numpy()*1000,good,1000,fmt='none',ecolor=COL[case],alpha=.6)
            for _,rr in g.iterrows():ax.annotate(str(rr.n_events),(rr.lag_s*1000,rr.estimate*1000),xytext=(0,6 if case=='SurgeLF' else -12),textcoords='offset points',ha='center',fontsize=6,color=COL[case])
        ax.axhline(0,color='.5',lw=.8);ax.set(xlabel='Time from exchange (ms)',ylabel=r'Excess downward flux ($\times10^{-3}U_\infty^2$)');ax.legend(fontsize=7)
        panel(ax,chr(97+j),f'Moving aperture {radius:.2f}D; labels give retained n')
    ax=axes[1,0]
    for radius,marker in [(.06,'s'),(.1,'o')]:
        g=bal[(bal.case=='SurgeLF')&(bal.radius_D==radius)&(bal.control=='phase_location')&(bal.block_cycles==2)].sort_values('lag_s')
        error(ax,g.lag_s.to_numpy()*1000+(-2 if radius==.06 else 2),g,1000,fmt=marker+'-',label=f'$r={radius:.2f}D$, n={int(g.n_events.iloc[0])}',color=COL['SurgeLF'],mfc='white' if radius==.06 else COL['SurgeLF'])
    ax.axhline(0,color='.5',lw=.8);ax.set(xlabel='Time from exchange (ms)',ylabel=r'Excess downward flux ($\times10^{-3}U_\infty^2$)');ax.legend()
    panel(ax,'c','The decline persists for fixed event/control sets')
    ax=axes[1,1]
    for control,style in [('phase_location','-'),('nonexchange_pair','--')]:
        g=t[(t.case=='SurgeLF')&(t.radius_D==.1)&(t.control==control)&(t.block_cycles==2)].sort_values('lag_s')
        ax.plot(g.lag_s*1000,g.n_events,'o'+style,color=COL['SurgeLF'],label='Phase / location' if control=='phase_location' else 'Also non-exchanging pair')
    ax.set(xlabel='Time from exchange (ms)',ylabel='LF surge events with at least 3 controls',ylim=(0,35));ax.legend()
    panel(ax,'d','Strict non-exchange controls lose post-event support')
    save(fig,'figS2_transport_support_and_controls')

def atlas():
    p=read('relative_pair_trajectories');m=read('pair_kinematics').query('window=="available"')
    with PdfPages(OUT/'supplement_reviewed_pair_atlas.pdf') as pdf:
        for case in COL:
            ids=sorted(p[p.case==case].event_id.unique())
            for start in range(0,len(ids),12):
                fig,axes=plt.subplots(4,3,figsize=(8.3,10.8),layout='constrained')
                for ax,eid in zip(axes.flat,ids[start:start+12]):
                    g=p[(p.case==case)&(p.event_id==eid)].sort_values('tau_s');info=m[(m.case==case)&(m.event_id==eid)].iloc[0]
                    for role,color in [('trailing','#009E73'),('leading','#CC79A7')]:
                        ax.plot(g[f'x_{role}_D'],g[f'y_{role}_D'],color=color,lw=1)
                        near=np.argmin(abs(g.tau_s));ax.scatter(g[f'x_{role}_D'].iloc[near],g[f'y_{role}_D'].iloc[near],color=color,s=16)
                        ax.scatter(g[f'x_{role}_D'].iloc[0],g[f'y_{role}_D'].iloc[0],facecolor='white',edgecolor=color,s=18)
                    ax.set_title(f'Event {eid}; tracks {int(info.track_a)}/{int(info.track_b)}\nt={info.event_time_s:.3f}s; sweep={-info.angular_sweep_deg:.0f} deg',fontsize=8)
                    ax.set(xlabel='$x/D$',ylabel='$y/D$',aspect='equal');ax.tick_params(labelsize=7);ax.grid(alpha=.15)
                for ax in list(axes.flat)[len(ids[start:start+12]):]:ax.set_visible(False)
                fig.suptitle(f'{LABEL[case]}: reviewed shared trajectories\nGreen: initially trailing; purple: leading. Open: start; filled: exchange.',fontsize=11)
                pdf.savefig(fig);plt.close(fig)

if __name__=='__main__':
    geometry();timing();transport();supplements();atlas()
    print('Three main figures, two supplements and a five-page pair atlas saved.')
