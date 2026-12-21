"""Appendix C2. Run from repository root with python scripts/plot_surge_lateral_stress.py."""
from transport_figure_inputs import OUT, load, stress
from scripts.transport_figure_bootstrap import plane_weights, U
from scripts.compare_transport_mean_shear import mean_fields
from scripts.compare_stress_gradients import gradient_fields
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    data = load(2.25)
    coords, fields, base, _ = stress.align_station(data, 'SurgeLF')
    z,y,x = coords
    means,support,*_ = mean_fields(data,coords)
    base &= np.logical_and.reduce(list(support.values()))
    gm = base.copy()
    gradients = {}
    for case in data:
        for step in (2,1):
            gradients[case,step],ok = gradient_fields(fields[case],means[case],coords,base,step)
            gm &= ok
    project, weights = plane_weights(coords,2.25)
    valid = (project @ gm.ravel().astype(float)) >= 1-1e-14
    w = (project.T @ (valid*weights.ravel())).reshape(base.shape)/.05
    print('coverage',w.sum(), 'ranges',z[[0,-1]],y[[0,-1]])
    dx = stress.clipped_widths(stress.cell_edges(x),(2.2,2.3))
    width = (base*dx).sum(axis=2)
    plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','font.size':9,'axes.linewidth':.6,'xtick.major.size':2.5,'ytick.major.size':2.5})
    fig,axes = plt.subplots(2,3,figsize=(7.1,4.24),sharex=True,sharey=True)
    fig.subplots_adjust(left=.185,right=.87,top=.915,bottom=.115,wspace=.10,hspace=.22)
    rows=[]
    for i,case in enumerate(('SurgeLF','SurgeHF')):
        for j,part in enumerate(('total','coherent','residual')):
            a=axes[i,j]
            values=fields[case][part+'_uw']/U**2
            m=np.divide((np.where(base,values,0)*dx).sum(axis=2),width,out=np.full_like(width,np.nan),where=width>0)
            g=np.where(w>0,gradients[case,1][part+'_Gz'],0)*w
            low=stress.clipped_widths(stress.cell_edges(y),(0,.25))
            full=stress.clipped_widths(stress.cell_edges(y),(0,.5))
            frac=np.divide(low,full,out=np.zeros_like(low),where=full>0)
            lower=(g*frac[None,:,None]).sum()
            g2=np.where(w>0,gradients[case,2][part+'_Gz'],0)*w
            lower2=(g2*frac[None,:,None]).sum()
            rows.append([case,part,lower,g.sum()-lower,g.sum(),lower2,g2.sum()-lower2,g2.sum()])
            print(rows[-1],np.nanpercentile(m*1000,[0,2,98,100]))
            im=a.pcolormesh(stress.cell_edges(z),stress.cell_edges(y),m.T*1000,cmap='RdBu_r',vmin=-8,vmax=8,rasterized=True)
            a.plot([-.015,.015],[.25,.25],color='.25',lw=.8)
            a.axvline(0,color='.2',ls=':',lw=.8)
            zz=np.linspace(-.4,.4,250)
            a.plot(zz,np.sqrt(.25-zz**2),'--',color='.25',lw=.65)
            a.set(xticks=[-.2,0,.2],yticks=[0,.2,.4,.6],xlim=(-.34,.34),ylim=(0,.68),aspect='equal')
            a.text(0,1.035,'('+chr(97+3*i+j)+')',transform=a.transAxes,va='bottom')
            if not i:
                a.text(.52,1.035,('$R_{uw}$',r'$\widetilde{R}_{uw}$',r"$R''_{uw}$")[j],transform=a.transAxes,ha='center',va='bottom')
            else:
                a.set_xlabel('$z/D$',labelpad=1)
            if not j:
                a.set_ylabel('$y/D$',labelpad=1)
                a.text(-.58,.5,'Surge,\n$St='+('0.6','1.5')[i]+'$',ha='center',va='center',transform=a.transAxes)
    cb=fig.colorbar(im,cax=fig.add_axes([.894,.128,.018,.774]),ticks=np.arange(-8,9,2))
    cb.set_label(r'Stress $/U_\infty^2$ ($10^{-3}$)',labelpad=3)
    path=OUT/'surge_lateral_stress_2p25D'
    pd.DataFrame(rows,columns=['case','part','lower_contribution','upper_contribution','Gz_H','lower_step2','upper_step2','Gz_H_step2']).to_csv(path.with_suffix('.csv'),index=False)
    for ext,dpi in [('pdf',400),('png',450)]:
        fig.savefig(path.with_suffix('.'+ext),dpi=dpi)
    fig.savefig(OUT/'lateral_preview.png',dpi=150)
if __name__=='__main__':
    main()

