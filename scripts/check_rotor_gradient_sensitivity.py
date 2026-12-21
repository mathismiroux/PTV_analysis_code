"""Compare Fig. 15 centreplane and rotor-volume averages at x/D=2.25."""
import numpy as np
import pandas as pd
from transport_figure_inputs import OUT, load, stress
from scripts.transport_figure_bootstrap import plane_weights
from scripts.compare_transport_mean_shear import mean_fields
from scripts.compare_stress_gradients import gradient_fields
from scripts.plot_case_energy import rotor_disk_cell_areas

def main():
    data = load(2.25)
    coords, fields, base, _ = stress.align_station(data, 'SurgeLF')
    means, masks, *_ = mean_fields(data, coords)
    base &= np.logical_and.reduce(list(masks.values()))
    gm = base.copy()
    gradients = {}
    for case in data:
        for step in (1, 2):
            gradients[case, step], valid = gradient_fields(fields[case], means[case], coords, base, step)
            gm &= valid
    ze, ye, xe = map(stress.cell_edges, coords)
    dx = stress.clipped_widths(xe, (2.2, 2.3))
    def volume(lo, hi):
        area = rotor_disk_cell_areas(ze, ye, dict(z=(-.5,.5), y=(lo,hi)))
        return gm * area[:,:,None] * dx
    lower, upper = volume(0,.25), volume(.25,.5)
    below = volume(-.5,0)
    project, weights = plane_weights(coords,2.25)
    good = project @ gm.ravel().astype(float) >= 1-1e-14
    plane = (project.T @ (good*weights.ravel())).reshape(base.shape)
    fraction = stress.clipped_widths(ye,(0,.25))/np.maximum(stress.clipped_widths(ye,(0,.5)),1e-15)
    rows = []
    for region, raw, low, requested in [
        ('plane', plane, plane*fraction[None,:,None], .05),
        ('upper_disk', lower+upper, lower, np.pi/80),
        ('disk', below+lower+upper, below+lower, np.pi/40)]:
        w, wl = raw/raw.sum(), low/raw.sum()
        for step in (1,2):
            for case in ('Static','SurgeLF','SurgeHF'):
                g = gradients[case,step]
                for part in (['total'] if case=='Static' else ['total','coherent','residual']):
                    gy,gz = [np.where(w>0,g[part+'_'+k],0) for k in ('Gy','Gz')]
                    a,b = (w*gy).sum(), (w*gz).sum()
                    c = (wl*gz).sum()
                    rows.append([region,step,case,part,raw.sum()/requested,wl.sum(),a,b,a+b,c,b-c])
    df = pd.DataFrame(rows,columns='region step case part coverage fraction_y_lt_025 Gy Gz Gperp Gz_below_025 Gz_above_025'.split())
    assert np.isfinite(df.iloc[:,4:]).all().all()
    np.testing.assert_allclose(df.query("region=='plane' and step==1 and part=='total' and case!='Static'").Gz,[.006505155,-.036039802],atol=1e-8)
    df.to_csv(OUT/'rotor_gradient_sensitivity_2p25D.csv',index=False)
    print(df.query("step==1 or part=='total'").round(5).to_string(index=False))

if __name__ == '__main__':
    main()
