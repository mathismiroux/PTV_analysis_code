"""Generate the processing manifest and selected-slab numerical diagnostics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from transport_figure_inputs import BASE,OUT,STATIONS,CASES
from transport_figure_bootstrap import DURATIONS,SEED
from report_transport_figures import interval

def main():
    intervals=pd.read_csv(OUT/'intervals_by_duration.csv')
    estimates=pd.read_csv(OUT/'estimates.csv')
    contrasts=pd.read_csv(OUT/'contrasts.csv')
    checks=pd.read_csv(OUT/'legacy_comparison.csv')
    bench=pd.read_csv(OUT/'benchmark.csv')
    dependence=[]
    for s in STATIONS:
        for case in CASES:
            path=OUT/'cycles'/f'{case}_{s:g}D.h5'
            if not path.exists():
                path=BASE/'reynolds_shear_stresses/robustness/cycles'/path.name
            with h5py.File(path) as f:
                # Proxy on native sampled donors, at most 64 evenly spaced per record.
                idx=np.unique(np.linspace(0,len(f['selected'])-1,min(64,len(f['selected'])),dtype=int))
                n=f['counts'][:,:,idx].sum(axis=1)
                u=f['sums'][0,:,:,idx].sum(axis=1)
                v=f['sums'][1,:,:,idx].sum(axis=1)
                mean_u=u.sum(0)/n.sum(0)
                mean_v=v.sum(0)/n.sum(0)
                uv=(f['products'][0,:,idx]-u*mean_v-v*mean_u+n*mean_u*mean_v).sum(1)/n.sum(1)
                freq=10 if case=='Static' else 5 if 'HF' in case else 2
                for sec in DURATIONS:
                    lag=round(sec*freq)
                    dependence.append(dict(station_D=s,case=case,lag_s=sec,lag_pairs=len(uv)-lag,correlation=np.corrcoef(uv[lag:],uv[:-lag])[0,1]))
    pd.DataFrame(dependence).to_csv(OUT/'temporal_dependence_check.csv',index=False)
    records=[]
    for s in STATIONS:
        files={c:np.load(OUT/f'draws_{c}_{s:g}.npz') for c in CASES}
        def component(c,k):
            labels=pd.DataFrame(json.loads(str(files[c]['labels'])))
            index=labels.index[(labels.region=='centre')&(labels.step==1)&(labels.quantity==k)][0]
            return files[c]['s0'][0,index],files[c]['s1'][:,index]
        for c in CASES:
            if c=='Static':continue
            row=dict(station_D=s,case=c)
            for k in ('Gperp','Cy','Cz','Cperp','Gy','Gz'):
                static,sd=component('Static','total_'+k)
                coherent,cd=component(c,'coherent_'+k)
                residual,rd=component(c,'residual_'+k)
                total,td=component(c,'total_'+k)
                np.testing.assert_allclose((td-sd),cd+(rd-sd),atol=1e-10)
                row[k+'_coherent']=coherent
                row[k+'_remainder']=residual-static
                row[k+'_difference']=total-static
                for key,val in [('remainder',rd-sd),('difference',td-sd),('coherent',cd)]:
                    row[k+'_'+key+'_low'],row[k+'_'+key+'_high']=np.quantile(val,[.025,.975])
            row['x_D']=estimates[(estimates.station_D==s)&(estimates.series==c)&estimates.low95.notna()].x_D.iloc[0]
            records.append(row)
        for f in files.values():f.close()
    pd.DataFrame(records).to_csv(OUT/'selected_convergence_balance.csv',index=False)
    coverage=estimates.groupby(['station_D','region']).coverage.agg(['min','max']).reset_index()
    coverage.to_csv(OUT/'coverage.csv',index=False)
    audit=checks.groupby('figure').agg(same_mask_max_error=('same_support_error',lambda a:abs(a).max()),five_case_max_change=('change',lambda a:abs(a).max()))
    sensitivity=intervals[(intervals.block_s==1)&intervals.series.str.contains('minus')].copy()
    width=sensitivity.high95-sensitivity.low95
    relative=(np.maximum(abs(sensitivity.half_draw_low-sensitivity.low95),abs(sensitivity.half_draw_high-sensitivity.high95))/width).dropna()
    manifest=dict(
        matching_manuscript='Downloads/PTV_paper draft.pdf, captions 15 and 16',
        source_audit=[record for s in STATIONS for record in json.loads((OUT/f'inputs_{s:g}.json').read_text())],
        earlier_pipeline=['plot_reynolds_shear_stresses.py, uv_profiles and shear_profiles on the >50% pipeline','compare_lf_volumes.py, compare_stress_gradients.py, plot_integrated_stress_gradients.py, lf_volume_comparison/central_plane/integrated_gradients_interval_mean','reynolds_stress_robustness.py, selected-slab cycle statistics and moving_block_counts'],
        cache_use='22 provenance-checked native covariance caches reused. Three missing 1.625D caches generated with the original energy and native covariance estimators. Path relocation D to E checked by file size, mtime, coordinates and actual times. Original selected-slab draws use unequal physical LF/HF durations and omit gradient donors. New joint draws use the earlier cycle accumulator.',
        axes='x streamwise, y vertical, z lateral. D=1.2 m (raw coordinates mm), Uinf=4 m/s.',
        validity='Simultaneously finite u,v,w and source fill attributes. Cache policy includes previously interpolated samples and retains individual zero values, strict >50% temporal fraction and >=3 observations in each of 32 original bins for moving cases. Static total only.',
        phase='Recording time times case forcing frequency plus original offset. LF 2 Hz, HF 5 Hz. Occupancy-weighted local phase means, population covariance. Original labels retained in draws. Full-record phase eligibility fixed. Empty resampled phase bins carry zero observed weight per the original stress bootstrap.',
        figure15='Original 2x3 layout and case styles. Signed Ruv/Uinf^2. Static reference grid cropped to all cases. Upper .35<y/D<.65 and core 0<y/D<.25, |z/D|<.2, clipped volume-weighted supported means. 0.1D slabs with original end trimming. Four original volumes shown. Extra 1.625D available in tables.',
        figure16='Original 3x2 surge/pitch layout in two frequency PNGs with identical row limits and static total references. Five volumes. SurgeLF reference grid cropped to five cases. Interpolate stresses, take centred 3-point quadratic derivatives in each volume on identical support for both steps 1 and 2, divide by each case local U before integration, then interpolate to z/D=0 with both neighbouring planes supported. Clip cell widths over 0<y/D<.5; divide observed integral by requested .5 and slab .1. Coverage gates .5/.8. Shading spans stencil steps. C values dimensional m/s^2; G dimensionless. G differences include differences in local mean U.',
        comparison_support='Five-case fixed intersection within each figure domain and record. Same cells, integration denominators and derivative stencil support for each contrast. Coverage extrema in coverage.csv. Separate stress and central-plane gradient domains.',
        intervals='Pointwise within-record 95% percentiles at one representative slab per volume, nearest retained slab to nominal x (ties upstream). Other slabs retain estimates and coverage. Non-circular moving blocks of original complete cycles (static 0.1 s units), truncated to original record length. Same time multiplicities for all voxels, velocity components and reductions of one record. Case and acquisition use independent RNG streams. Refit local means, binned stresses, both derivatives and local velocity denominator each draw. Calibration and independent experiment variability outside scope.',
        primary_s=1,sensitivity_s=[2,3],duration_choice='1 s is a common whole-cycle duration for 2 and 5 Hz; 0.5 s cuts an HF cycle. 2 and 3 s are longer sensitivity choices; only a few long blocks fit ten seconds.',
        dependence_check='temporal_dependence_check.csv records lag correlations in cycle-averaged uv fluctuation products pooled over up to 64 native bootstrap donors. Short-record diagnostic; block lengths chosen by physical duration before evaluating contrast intervals.',
        draws={'primary':1000,'per_sensitivity':250,'seed':SEED,'seed_components':['seed','round(station_D*1000)','case_index','block_seconds'],'case_order':CASES,'attempts_success_and_reasons':'intervals_by_duration.csv'},
        stability_half_vs_full_primary_contrasts=dict(median_max_endpoint_shift_fraction_width=float(relative.median()),p95=float(relative.quantile(.95)),maximum=float(relative.max())),
        validation_summary=audit.to_dict('index'),
        runtime=dict(total_record_seconds=float(bench.elapsed_seconds.sum()),minimum=float(bench.elapsed_seconds.min()),maximum=float(bench.elapsed_seconds.max()),timed_scope='cycle statistic reads and bootstrap, excluding initial native preparation and plotting'),
        interpretation='Positive C or G is a positive contribution from the selected transverse stress gradients. A negative residual-minus-static remainder can offset positive coherent convergence. selected_convergence_balance.csv gives their signed sum and separately bootstrapped limits. The remainder compares residual moving stress gradients with static total.',
        files=['estimates.csv','contrasts.csv','intervals_by_duration.csv','selected_convergence_balance.csv','legacy_comparison.csv','coverage.csv','benchmark.csv','Figure15.png','Figure16.png','Figure16_HF.png','FigureS_contrasts.png'])
    (OUT/'processing_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(audit,coverage,manifest['stability_half_vs_full_primary_contrasts'],sep='\n')

if __name__=='__main__':main()
