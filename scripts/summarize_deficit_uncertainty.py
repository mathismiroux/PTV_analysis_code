"""Package completed cycle-resampling results as PNGs, tables, LaTeX and PPTX."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_phase_spatial_support import CASES,STATIONS,COLORS,LABELS
from scripts.bootstrap_deficit_modulation import multiplicities


def write_conclusions(out,strict,sensitivity):
    """Dataset-specific wording, guarded against silently reusing stale numbers."""
    selected=sensitivity[sensitivity.comparison=='near_4p6_to_last']
    assert ((selected.conditional_p025<0)&(selected.conditional_p975>0)).all()
    rows=strict[strict.comparison=='near_4p6_to_last'][['block_cycles','successful','replicates']].merge(
        selected[['block_cycles','successful','replicates','conditional_p025','conditional_p975']],
        on='block_cycles',suffixes=('_strict','_sensitivity'))
    np.testing.assert_array_equal(rows.successful_strict,[52,103,91])
    np.testing.assert_array_equal(rows.successful_sensitivity,[1999,1996,1975])
    np.testing.assert_allclose(selected.estimate,.025727171376617508,atol=1e-12,rtol=0)
    rows.to_csv(out/'final_surge_comparison_for_manuscript.csv',index=False)
    text='''CONCLUSION
The observed final-volume surge increase persists on fixed spatial support, but
the resampling evaluation does not establish it as statistically resolved growth.
On the same 309 cells across phase and all 31 supported downstream positions,
A_pp rises from 0.061427 at x/D=4.594308 to 0.087154 at x/D=5.121825:
the observed difference is +0.025727 (dimensionless deficit).

Reapplying 30% sampling in every frozen cell/phase leaves only 52, 103 and 91
of 2000 paired draws for 1-, 2- and 4-cycle blocks. These surviving-draw ranges
cannot justify a confidence interval for the original strict calculation.

In the separate sensitivity retaining the same mask but requiring only positive
counts in resampled means, 1999, 1996 and 1975 paired draws survive. All three
2.5th--97.5th percentile ranges span zero. These are conditional sensitivity
ranges, not a replacement for strict-pipeline confidence intervals. Differences
between the first and last supported positions, and slopes using all supported
positions, likewise span zero for every block length in this sensitivity.

This does not show that the physical increase is absent. It means this record
and these checks do not provide a clear statistical basis for claiming renewed
downstream growth. Keep the observed increase descriptive and qualified.

The primary Figure 9 mask remains case- and x-specific: its last-point amplitude
is approximately 0.083142. The 0.087154 value above is from the separate mask
held fixed across downstream positions. Do not mix these estimators in the text.

No amplitude interval covers missing angular regions, systematic measurement
errors, interpolation choices or support-selection uncertainty. No population
coherence test or simultaneous confidence band is claimed.
'''
    (out/'CONCLUSIONS.txt').write_text(text+'\n'+rows.to_string(index=False),encoding='utf-8')
    tex=r'''% Results: use with the phase-invariant Figure 9.
In the final measurement volume, the low-frequency surge modulation increases
towards the downstream end. This increase persists when the contributing cells
are also held fixed across the supported streamwise positions. However,
cycle-resampling diagnostics do not establish the increase as statistically
resolved downstream growth. Reapplying the phase-bin sampling requirement
leaves too few admissible resamples for a reliable uncertainty interval, while
a separate sensitivity calculation allowing weakly sampled phase-bin means
produces downstream-change ranges spanning zero for all tested block lengths.
The increase is therefore reported as a feature of the observed record, with
caution regarding its magnitude and physical interpretation.

% Appendix results; accompanies appendix_methods.tex and the diagnostic figures.
For low-frequency surge in the final volume, the same 309 cells were retained
across phase and all 31 supported streamwise positions. On this common support,
$A_{mathrm{pp}}$ increased from $0.0614$ at $x/D=4.59$ to $0.0872$ at
$x/D=5.12$, giving $Delta A_{mathrm{pp}}=0.0257$. Reapplying the 30%
sampling criterion in every resample left only 52, 103 and 91 admissible paired
draws out of 2,000 for block lengths of one, two and four cycles, respectively.
Percentiles of these surviving draws are not interpreted as confidence intervals.

In the separate sensitivity calculation, the original support was retained but
resampled means required only positive counts at every cell and phase. This
left 1,999, 1,996 and 1,975 admissible paired draws. Their respective
2.5th--97.5th percentile ranges for $Delta A_{mathrm{pp}}$ were approximately
$[-0.025,0.059]$, $[-0.020,0.055]$ and $[-0.010,0.049]$. All span zero.
These conditional ranges describe sensitivity to the observed cycle selection;
they admit weakly sampled bins and do not remedy incomplete angular coverage.
The results support a cautious, descriptive interpretation of the downstream
increase rather than a claim of established renewed growth.
'''
    (out/'suggested_results_and_appendix.tex').write_text(tex,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--refresh',action='store_true',help='Regenerate this run\'s own report exports')
    args=parser.parse_args();out=args.folder.resolve()
    if (out/'Uncertainty_evaluation.pptx').exists() and not args.refresh:raise FileExistsError('Completed exports already exist')
    manifest=json.loads((out/'manifest.json').read_text())
    if Path(manifest['output']).resolve()!=out:raise ValueError('Manifest output does not match this run')
    if len(manifest['volumes'])!=16:raise ValueError('Full calculation not complete')
    df=pd.read_csv(out/'amplitude_intervals.csv')
    contrasts=pd.read_csv(out/'surge_final_downstream_contrasts.csv')
    reproduction=pd.read_csv(out/'reproduction.csv')
    blocks=[1,2,4]
    plots=[]
    amplitude_upper=1.08*max(df.estimate.max(),df.upper95.max())
    # Show actual unconditional-availability intervals, never conditional ranges
    # disguised as uncertainty bands for the original estimator.
    fig,axes=plt.subplots(4,3,figsize=(14,12),sharex=True,sharey=True,layout='constrained')
    for ci,case in enumerate(CASES):
        for li,length in enumerate(blocks):
            ax=axes[ci,li]
            for station in STATIONS:
                g=df[(df.case==case)&(df.volume==station)&(df.block_cycles==length)].sort_values('x_over_D')
                ax.plot(g.x_over_D,g.estimate,color=COLORS[case])
                ax.fill_between(g.x_over_D,g.lower95,g.upper95,color=COLORS[case],alpha=.25)
                bad=g.interval_status!='all_draws_available'
                ax.plot(g.loc[bad,'x_over_D'],g.loc[bad,'estimate'],'x',color='.4',ms=3)
            ax.grid(alpha=.15);ax.set_ylim(0,amplitude_upper)
            if ci==0:ax.set_title(f'{length}-cycle blocks')
            if li==0:ax.set_ylabel(LABELS[case]+'\n'+r'$A_{\mathrm{pp}}$')
            if ci==3:ax.set_xlabel('$x/D$')
    fig.suptitle('Fixed-support peak-to-peak deficit: approximate pointwise 95% percentile intervals\n'
                 'Shading only where all 2,000 draws are available; crosses indicate failed draws')
    name='01_amplitude_intervals.png';fig.savefig(out/name,dpi=170);plt.close(fig)
    plots.append((name,'Amplitude estimates and available percentile intervals'))
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True,layout='constrained')
    for case,ax in zip(CASES,axes.flat):
        for length,ls in zip(blocks,['-','--',':']):
            for si,station in enumerate(STATIONS):
                g=df[(df.case==case)&(df.volume==station)&(df.block_cycles==length)].sort_values('x_over_D')
                ax.plot(g.x_over_D,100*g.success_fraction,ls,color={1:'#0072B2',2:'#D55E00',4:'#009E73'}[length],
                        label=f'{length}-cycle blocks' if si==0 else None)
        ax.set(title=LABELS[case],xlabel='$x/D$',ylabel='Available bootstrap draws [%]',ylim=(-2,102))
        ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Availability on frozen support: every retained cell must pass 30% sampling in every phase bin')
    name='02_bootstrap_availability.png';fig.savefig(out/name,dpi=170);plt.close(fig)
    plots.append((name,'Sampling failures under cycle resampling'))
    saved=np.load(out/'SurgeLF_4.75D_bootstrap.npz')
    x=saved['x_over_D'];original=np.ptp(saved['original_common'],axis=0)
    supported=np.flatnonzero(saved['valid_x'])
    failure_rows=[]
    with h5py.File(out/'SurgeLF_4.75D_cycle_statistics.h5') as cache:
        flat=cache['selected_flat'][:]
        ids=np.flatnonzero((flat%len(x)==supported[-1]) & np.isin(flat//len(x),saved['common_cells']))
        counts=cache['counts'][:,:,ids].astype(float)
        totals=cache['phase_totals'][:]
        for length in blocks:
            draws=multiplicities(len(counts),length,manifest['replicates'],manifest['seed']+length)
            cc=(draws@counts.reshape(len(counts),-1)).reshape(len(draws),32,-1)
            expected=draws@totals
            failure_rows.append(dict(block_cycles=length,x_over_D=x[supported[-1]],common_cells=len(ids),
                all_cells_positive=int((cc>0).all(axis=(1,2)).sum()),
                all_cells_pass30=int(((cc>0)&(cc>=np.ceil(.3*expected)[:,:,None])).all(axis=(1,2)).sum())))
    pd.DataFrame(failure_rows).to_csv(out/'final_endpoint_failure_diagnosis.csv',index=False)
    # Verify shared support calculation against the earlier downstream audit.
    old=pd.read_csv(Path(manifest['audit'])/'downstream_available_x.csv')
    old=old[(old.case=='SurgeLF')&(old.volume=='4.75D')].sort_values('x_over_D')
    np.testing.assert_allclose(original[supported],old.fixed_phase_and_available_x_pp,atol=1e-7,rtol=0)
    common_rows=[]
    fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=True,layout='constrained')
    for li,length in enumerate(blocks):
        pp=np.ptp(saved[f'common_curves_L{length}'],axis=1)
        low=np.full(len(x),np.nan);high=low.copy();success=np.isfinite(pp).sum(axis=0)
        for xi in supported:
            good=np.isfinite(pp[:,xi])
            if good.sum()>=2:low[xi],high[xi]=np.quantile(pp[good,xi],[.025,.975])
            common_rows.append(dict(x_over_D=x[xi],block_cycles=length,estimate=original[xi],
                successful=int(good.sum()),replicates=len(pp),conditional_p025=low[xi],conditional_p975=high[xi]))
        axes[0,li].plot(x,original,color=COLORS['SurgeLF'])
        axes[0,li].fill_between(x,low,high,color='.6',alpha=.3)
        axes[0,li].set(title=f'{length}-cycle blocks',ylabel=r'$A_{\mathrm{pp}}$',ylim=(0,None))
        axes[1,li].plot(x[supported],100*success[supported]/len(pp),color='black')
        axes[1,li].set(xlabel='$x/D$',ylabel='Available draws [%]',ylim=(-2,102))
        for ax in axes[:,li]:ax.grid(alpha=.2)
    fig.suptitle('Final-volume surge: same cells across phase AND supported downstream positions\n'
                 'Grey ranges: 2.5th–97.5th percentiles CONDITIONAL ON SUCCESS; not unconditional confidence intervals')
    upper=1.08*max(r['conditional_p975'] for r in common_rows if np.isfinite(r['conditional_p975']))
    for ax in axes[0]:ax.set_ylim(0,upper)
    name='03_surge_final_common_support.png';fig.savefig(out/name,dpi=170);plt.close(fig)
    plots.append((name,'Final surge: conditional ranges and draw availability'))
    pd.DataFrame(common_rows).to_csv(out/'surge_final_common_support_intervals.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained')
    for ax,(comparison,g) in zip(axes,contrasts.groupby('comparison',sort=False)):
        for yi,(_,r) in enumerate(g.iterrows()):
            ax.plot(r.estimate,yi,'o',color='#386bff')
            if np.isfinite(r.conditional_p025):
                ax.plot([r.conditional_p025,r.conditional_p975],[yi,yi],color='.4',lw=3)
            ax.text(.02,yi+.15,f'{int(r.successful)}/{int(r.replicates)} draws',transform=ax.get_yaxis_transform(),fontsize=9)
        ax.axvline(0,color='black',ls=':');ax.set_yticks(range(len(g)),[f'{int(l)}-cycle blocks' for l in g.block_cycles])
        ax.set_title(comparison.replace('_',' '),fontsize=10)
        ax.set_xlabel('Slope per x/D' if comparison.startswith('slope') else r'$\Delta A_{\mathrm{pp}}$')
        ax.set_ylim(-.5,len(g)-.5);ax.grid(axis='x',alpha=.2)
    fig.suptitle('Exploratory downstream contrasts: shared resampled cycles and shared cells\n'
                 'Blue: observed; grey: conditional percentile ranges (unavailable when fewer than 2 successful draws)')
    name='04_downstream_contrasts.png';fig.savefig(out/name,dpi=170);plt.close(fig)
    plots.append((name,'Paired downstream contrasts: do not infer significance from conditional ranges'))
    sensitivity=pd.read_csv(out/'threshold_sensitivity_key_locations.csv')
    sensitivity_contrasts=pd.read_csv(out/'threshold_sensitivity_downstream_contrasts.csv')
    write_conclusions(out,contrasts,sensitivity_contrasts)
    fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=True,layout='constrained')
    for li,length in enumerate(blocks):
        g=sensitivity[(sensitivity.support=='common_support')&(sensitivity.block_cycles==length)].sort_values('x_over_D')
        axes[0,li].plot(g.x_over_D,g.estimate,color=COLORS['SurgeLF'])
        axes[0,li].fill_between(g.x_over_D,g.conditional_p025,g.conditional_p975,color='#E69F00',alpha=.25)
        axes[0,li].set(title=f'{length}-cycle blocks',ylabel=r'$A_{\mathrm{pp}}$',ylim=(0,None))
        strict=pd.DataFrame(common_rows)
        strict=strict[strict.block_cycles==length]
        axes[1,li].plot(strict.x_over_D,100*strict.successful/strict.replicates,color='.4',label='30% reapplied')
        axes[1,li].plot(g.x_over_D,100*g.success_fraction,color='#E69F00',label='Positive counts only')
        axes[1,li].set(xlabel='$x/D$',ylabel='Available draws [%]',ylim=(-2,102))
        axes[1,li].legend(fontsize=8)
        for ax in axes[:,li]:ax.grid(alpha=.2)
    fig.suptitle('Separate sensitivity: 30% criterion selects frozen support ONLY; resampled means require positive counts\n'
                 'Same 309 cells; orange ranges conditional on available draws; weakly sampled means now admitted')
    upper=1.08*sensitivity.loc[sensitivity.support=='common_support','conditional_p975'].max()
    for ax in axes[0]:ax.set_ylim(0,upper)
    name='05_threshold_sensitivity.png';fig.savefig(out/name,dpi=170);plt.close(fig)
    plots.append((name,'Separate sensitivity: threshold applied at support selection only'))
    availability=df.groupby(['case','volume','block_cycles']).agg(
        positions=('estimate','size'),median_available_fraction=('success_fraction','median'),
        minimum_available_fraction=('success_fraction','min'),maximum_available_fraction=('success_fraction','max'),
        full_availability_positions=('interval_status',lambda a:int((a=='all_draws_available').sum())))
    availability.to_csv(out/'availability_summary.csv')
    keys=[]
    for case in CASES:
        for target,station in [(1.,'1D'),(2.5,'2.25D'),(3.23,'3.5D'),(5.12,'4.75D')]:
            g=df[(df.case==case)&(df.volume==station)]
            chosen=g.loc[(g.x_over_D-target).abs().idxmin(),'x_over_D']
            keys.append(g[g.x_over_D==chosen].assign(requested_x=target))
    pd.concat(keys).to_csv(out/'key_locations.csv',index=False)
    report='''FIGURE 9 CYCLE-RESAMPLING UNCERTAINTY

METHOD
All original production scripts/data and earlier figures are preserved.
2000 non-circular moving-block draws for each of 1, 2 and 4 cycles.
Resample the original number of cycles with replacement (truncate last block).
Use the same selected cycle indices for every cell/x in one acquisition.
Acquisitions/cases are resampled independently, never joined across volumes.
Use original production phase-bin assignment. Every input record consists of
complete cycles; cycle-ID rounding only resolves float32 boundary encoding.
Pool sample sums/counts before dividing (do not average cycle means equally).
Reproduce saved per-cell phase means and all 508 supported fixed-support curves.
Freeze support to the full-record phase-invariant mask; retain original 24 radial
bins, equal within-bin cell weights and annular weights. No harmonic-fit mask.
Reapply >=30% scheduled samples in EVERY phase bin at EVERY frozen cell. One
failed cell invalidates the full-radius replicate at that x. Never change masks.
No missing data are filled; no partial-bin or partial-phase average is substituted.
Keep upstream interpolation unchanged: this is conditional on reconstructed data.

INTERVAL POLICY
Percentile ranges are approximate pointwise uncertainty intervals only where all
generated draws are available. When draws fail, surviving-draw quantiles are
exported separately as CONDITIONAL diagnostics, not confidence intervals for the
original estimator. No arbitrary tolerated failure percentage is used. Even 100%
observed success does not establish exact coverage or eliminate selection effects.
Percentile amplitude intervals are not null tests of coherent response: peak-to-
peak extrema are nonnegative and noise-sensitive. No simultaneous coverage claim.

DOWNSTREAM TEST
For final-volume SurgeLF use identical 309 transverse cells across phase and all
31 already-supported x planes (not across other volumes). Resample jointly.
Calculate paired last-minus-first-supported A_pp; last-minus-nearest-4.6 A_pp;
and the ordinary least-squares A_pp slope over all supported x. These are
exploratory choices following inspection of this record, not preregistered tests.
A failed endpoint invalidates its difference; a failed x invalidates the slope.
There is no spatial independence assumption in these paired calculations.

LIMITATIONS
The small record (20 LF or 50 HF cycles) limits inferential precision, especially
with 4-cycle blocks. Block-length sensitivity does not prove stationarity.
Support was selected from the same full record and is conditioned on here; this
does not estimate support-selection uncertainty or unseen angular-region error.
Independent repeats, calibration and interpolation uncertainty are not included.
No positive-count-only relaxation or stricter-support replacement is silently used.
If many resamples fail, report the estimator as insufficiently supported for this
bootstrap, rather than presenting surviving-draw quantiles as reliable intervals.

RESULTS
'''
    report+=f'Maximum reproduced spatial waveform error: {reproduction.waveform_max_error.max():.3g}\n'
    report+=f'Full-availability intervals: {(df.interval_status=="all_draws_available").sum()}/{len(df)} position/block combinations.\n'
    report+='\nAvailability summary:\n'+availability.to_string()+'\n\nDownstream contrasts:\n'+contrasts.to_string(index=False)
    report+='\n\nFinal endpoint failure diagnosis (309 common cells):\n'+pd.DataFrame(failure_rows).to_string(index=False)
    report+='\nMost final-endpoint failures reflect the 30% threshold, rather than a completely empty cell/phase bin.\n'
    report+='''
SEPARATE THRESHOLD SENSITIVITY
The 30% rule can either be reapplied to each bootstrap record (primary run) or
used once to select the fixed spatial support. To distinguish these choices,
the latter was evaluated at four key locations per case and throughout the final
surge volume on common support. It requires a positive count in every frozen
cell/phase, but permits resampled means that fail 30%. Same cycle draws/weights.
This is a separate conditional-on-selected-support estimator sensitivity, not a
replacement for the strict pipeline. It cannot establish adequate sampling of
weakly populated bins. Failed positive-count draws are still explicitly reported.
'''
    report+='\nPositive-count-only downstream contrasts:\n'+sensitivity_contrasts.to_string(index=False)
    (out/'REPORT.txt').write_text(report,encoding='utf-8')
    tex=r'''% Methods / appendix; results should cite availability_summary.csv and contrasts.
Sampling sensitivity of the peak-to-peak deficit modulation was assessed using
2,000 moving-block bootstrap replicates with block lengths of one, two and four
consecutive motion cycles. Each replicate contained the original number of
cycles, and the same resampled cycles were used at all spatial locations within
an acquisition. Phase-bin means were recomputed from pooled sample sums and
counts before applying the fixed spatial weights and evaluating
$A_{\mathrm{pp}}=\max_\phi\delta_m-\min_\phi\delta_m$.

The spatial support was held fixed to that of the full-record estimate. The
30\% sampling requirement was reapplied in each phase bin; any failure at a
retained cell made the corresponding replicate unavailable. The proportion of
available replicates was therefore evaluated alongside the amplitude ranges.
Percentiles calculated after excluding unavailable replicates describe only
the surviving resamples and are not interpreted as confidence intervals for
the original estimator. The analysis is conditional on the measured support
and existing velocity reconstruction, and does not quantify uncertainty from
unmeasured angular regions.

A separate sensitivity calculation used the 30\% criterion only to select
the frozen support from the full record. Resampled phase-bin means then
required positive sample counts at every retained cell, without reapplying
the 30\% cutoff. This distinguishes failures of the sampling criterion from
undefined means, but admits weakly sampled bins and does not replace the
primary uncertainty evaluation.
'''
    (out/'appendix_methods.tex').write_text(tex,encoding='utf-8')
    commands=('Run from '+str(ROOT)+'\n\n'
        'python scripts/bootstrap_deficit_modulation.py --output outputs/deficit_cycle_uncertainty_NEW --replicates 2000\n'
        'python scripts/diagnose_deficit_threshold_sensitivity.py outputs/deficit_cycle_uncertainty_NEW\n'
        'python scripts/summarize_deficit_uncertainty.py outputs/deficit_cycle_uncertainty_NEW\n\n'
        'The scripts refuse to overwrite completed outputs. No PDF is produced.\n')
    (out/'REPRODUCE.txt').write_text(commands,encoding='utf-8')
    shutil.copy2(__file__,out/Path(__file__).name)
    shutil.copy2(ROOT/'scripts/diagnose_deficit_threshold_sensitivity.py',out/'diagnose_deficit_threshold_sensitivity.py')
    deck=Presentation();deck.slide_width=Inches(16);deck.slide_height=Inches(10)
    for filename,title in plots:
        slide=deck.slides.add_slide(deck.slide_layouts[6])
        tf=slide.shapes.add_textbox(Inches(.4),Inches(.1),Inches(15.2),Inches(.6)).text_frame
        tf.text=title;tf.paragraphs[0].font.size=Pt(23)
        with Image.open(out/filename) as im:w,h=im.size
        scale=min(15.2/w,8.7/h);w*=scale;h*=scale
        slide.shapes.add_picture(str(out/filename),Inches((16-w)/2),Inches(.9+(8.7-h)/2),width=Inches(w),height=Inches(h))
        slide.notes_slide.notes_text_frame.text=commands+'\n'+report[:6000]
    deck.save(out/'Uncertainty_evaluation.pptx')
    print('Packaged '+str(out))
    print(contrasts.to_string(index=False))


if __name__=='__main__':main()
