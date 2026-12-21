"""Build the claim audit and appendix from freshly verified POD values.

python scripts/write_pooled_pod_review_audit.py artifacts/pod_final_review_20261122
"""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def run(out):
    rows=list(csv.DictReader((out/'verified_values.csv').open()))
    data={(float(r['station_D']),r['case']):r for r in rows}
    audit=[]
    def item(claim, keys, field, expected, correction, tol=.051):
        values=[float(data[k][field]) for k in keys]
        if expected is not None:
            assert all(abs(a-b)<=tol for a,b in zip(values,expected)), (claim,values,expected)
        audit.append(dict(claim=claim,source_calculation=f'verified_values.csv: {field}; '+str(keys),
                          verified_value='; '.join(f'{v:.6g}' for v in values),manuscript_correction=correction))
    pair=lambda s:[(s,'SurgeLF'),(s,'PitchLF')]
    item('p25 lines526-527: LF pair fraction at 2.25D (%)',pair(2.25),'pair_total_pct',[38.5,43.9],'Retain')
    item('p25 lines527: LF pair fraction at 3.5D (%)',pair(3.5),'pair_total_pct',[24.9,29.9],'Retain')
    item('p26 lines535-537: LF pair/resolved coherent at 2.25D (%)',pair(2.25),'pair_coherent_resolved_pct',[89.4,85.4],'Retain; denominator is resolved coherent energy')
    item('p26 lines539-540: LF coherent100/full at 2.25D (%)',pair(2.25),'coherent100_full_pct',[34.5,42.6],'Retain; maximum only among four selected stations')
    item('p26 lines541: LF coherent100/full at 3.5D (%)',pair(3.5),'coherent100_full_pct',[20.0,26.1],'Retain')
    item('p26 lines542: LF pair captures about70% at 3.5D',pair(3.5),'pair_coherent_resolved_pct',[69.7,71.5],'Give explicit 69.7% and 71.5%')
    item('p26 lines544: HF coherent100/full at 1D (%)',[(1.,'SurgeHF'),(1.,'PitchHF')],'coherent100_full_pct',[5.9,13.2],'Retain')
    item('p26 lines544: HF coherent100/full at 2.25D (%)',[(2.25,'SurgeHF'),(2.25,'PitchHF')],'coherent100_full_pct',[1.4,.9],'Retain')
    item('p27 lines545: HF fractions below0.3% farther downstream',[(s,c) for s in (3.5,4.75) for c in ('SurgeHF','PitchHF')],'coherent100_full_pct',None,'Retain; maximum is 0.293141%, not rounded to a strict 0.3% bound')
    assert max(float(data[s,c]['coherent100_full_pct']) for s in (3.5,4.75) for c in ('SurgeHF','PitchHF'))<.3
    item('p27 line545: LF resolved coherent about6% at 4.75D',pair(4.75),'coherent100_full_pct',[6.2,6.1],'Retain as approximately6%; exact values in appendix')
    phase_keys=[(s,c) for s in (1.,2.25,3.5) for c in ('SurgeLF','PitchLF')]
    item('p27 lines549-550: LF phase difference about84-94 degrees',phase_keys,'phase_difference_deg',[84.3,85.6,93.,93.6,86.8,85.1],'Retain; name sampled stations; modal phase, saved signs, instantaneous-coefficient fit')
    for s,expected in ((2.25,[.823198,.776116,.835080,.814118]),(3.5,[.459931,.647361,.526439,.702904])):
        vals=[float(data[s,c][key]) for c in ('SurgeLF','PitchLF') for key in ('r2_mode1','r2_mode2')]
        np.testing.assert_allclose(vals,expected,atol=1e-6)
        audit.append(dict(claim=f'p27 lines552-554: instantaneous harmonic R2 at {s}D',source_calculation='OLS [1, cos(2*pi*2*t), sin(2*pi*2*t)] on saved a(t); 1-SSE/SST',verified_value='; '.join(f'{v*100:.4f}%' for v in vals),manuscript_correction='Retain ranges 78-84% / 46-70%; interpret as relative variance, not absolute non-harmonic energy'))
    for comp,exp in [('v',[54,54,64,64,73,73]),('u',[41,41,28,28,19,19])]:
        item(f'p27 lines556-558: component {comp} pair-energy fractions (%)',phase_keys,f'pair_{comp}_pct',exp,'Retain rounded values; full 3D integral with coefficient cross terms',tol=.6)
    item('p27 lines546-547: LF repeatability weakens at final station',phase_keys+pair(4.75),'cv100',None,'Quantify Q100; full-record spatial basis is not held out')
    item('HF modes3-4 near1D: resolved coherent capture (%)',[(1.,'SurgeHF'),(1.,'PitchHF')],'pair34_coherent_resolved_pct',[49.7,59.2],'Add direct Figure A(i,j); retain largest individual contributors, not all coherent energy')
    item('HF modes1-2 near1D: resolved coherent capture (%)',[(1.,'SurgeHF'),(1.,'PitchHF')],'pair_coherent_resolved_pct',[16.1,15.0],'Add contrast with modes3-4')
    for c in ('SurgeHF','PitchHF'):
        assert data[1.,c]['top_coherent_modes'].split(',')[:2]==['3','4']
    # Verify qualitative statements against the actual selected station/case data.
    for c in ('SurgeLF','PitchLF'):
        assert max((float(data[s,c]['coherent100_full_pct']),s) for s in (1.,2.25,3.5,4.75))[1]==2.25
        assert max((float(data[s,c]['pair_total_pct']),s) for s in (1.,2.25,3.5,4.75))[1]==2.25
    for s in (1.,2.25,3.5):
        assert float(data[s,'PitchLF']['coherent100_full_pct'])>float(data[s,'SurgeLF']['coherent100_full_pct'])
    for s in (2.25,3.5):
        for c in ('SurgeLF','PitchLF'):
            assert float(data[s,c]['pair_total_pct'])>float(data[s,'Static']['pair_total_pct'])
    # Identify editorial problems independently of numerical agreement.
    for claim,correction in [
        ('Figure12 caption says mean PSD','Specify pair energy PSD = half the SUM of coefficient PSDs; numerically equal to their mean because there are two, but physical meaning is summed pair energy'),
        ('Figure13 caption describes two panels but image has eight','Replace with verified two-panel Figure B; remove trivial100% and modes1-5/1-10'),
        ('Figure14 placeholder','Replace with Figure C using actual saved modes and phase-conditioned coefficients; no per-case phase alignment'),
        ('Unspecified harmonic inputs and explained fraction','Add instantaneous OLS fit, intercept, equal weights, complex phase convention and 1-SSE/SST'),
        ('POD variance convention','Population N normalisation throughout; saved mean-square vs centred variance agree within numerical tolerance; no N-1'),
        ('Spatial weighting ambiguity','Write X row explicitly as q^T W^(1/2), with w=cell volume / retained total volume'),
        ('Repeatability wording','Define aggregate held-cycle squared-error ratio and full-record-basis limitation; retain negative scores'),
        ('Double transition before3.3','Use preceding section final sentence only; replacement POD opener avoids repeating its full conclusion'),
        ('Missing spatial interpretation','Describe sign-changing lobes observed in newly generated reconstructed fields; no vortex or convection inference'),
        ('1.625D and redundant diagnostics','Use only four selected stations in new main figures and appendix; retain old files unchanged, do not cite excluded diagnostics'),
        ('Quantitative pooled/independent comparability','Do not equate POD energies with preceding valid-observation TKE; preserve resolved denominator wording')]:
        audit.append(dict(claim=claim,source_calculation='PDF pages11,25-28; implementation and visual inspection',verified_value='Editorial/methodological clarification',manuscript_correction=correction))
    with (out/'numerical_audit.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
    checks=json.loads((out/'verification.json').read_text())['checks']
    lines=[r'\section{POD numerical and temporal diagnostics}',r'\label{sec:pod_diagnostics}',
           r'Tables~\ref{tab:pod_predictions} and~\ref{tab:pod_pair} retain the diagnostics supporting the main figures. All values were recalculated from the saved coefficients and modes; no new POD fit was performed. The 1.625D acquisition is excluded from these comparisons.',
           r'\begin{table}[htbp]\centering\small',
           r'\caption{Coherent fractions and temporal prediction. $F_2$: pair fraction of resolved coherent energy; $G_{100}$: resolved coherent fraction of complete energy; $Q_{100}$: held-cycle score. Fractions are percentages.}\label{tab:pod_predictions}',
           r'\begin{tabular}{rlrrr}\toprule $x/D$ & Case & $F_2$ (\%) & $G_{100}$ (\%) & $Q_{100}$ \\ \midrule']
    for s in (1.,2.25,3.5,4.75):
        for c in ('SurgeLF','PitchLF','SurgeHF','PitchHF'):
            r=data[s,c];label=c.replace('LF',' LF').replace('HF',' HF')
            lines.append(f'{s:g} & {label} & {float(r["pair_coherent_resolved_pct"]):.2f} & {float(r["coherent100_full_pct"]):.2f} & {float(r["cv100"]):.4f} '+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{table}',r'\begin{table}[htbp]\centering\small',
              r'\caption{LF harmonic and component diagnostics. $R_j^2$ measures explained instantaneous coefficient variance. Component shares use the full-volume, phase-conditioned pair, including coefficient cross terms.}\label{tab:pod_pair}',
              r'\begin{tabular}{rlrrrrrr}\toprule $x/D$ & Case & $\Delta\varphi$ ($^\circ$) & $R_1^2$ & $R_2^2$ & $u$ (\%) & $v$ (\%) & $w$ (\%) \\ \midrule']
    for s,c in phase_keys:
        r=data[s,c]
        lines.append(f'{s:g} & {c.replace("LF"," LF")} & {float(r["phase_difference_deg"]):.2f} & {float(r["r2_mode1"]):.3f} & {float(r["r2_mode2"]):.3f} & {float(r["pair_u_pct"]):.2f} & {float(r["pair_v_pct"]):.2f} & {float(r["pair_w_pct"]):.2f} '+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{table}',
              r'The weighted Gram matrix of all 100 modes was checked against the identity, and pooled eigenvalues against the equally weighted mean case modal variances. Coefficient energies, saved spectral variances and rectangular-periodogram integrals agree. Recomputed Welch spectra and phase partitions agree with the saved outputs. An independent group-by calculation verifies phase-energy closure and the held-cycle score. Reconstructed component energies include the off-diagonal coefficient covariance and sum to the pair coherent energy.',
              r'\begin{table}[htbp]\centering\small',
              r'\caption{Support and eigenpair diagnostics by station. Relative covariance eigenpair residuals assess numerical approximation; they are not statistical uncertainty. Support fractions refer to each station\textquotesingle s target grid.}\label{tab:pod_numerics}',
              r'\begin{tabular}{rrrrr}\toprule $x/D$ & Support (\%) & Max. residual 1--4 & Max. residual 1--20 & Max. residual 1--100 \\ \midrule']
    for s in (1.,2.25,3.5,4.75):
        r=next(c for c in checks if c['station_D']==s)
        lines.append(f'{s:g} & {100*r["spatial_coverage"]:.1f} & {r["max_residual_first4"]:.2g} & {r["max_residual_first20"]:.2g} & {r["max_residual_all100"]:.3f} '+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{table}',
              'The maximum weighted orthogonality error is '+f'{max(c["weighted_gram_max_error"] for c in checks):.2g}'+
              ', and the maximum per-mode phase-energy closure error is '+f'{max(c["phase_closure_error"] for c in checks):.2g}'+r' $\mathrm{m^2\,s^{-2}}$. Leading modes are numerically better resolved than the high-order tail.']
    appendix=('\n'.join(lines)+'\n').replace(r'\begin{table}[htbp]',r'\begin{table}[H]')
    (out/'pod_appendix.tex').write_text(appendix,encoding='utf-8')
    wrapper=out/'pod_review.tex'
    if wrapper.exists():
        standalone=wrapper.read_text(encoding='utf-8')
        for name in ('pod_methods.tex','pod_results.tex','pod_appendix.tex'):
            standalone=standalone.replace('\\input{'+name+'}',(out/name).read_text(encoding='utf-8'))
        (out/'pod_section_standalone.tex').write_text(standalone,encoding='utf-8')
    print(f'Wrote {len(audit)} audit entries and appendix')


if __name__=='__main__':
    run(Path(sys.argv[1]))
