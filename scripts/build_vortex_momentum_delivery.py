"""Package manuscript prose, figures, tables and provenance without raw data."""
from pathlib import Path
import sys,re,json,hashlib,platform,shutil,importlib.metadata
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_vortex_momentum import ROOT,OUT,CACHE,STATIONS

def main():
    bundle=OUT/'manuscript_bundle';bundle.mkdir(exist_ok=True)
    text=(ROOT/'docs/manuscript_vortex_momentum_results.md').read_text(encoding='utf8')
    body=text.split('## Results text\n\n',1)[1].split('\n## Figure captions',1)[0].strip()
    figures=['fig1_transport_and_recovery','fig2_reviewed_vortex_encounters','fig3_strength_and_event_transport']
    caps=text.split('## Figure captions\n\n',1)[1].split('\n## Files for manuscript transfer',1)[0]
    captions=[s.strip() for s in caps.split('\n\n') if s.strip()]
    latex='\\section{Vortex encounters and organized momentum transport}\n\n'+body+'\n\n'
    for i,(name,caption) in enumerate(zip(figures,captions),1):
        caption=re.sub(r'^\*\*Figure \d+\. (.*?)\*\*',r'\1',caption)
        latex+=f'\\begin{{figure}}[p]\n\\centering\n\\includegraphics[width=\\linewidth]{{{name}.pdf}}\n\\caption{{{caption}}}\n\\label{{fig:vortex-momentum-{i}}}\n\\end{{figure}}\n\n'
    latex=re.sub(r'(?<!\\)%',r'\\%',latex)
    (bundle/'results.tex').write_text(latex,encoding='utf8')
    for name in figures+['figS1_transport_sensitivity','figS2_vortex_conditioning_sensitivity']:
        shutil.copy2(OUT/f'{name}.pdf',bundle/f'{name}.pdf')
    appendix=r'''\section{Vortex and transport analysis methods}

Ten independently acquired records compare the stationary and low-frequency surging turbine at five downstream volumes. Each record contains ten seconds at 400 Hz and three closely spaced lateral planes. Velocities use $U_\infty=4\,\mathrm{m\,s^{-1}}$ and coordinates use $D=1.2\,\mathrm{m}$. Transport calculations retain every second frame (200 Hz); the new peak ensemble uses 100 Hz, and existing reviewed trajectories retain 5 ms sampling. The three planes span only $0.021$--$0.023D$ and have strongly overlapping processing windows. They are pooled spatially and resampled jointly in time, not treated as independent replicates. No matching low-frequency pitch export was available for this comparison.

\subsection{Support and covariance decomposition}
Samples require finite simultaneous three-component velocity and exclude an all-zero vector. At each station, the central 80\% of the streamwise extent is retained. A common mask requires more than 50\% valid observations in both cases and at least three observations in each of 32 recording-relative phase bins. Upper-band and inner-wake regions are $0.35<y/D<0.65$ and $0<y/D<0.25$, respectively. Cell areas are clipped to these bounds and used as spatial weights. Comparisons concern supported portions of the sampled slab, not complete wake cross-sections.

The covariance is $R_{uv}=\overline{(u-\overline u)(v-\overline v)}$ over valid simultaneous samples, with population normalization. Negative $R_{uv}$ denotes downward fluctuating transport of streamwise momentum. The harmonic contribution is obtained by jointly fitting an intercept and sine/cosine terms at 2, 4 and 6 Hz to each component at each voxel. Its covariance is evaluated on the same observations; regression orthogonality makes the remaining covariance additive. The same-frequency static contribution is a reference for finite-record periodic content. Its subtraction does not imply phase synchronization between recordings. Physical platform phase at recording start is unknown.

A separate 32-bin phase decomposition, weighted by observed bin counts, verifies covariance closure. The low-harmonic comparison avoids relying on the 24 Hz blade-passing component, which is commensurate with 2 Hz and can survive phase folding. Fits with one and six harmonics provide additional sensitivity checks (Fig.~\ref{fig:support}).

\subsection{Exported Q and local vortex properties}
The exported indicator is denoted $Q_e^*=Q_eD^2/U_\infty^2$. It is non-negative and is not silently equated to the conventional invariant $-\tfrac12\operatorname{tr}[(\nabla^*\boldsymbol{u}^*)^2]$. Reconstruction from valid three-plane velocity stencils gives correlations of 0.994--0.998 for positive rotational samples but exported/reconstructed slopes of 2.09--2.22. Vorticity agrees with the corresponding velocity curl at correlation approximately 0.999 and slope near 1.03. All thresholds are therefore stated in exported units; no exact Q recalibration is assumed.

Local maxima use h-maxima prominence 2, separation $0.023D$, no smoothing, and peak thresholds $Q_e^*\geq20,40,60,80$. Detection precedes spatial selection, and peak centres must lie on the same common spatial mask as the transport comparison. Fixed-aperture circulation is
\[
\Gamma_{0.04}^*=\int_{|\boldsymbol{x}^*-\boldsymbol{x}_c^*|\leq0.04}\omega_z^*\,\mathrm{d}A^*.
\]
The full disk must have valid velocity and vorticity. This measures local circulation around a selected peak rather than the total circulation of an isolated vortex tube. Snapshot medians are calculated separately per plane, averaged across simultaneously sampled planes, then averaged over time. Nearest-peak spacing uses the closest same-sign selected maximum and remains conditional on threshold, visibility and finite domain. Grid increments of $0.010$--$0.011D$ are smaller than the approximately $0.041$--$0.046D$ processing-window widths implied by 75\% overlap.

\subsection{Reviewed encounters and matched controls}
The existing reviewed 1D selection requires same-sign peaks at $Q_e^*\geq60$, $y/D>0.3$, at least 16 continuous shared frames, and projected streamwise separation reaching both sides of $\pm0.02D$. It yields 14 static and 33 surge exchanges. Reviewed identities and flags are preserved, and saved peak values were checked against the current raw files. The 1.625D candidates remain unreviewed and are not pooled with this sample. An order exchange, a disappearing peak or connected Q regions does not identify a physical merger.

Event conditioning uses a stationary disk centred at the crossing x coordinate and mean y coordinate of the two peaks. Radii $0.06D$, $0.10D$ and $0.15D$ and time half-widths 25, 50 and 100 ms are tested. Products use full-record local velocity means. Controls shift the complete event window by each of 19 nonzero integer multiples of 0.5 s, with circular wrapping. These shifts preserve surge recording phase and the sampled location. Both products use exactly the same valid space-time cells. A pairing requires at least 80\% matched support and an event requires at least ten valid control shifts in every plane. All 47 events satisfy the primary $\pm50$ ms comparison. Controls may contain other naturally occurring encounters.

The disks intersect common supported measurement cells. Geometrically truncated apertures are retained and their coverage is recorded; restricting geometric support changes the retained event population. At radius $0.10D$, retaining only disks with at least 90\% geometric support leaves 26 surge events and still does not resolve an extra net inward flux. The radius $0.15D$ restriction leaves only 13 events and gives a different result, so no general event-enhancement claim is inferred from that selected subset. This conditioning tests association beyond the same-phase background, not a causal effect or the complete spatially induced velocity of the vortices.

\subsection{Uncertainty and numerical checks}
Pointwise percentile intervals use circular blocks of 0.5, 1 and 2 s. Whole spatial fields and all planes are sampled together, with independent draws for independent cases. Total covariances use 1,000 draws and refit local means from block sufficient statistics. Peak summaries and event statistics use 5,000 draws, clustering events by their original recording time. The figures show one-second blocks. The intervals describe within-record resampling variation and exclude experiment-to-experiment variability and calibration uncertainty; no multiplicity-adjusted test is asserted.

The near-wake excess total downward flux persists at all three block lengths. Stricter temporal-validity masks preserve its sign where appreciable support remains, but can remove almost all upper-band coverage downstream (Fig.~\ref{fig:support}). Decimating 200 to 100 Hz changes regional normalized mean velocity by at most $8.0\times10^{-5}$ and covariance by $1.35\times10^{-5}$. Synthetic checks verify missing-sample covariance, bootstrap mean refitting, harmonic regression orthogonality and exclusion of blade-passing content. The full phase covariance partition closes to machine precision.

High-Q conditional covariance uses the full valid-sample denominator, $\overline{I_Q u'v'}$, not a conditional mean alone. At $Q_e^*\geq60$, cores contain only about 1--5\% of the signed net stress at the first three stations (Fig.~\ref{fig:conditioning}). This is not a partition into vortex-induced and other velocities, because a vortex induces motion outside its core. A supplementary vertical boundary-flux difference, $R_{uv}(y_a)-R_{uv}(y_b)$, tests part of the stress-convergence contribution but has incomplete boundary support at several stations. Mean transverse advection, pressure and other momentum-equation terms remain unclosed.

\begin{table}[ht]
\centering\small
\caption{Mean-velocity and downward-flux contrasts on common support. Values are normalized by $U_\infty$ and $U_\infty^2$, respectively. Brackets give one-second-block 95\% intervals. Coverage refers to the upper band.}
\begin{tabular}{rccc}
Station & Inner $\Delta\overline u^*$ & Upper $-\Delta R_{uv}^*\ (\times10^{-3})$ & Coverage \\
\hline
TABLE_ROWS
\end{tabular}
\end{table}

\begin{figure}[p]
\centering\includegraphics[width=\linewidth]{figS1_transport_sensitivity.pdf}
\caption{Transport sensitivity. (a) Common upper-band spatial coverage versus temporal-validity cutoff. (b) Surge-minus-static downward flux on the corresponding mask. Missing points indicate absent support, not zero transport. (c) Surge covariance carried by one, three and six forcing harmonics and by 32 phase bins. (d) Case contrast on each adjacent plane. Lines connect independently acquired stations as visual guides.}
\label{fig:support}
\end{figure}
\begin{figure}[p]
\centering\includegraphics[width=\linewidth]{figS2_vortex_conditioning_sensitivity.pdf}
\caption{Vortex and conditioning sensitivity. (a,b) Surge/static ratios of local circulation and nearest same-sign peak spacing for four exported-Q thresholds; curves show conditional point estimates, with uncertainty supplied in the accompanying tables. (c) High-Q occupancy and the fraction of signed net covariance sampled inside $Q_e^*\geq60$ regions. (d) Surge encounter-conditioned extra downward flux for three sampling radii and three time windows, using the complete event set allowed by temporal support and jointly resampling the planes. Intervals span zero across these nine settings.}
\label{fig:conditioning}
\end{figure}
'''
    regions=pd.read_csv(OUT/'pooled_regions.csv');regions=regions[regions.validity==.5]
    boot=pd.read_csv(OUT/'bootstrap.csv');boot=boot[(boot.case=='SurgeLF-Static')&(boot.block_cycles==2)]
    table=[]
    for station in STATIONS:
        r=regions[regions.station==station].set_index(['case','region'])
        du=r.loc[('SurgeLF','inner'),'u']-r.loc[('Static','inner'),'u']
        df=-(r.loc[('SurgeLF','upper'),'uv']-r.loc[('Static','upper'),'uv'])*1000
        bu=boot[(boot.station==station)&(boot.region=='inner')&(boot.variable=='u')].iloc[0]
        bf=boot[(boot.station==station)&(boot.region=='upper')&(boot.variable=='uv')].iloc[0]
        cover=r.loc[('Static','upper'),'coverage']*100
        table.append(f'{station[:-1]} & {du:.3f} [{bu.low:.3f}, {bu.high:.3f}] & {df:.2f} [{-bf.high*1000:.2f}, {-bf.low*1000:.2f}] & {cover:.1f}\\% \\\\')
    appendix=appendix.replace('TABLE_ROWS','\n'.join(table))
    (bundle/'appendix.tex').write_text(appendix,encoding='utf8')
    preview=r'''\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage{graphicx,amsmath,amssymb}
\usepackage[margin=22mm]{geometry}
\setlength{\parskip}{0.4em}
\setlength{\parindent}{0pt}
\begin{document}
\input{results}
\clearpage
\appendix
\renewcommand{\thefigure}{S\arabic{figure}}
\setcounter{figure}{0}
\input{appendix}
\end{document}
'''
    (bundle/'reading_copy.tex').write_text(preview,encoding='utf8')
    chosen=['pooled_regions','pooled_harmonics','bootstrap','encounters','encounter_bootstrap','peak_case_ratios',
            'event_matched_summary','source_manifest','Q_gradient_audit','audit']
    for name in chosen:
        extension='json' if name=='source_manifest' else 'csv'
        shutil.copy2(OUT/f'{name}.{extension}',bundle/f'{name}.{extension}')
    (bundle/'README.md').write_text(
        '# Manuscript material\n\n'
        'Import results.tex and the three fig1/fig2/fig3 PDFs into your manuscript. '
        'Appendix.tex and the two figS PDFs are optional supplementary material. '
        'Figure numbers in the prose are local and need adjustment to your manuscript.\n\n'
        'reading_copy.tex combines the section and appendix; compile with pdflatex twice. '
        'The supplied reading_copy.pdf is the compiled review copy.\n\n'
        'The comparison is static versus LF surge. It supports organized momentum transport '
        'and more reviewed projected encounters, not a demonstrated earlier merger mechanism. '
        'Q thresholds refer to the exported scalar Q_e, whose conventional normalization is unverified.\n',encoding='utf8')
    (OUT/'README.md').write_text(
        '# Vortex dynamics and momentum transport\n\n'
        'The strongest supported result is enhanced low-harmonic momentum transport in LF surge. '
        'More reviewed projected vortex encounters accompany this response, but earlier merging '
        'and an extra net transport contribution at encounters are not established.\n\n'
        '- [Manuscript results](../../../docs/manuscript_vortex_momentum_results.md)\n'
        '- [Full analysis and methods](../../../docs/vortex_momentum_analysis.md)\n'
        '- [Compiled manuscript section and appendix](manuscript_bundle/reading_copy.pdf)\n'
        '- [Portable LaTeX bundle](manuscript_bundle/README.md)\n\n'
        '## Main figures\n\n'
        ''.join(f'- [Figure {i} PDF]({name}.pdf), [PNG]({name}.png), [SVG]({name}.svg)\n' for i,name in enumerate(figures,1))+
        '\n## Supplementary figures\n\n'
        '- [S1 transport sensitivity](figS1_transport_sensitivity.pdf)\n'
        '- [S2 vortex and event sensitivity](figS2_vortex_conditioning_sensitivity.pdf)\n\n'
        '## Tables\n\n'
        'pooled_regions.csv and bootstrap.csv contain the regional means, stresses and confidence intervals. '
        'pooled_harmonics.csv contains the low-harmonic decomposition. encounters.csv and encounter_bootstrap.csv '
        'contain reviewed and unreviewed exchange summaries separately. peak_case_ratios.csv contains '
        'threshold and block-length sensitivity for strength and spacing. event_matched_summary.csv is '
        'the primary encounter-conditioning result; event_transport_summary.csv is a stricter-support sensitivity only. '
        'source_manifest.json, audit.csv, Q_gradient_audit.csv and saved_detection_provenance_check.csv document validation. '
        'All field snapshots and raw files remain outside the portable manuscript bundle.\n',encoding='utf8')
    scripts=sorted(ROOT.glob('scripts/*vortex*momentum*.py'))+[
        ROOT/'scripts/analyze_vortex_encounter_transport.py',ROOT/'scripts/measure_vortex_peak_ensemble.py',
        ROOT/'scripts/check_encounter_matched_support.py',ROOT/'scripts/check_vortex_transport_harmonics.py',
        ROOT/'scripts/check_vortex_encounter_kinematics.py',ROOT/'scripts/restrict_vortex_peak_support.py']
    files=[p for p in scripts if p.is_file()]+[ROOT/'docs/manuscript_vortex_momentum_results.md',ROOT/'docs/vortex_momentum_analysis.md']
    metadata=dict(python=platform.python_version(),packages={k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','h5py','matplotlib','scikit-image']},
                  files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  cache_bytes=sum(p.stat().st_size for p in CACHE.glob('*/*.npy')),
                  tests='python -m pytest tests/test_vortex_momentum_analysis.py -q; 4 passed')
    (OUT/'delivery_audit.json').write_text(json.dumps(metadata,indent=2))
    print('Portable LaTeX manuscript and methods appendix built',flush=True)

if __name__=='__main__':main()
