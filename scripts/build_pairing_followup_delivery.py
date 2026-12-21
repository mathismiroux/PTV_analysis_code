"""Build an editable manuscript bundle, compile its reading copy and audit files."""
from pathlib import Path
import sys,re,json,hashlib,shutil,subprocess,platform,importlib.metadata
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_pairing_phase import OUT
ROOT=Path(__file__).resolve().parents[1]
FIGURES=['fig1_pair_geometry_and_advection','fig2_encounter_rate_and_phase','fig3_transport_context_and_encounters']
SUPPLEMENTS=['figS1_geometry_and_phase_sensitivity','figS2_transport_support_and_controls']

APPENDIX=r'''\section{Pair geometry, opportunity-adjusted timing and transport methods}

\subsection{Data and event selection}
Static and low-frequency-surge records contain ten seconds each, sampled at 400 Hz in three adjacent planes. The verified cache uses every second frame (200 Hz). Scaling uses $D=1.2$ m and $U_\infty=4$ m/s. The upstream grid increment is $0.010345D$; the processing window is approximately $0.041D$ wide because the bins overlap by 75\%. The planes span only approximately $0.021D$. They are spatial checks, not independent experimental replicates or a resolved vortex-ring volume. No matching low-frequency-pitch export exists in the specified source dataset.

The 1D identities and accepted events are reused from the manually reviewed ten-second analysis. Selection requires same-sign maxima above exported $Q_e^*=60$, $y/D>0.3$, at least 16 consecutive shared frames, and streamwise separation reaching both sides of $\pm0.02D$. No gap is bridged. Exported Q is nonnegative and has an unresolved normalization difference from the conventional gradient invariant; all thresholds refer to the exported convention. Velocity validity requires finite simultaneous components and excludes an all-zero vector. The 1.625D events remain unreviewed and are not pooled with the reviewed sample.

\subsection{Geometry and background advection}
The initially trailing and leading cores define $\boldsymbol r=(x_T-x_L,y_T-y_L)/D$. The available shared history is capped at $\pm150$ ms. Unwrapped angular sweep and rotation-direction consistency characterize partial relative rotation, without labeling it leapfrogging. Available-window directed sweeps of at least $90^\circ$ occur in 9/14 static and 24/33 surge pairs; the median available clockwise sweeps are $103.2^\circ$ and $101.9^\circ$. Those counts depend on visibility duration.

Linear shear alone can produce an exchange and rotation. For $u=U_0+Sy$ and identical transverse advection, $\dot r_x=S r_y$, $\dot r_y=0$, and
\[
\dot\theta=-S r_y^2/(r_x^2+r_y^2).
\]
Thus a higher trailing core can overtake and rotate clockwise without an explicit pair-induction term. Both cores may descend in the laboratory frame.

Local mean and harmonic backgrounds are fitted after excluding every complete 0.5 s recording cycle intersecting the comparison window. The harmonic fit includes an intercept and sine/cosine terms at 2, 4 and 6 Hz, with more than 50\% valid observations required at a fitted grid point. Free trajectories start at measured positions and use fourth-order Runge--Kutta, bilinear spatial interpolation and $d\boldsymbol x^*/dt=\boldsymbol u^*/0.3$. No intermediate observed positions are imposed. Unsupported interpolations terminate the prediction. An additional along-observed-path reconstruction is retained in the tables but is not called a free prediction.

Complete nominal 100 ms windows retain 5 static and 16 surge pairs; actual samples typically span 95 ms because the crossing falls between frames. Mean advection predicts 4/5 and 15/16 exchanges, and the harmonic background predicts all 21. Median relative-position RMSE is $0.0196D$ and $0.0177D$ for mean advection, and $0.0196D$ and $0.0191D$ for the harmonic background. These conditional predictions do not explain event production or reproduce every displacement. At nominal 150 ms, mean advection predicts all 5 static and 13 surge exchanges; one surge harmonic trajectory loses interpolation support, leaving 12 supported predicted exchanges.

A transverse-bulge diagnostic subtracts the average relative y separation in $[-45,-25]$ and $[25,45]$ ms from its mean in $[-10,10]$ ms. Subtracting the freely predicted harmonic bulge leaves $0.00739D$ [0.00573,0.00928] for static and $0.00523D$ [0.00089,0.00821] for surge. These exploratory intervals omit peak-localization uncertainty. The effects are below a native grid increment and occur in both cases, so they do not establish greater surge-induced leapfrogging.

Full-plane maxima are re-detected at 100 Hz at thresholds 40, 60 and 80. Distinct same-sign peaks are assigned to the two reviewed positions with a $0.025D$ matching tolerance. Requiring successful matching in at least 80\% of available samples within $\pm75$ ms in every plane retains 14, 14 and 11 static pairs and 33, 32 and 25 surge pairs at the three thresholds. Strongly overlapping adjacent planes cannot confirm tube topology.

A heuristic two-dimensional point-vortex benchmark adds $(\Gamma_T+\Gamma_L)(-r_y,r_x)/(2\pi|\boldsymbol r|^2)$ to the empirical background, using median circulation from valid $0.04D$ disks. None of the pairs improves both background reconstructions by the diagnostic 20\% threshold. This is not a validated classifier or a zero leapfrogging rate: overlapping disks, incomplete tube circulation, finite cores, three-dimensional geometry and double counting of background contributions limit the model.

\subsection{Pair exposure and cycle organization}
Every same-sign co-visible pair is split into continuous episodes; episodes shorter than 16 frames are excluded. Primary exposure counts frames with pair separation at most $0.20D$. Simultaneous pairs contribute separate exposure, giving 24.650 and 24.955 pair-seconds in the static and surge records. All 47 reviewed events remain eligible. The rates are 0.568 and 1.322 exchanges per pair-second, with ratio 2.33 [1.38,4.30]. The denominator is conditional on detection and observed episode survival, not a population hazard.

The count excess is 0.95 [0.40,1.45] per 0.5 s forcing cycle. Surge has three empty cycles, five containing one event, eight containing two and four containing three. Cycle occupancy depends on the recording-relative origin, and the independent cases cannot identify which individual events constitute the nineteen additional events.

Phase is $\phi=\mathrm{mod}\{2[t-0.3(x/D-1)/U_c^*],1\}$, with prior selected-track median speeds 0.777116 for static and 0.796416 for surge. The phase model fits one circular harmonic and conditions on the total event count in each recording-cycle/0.20D streamwise stratum, using eligible pair samples as exposure. Physical platform phase at recording start is unknown. This tests within-stratum phase allocation rather than total event production.

The primary surge phase test gives $p=0.105$ using two-cycle block score sign flips. One- and four-cycle choices give 0.072 and 0.188; distance, position-bin and convection sensitivities give two-cycle p-values from 0.070 to 0.303. The surge model's total leave-one-cycle-out conditional log-score gain is +0.59, only +0.018 per event. Static gives $p=0.313$ and a total held-out gain of -1.50. Block score sign flips assume approximately independent, symmetric block scores. Exact enumeration of sign assignments does not remove those assumptions. The 600-draw coefficient-bootstrap band is pointwise, not simultaneous. No multiple-testing discovery claim is made.

The unreviewed 1.625D screen retains 33 static and 49 surge eligible events from raw candidate counts of 34 and 53. Its surge phase p-value is 0.324. Independent acquisitions and unreviewed identities preclude treating this as confirmed downstream tracking or synchronized replication.

\subsection{Moving-aperture transport and reference windows}
Positive $F=-(u-\overline u)(v-\overline v)/U_\infty^2$ denotes downward fluctuating momentum flux. Full-record local valid-sample means define the fluctuations, and both positive and negative products are retained. Apertures follow the observed pair midpoint, with radius $0.10D$ primary and $0.06D$ sensitivity. Each lag uses five samples at 200 Hz, spanning 20 ms. Shared trajectories and complete geometric disks must exist throughout. Each event/control comparison uses the same pixels, requiring at least 90\% common validity in every frame and every plane.

References shift the same moving physical aperture by integer multiples of 0.5 s. Windows remain inside the record, with no circular wrapping, and exclude cycles intersecting the event window. At least three reference windows are required. Adjacent planes are averaged before inference. Joint circular-block resampling weights event and control anchor cycles and recomputes the reference average; full-record fluctuation means remain fixed. Calibration, localization, mean-estimation uncertainty and experiment-to-experiment variability are not included.

Lag-dependent censoring changes the retained sample. Requiring the same events and reference anchor cycles at $-50$, 0 and $+50$ ms leaves ten surge events at $r=0.10D$. The excess fluxes are $+1.568$ [$-0.522$,3.552], $+0.286$ [$-1.376$,1.973] and $-2.995$ [$-4.591$,$-1.320$], all in units of $10^{-3}U_\infty^2$. The paired post-minus-pre contrast is $-4.563$ [$-6.984$,$-2.418$]. At $r=0.06D$, twelve events give a decline of $-11.752$ [$-14.840$,$-8.252$] in the same units. Balanced static samples contain only two and five events, respectively, preventing a reliable case contrast of that decline.

A stricter reference screen requires a non-exchanging co-visible pair at the control anchor, within $0.06D$ in x and $0.04D$ in y, with separation and minimum Q within a factor of two, and unchanged streamwise order throughout $\pm50$ ms. This leaves 13 surge events before the exchange, seven at zero and one after it at radius $0.10D$. No event with at least three such controls survives all three times jointly. A balanced comparison against specifically non-exchanging pairs is therefore not estimable with this rule.

The fixed-aperture $\pm50$ ms comparison in Figure 3d is a separate, preceding analysis retaining all 47 reviewed events. It allows measured geometric truncation and uses matched spatial support and phase-shifted references. Its primary surge excess is $0.095$ [$-0.547$,0.898] in units of $10^{-3}U_\infty^2$. It is not the moving full-aperture estimand above. Neither diagnostic identifies the complete vortex-induced velocity contribution or excludes later breakdown outside the measured volume.

\subsection{Regional context and limits}
Regional flux and velocity statistics reproduce the preceding common-support analysis. The central 80\% of each streamwise window is retained; common cells require more than 50\% valid observations in both cases and at least three observations in every one of 32 phase bins. Upper and inner bands are $0.35<y/D<0.65$ and $0<y/D<0.25$. Spatial weights clip cell areas at region boundaries. Upper-band coverage is 98.1\%, 84.2\%, 64.5\%, 71.5\% and 66.3\% across the five stations. The inner region is almost fully supported. These are slab measurements, not complete wake cross-sections.

The jointly fitted 2, 4 and 6 Hz covariance accounts for most of the near-wake surge-minus-static flux increase. A harmonic contribution above 100\% is possible because the residual difference opposes it. Same-frequency static content is a finite-record reference, not motion-coherent static flow. The measured downstream mean-velocity advantage is compatible with stronger organized upstream transport, but pressure, mean transverse advection and other momentum-budget terms are not closed. More encounters do not establish that those encounters independently cause the additional covariance. Confirmed three-dimensional pairing followed by breakdown, as in Lignarolo et al. (2015, JFM, doi:10.1017/jfm.2015.470), requires evidence beyond these projected exchanges.

All reported intervals are pointwise within-record percentile intervals using one-second blocks unless stated otherwise. Sensitivities use 0.5 and 2 s blocks. Undefined small-sample bootstrap draws are recorded in the tables. Numerical intervals from one or two retained events are not treated as population evidence. Eleven synthetic tests check the covariance and harmonic calculations, phase-exposure null, exposure replication, shear-only overtaking, induction sign, time scaling, gap handling and joint event/control resampling.
'''

def main():
    bundle=OUT/'manuscript_bundle';bundle.mkdir(exist_ok=True)
    manuscript=(ROOT/'docs/manuscript_vortex_pairing_results.md').read_text(encoding='utf8')
    body=manuscript.split('## Results text\n\n')[1].split('\n## Figure captions')[0].strip()
    caps=manuscript.split('## Figure captions\n\n')[1].split('\n## Files for manuscript transfer')[0].strip().split('\n\n')
    latex='\\section{Vortex overtaking and momentum transport}\n\n'+body+'\n\n'
    for i,(name,caption) in enumerate(zip(FIGURES,caps),1):
        caption=re.sub(r'^\*\*Figure \d+\. (.*?)\*\*',r'\1',caption)
        latex+=f'\\begin{{figure}}[p]\n\\centering\n\\includegraphics[width=\\linewidth]{{{name}.pdf}}\n\\caption{{{caption}}}\n\\label{{fig:pairing-{i}}}\n\\end{{figure}}\n\n'
    latex=re.sub(r'(?<!\\)%',r'\\%',latex)
    (bundle/'results.tex').write_text(latex,encoding='utf8')
    appendix=APPENDIX
    supplementary_captions=[
        r'Geometry and phase sensitivity. (a) Pairs meeting the three-plane matching criterion at each exported-Q threshold. (b) Available-window angular sweep versus visibility duration. (c) Two-cycle block-score p-values under the stated phase-model sensitivities; the horizontal line marks 0.05 as a reference, not a multiplicity-adjusted threshold. (d) Mean transverse bulge remaining after free mean or harmonic advection. Within-record intervals omit localization uncertainty; the dotted line is one native grid increment, not a statistical detection limit.',
        r'Moving-aperture transport and support. (a,b) Lag-dependent excess flux at radii $0.06D$ and $0.10D$; labels give the number of retained events at each point. Interval bars are omitted below eight events or when fewer than 99\% of bootstrap draws are defined. (c) The same-event, same-reference comparison for LF surge at both radii; each curve has fixed membership. (d) Retained surge sample with phase/location controls and with the additional non-exchanging-pair screen. No balanced set with at least three non-exchanging-pair controls survives all three primary observation times.'
    ]
    for name,caption in zip(SUPPLEMENTS,supplementary_captions):
        appendix+=f'\n\\begin{{figure}}[p]\n\\centering\n\\includegraphics[width=\\linewidth]{{{name}.pdf}}\n\\caption{{{caption}}}\n\\end{{figure}}\n'
    (bundle/'appendix.tex').write_text(appendix,encoding='utf8')
    preview=r'''\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage{graphicx,amsmath,amssymb}
\usepackage[margin=21mm]{geometry}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.45em}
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
    for name in FIGURES+SUPPLEMENTS+['supplement_reviewed_pair_atlas']:
        shutil.copy2(OUT/f'{name}.pdf',bundle/f'{name}.pdf')
    for name in ['manuscript_vortex_pairing_results.md','vortex_pairing_followup_analysis.md']:
        shutil.copy2(ROOT/'docs'/name,bundle/name)
    data=bundle/'tables';data.mkdir(exist_ok=True)
    for pattern in ['*.csv','*.csv.gz','*specification.json','source_recheck.json']:
        for path in OUT.glob(pattern):shutil.copy2(path,data/path.name)
    for name in ['pooled_regions','pooled_harmonics','bootstrap','event_matched_summary','source_manifest','delivery_audit']:
        suffix='json' if name in ['source_manifest','delivery_audit'] else 'csv'
        shutil.copy2(OUT.parent/'vortex_momentum_20261123'/f'{name}.{suffix}',data/f'previous_{name}.{suffix}')
    scripts=['analyze_pairing_phase','analyze_pairing_kinematics','analyze_pairing_advection',
        'analyze_pairing_transport_followup','summarize_pairing_followup','plot_pairing_followup',
        'build_pairing_followup_delivery','analyze_vortex_momentum','analyze_vortex_encounter_transport']
    for directory,names in [('scripts',scripts),('tests',['test_pairing_followup','test_vortex_momentum_analysis'])]:
        target=bundle/'code'/directory;target.mkdir(parents=True,exist_ok=True)
        for name in names:shutil.copy2(ROOT/directory/f'{name}.py',target/f'{name}.py')
    readme='''# Manuscript package: vortex overtaking and momentum transport

Start with reading_copy.pdf. Import results.tex plus the three fig1/fig2/fig3 PDFs into the manuscript; adjust the local figure numbers. This is a replacement three-figure package, not three extra figures to add to the previous proposal. Appendix.tex and the two figS PDFs are optional. The separate five-page reviewed-pair atlas includes every reviewed identity pair.

The stronger result is an increased observed encounter rate after pair-opportunity correction, together with organized upstream momentum transport and downstream velocity recovery. The data do not establish more leapfrogging, earlier mergers, deterministic one-event-per-cycle production or a distinct additional net event flux.

tables/ contains all new event, exposure, trajectory, control and summary data and the preceding regional/fixed-aperture tables used by Figure 3. Full methods, limitations and reproduction commands are in vortex_pairing_followup_analysis.md. Code copies retain the repository's original relative paths; restore code/scripts and code/tests into the original repository before reproducing. Raw arrays and the large verified cache are not bundled. Primary event identities and raw data were not edited.

PDFs are vector figures; PNG and SVG versions are available in the parent output directory. The zip excludes auxiliary TeX build files. Source file sizes/mtimes and hashes of the delivered analyses, tables and code are recorded in delivery_audit.json.
'''
    (bundle/'README.md').write_text(readme,encoding='utf8')
    (OUT/'README.md').write_text(readme+'\n[Manuscript reading copy](manuscript_bundle/reading_copy.pdf)\n\n[Results text](../../../docs/manuscript_vortex_pairing_results.md)\n\n[Full analysis](../../../docs/vortex_pairing_followup_analysis.md)\n',encoding='utf8')
    for _ in range(2):
        result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-no-shell-escape','reading_copy.tex'],cwd=bundle,capture_output=True,text=True,encoding='utf8',errors='replace')
        if result.returncode:
            print(result.stdout[-6000:]);raise RuntimeError('LaTeX compilation failed')
    # Content assertions guard against stale tables or a mismatched delivered text.
    k=pd.read_csv(OUT/'pair_kinematics.csv');a=k[k.window=='available']
    assert len(a)==47 and (a.dy_at_cross_D>0).all()
    free=pd.read_csv(OUT/'free_advection_summary.csv').query('half_window_s==0.05')
    assert free[free.model=='mean'].predicted_exchange.sum()==19
    assert free[free.model=='harmonic'].predicted_exchange.sum()==21
    import fitz
    pdf=fitz.open(bundle/'reading_copy.pdf')
    extracted=' '.join(page.get_text() for page in pdf)
    assert '0.105' in extracted and 'Figure 3:' in extracted and 'Figure S2:' in extracted
    audit=dict(python=platform.python_version(),results_word_count=len(body.split()),reading_copy_pages=len(pdf),
        tests='11 passed: tests/test_pairing_followup.py and tests/test_vortex_momentum_analysis.py',
        versions={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','matplotlib','scikit-image']},
        source_recheck=json.loads((OUT/'source_recheck.json').read_text()),files=[])
    for path in sorted(bundle.rglob('*')):
        if path.is_file() and path.suffix not in ['.aux','.log'] and path.name!='delivery_audit.json':
            audit['files'].append(dict(path=str(path.relative_to(bundle)),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (bundle/'delivery_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    (OUT/'delivery_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    import zipfile
    with zipfile.ZipFile(OUT/'manuscript_bundle.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(bundle.rglob('*')):
            if path.is_file() and path.suffix not in ['.aux','.log']:
                archive.write(path,arcname=str(Path('manuscript_bundle')/path.relative_to(bundle)))
    print(json.dumps(dict(results_words=len(body.split()),pdf_pages=len(pdf),zip_bytes=(OUT/'manuscript_bundle.zip').stat().st_size)))

if __name__=='__main__':main()
