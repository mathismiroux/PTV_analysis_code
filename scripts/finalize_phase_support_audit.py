"""Package the completed spatial-support audit as tables, PNGs, report and PPTX."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_phase_spatial_support import CASES,STATIONS,COLORS,LABELS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit",type=Path)
    args=parser.parse_args()
    out=args.audit.resolve()
    if (out/"AUDIT_REPORT.txt").exists():raise FileExistsError("Audit package already exists.")
    s=pd.read_csv(out/"support_summary.csv")
    p=pd.read_csv(out/"phase_waveforms.csv")
    common=pd.read_csv(out/"common_case_support.csv")
    key=pd.read_csv(out/"key_locations.csv")
    key=key.merge(common[common.group=="LF_pair"][["case","volume","x_over_D","common_pp"]],
                  on=["case","volume","x_over_D"],how="left")
    comparison=key[["case","volume","requested_x_over_D","x_over_D","original_pp","fixed_pp",
                    "fixed_minus_original","absolute_change","support_only_pp","common_pp",
                    "original_cells_min","original_cells_max","fixed_cells","fixed_complete_bins"]]
    comparison.to_csv(out/"comparison_table.csv",index=False)

    # Export a usable Figure 9 replacement. NaNs stay NaN; volumes stay separate.
    fig=plt.figure(figsize=(13,8),layout="constrained")
    grid=fig.add_gridspec(3,2,width_ratios=[1.25,1])
    right=fig.add_subplot(grid[:,1])
    for ri,(station,target) in enumerate([("1D",1),("2.25D",2.5),("3.5D",3.75)]):
        ax=fig.add_subplot(grid[ri,0])
        for case in CASES:
            a=p[(p.case==case)&(p.volume==station)]
            x=a.loc[(a.x_over_D-target).abs().idxmin(),"x_over_D"]
            a=a[a.x_over_D==x].sort_values("phase_degrees")
            phi,values=a.phase_degrees.to_numpy(),a.fixed.to_numpy()
            ax.plot(np.r_[phi[-1]-360,phi,phi[0]+360],np.r_[values[-1],values,values[0]],color=COLORS[case])
        ax.set(xlim=(0,360),xticks=[0,90,180,270,360],ylabel=r"$\delta_m(x,\phi)$",title=rf"$x/D\simeq{target:g}$")
        ax.grid(alpha=.2)
        if ri==2:ax.set_xlabel("Imposed-motion phase [degrees]")
    for case in CASES:
        for vi,station in enumerate(STATIONS):
            a=s[(s.case==case)&(s.volume==station)].sort_values("x_over_D")
            right.plot(a.x_over_D,a.fixed_pp,color=COLORS[case],label=LABELS[case] if vi==0 else None)
    right.set(xlabel="$x/D$",ylabel=r"$A_{\mathrm{pp}}=\max_\phi\delta_m-\min_\phi\delta_m$",ylim=(0,None))
    right.grid(alpha=.2);right.legend()
    fig.suptitle("Phase-invariant support; complete radial interval required")
    fig.savefig(out/"07_figure9_fixed_support.png",dpi=220);plt.close(fig)
    manifest=json.loads((out/"audit_manifest.json").read_text())
    previous=Path(manifest["arguments"]["figure8_folder"])
    shutil.copy2(previous/"figure8.png",out/"08_figure8_verified.png")
    export_check={"figure8_png_exists":(previous/"figure8.png").exists(),
                  "figure9_png_exists":(previous/"figure9/wake_deficit_peak_to_peak.png").exists(),
                  "latex_search":"No Figure 8/9 include paths found in workspace .tex files or the PTV_wake publication directory."}
    try:
        with zipfile.ZipFile(previous/"Phase_average_results_Figures_7-9_revised.pptx") as z:
            hashes={hashlib.sha256(z.read(n)).hexdigest():n for n in z.namelist() if n.startswith("ppt/media/")}
            export_check["embedded_image_matches"]={str(f):hashes.get(hashlib.sha256(f.read_bytes()).hexdigest())
                for f in [previous/"figure8.png",previous/"figure9/wake_deficit_peak_to_peak.png"]}
    except PermissionError:
        export_check["pptx_check"]="Existing deck could not be read: PermissionError (possibly open/locked). No unlock or modification attempted."
    (out/"export_verification.json").write_text(json.dumps(export_check,indent=2),encoding="utf-8")

    report = """AUDIT OF PTV FIGURES 8 AND 9

VERDICT
The existing Figure 9 estimates are reproducible, but they use the same selection
criteria rather than the same retained cells across phases or cases. Fixing phase
support preserves the principal low-frequency contrast and stronger low-frequency
pitch in the intermediate volumes. The final-volume surge increase persists under
both phase-fixed and downstream-fixed support; it cannot be dismissed as solely
a phase-dependent-mask artefact. Its quantitative reliability remains constrained
by missing outer-annulus coverage at a stricter temporal-validity threshold.
No arithmetic bug in the reproduced full-radius integration was found.

CONFIRMED MISMATCHES, CHOICES AND OPEN QUESTIONS
1. Same masking criteria is true; shared final cells across cases is false.
   Figure 9's original final cells and weights also vary across phase.
2. The top-level plot_wake_pulsing.py docstring describes fixed support, but its
   --ignore-phase-validity branch explicitly performs independent phase reductions.
   The saved settings accurately record the latter. This is a documentation
   mismatch, not evidence that the calculation ran a different branch.
3. Saved min_valid_fraction=0.5 is bypassed at the Figure 9 reduction stage.
   However, the input means already require >=ceil(0.30*N_phase) valid samples.
   Therefore 'no validity threshold' is incomplete as a description of the pipeline.
4. 'coverage' in this run means represented annular weight. A value of one means
   every annulus has at least one contributing cell, NOT full physical disk coverage.
   A bin-complete phase uses annular weights summing to one even with small angular
   coverage. Treating this field as area coverage would be an interpretation error.
5. Independent R2 masks in Figure 8 are deliberate implementation choices.
   There is no R2 threshold in Figure 9 peak-to-peak calculation.
6. The intended interval 0 <= r/D < 0.5 is correctly implemented for the actual
   D=1200 mm, dr=25 mm: exactly 24 bins. No radial truncation or missing-bin
   renormalisation occurs in a reported complete estimate.
7. No data-driven statistical adequacy threshold for cell count, amplitude
   resolution or A_pp uncertainty was supplied. One cell/bin reproduces the current
   definition; it establishes mathematical availability, not statistical convergence.

SOURCE / FUNCTION TRACE (line numbers refer to unchanged snapshots)
ptv_flow/postprocess.py:86 _phase_from_frequency:
    phi=(2*pi*f*t+phase_offset) mod 2*pi.
ptv_flow/postprocess.py:96 _phase_bin_indices:
    floor(phi/(2*pi/32)); bin centres run from 5.625 to 354.375 degrees.
ptv_flow/postprocess.py:1061 phase_average_volume:
    Source interpolated_velocity.nc, vector validity (all u,v,w finite).
    Valid observations pooled within each phase bin; divisor is valid sample count.
    At least one observation and >=ceil(0.3*scheduled_bin_count) are required.
    Rejected phase means are NaN; temporal u_mean pools all valid observations,
    including observations in bins later rejected for insufficient coverage.
ptv_flow/postprocess.py:103 _first_harmonic_from_phase_means:
    Unweighted least-squares offset + a*cos(phi)+b*sin(phi) on finite phase means.
    Amplitude sqrt(a*a+b*b), in source velocity units; not an instantaneous fit.
scripts/add_harmonic_r2_to_phase_average_files.py:34 harmonic_r2_chunk:
    1-SSE/SST of finite phase-bin means about their unweighted mean.
scripts/plot_wake_pulsing.py:181 calculate:
    Read u_phase_mean, u_phase_count, phase_sample_count, x,y,z and U_inf=4.
    Local deficit=1-u_phase_mean/U_inf. Remove 10% of EACH coordinate span at both
    ends (inclusive retained bounds), separately in every volume. Exclude 1.625D.
    The annular route does NOT use the saved rectangle/sector bounds.
scripts/plot_wake_pulsing.py:138 reduce_annular:
    Original ignore_phase_validity=True calls the reducer separately at each phase
    with minimum fraction zero. Geometry is y>=0, radial membership
    25*j <= sqrt(y*y+z*z) < 25*(j+1), j=0,...,23.
    Finite deficit + positive counts + positive scheduled samples define availability.
    Within each bin: equal weight per retained spatial cell, NOT sample-count weight.
    Each cell gets w_j/n_j(phi), w_j=((j+1)^2-j^2)/24^2.
    Empty radial bin -> that phase estimate is NaN. Missing bins are not filled.
scripts/plot_wake_pulsing.py:107 reduce_plane:
    np.where excludes unsupported terms from sums, then divides by total retained
    weights. For complete annuli these sum to one; there is no missing-annulus
    compensation. The implicit within-bin normalisation changes when n_j changes.
    Membership can also change without n_j changing, altering which values receive
    those weights. There is no silent nanmean: selection and normalisation are
    explicit, but phase varying in this branch.
scripts/plot_wake_pulsing_peak_to_peak.py:18 main:
    Read wake_pulsing_phase.csv and wake_pulsing_summary.csv. Group by case, source
    volume and x. Pandas min/max are guarded by count==size and count>1, so ANY
    missing phase invalidates A_pp. Extrema are over the 32 saved bin-centre values.
    No sinusoidal fit, R2 filtering, smoothing or interpolation enters A_pp.
    Curves repeat end bins to draw a periodic boundary; this changes display only.
    The profiles use nearest x separately within the containing volume.
    Separate source-volume groups are plotted separately; gaps are not bridged.

PREPROCESSING THAT MUST NOT BE CONFUSED WITH THE AUDIT REDUCTION
The source input is already interpolated_velocity.nc, not untouched particle data.
Its metadata records sequential linear gap interpolation in t,z,y,x with maximum
temporal gap 2, spatial gap 5, and 10 passes. Filled finite samples contribute to
phase means. Neither the original Figure 9 reduction nor this audit adds missing
measurements as zero or interpolates unsupported spatial regions. Masked zeros in
the sums are neutral arithmetic elements, and unsupported results remain NaN.
The audit is conditional on this existing velocity reconstruction/interpolation.
It does not independently validate those upstream choices or phase synchronisation.

SUPPORT DIAGNOSTICS AND CONTROL
radial_phase_counts.csv.gz contains EVERY case/x/bin/phase count, fixed intersection
counts, union counts, cells with varying membership and occupied 15-degree sectors.
membership_*.npz stores the actual Boolean memberships with physical coordinates.
support_summary.csv additionally gives pairwise Jaccard similarity, maximum
effective-weight total variation, fixed-support loss, bin completeness and area.
The area diagnostic integrates cropped-grid cell footprints over the upper
semicircle by 16x16 quadrature. It is an approximate footprint fraction, not
evidence of angular representativeness. Sector occupancy counts are not measured
arc fractions; isolated cell centres, particularly near the axis, limit that metric.

Support-only diagnostic: hold the SAME file's local temporal-mean deficit fixed
at every phase, then apply the ORIGINAL phase-dependent masks and annular weights.
Mean data were available at all selected cells; no substitution was required.
Any resulting waveform modulation comes from spatial support in this control.
This is an illustrative isolation of support effects for this spatial field,
not an upper bound on errors in the actual phase-dependent field. Its amplitude
is NOT subtracted from measured A_pp. The fixed-mask mean control is constant
to floating-point precision wherever its full-radius estimate is available.

PRIMARY FIXED-SUPPORT ESTIMATOR
For each case and x separately, intersect the existing finite/positive-count
selection over all 32 phases, keeping the SAME radial bins and weights.
Every radial bin must contain >=1 of these fixed cells. Missing bins yield NaN;
no reduced-radius replacement is used. A second diagnostic requires >=3 cells/bin,
and another requires >=50% of scheduled samples at EVERY phase.
These are explicitly different sensitivity checks, not tuned acceptance rules.
The innermost bin contains only 1--2 grid cells in these data. Thus the three-cell
rule makes ALL complete-radius estimates unavailable, largely for grid-resolution
reasons; it cannot establish that the large-radius signal itself is absent.

CROSS-CASE AND DOWNSTREAM SUPPORT
Within volumes 2.25D, 3.5D and 4.75D all four grids coincide in physical coordinates.
Pairwise and four-case intersections therefore require no interpolation.
The 1D surge and pitch lateral grids have NO exact common z nodes. Their indices
were NOT intersected. Surge LF/HF and pitch LF/HF comparisons at 1D are possible
on their respective grids. No cross-grid interpolation or extrapolation is used.
All Figure 8 u/v mask pairs differ, and no evaluated cross-case mask comparison
has identical final support; see the exported overlap tables.
Within-volume downstream checks intersect transverse cells across x, independently
for each acquisition. Full-x intersection is unavailable for PitchLF 3.5D and
SurgeLF 4.75D because some x locations lack a complete fixed radial interval.
An explicitly separate check uses ALL positions already supported by the primary
full-radius estimator, with no amplitude-based selection. It excludes three
positions for PitchLF 3.5D and one for SurgeLF 4.75D.
No intersection is imposed across separate volumes.

NUMERICAL FINDINGS
All 16 original Figure 9 volumes and all 32 Figure 8 case/component/volume arrays
reproduce to the tolerances recorded in reproduction.csv and figure8_reproduction.csv.
Original Figure 9 has 509/512 fully phase-complete x estimates; fixed support has
508/512. The newly unavailable point is SurgeLF x/D=4.410825 (one empty bin).
PitchLF x/D=3.160825,3.183758,3.206700 were already unavailable for full-cycle A_pp.

Near x/D=2.500742:
    PitchLF: original 0.158459 -> fixed 0.159160; support-only 0.004404.
    SurgeLF: original 0.082800 -> fixed 0.087127; support-only 0.003960.
Near x/D=3.229633:
    PitchLF: original 0.179055 -> fixed 0.183333; support-only 0.003135.
    SurgeLF: original 0.132666 -> fixed 0.133163; support-only 0.000284.
    On common LF-pair cells: pitch 0.183333, surge 0.130835 (408 cells each).
    On all-four-case common cells: PitchLF 0.184370, SurgeLF 0.131304,
    PitchHF 0.014974, SurgeHF 0.015350 (366 cells each).
The LF>HF ordering holds at every evaluable all-four-case-common position (92/92
for each motion), and at every same-motion LF/HF common-support position (127 for
surge, 125 for pitch). Stronger pitch holds throughout the supported intermediate
volumes. These are estimator comparisons, not calibrated significance tests.

The primary fixed global peak remains at x/D=3.229633 for pitch (0.183333).
The surge peak moves by one grid interval to x/D=3.206700 (0.133172); at 3.229633
it is 0.133163. Do not overinterpret this almost flat sampled maximum.
Peak locations for the HF curves also shift slightly; peak_comparison.csv records
all values. The pitch maximum is not established as a continuous peak across gaps.

FINAL-VOLUME SURGE
At x/D=5.121825: original 0.073259 -> fixed 0.083142; mean-field control 0.004150.
The largest absolute original-to-fixed A_pp change anywhere is 0.010346, for
SurgeLF at x/D=5.075958. This exceeds the corresponding support-only control;
the control is not a correction term or error bound.
Fixing the SAME 309 transverse cells across phase AND all 31 supported final-volume
x positions gives A_pp=0.061427 at x/D=4.594308 and 0.087154 at x/D=5.121825.
The downstream increase therefore survives the measured-support tests performed.
It is inappropriate to attribute it solely to changing masks.
However the >=50%-per-phase-sample rule leaves NO full-radius final-volume surge
estimate. At the last position the unsupported bins span r/D=0.3958--0.5;
at x/D=4.754858 they span r/D=0.4375--0.5. Outer-wake temporal coverage, rather
than just the total spatial-cell count, remains the important limitation.
The baseline fixed-cell footprint at the last point represents about 46.6% of
the upper semicircle (23.3% of the full disk), despite nominal annular completeness.

FIGURE 8
Units are dimensional m/s: amplitude is never divided by U_inf in the radial
plotter. U_inf=4 m/s gives the normalised values quoted in the manuscript.
scripts/harmonic_radial_average.py:67 load_radial_harmonic selects local amplitudes
with R2>0.9 and strictly MORE THAN 50% valid samples in EVERY phase bin, keeps y>=0
and crops only x by 10% at either end. It does not use Figure 9's transverse crop.
scripts/harmonic_radial_average.py:15 average_annuli averages the local positive
amplitudes with equal spatial-cell weights (minimum 1 cell), before any net-waveform
interpretation. It does not average complex coefficients in this selected mode.
The display extends to r/D=0.6; the quoted maxima restrict r/D<0.5 and 2<=x/D<=2.5.
The verified vertical maxima are:
    SurgeLF 0.724686 m/s at x/D=2.355908, r/D=0.322917 (27 cells);
    PitchLF 0.840565 m/s at x/D=2.355908, r/D=0.489583 (10 cells);
    SurgeHF 0.214880 m/s; PitchHF 0.162842 m/s in the same stated window.
The prior rounded quotations match. They are maxima over DIFFERENT retained
regions, not common-cell component or case comparisons.
An additional minor display issue is that plot_harmonic_composite uses first/last
x centres as imshow extent edges. The data arrays are correct but the displayed
pixel centres are slightly compressed in x (about half a cell at the endpoints).
Reported quantitative x locations should come from the saved arrays, as here.
No production plotting code was changed by this audit.

EXPORT AND MISSING INPUTS
The revised PNGs exist with dimensional Figure 8 colour-bar units and Figure 9
delta_m/A_pp notation, motion/St legends, Imposed-motion phase axis, and disconnected
volumes. This audit also exports 07_figure9_fixed_support.png with the fixed-support
calculation, distinct from the still-preserved original Figure 9.
See export_verification.json for the attempted existing-PPTX media check.
No Figure 8/9 LaTeX include paths were found in the workspace or searched
PTV_wake publication directory. The actual manuscript .tex/project is needed
to verify which images a paper compilation includes.
Acquisition synchronisation metadata is insufficient to independently verify the
physical phase-zero definition; amplitude and A_pp do not depend on a uniform
phase-origin shift. No independent repeats or field-wide A_pp confidence intervals
are supplied. Therefore absolute changes are reported without relative percentage
changes gated by an invented amplitude-resolution threshold.

PRESERVATION / REPRODUCTION
Original plotting scripts and results are untouched. Source snapshots and SHA256
digests are included. The main audit script refuses an existing output directory.
The supplementary scripts refuse to overwrite their completed output products.
No PDFs are generated. Run the commands in REPRODUCE.txt from the repository.
"""
    (out/"AUDIT_REPORT.txt").write_text(report,encoding="utf-8")
    wording=r"""% For use WITH the separately exported fixed-support Figure 9.
% These are descriptive estimator comparisons, not significance claims.
The low-frequency cases retain greater deficit modulation after restricting
each streamwise location to cells available throughout the motion cycle.
Near $x/D=2.50$, the peak-to-peak variations are approximately $0.159$ for
pitch and $0.087$ for surge. Near $x/D=3.23$, they are approximately $0.183$
and $0.133$, respectively. The larger pitch response in these intermediate
volumes also persists when both cases use common spatial support.

In the final surge volume, the apparent downstream increase persists when
the contributing cells are held fixed across phase and, separately, across
the supported streamwise positions. It therefore cannot be attributed solely
to changes in the averaging support. Its magnitude nevertheless warrants
caution: requiring at least 50\% valid samples in every phase bin leaves
insufficient outer-annulus support for a full-radius estimate in this volume.

\caption{Phase-resolved wake-deficit modulation for surge and pitch at
$St=0.6$ and $1.5$. Left: annular-area-weighted deficit $\delta_m(x,\phi)$
at the retained planes nearest the indicated downstream positions.
Right: $A_{\mathrm{pp}}=\max_\phi\delta_m-\min_\phi\delta_m$, evaluated
after spatial averaging. At each position and for each case, the same
cells and weights are used at every phase, with at least one retained
cell in each 25\,mm annulus over $0\leq r/D<0.5$. No harmonic-fit
criterion is applied. The estimates describe incomplete angular coverage
in the upper wake; support can differ between cases and downstream
positions. Independently acquired volumes remain disconnected.}
\label{fig:deficit_pulsing}

% If retaining the ORIGINAL figure instead, use this support statement:
% The same selection criteria are used for all cases, but the retained cells
% and within-annulus weights can vary with phase. Separate fixed-support
% diagnostics preserve the principal low-frequency contrast and the stronger
% pitch modulation in the intermediate volumes.
"""
    (out/"suggested_results_and_caption.tex").write_text(wording,encoding="utf-8")
    (out/"REPRODUCE.txt").write_text(
        "Run from "+str(ROOT)+"\n\n"
        "python scripts/audit_phase_spatial_support.py --output outputs/phase_support_audit_NEW\n"
        "python scripts/audit_phase_downstream_support.py outputs/phase_support_audit_NEW\n"
        "python scripts/finalize_phase_support_audit.py outputs/phase_support_audit_NEW\n\n"
        "Use a new output name each time. Defaults read E: data and the preserved Figure 8/9 exports.\n",
        encoding="utf-8")
    for name in ["audit_phase_downstream_support.py","finalize_phase_support_audit.py"]:
        shutil.copy2(ROOT/"scripts"/name,out/"source_snapshots"/name)
    # A compact review deck embeds the actual exported figures and commands.
    deck=Presentation();deck.slide_width=Inches(16);deck.slide_height=Inches(10)
    images=[
        ("01_original_fixed_support_only.png","Original, phase-fixed and support-only estimates"),
        ("02_phase_waveforms.png","Waveforms at the main comparison locations"),
        ("03_support_coverage.png","Spatial support and annular completeness"),
        ("04_common_case_support.png","Common physical support across cases"),
        ("05_support_sensitivities.png","Coverage and cell-count sensitivity checks"),
        ("06_downstream_fixed_available_x.png","Fixed transverse cells across supported x positions"),
        ("07_figure9_fixed_support.png","Figure 9: phase-invariant support replacement"),
        ("08_figure8_verified.png","Figure 8: verified original R² > 0.9 export")]
    for filename,title in images:
        sl=deck.slides.add_slide(deck.slide_layouts[6])
        tf=sl.shapes.add_textbox(Inches(.4),Inches(.1),Inches(15.2),Inches(.6)).text_frame
        tf.text=title;tf.paragraphs[0].font.size=Pt(25)
        with Image.open(out/filename) as im:iw,ih=im.size
        scale=min(15.2/iw,8.7/ih);w,h=iw*scale,ih*scale
        sl.shapes.add_picture(str(out/filename),Inches(.4+(15.2-w)/2),Inches(.9+(8.7-h)/2),
                             width=Inches(w),height=Inches(h))
        sl.notes_slide.notes_text_frame.text=(out/"REPRODUCE.txt").read_text()+"\n\n"+title+"\n"+str(out/filename)
    deck.save(out/"Phase_support_audit_figures.pptx")
    print("Packaged audit:",out)


if __name__=="__main__":main()
