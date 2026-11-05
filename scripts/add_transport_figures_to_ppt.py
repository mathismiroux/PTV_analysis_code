"""Insert annotated coherent momentum transport results into the paper deck.

Existing slides and notes are retained. Saves a timestamped backup and validates
all original media and slide IDs before replacing the target presentation.
"""
from pathlib import Path
from datetime import datetime
import argparse,json,shutil,zipfile
from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor

REPO=Path(__file__).resolve().parents[1]
ROOT=REPO/'outputs/figures/transport_valid_gt50'
MARKER='COHERENT_MOMENTUM_TRANSPORT_ADDITION_2026_10_09'
NAVY='18364B'; TEAL='007F89'; GRAY='536572'


def text(slide,value,x,y,w,h,size=18,color=NAVY,bold=False):
 shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
 tf=shape.text_frame;tf.word_wrap=True
 tf.margin_left=tf.margin_right=Inches(.02)
 tf.margin_top=tf.margin_bottom=Inches(.02)
 for i,line in enumerate(value.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line
  p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color)
  p.space_after=Pt(10)
 return shape


def picture(slide,path,x,y,w,h):
 with Image.open(path) as im: iw,ih=im.size
 scale=min(w/iw,h/ih);pw,ph=iw*scale,ih*scale
 sh=slide.shapes.add_picture(str(path),Inches(x+(w-pw)/2),Inches(y+(h-ph)/2),width=Inches(pw),height=Inches(ph))
 sh.name='Transport figure: '+str(path.relative_to(ROOT))


def notes(slide,findings,transition,limits,sources,method='',command=''):
 blocks=[MARKER,'MAIN FINDINGS',findings,'FIGURE CONNECTIONS / SPEAKING TRANSITION',transition,'INTERPRETATION / CHECK BEFORE PUBLICATION',limits,'NOTATION / SUPPORT',method or 'x/u streamwise; y/v vertical; z/w lateral. Covariances normalized by Uinf². See preceding methodology slide.','SOURCE',sources]
 if command:blocks+=['PLOTTING PROVENANCE / CLI',command]
 slide.notes_slide.notes_text_frame.text='\n'.join(blocks)


def add_slide(deck,title,subtitle,figure=None,callout='',wide=False,footer=''):
 slide=deck.slides.add_slide(deck.slide_layouts[6])
 slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor(255,255,255)
 text(slide,title,.55,.25,12.2,.56,26,bold=True)
 text(slide,subtitle,.57,.87,12.15,.52,15,GRAY)
 if figure:
  if wide:
   picture(slide,ROOT/figure,.48,1.43,12.34,4.77)
   text(slide,callout,.65,6.32,12.0,.67,17,TEAL,bold=True)
  else:
   picture(slide,ROOT/figure,.45,1.45,7.75,5.32)
   text(slide,callout,8.45,1.75,4.25,4.96,19)
 text(slide,footer or 'Measured support only | Independent volumes | No closed recovery budget',.6,7.13,12.0,.23,10,GRAY)
 return slide


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--deck',type=Path,required=True)
 args=p.parse_args();path=args.deck.resolve();before_stat=path.stat();deck=Presentation(path)
 for slide in deck.slides:
  if slide.has_notes_slide and MARKER in slide.notes_slide.notes_text_frame.text: raise ValueError('Transport slides already exist; refusing duplicate insertion')
 original_ids=[s.slide_id for s in deck.slides]
 anchor=next(i for i,s in enumerate(deck.slides) if any(sh.has_text_frame and 'Vortical wake transition' in sh.text for sh in s.shapes))
 created=[]
 s=add_slide(deck,'Coherent momentum transport','Does the organized velocity response produce a net momentum flux?')
 text(s,'u = U + ũ(φ) + u″\nRuv = ⟨u′v′⟩ = ⟨ũṽ⟩ + ⟨u″v″⟩\nGy = −[D / (U∞ U)] ∂Ruv/∂y\nGz = −[D / (U∞ U)] ∂Ruw/∂z',.75,1.65,7.0,2.65,24)
 text(s,'Flux: signed covariance.\nContribution: its spatial gradient.\nEnergy: component amplitudes alone.\nThese answer different questions.',8.2,1.7,4.4,2.75,20,TEAL)
 text(s,'Support and averaging',.75,4.65,11.5,.4,21,bold=True)
 text(s,'More than 50% simultaneous valid velocity vectors; 32 phase bins, ≥3 observations per bin.\nCount-weighted phase decomposition; common masks; cell-volume-weighted regional averages.\nDownstream comparison: observed integral over 0 < y/D < 0.5 divided by 0.5; missing intervals stay missing.',.75,5.17,11.75,1.43,17)
 notes(s,'Strong coherent velocity fluctuations need not produce strong net coherent shear stress. A small regional covariance can nevertheless have a nonzero spatial gradient.','Follow the energy/POD evidence with signed flux, phase cancellation and stress-gradient contributions; then examine cross-volume consistency.','Gy and Gz are selected transverse-stress contributions. Pressure, mean transverse advection, streamwise normal-stress divergence and viscosity are not evaluated. Statistical gradient confidence intervals have not been calculated.','docs/manuscript_transport_methods.md\ndocs/manuscript_coherent_momentum_transport.md\ndocs/lf_volume_gradients.md','U is the temporal mean streamwise velocity. ũ is the phase-conditioned departure; u″ is the within-phase residual. x/u streamwise, y/v vertical, z/w lateral. No full-wake or missing-area extrapolation.');created.append(s)

 s=add_slide(deck,'Shear-stress partition changes downstream','Total, coherent and residual streamwise–vertical covariance on common five-case support','reynolds_shear_stresses/uv_profiles.png','Near x/D=2.25, coherent stress is substantial in the upper band; farther downstream the upper-band stress is mainly residual.',wide=True,footer='Upper band: 0.35<y/D<0.65 | Inner wake: 0<y/D<0.25 | |z/D|<0.2 | >50% temporal validity')
 notes(s,'At x/D=2.25 in the upper band, coherent Ruv/Uinf² is −0.00457 for surge LF and −0.00695 for pitch LF (about 48% and 72% of signed total stress). At x/D=3.45, corresponding coherent terms are −0.000503 and +0.0000628, while residual terms are −0.00631 and −0.00666.','Ask why similar coherent component amplitudes produce different inner-wake coherent fluxes.','Upper-band requested-region coverage is approximately 65%, 79% and 72% at selected 2.25D, 3.5D and 4.75D slabs. These are conditional regional comparisons, not full-wake momentum gains. No coherent-to-residual energy transfer is established.',str(ROOT/'reynolds_shear_stresses/uv_profiles.png')+'\n'+str(ROOT/'reynolds_shear_stresses/shear_profiles.csv'),command='python scripts/rerun_transport_valid50.py --stages stresses');created.append(s)

 s=add_slide(deck,'Comparable amplitudes, different signed transport','Phase-resolved coherent velocities and their local product at x/D=3.45','coherent_transport_mechanism/components_3.5D_core.png','Surge: net coherent Ruv/U∞² ≈ +0.00265.\nPitch: ≈ −0.000049.\nNet-to-gross ratio: 67% versus 1.4%.\nPitch has strong alternating products that almost cancel over the cycle.',footer='Inner wake: 0<y/D<0.25, |z/D|<0.2 | Full requested region supported | Phases are recording-relative')
 notes(s,'Coherent RMS u/Uinf: 0.0696 surge, 0.0728 pitch; v/Uinf: 0.0800 surge, 0.0739 pitch. Positive/negative local product contributions: surge +0.003296 and −0.000651; pitch +0.001709 and −0.001758. Pitch cancellation is primarily between phases (about 90% of gross contribution), rather than only between spatial locations.','Component organization explains why coherent energy is not a proxy for net coherent shear stress. Next locate the stress within the measured wake.','Displayed phase curves are spatial means of local products, not products of spatial mean velocities. Cycle stresses use observed-count weighting, not an unweighted average of the displayed phase curves. Regional cancellation is not absence of spatial redistribution. In a narrower inner region the net-to-gross ratios are 78% and 17%. Half-record variability limits repeatability claims.',str(ROOT/'coherent_transport_mechanism/components_3.5D_core.png')+'\n'+str(ROOT/'coherent_transport_mechanism/component_summary.csv')+'\n'+str(ROOT/'transport_convergence/cancellation.csv'));created.append(s)

 s=add_slide(deck,'Coherent transport is spatially structured','Mean deficit, vertical shear and Ruv partitions at x/D=3.45','transport_mean_shear/context_uv_SurgeLF_PitchLF_3.5D.png','Surge has a positive coherent-flux region in the inner wake; pitch is weaker there. Total upper-wake flux remains mainly residual.',wide=True)
 notes(s,'The covariance maps locate the surge–pitch difference relative to the mean deficit and vertical shear. Coherent and residual stress can act differently across the same section.','Move from covariance magnitude to spatial gradients: a nearly cancelled regional mean stress does not imply a zero momentum-equation contribution.','Positive Ruv denotes upward fluctuating flux of streamwise momentum in this coordinate convention; recovery depends on divergence and the other momentum-equation terms. Blank areas are unsupported; colour scales clip at the pooled 98th percentile.',str(ROOT/'transport_mean_shear/context_uv_SurgeLF_PitchLF_3.5D.png')+'\n'+str(ROOT/'transport_mean_shear/manifest.json'));created.append(s)

 s=add_slide(deck,'A small mean stress can have a nonzero gradient','Total, coherent and residual Gy + Gz at x/D=3.45','stress_gradients/maps_SurgeLF_PitchLF_3.5D.png','Both motions have a negative coherent contribution in the sampled inner wake; positive residual contributions outweigh it.',wide=True,footer='Central derivative stencils: 1 and 2 grid spacings | Fixed derivative support | Blank areas unsupported')
 notes(s,'Original inner-wake coherent Gy+Gz ranges approximately −0.0148 to −0.0142 for surge and −0.0188 to −0.0183 for pitch across both masks/stencils. Residual contributions are positive and larger, leaving a positive total. In the narrower region coherent signs remain negative but the relative case ordering changes.','Integrate the available transverse contributions over a fixed requested height to compare downstream behaviour.','Signs are more robust to the tested region bounds than the surge–pitch ranking. These maps use the original Static reference grid and crop across five geometries, with the LF-pair support. The following extended LF comparisons consistently use the SurgeLF reference grid and pairwise geometry. Stencil sensitivity is not statistical uncertainty.',str(ROOT/'stress_gradients/maps_SurgeLF_PitchLF_3.5D.png')+'\n'+str(ROOT/'stress_gradients/region_summary.csv'),command='python scripts/rerun_transport_valid50.py --stages gradients');created.append(s)

 s=add_slide(deck,'Downstream stress-gradient contributions: centre plane','Observed vertical integral / 0.5; z/D=0; includes the 1.625D acquisition','lf_volume_comparison/central_plane/integrated_gradients_interval_mean.png','The 1.625D volume shows positive coherent contributions for both LF motions.\nAt x/D=1.65, coherent Gy+Gz:\nsurge 0.0412; pitch 0.0548.\nDotted curves identify 1.625D.\nShading is stencil sensitivity, not confidence intervals.')
 notes(s,'At x/D=1.65, coherent Gy: 0.030899 surge and 0.039557 pitch; coherent Gz: 0.010295 and 0.015260. The summed pitch contribution is 33% larger on the centre plane, with 100% common spatial coverage at this slab.','Check whether the centre-plane ranking also describes a laterally averaged region.','Independent acquisitions remain separate; the pitch overlap mismatch prevents interpreting these segments as one fully consistent downstream curve. Positive terms are contributions to the mean momentum equation, not a measured recovery-rate curve. Missing portions of the requested height are not reconstructed.',str(ROOT/'lf_volume_comparison/central_plane/integrated_gradients_interval_mean.png')+'\n'+str(ROOT/'lf_volume_comparison/central_plane/downstream_integrals.csv'),method='LF-pair support. SurgeLF reference grid at each station. Integrate 0<y/D<0.5 and divide by 0.5, average over 0.1D x slabs, exact z/D=0 interpolation with all contributors supported.',command='python scripts/compare_lf_volumes.py --skip-preparation');created.append(s)

 s=add_slide(deck,'The motion ranking depends on lateral sampling','Same vertical interval, averaged over |z/D|<0.2','lf_volume_comparison/lateral_band/integrated_gradients_interval_mean.png','At x/D=1.65, coherent Gy+Gz:\nsurge 0.0427; pitch 0.0454.\nPitch is only 6.4% larger in this band, versus 33% on the centre plane.\nThe pitch decrease within the 2.25D recording also appears in the band average.')
 notes(s,'At x/D=1.65, coherent sum is 0.042725 surge and 0.045446 pitch; common coverage 97.87%. Pitch coherent Gy in the 2.25D recording decreases from 0.047207 at x/D=1.95 to 0.022259 at 2.55, while coverage increases from 81.50% to 87.27%.','Compare acquisition-specific segments, then investigate the pitch decrease without filling missing support.','Do not generalize a centre-plane ranking to the whole wake. These integrals average over the requested lateral width and retain missing support. Band and centre-plane terms describe different sampled regions.',str(ROOT/'lf_volume_comparison/lateral_band/integrated_gradients_interval_mean.png')+'\n'+str(ROOT/'lf_volume_comparison/lateral_band/downstream_integrals.csv'),command='python scripts/compare_lf_volumes.py --skip-preparation');created.append(s)

 s=add_slide(deck,'Compare the volumes as separate measurements','Acquisition colours distinguish 1D, 1.625D, 2.25D, 3.5D and 4.75D','lf_volume_comparison/diagnostics/lf_volumes_comparison.png','In 1.625D, both motions have strong positive coherent contributions.\nPitch coherent Gy peaks near x/D=1.65 within this recording.\nThe adjacent pitch segments do not join consistently in their overlap.\nA unique global peak location is unresolved.')
 notes(s,'The 1.625D volume adds an intermediate location where the coherent contribution is substantial for both LF motions. It exposes an inter-volume inconsistency for pitch that was not apparent with only 1D and 2.25D.','Diagnose the decrease within 2.25D separately from the mismatch between recordings.','Each curve segment is independently acquired. The plot does not establish convection speeds, one continuous evolution, a global maximum or a causal recovery mechanism. All plotted quantities use common LF-pair derivative support within each station.',str(ROOT/'lf_volume_comparison/diagnostics/lf_volumes_comparison.png')+'\n'+str(ROOT/'lf_volume_comparison/diagnostics/fixed_support_comparison.csv'),command='python scripts/diagnose_lf_volume_gradients.py');created.append(s)

 s=add_slide(deck,'Pitch LF at 2.25D: the decrease survives support checks','Compare fixed support, velocity normalization and the underlying coherent covariance','lf_volume_comparison/diagnostics/pitch_2.25D_decline_diagnostics.png','Coherent Gy falls 63% on original support and 69% on fixed support; mean U changes only 4.7%. The upper coherent stress lobe weakens.',wide=True)
 notes(s,'Between x/D=1.95 and 2.55: coherent Gy decreases 0.056583→0.021138 on original support. On identical y support at all retained x planes (88.86% requested height), it decreases 0.062679→0.019295. The wider stencil gives 0.061165→0.019728. Coherent My before division by local Ustar decreases 67%; supported mean Ustar rises 0.468809→0.490907. In the fixed-support upper strip 0.35<y/D<0.45, Ruv weakens −0.009908→−0.002905; signed covariance normalized by component variances changes −0.809→−0.255. Coherent u variance falls about 18%, while v variance rises about 6%.','The decrease is in the measured covariance structure. Next check whether adjacent recordings reproduce that structure in their overlap.','These support and stencil checks do not rule out finite-record variability, registration or interpolation effects. Weaker signed covariance relative to component amplitudes is not proof of vortex breakdown, energy transfer or disappearance of all coherent motion. The upper-strip metric is a ratio of spatially averaged covariance/variances.',str(ROOT/'lf_volume_comparison/diagnostics/pitch_2.25D_decline_diagnostics.png')+'\n'+str(ROOT/'lf_volume_comparison/diagnostics/fixed_support_comparison.csv'),command='python scripts/diagnose_lf_volume_gradients.py');created.append(s)

 s=add_slide(deck,'The pitch overlap mismatch limits the interpretation','Same physical region, same grid and mask: 1.9<x/D<2.0, z/D=0','lf_volume_comparison/diagnostics/overlap_common_grid.png','Coherent vertical term:\nSurge: 0.0207 vs 0.0210.\nPitch: 0.0310 vs 0.0530.\nValues compare the 1.625D and 2.25D recordings.\nPitch differs by about 71%; its stress profiles also differ.\nCause remains unresolved.')
 notes(s,'Overlap audit uses all four LF recordings, one common grid and mask across cases/volumes/partitions/stencils. Requested-region coverage is 93.9975%. Coherent Gy is 0.020662/0.020959 for surge and 0.031017/0.052978 for pitch (1.625D/2.25D). Lateral terms also differ, including surge: 0.008136/0.014828; pitch: 0.016247/0.004534. Pitch mean Ustar differs 0.460249/0.489044. Wider-stencil pitch Gy remains mismatched: 0.031209/0.052097.','Retain the supported within-recording decrease. Before connecting volumes causally, examine finite-record variability, experimental repeatability, coordinate registration and interpolation. This motivates a validated vortex-mechanism test.','Surge agreement here applies to the integrated vertical term; its profiles and lateral terms do not agree everywhere. Profiles display at least 90% axial coverage. Both pitch files record identical interpolation method/axes/gap limits/passes. Their covariance mismatch is not removed by harmonizing coordinates and masks, but its physical versus experimental origin is unproven.',str(ROOT/'lf_volume_comparison/diagnostics/overlap_common_grid.png')+'\n'+str(ROOT/'lf_volume_comparison/diagnostics/overlap_common_grid.csv')+'\n'+str(REPO/'docs/lf_volume_gradients.md'),command='python scripts/audit_lf_volume_overlap.py');created.append(s)

 ids=deck.slides._sldIdLst
 elements=list(ids)[-len(created):]
 for e in elements:ids.remove(e)
 for offset,e in enumerate(elements):ids.insert(anchor+offset,e)
 stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
 backup=path.with_name(path.stem+'_before_transport_'+stamp+path.suffix)
 shutil.copy2(path,backup)
 staged=path.with_name(path.stem+'_transport_staging'+path.suffix)
 deck.save(staged)
 check=Presentation(staged)
 assert len(check.slides)==len(original_ids)+len(created)
 assert [s.slide_id for s in check.slides if s.slide_id in original_ids]==original_ids
 assert sum(s.has_notes_slide and MARKER in s.notes_slide.notes_text_frame.text for s in check.slides)==len(created)
 with zipfile.ZipFile(backup) as old,zipfile.ZipFile(staged) as new:
  preserved=[n for n in old.namelist() if n.startswith(('ppt/media/','ppt/embeddings/','ppt/slides/slide','ppt/notesSlides/notesSlide')) and n.endswith(('.xml','.png','.jpg','.jpeg','.gif','.mp4','.xlsx','.bin','.emf','.wmf'))]
  for name in preserved:
   a,b=old.read(name),new.read(name)
   if name.endswith('.xml'):
    a,b=[etree.tostring(etree.fromstring(v),method='c14n') for v in (a,b)]
   assert a==b,f'Original content changed: {name}'
 if (path.stat().st_mtime_ns,path.stat().st_size)!=(before_stat.st_mtime_ns,before_stat.st_size):raise ValueError('Deck changed during edit; staged result retained, target not overwritten')
 staged.replace(path)
 record=dict(deck=str(path),backup=str(backup),inserted_slides=list(range(anchor+1,anchor+len(created)+1)),titles=[s.shapes[0].text for s in created],original_slide_count=len(original_ids),final_slide_count=len(check.slides),original_parts_checked=len(preserved))
 report=ROOT/'lf_volume_comparison/powerpoint_transport_update.json';report.write_text(json.dumps(record,indent=2),encoding='utf-8')
 print(json.dumps(record,indent=2),flush=True)

if __name__=='__main__':main()
