"""Append parameter-diversity diagnostics to the original manuscript and reply."""
from pathlib import Path
import io,os,tempfile,json
from docx import Document
import tracking_selection as q
from tracking_diversity import REC,MAT
from revise_tracking_selection import new_para,set_text,table,package_preservation

def main():
    base=q.PROJECT.parents[1];mp=base/'翟博明JoVE manuscript.docx';rp=base/'翟博明 JoVE一修 请于12.19修回.docx'
    before=mp.read_bytes();rbefore=rp.read_bytes();d=Document(io.BytesIO(before));r=Document(io.BytesIO(rbefore))
    assert not any(p.text=='Geometry and observation-quality sensitivity' for p in d.paragraphs)
    assert json.loads((REC/'verification.json').read_text('utf-8'))['passed']
    tmp=Path(tempfile.mkdtemp(prefix='jove_tracking_diversity_',dir=Path(os.environ['LOCALAPPDATA'])/'Temp'));(tmp/'before_manuscript.bin').write_bytes(before);(tmp/'before_review.bin').write_bytes(rbefore)
    h=new_para(d,'Geometry and observation-quality sensitivity',style='Heading 3',keep=True);h.paragraph_format.page_break_before=True
    new_para(d,'Extend Supplementary Section S11 with 12 parameter configurations, combining the six motion/visibility conditions with two geometry schedules. Each configuration has 180 frames at 15 FPS and two identities. The first geometry schedule uses linear horizontal motion with bed/wheelchair base widths of 126/74 pixels and heights of 80/105 pixels. The second uses smoothstep motion, widths multiplied by 1.20 and heights by 0.85. Both paths traverse normalized x from 0.16 to 0.84 in opposite directions. Scale variation multiplies dimensions by 0.72 + 0.50 sin(πt), where t is normalized sequence time. Partial visibility is 0.60 or 0.40 during frames 60–105. Full-disappearance gaps contain 10 or 20 frames, and re-entry gaps contain 35 or 45 frames. Crossing conditions contain two beds; other conditions contain a bed and wheelchair.')
    new_para(d,'The 12 configurations contain 2,160 frames, 24 trajectory identities, 4,210 visible GT observations and 4,320 latent identity-frame records. The two geometry schedules change box dimensions and temporal displacement. Their identifiers denote parameter configurations; they do not denote additional photographed devices or background sources. Equipment appearance and scene-image diversity remain outside this geometry-based analysis.')
    new_para(d,'Define two paired observation-quality conditions using seed 20261218 and shared block, confidence, frame and coordinate draws. Q1 bed/wheelchair block retention is 0.80/0.60, frame retention is 0.97, coordinate/size jitter is 0.015 of box extent, and confidence is 0.55 plus 0.35 times the block confidence draw. Q2 values are 0.55/0.35, 0.94, 0.040 and 0.35 plus 0.50 times the same confidence draw. Multiply block retention by the recorded partial-visibility fraction. Each sequence receives the same 20 wheelchair distractor observations at score 0.68 in both conditions. Candidates depend on GT boxes, visibility schedules and fixed response parameters; no image-dependent detector output enters this comparison. Q1 and Q2 jointly vary several observation properties, so their difference reflects combined input quality rather than an isolated causal factor.')
    new_para(d,'Apply the unchanged FrameIoU and ByteTrack settings, same-class IoU matching, TrackEval aggregation, region boundaries and event tolerance. Use 4,210 visible observations for strict region accuracy, 48 GT transitions for event recall, and 72 identity–region cells for dwell MAE. Zero-observation Full-GT and Visible-GT dwell MAE references are 4.000 s and 3.898 s. Keep the source-image cohort and parameter configurations separate. Report sequence results as descriptive repeated-condition evidence without treating adjacent frames as independent equipment observations.')
    rows=q.read(MAT/'tables/D1_pooled_metrics.csv')
    table(d,'Supplementary Table S30. Tracking sensitivity to geometry and observation-quality conditions.',
        ['Input / association','IDF1','HOTA','DetA','AssA','MOTA'],
        [[a['profile']+' / '+a['association'],*[f"{float(a[k]):.2f}" for k in ('IDF1','HOTA','DetA','AssA','MOTA')]] for a in rows],
        [2.05,.68,.68,.68,.68,.73],
        'All values are percentages. Each condition uses the same 12 parameter configurations and GT schedules. Q1/Q2 are paired GT-conditioned response inputs. The table evaluates association sensitivity to the supplied observations.')
    table(d,'Supplementary Table S31. Coverage, regional transitions and dwell error in parameter configurations.',
        ['Input / association','Matched GT','Strict RA','Events','Full MAE','Visible MAE'],
        [[a['profile']+' / '+a['association'],a['matched_GT_boxes'],f"{100*float(a['Region_Accuracy_all_GT']):.2f}",a['correct_switches']+'/48',f"{float(a['Dwell_time_MAE_seconds']):.3f}",f"{float(a['Visible_dwell_time_MAE_seconds']):.3f}"] for a in rows],
        [1.95,.80,.70,.65,.70,.70],
        'Matched GT and strict RA use all 4,210 visible GT observations; strict RA is a percentage. Events reports correctly recovered transitions out of 48 GT transitions. Full/Visible MAE are seconds averaged over 72 identity–region cells. Predicted-event counts and precision remain in the accompanying per-sequence and pooled records.')
    next(p for p in d.paragraphs if p.text.startswith('Supplementary Table S31.')).paragraph_format.page_break_before=True
    a=next(a for a in rows if a['profile']=='Q1' and a['association']=='ByteTrack');b=next(a for a in rows if a['profile']=='Q2' and a['association']=='ByteTrack')
    new_para(d,f"For ByteTrack, IDF1 was {float(a['IDF1']):.2f}% under Q1 and {float(b['IDF1']):.2f}% under Q2; HOTA was {float(a['HOTA']):.2f}% and {float(b['HOTA']):.2f}%, respectively. Matched observations were {a['matched_GT_boxes']}/4,210 and {b['matched_GT_boxes']}/4,210. Correct regional transitions were {a['correct_switches']}/48 and {b['correct_switches']}/48, and Full-GT dwell MAE was {float(a['Dwell_time_MAE_seconds']):.3f} s and {float(b['Dwell_time_MAE_seconds']):.3f} s. These differences describe the combined observation-quality conditions under fixed association rules. The parameter sweep expands geometric and temporal conditions while preserving the distinction between workflow diagnostics and independent equipment or real-video generalization.")
    p=next(p for p in d.paragraphs if p.text.startswith('Generate the six fixed controlled conditions from training-partition'));old=p.text;set_text(p,old+' Supplementary Tables S30–S31 add 12 geometry configurations under paired GT-conditioned observation-quality inputs.')
    target=next(p for p in r.paragraphs if p.text.startswith('【已补充本轮材料，独立泛化评价尚未完成】'));oldreply=target.text
    reply=oldreply+' 本轮进一步补充12组几何与可见性参数配置，在两组固定候选质量条件下运行相同FrameIoU/ByteTrack程序；Tables S30–S31报告IDF1、HOTA、DetA/AssA、MOTA、严格区域准确率、48次区域转换及72个身份—区域单元停留误差。所有候选依赖GT几何，参数配置不作为新增真实设备或背景，独立实测泛化评价仍保留待完成。'
    set_text(target,reply)
    out=io.BytesIO();d.save(out);ro=io.BytesIO();r.save(ro);pres=package_preservation(before,out.getvalue())
    assert [p.text for p in Document(io.BytesIO(rbefore)).paragraphs if p.text!=oldreply]==[p.text for p in r.paragraphs if p.text!=reply]
    assert mp.read_bytes()==before and rp.read_bytes()==rbefore
    mp.write_bytes(out.getvalue());rp.write_bytes(ro.getvalue())
    q.dump(REC/'word_revision.json',dict(temp_dir=str(tmp),original_hashes={'manuscript':q.sha(tmp/'before_manuscript.bin'),'review':q.sha(tmp/'before_review.bin')},revised_hashes={'manuscript':q.sha(mp),'review':q.sha(rp)},preservation=pres,method_before=old,method_after=p.text,review_before=oldreply,review_after=reply,new_tables=['S30','S31']))
    print(tmp)

if __name__=='__main__':main()
