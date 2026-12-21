"""Scoped original-document update for reviewer 3 comment 6."""
from pathlib import Path
import io,os,tempfile,json,re
from docx import Document
import tracking_selection as q
from tracking_holdout import REC,MAT
from revise_tracking_selection import set_text,new_para,table,package_preservation

def main():
    base=q.PROJECT.parents[1];mp=base/'翟博明JoVE manuscript.docx';rp=base/'翟博明 JoVE一修 请于12.19修回.docx'
    before=mp.read_bytes();rbefore=rp.read_bytes();d=Document(io.BytesIO(before));r=Document(io.BytesIO(rbefore))
    assert not any(p.text.startswith('Supplementary Section S11.') for p in d.paragraphs)
    assert json.loads((REC/'verification.json').read_text('utf-8'))['passed']
    tmp=Path(tempfile.mkdtemp(prefix='jove_tracking_holdout_',dir=Path(os.environ['LOCALAPPDATA'])/'Temp'))
    (tmp/'before_manuscript.bin').write_bytes(before);(tmp/'before_review.bin').write_bytes(rbefore)
    changes=[]
    def append(prefix,text):
        p=next(p for p in d.paragraphs if p.text.startswith(prefix));old=p.text;set_text(p,old+' '+text);changes.append(dict(before=old,after=p.text))
    append('Generate the six fixed controlled conditions from training-partition',
        'Evaluate the additional source-image-held-out cohort separately (Supplementary Section S11). Audit source filenames, source hashes and archived test annotations; retain source-image and physical-device identity as distinct sampling levels. Its candidate inputs derive from GT geometry under fixed response rules.')
    append('Table 5 and Figure 3 compare Oracle GT-box input',
        'Supplementary Section S11 reports a separate six-sequence source-image-held-out diagnostic cohort. The four equipment appearances and one background source remain reused across conditions; the analysis concerns association under specified candidate inputs.')
    append('A zero-observation predictor has Full-GT dwell MAE',
        'The additional source-image-held-out cohort uses three bed appearances, one wheelchair appearance and one background source. Appearance and brightness changes occur in the rendered frames, while candidate generation depends on GT geometry and fixed response parameters. These outputs establish the behavior of association and spatial evaluation under the supplied inputs; detector response to unseen appearance, physical-device independence and real-video generalization require separate evidence.')
    h=new_para(d,'Supplementary Section S11. Source-image-held-out tracking diagnostics',style='Heading 2',keep=True);h.paragraph_format.page_break_before=True
    new_para(d,'Select the five available archived test images by their exact correspondence to the test-annotation summary. Check source filenames against the archived training list and the original controlled source manifest, and compare source hashes against the original source hashes. Retain one largest annotated hospital-bed crop from each of three images, one wheelchair crop from a fourth image, and one background from an image without annotated beds or wheelchairs. Source-image membership is verified; physical-device identifiers and complete training-image pixel hashes are unavailable. The test images have already served independent-image detector evaluation, so this cohort represents an additional use of the existing test partition rather than a newly collected external test set.')
    new_para(d,'Construct six 180-frame sequences at 15 FPS and 640×480 pixels using translation, scale variation, partial occlusion, disappearance, re-entry and same-class crossing. Cycle the three bed crops across conditions; reuse the single wheelchair crop and background. The crossing condition contains two beds; the remaining conditions contain one bed and one wheelchair. Save source assignment, per-frame geometry, visible GT and latent presence before replay. Retain the original six-sequence cohort and its results separately. Brightness changes are derived views of one background source. Count independent source images separately from trajectories, frames and boxes.')
    table(d,'Supplementary Table S28. Sampling levels in the original and source-image-held-out cohorts.',
        ['Sampling level','Original cohort','Additional cohort'],
        [['Sequences','6','6'],['Frames','1,080','1,080'],['Trajectory identities','12','12'],['Visible GT boxes','2,115','2,115'],['Bed appearances used','2','3'],['Wheelchair appearances used','1','1'],['Background sources','3','1'],['Source partition','Train','Test']],
        [2.6,1.45,1.45],
        'Each cohort contains two trajectories per sequence. Repeated appearances and adjacent frames share sources. The additional cohort has five source images: four equipment-crop sources and one background. Physical equipment identities are unknown. Equal frame and GT counts follow the retained motion/visibility schedule and do not increase the number of independent sources.')
    new_para(d,'Use two candidate conditions. Oracle supplies visible GT boxes at score 0.99. The perturbed condition uses GT coordinates, seed 20261217, nine 20-frame blocks per identity, block retention 0.55 for beds and 0.35 for wheelchairs, frame retention 0.94, and coordinate/size jitter with standard deviation 0.025 of the corresponding box extent. Assign retained candidates a block score of 0.45 plus 0.40 times a uniform draw. Add one fixed wheelchair distractor during frames 41–60 of each sequence. These parameters are fixed without metric-directed search. Save all random draws. Candidate inputs depend on GT geometry; rendered appearance and brightness do not enter candidate scoring.')
    new_para(d,'Apply the existing class-separated FrameIoU and ByteTrack implementations with the same score thresholds, NMS, matching, region boundaries and event tolerance. Keep 2,115 visible observations, 12 identities, 24 GT transitions and 36 identity–region cells as the additional cohort denominators. The zero-observation Full-GT and Visible-GT dwell MAE references are 4.000 s and 3.917 s. Report cohorts separately. Report DetA, AssA and HOTA using the existing multi-threshold TrackEval aggregation. Treat the six sequences as repeated condition runs sharing appearance/background sources; source reuse precludes frame-level independent-sample significance tests.')
    summary=q.read(MAT/'tables/H2_pooled_metrics.csv')
    table(d,'Supplementary Table S29. Association results for the additional source-image-held-out cohort.',
        ['Input / association','IDF1','HOTA','DetA','AssA','Strict RA'],
        [[('Oracle' if a['layer']=='oracle' else 'Perturbed')+' / '+a['association'],*[f"{float(a[k]):.2f}" for k in ('IDF1','HOTA','DetA','AssA')],f"{100*float(a['Region_Accuracy_all_GT']):.2f}"] for a in summary],
        [2.05,.68,.68,.68,.68,.73],
        'All values are percentages. Strict RA uses all 2,115 visible GT boxes. Oracle and perturbed candidates are GT-conditioned inputs. Results quantify association and region behavior under these inputs; they do not measure detector inference on held-out equipment images.')
    a=next(a for a in summary if a['layer']=='perturbed' and a['association']=='ByteTrack');b=next(a for a in summary if a['layer']=='perturbed' and a['association']=='FrameIoU')
    report=(f"With perturbed input, FrameIoU and ByteTrack achieved IDF1 of {float(b['IDF1']):.2f}% and {float(a['IDF1']):.2f}% and HOTA of {float(b['HOTA']):.2f}% and {float(a['HOTA']):.2f}%. "
        f"ByteTrack matched {a['matched_GT_boxes']} of 2,115 visible observations; strict region accuracy was {100*float(a['Region_Accuracy_all_GT']):.2f}%. "
        f"Region-event recovery was {a['correct_switches']} of 24 GT transitions, with {a['predicted_switches']} predicted transitions. Full-GT and Visible-GT dwell MAE were {float(a['Dwell_time_MAE_seconds']):.3f} s and {float(a['Visible_dwell_time_MAE_seconds']):.3f} s. "
        'Sequence-level metrics, event matching and dwell records accompany the pooled results. Their differences reflect the supplied candidate schedule and association rules. A single wheelchair appearance and background source constrain diversity; additional physical equipment identities, independent backgrounds and annotated real videos remain necessary for broader generalization assessment.')
    new_para(d,report)
    target=next(p for p in r.paragraphs if p.text.startswith('【部分修改，尚未解决】感谢审稿人3的建议，我已经改正为每序列2条'))
    oldreply=target.text
    reply=('【已补充本轮材料，独立泛化评价尚未完成】感谢审稿人3的建议，我已经在Supplementary Section S11及Tables S28–S29补充来源图像留出的追踪诊断，并同步方法、结果和讨论。新增材料使用五张与归档测试标注对应的图像，核对其未出现在训练名单及原受控素材清单中，并保留来源、摘要和逐序列分配；提取三个病床外观、一个轮椅外观及一个背景。新增六段序列各含两条轨迹，共12条，独立报告2,115个可见框，未将连续框作为独立设备样本。补充Oracle与固定GT条件候选输入下的FrameIoU/ByteTrack结果、DetA/AssA、严格区域准确率、事件召回及停留误差，原有数据全部保留。来源图像留出不等于物理设备身份留出；轮椅及背景仍复用，候选由GT几何和固定参数产生，因此本轮结果用于追踪流程诊断。对未见设备外观和真实成像条件的检测泛化、独立物理设备及带标注真实视频评价仍缺少证据，本条保留为部分解决。')
    set_text(target,reply)
    out=io.BytesIO();d.save(out);ro=io.BytesIO();r.save(ro)
    preservation=package_preservation(before,out.getvalue())
    assert [p.text for p in Document(io.BytesIO(rbefore)).paragraphs if p.text!=oldreply]==[p.text for p in r.paragraphs if p.text!=reply]
    assert all([[c.text for c in row.cells] for row in t.rows]==[[c.text for c in row.cells] for row in d.tables[i].rows] for i,t in enumerate(Document(io.BytesIO(before)).tables))
    assert mp.read_bytes()==before and rp.read_bytes()==rbefore
    mp.write_bytes(out.getvalue());rp.write_bytes(ro.getvalue())
    q.dump(REC/'word_revision.json',dict(temp_dir=str(tmp),changes=changes,review_before=oldreply,review_after=reply,preservation=preservation,original_hashes={'manuscript':q.sha(tmp/'before_manuscript.bin'),'review':q.sha(tmp/'before_review.bin')},revised_hashes={'manuscript':q.sha(mp),'review':q.sha(rp)},new_section='S11',new_tables=['S28','S29']))
    print(tmp)

if __name__=='__main__':main()
