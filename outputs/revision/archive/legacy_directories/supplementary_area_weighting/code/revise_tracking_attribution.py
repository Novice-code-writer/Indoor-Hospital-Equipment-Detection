"""In-place reviewer 3 comment 3 update using instrumented, unchanged A4 replay."""
from pathlib import Path
from copy import deepcopy
import io,json,tempfile,re,hashlib,os
from docx import Document
from docx.shared import RGBColor
import tracking_selection as q
from revise_tracking_selection import table,new_para,set_text,package_preservation

REC=q.PACKAGE/'records/tracking_attribution'
MAT=q.PACKAGE/'materials/tracking_attribution'


def main():
    base=q.PROJECT.parents[1];mp=base/'翟博明JoVE manuscript.docx';rp=base/'翟博明 JoVE一修 请于12.19修回.docx'
    before=mp.read_bytes();rbefore=rp.read_bytes();d=Document(io.BytesIO(before));r=Document(io.BytesIO(rbefore))
    assert not any(p.text.startswith('Supplementary Section S10.') for p in d.paragraphs),'Already applied.'
    assert json.loads((REC/'verification.json').read_text('utf-8'))['passed']
    tmp=Path(tempfile.mkdtemp(prefix='jove_tracking_attribution_revision_',dir=Path(os.environ['LOCALAPPDATA'])/'Temp'));(tmp/'before_manuscript.bin').write_bytes(before);(tmp/'before_review.bin').write_bytes(rbefore)
    changes=[]
    def update(prefix,text=None,append=None):
        p=next(p for p in d.paragraphs if p.text.startswith(prefix));old=p.text;new=text if text is not None else old+append
        set_text(p,new);changes.append(dict(before=old,after=new))
    update('Use TrackEval for IDF1, HOTA and MOTA.',append=' Report DetA and AssA with HOTA and log candidate-to-confirmation states under unchanged tracker rules (Supplementary Section S10).')
    update('Relative to FrameIoU under end-to-end input',append=' DetA changed from 8.06% to 6.96%, while AssA increased from 25.22% to 39.77% (Supplementary Table S27).')
    p=next(p for p in d.paragraphs if p.text.startswith('The controlled comparison identifies an observation-coverage limitation:'))
    old=p.text
    new='The controlled comparison identifies an observation-coverage limitation: ByteTrack IDF1 changed from 96.71% with GT boxes to 13.49% with A4 detections. The logged A4 stages matched 629 visible GT observations at candidate input, 176 after update or initialization and 173 after confirmation (Supplementary Section S10). These state snapshots separate observed losses without isolating their causal contributions. The wheelchair maximum candidate score of 0.547 in the nursing-window example lies below the 0.60 initialization threshold; evaluating a lower threshold requires corresponding false-positive assessment.'
    set_text(p,new);changes.append(dict(before=old,after=new))
    p=next(p for p in d.paragraphs if p.text.startswith('E2E ByteTrack achieved IDF1 13.49%'))
    old=p.text;new=old+' Supplementary Section S10 adds score eligibility, initialization/confirmation events and DetA/AssA to the aggregate stage counts.';set_text(p,new);changes.append(dict(before=old,after=new))
    head=new_para(d,'Supplementary Section S10. Stage-wise observation loss and detection–association decomposition',style='Heading 2',keep=True);head.paragraph_format.page_break_before=True
    new_para(d,'Replay the unchanged A4 candidate stream on the six controlled sequences with the same class-separated ByteTrack implementation and settings used in Supplementary Section S9. Begin with saved detections at score ≥0.10 after NMS; detections below this saved floor are unavailable. Distinguish high-score candidates at ≥0.50 from second-stage candidates at >0.10 and <0.50. New trajectories require score ≥0.60. Log STrack activation, update and reactivation calls without modifying their state calculations, then compare returned tracks with the existing output.')
    new_para(d,'Record four current-frame snapshots: saved candidates, tracker-score-eligible candidates, updated or initialized states before the return filter, and returned confirmed tracks. Match each snapshot independently to the same 2,115 visible GT observations using same-class IoU ≥0.50 and one-to-one assignment. State-stage boxes contain Kalman updates. Candidate dispositions partition input observations; they do not form a disjoint attribution of GT losses because candidate and updated-state geometry differ. Preserve per-GT match flags and per-candidate event records for this distinction.')
    stage=[a for a in q.read(MAT/'tables/T1_stage_coverage.csv') if a['sequence']=='ALL']
    labels={'saved_candidates':'Saved candidates','tracker_score_eligible':'Score eligible','updated_or_initialized_states':'Updated/initialized','returned_confirmed_tracks':'Confirmed return'}
    table(d,'Supplementary Table S25. A4 observation coverage at logged processing states.',
          ['State','Observations','TP','FP','FN','Coverage'],
          [[labels[a['stage']],a['observations'],a['TP'],a['FP'],a['FN'],f"{float(a['coverage_pct']):.2f}"] for a in stage],
          [1.65,.85,.75,.75,.75,.75],
          'Counts refer to observations, with 2,115 visible GT as the fixed denominator; coverage is a percentage. Candidate snapshots use saved boxes; state snapshots use updated boxes. The saved 0.10 floor precedes this diagnostic, so its discarded detections cannot be counted here.')
    new_para(d,'Saved candidates contain 629 matched and 520 unmatched observations, giving 29.74% GT coverage. All 1,149 saved candidates remain score eligible. Updated or initialized states contain 176 matches and 24 false positives, giving 8.32% coverage. Confirmation returns 173 matches and 24 false positives, giving 8.18% coverage. The paired GT records show 453 matched observations lost between eligibility and the updated/initialized snapshot and three between that snapshot and return, with no newly matched GT observations at either transition. These are observed state differences under fixed settings.')
    dispositions=q.read(MAT/'tables/T2_candidate_dispositions.csv')
    labels2={'confirm':'Confirm tentative','high_update':'High-score update','initialize_tentative':'Initialize tentative','low_update':'Low-score update','new_threshold_rejected':'Below new-track threshold','reactivate':'Reactivate lost track','unassociated_low':'Unassociated low score'}
    table(d,'Supplementary Table S26. Candidate destinations in the unchanged A4 replay.',
          ['Destination','Candidates','Returned','Not returned'],
          [[labels2[a['disposition']],a['count'],a['returned'],a['not_returned']] for a in dispositions],
          [2.60,1.00,.95,.95],
          'Rows partition 1,149 candidate observations. Returned counts denote output observations, not TP counts. A candidate destination can differ from its updated-box GT matching status; these counts must not be added directly as causal GT-loss components.')
    new_para(d,'The event log records 919 unassociated low-score observations and 30 unmatched high-score observations below the new-track threshold. Three tentative initializations are withheld at their initial frame and confirmed on the following frame; these are delayed observations, not three permanently rejected trajectories. The returned stream comprises 71 high-score updates, 121 low-score updates, three confirmations and two reactivations. These counts describe executed lifecycle and association operations. Their contribution to accuracy requires controlled changes to the corresponding rules.')
    components=[a for a in q.read(MAT/'tables/T4_HOTA_components.csv') if a['sequence']=='ALL']
    new_para(d,'Extract detection accuracy (DetA) and association accuracy (AssA) from the existing TrackEval HOTA result arrays for Oracle and A4 end-to-end inputs with FrameIoU and ByteTrack. Combine sequence and class results using the existing metric-specific rules, then average each metric over the same 19 IoU thresholds. HOTA is calculated from detection and association terms at each threshold before averaging. Multiplying the separately reported DetA and AssA means does not reconstruct the reported HOTA. The stage coverage in Supplementary Table S25 uses IoU 0.50 and therefore differs from the multi-threshold DetA definition.')
    table(d,'Supplementary Table S27. Detection and association components of controlled tracking.',
          ['Input','Association','DetA','AssA','HOTA','IDF1'],
          [['Oracle' if a['layer']=='oracle' else 'A4 E2E',a['association'],*[f"{float(a[k]):.2f}" for k in ('DetA','AssA','HOTA','IDF1')]] for a in components],
          [.85,1.15,.85,.85,.85,.95],
          'All metrics are percentages. DetA/AssA/HOTA are separately averaged over the same HOTA threshold array after TrackEval aggregation. IDF1 follows its existing global identity-matching definition. Original HOTA, IDF1, MOTA, FP, FN and IDSW values are reproduced without alteration.')
    new_para(d,'For A4 end-to-end input, FrameIoU and ByteTrack achieved DetA of 8.06% and 6.96% and AssA of 25.22% and 39.77%, respectively. HOTA increased from 14.25% to 16.64% despite lower detection accuracy. Together with FP decreasing from 86 to 24, FN increasing from 1,917 to 1,942 and fragmentation increasing from two to five, this pattern reflects stronger association consistency among retained observations alongside reduced coverage. One identity switch under ByteTrack requires interpretation with only two covered GT identities and 173 matched observations. The saved candidate floor, initialization barrier, confirmation delay and association/lifecycle state jointly constrain the observed output; these records do not identify an exclusive detector-level cause.')
    target=next(p for p in r.paragraphs if p.text.startswith('【部分修改，尚未解决】感谢审稿人3的建议，我已经补充ByteTrack相对FrameIoU'))
    oldreply=target.text
    reply='【已完成本轮模板修改】感谢审稿人3的建议，我已经在Supplementary Section S10及Tables S25–S27补充A4逐阶段观察覆盖、候选去向和DetA/AssA，并同步Protocol、Results及Discussion。沿用既有候选与追踪规则，候选、分数合格、更新或初始化、确认返回阶段分别匹配629、629、176和173个GT，覆盖率分别为29.74%、29.74%、8.32%和8.18%；误报由520降至24。新增日志区分低分未关联、新轨迹阈值未满足、暂存初始化、确认及高低分更新；三条暂存观察均在下一帧确认，未表述为永久丢失轨迹。A4端到端FrameIoU/ByteTrack的DetA分别为8.06%/6.96%，AssA为25.22%/39.77%，HOTA为14.25%/16.64%。已保留误报、漏报、碎片及低覆盖率之间的取舍，收紧单独归因于检测器的解释。所有原指标复现一致，候选输入低于已保存0.10阈值的部分保留为记录范围之外；逐阶段快照与事件计数用于描述去向，不写成独立因果贡献。'
    set_text(target,reply)
    out=io.BytesIO();d.save(out);rout=io.BytesIO();r.save(rout)
    keep=package_preservation(before,out.getvalue())
    assert [p.text for p in Document(io.BytesIO(rbefore)).paragraphs if p.text!=oldreply]==[p.text for p in r.paragraphs if p.text!=reply]
    assert [p.text for p in Document(io.BytesIO(before)).paragraphs if re.match(r'^\d+\. ',p.text)]==[p.text for p in d.paragraphs if re.match(r'^\d+\. ',p.text)]
    assert mp.read_bytes()==before and rp.read_bytes()==rbefore
    mp.write_bytes(out.getvalue());rp.write_bytes(rout.getvalue())
    q.dump(REC/'word_revision.json',dict(temp_dir=str(tmp),changes=changes,review_before=oldreply,review_after=reply,preservation=keep,
                                      original_hashes={'manuscript':hashlib.sha256(before).hexdigest(),'review':hashlib.sha256(rbefore).hexdigest()},
                                      revised_hashes={'manuscript':q.sha(mp),'review':q.sha(rp)},new_section='S10',new_tables=['S25','S26','S27'],new_figures=0))
    print(json.dumps(dict(temp_dir=str(tmp),preservation=keep,tables=len(d.tables)),ensure_ascii=False))


if __name__=='__main__':main()
