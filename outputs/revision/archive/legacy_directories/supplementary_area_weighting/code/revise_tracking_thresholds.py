"""In-place reviewer 3 comment 7 update from the nine-cell threshold analysis."""
from pathlib import Path
import io,os,tempfile,json
from docx import Document
import tracking_selection as q
from tracking_thresholds import REC,MAT
from revise_tracking_selection import new_para,set_text,table,package_preservation

def main():
    base=q.PROJECT.parents[1];mp=base/'翟博明JoVE manuscript.docx';rp=base/'翟博明 JoVE一修 请于12.19修回.docx'
    before=mp.read_bytes();rbefore=rp.read_bytes();d=Document(io.BytesIO(before));r=Document(io.BytesIO(rbefore))
    assert not any(p.text.startswith('Supplementary Section S12.') for p in d.paragraphs)
    assert json.loads((REC/'verification.json').read_text('utf-8'))['passed']
    tmp=Path(tempfile.mkdtemp(prefix='jove_tracking_thresholds_',dir=Path(os.environ['LOCALAPPDATA'])/'Temp'));(tmp/'before_manuscript.bin').write_bytes(before);(tmp/'before_review.bin').write_bytes(rbefore)
    changes=[]
    def append(prefix,text):
        p=next(p for p in d.paragraphs if p.text.startswith(prefix));old=p.text;set_text(p,old+' '+text);changes.append(dict(before=old,after=p.text))
    append('Use frozen A4 weights and the predefined tracking thresholds.',
        'Supplementary Section S12 evaluates a separate GT-conditioned development input across detection confidence floors 0.10/0.20/0.30 and initialization thresholds 0.50/0.60/0.70, with all other tracking rules fixed. Preserve the original video configuration and report threshold sensitivity separately.')
    append('No Camera2 window formed a valid wheelchair trajectory.',
        'The nine-cell development analysis in Supplementary Tables S32–S33 quantifies the coverage–false-track trade-off under specified GT-conditioned inputs. It supplies threshold diagnostics alongside the qualitative video outputs; it does not measure a change in the nine video clips.')
    append('The controlled comparison identifies an observation-coverage limitation:',
        'In the separate development input at detection floor 0.10, reducing initialization from 0.60 to 0.50 left five valid wheelchair identities covered while increasing unmatched predicted tracks from six to 12; raising initialization to 0.70 reduced valid wheelchair coverage to three of five (Supplementary Section S12). These differences concern the supplied development candidates. The original video configuration remains 0.10/0.60, and annotated moving-equipment video evaluation remains necessary for external accuracy claims.')
    h=new_para(d,'Supplementary Section S12. Detection and initialization threshold sensitivity',style='Heading 2',keep=True);h.paragraph_format.page_break_before=True
    new_para(d,'Use six development parameter sequences, T01–T06, with the six motion/visibility conditions and seed 20261219. Each contains 180 frames, two identities and 15 FPS. Derive a separate geometry schedule from the first six configurations in Supplementary Section S11: multiply width and height by 0.90, shift bottom-center y by eight pixels, and use opposite horizontal paths between normalized positions 0.18 and 0.82 with temporal exponent 1.2. Retain the condition visibility schedule. These are parameter-defined development inputs, with new geometry and random draws; they share the earlier condition template rather than independently acquired equipment or video sources. Visible GT totals 2,115 observations; latent presence totals 2,160 identity-frames, with 12 identities, five wheelchair identities, 900 visible wheelchair boxes, 24 region transitions and 36 identity–region cells.')
    new_para(d,'Generate one common candidate stream from visible GT geometry before the threshold sweep. Bed/wheelchair 20-frame block retention is 0.72/0.55, multiplied by partial visibility; within-block frame retention is 0.96. Coordinate and size jitter is 0.02 of box extent. Candidate confidence is 0.12 plus 0.78 times a uniform block draw, with low-score continuation bands of 0.15 during frames 71–80 and 0.25 during frames 81–90. Each sequence receives five fixed wheelchair distractor positions during frames 31–60 at scores 0.08, 0.16, 0.26, 0.54 and 0.74. Save all candidates above the 0.05 archive floor and all random draws. The candidate-generation rules are fixed before evaluation; detector weights and image inference are outside this diagnostic.')
    new_para(d,'Evaluate the full 3×3 grid of detection confidence floors 0.10, 0.20 and 0.30 and new-track thresholds 0.50, 0.60 and 0.70. Filter the same saved candidates for each floor, then apply the same class-separated NMS, ByteTrack implementation and region rules. Keep high-score association at 0.50, low-score boundary at 0.10, match threshold at 0.80, score fusion enabled and track_buffer at 30. Reset tracking pools for every sequence and threshold combination. New-track creation uses the remaining high-score set; low-score candidates support association with existing tracks. A 0.547 candidate lies above the high-score threshold but below the original 0.60 new-track threshold. Reducing initialization to 0.50 removes that score barrier, while track confirmation, association and competing candidates still affect the returned output.')
    new_para(d,'Measure IDF1, HOTA, DetA, AssA, MOTA, false-positive observations, missed observations and identity switches using the existing metric implementation. Count an unmatched predicted track when its returned identity has no same-class IoU ≥0.50 GT match anywhere in that sequence. Count valid wheelchair coverage when one predicted identity matches the same wheelchair GT identity for at least 15 consecutive frames. This diagnostic uses annotated matches, whereas the unannotated nursing-video continuation rule uses returned predictions. Also retain wheelchair matched-box coverage, strict region accuracy, event precision/recall and Full/Visible-GT dwell MAE. The pooled-record files retain every metric; Supplementary Tables S32–S33 summarize threshold behavior. Interpret differences across the same development inputs descriptively, without frame-level independence assumptions.')
    rows=q.read(MAT/'tables/T1_pooled_metrics.csv')
    table(d,'Supplementary Table S32. Detection and initialization threshold grid on development inputs.',
        ['Det. / init.','IDF1','HOTA','DetA','AssA','FP','FN'],
        [[f"{float(a['detection_floor']):.2f} / {float(a['initialization_threshold']):.2f}",*[f"{float(a[k]):.2f}" for k in ('IDF1','HOTA','DetA','AssA')],a['FP'],a['FN']] for a in rows],
        [1.1,.75,.75,.75,.75,.70,.70],
        'IDF1/HOTA/DetA/AssA are percentages. FP/FN count object observations. The same 2,115 visible GT boxes and saved candidate stream are used in all nine cells. Candidate generation depends on GT geometry and fixed response rules. The original video configuration is detection floor 0.10 and initialization 0.60.')
    next(p for p in d.paragraphs if p.text.startswith('Supplementary Table S32.')).paragraph_format.page_break_before=True
    cap='Supplementary Table S33. Wheelchair coverage, unmatched tracks and regional outcomes across thresholds.'
    table(d,cap,
        ['Det. / init.','Wheel obs.','Valid wheel','False tracks','Events','Full MAE','Visible MAE'],
        [[f"{float(a['detection_floor']):.2f} / {float(a['initialization_threshold']):.2f}",a['wheelchair_matched_GT']+'/900',a['wheelchair_valid_tracks_15_frames']+'/5',a['false_tracks'],a['correct_switches']+'/24',f"{float(a['Dwell_time_MAE_seconds']):.3f}",f"{float(a['Visible_dwell_time_MAE_seconds']):.3f}"] for a in rows],
        [1.0,.90,.80,.80,.70,.65,.65],
        'Wheel obs. counts matched visible wheelchair boxes; valid wheel counts GT identities with at least 15 consecutive same-predicted-identity matches. False tracks have zero GT matches over their returned lifetime. Events reports correct transitions out of 24 GT transitions. Full/Visible MAE are seconds averaged over 36 identity–region cells; zero-observation references are 4.000/3.917 s. These definitions differ from unannotated video output statistics.')
    next(p for p in d.paragraphs if p.text==cap).paragraph_format.page_break_before=True
    a=next(a for a in rows if float(a['detection_floor'])==.1 and float(a['initialization_threshold'])==.6)
    b=next(a for a in rows if float(a['detection_floor'])==.1 and float(a['initialization_threshold'])==.5)
    c=next(a for a in rows if float(a['detection_floor'])==.1 and float(a['initialization_threshold'])==.7)
    e=next(a for a in rows if float(a['detection_floor'])==.3 and float(a['initialization_threshold'])==.6)
    new_para(d,f"At detection floor 0.10, initialization 0.50/0.60/0.70 yielded IDF1 of {float(b['IDF1']):.2f}%/{float(a['IDF1']):.2f}%/{float(c['IDF1']):.2f}% and HOTA of {float(b['HOTA']):.2f}%/{float(a['HOTA']):.2f}%/{float(c['HOTA']):.2f}%. Valid wheelchair coverage was {b['wheelchair_valid_tracks_15_frames']}/5, {a['wheelchair_valid_tracks_15_frames']}/5 and {c['wheelchair_valid_tracks_15_frames']}/5, while unmatched predicted tracks numbered {b['false_tracks']}, {a['false_tracks']} and {c['false_tracks']}. Lower initialization increased HOTA and retained more observations, alongside more unmatched tracks; IDF1 favored the 0.60 setting within this detection-floor slice. At initialization 0.60, raising detection floor from 0.10 to 0.30 changed IDF1 from {float(a['IDF1']):.2f}% to {float(e['IDF1']):.2f}% and valid wheelchair coverage from {a['wheelchair_valid_tracks_15_frames']}/5 to {e['wheelchair_valid_tracks_15_frames']}/5. The paired records show that removal of low-score observations changes continuity as well as candidate counts.")
    new_para(d,'The development sweep describes sensitivity to threshold changes under its recorded candidate distribution. It supplies no new annotated OpenRoboCare identity, region-event or dwell records. Retain the original video thresholds and nine-clip statistics. The stationary-bed output remains a qualitative demonstration of persistent returns. Deployment threshold selection requires annotated data spanning moving equipment, occlusion and regional transitions, with coverage and false-track costs considered together.')
    target=next(p for p in r.paragraphs if p.text.startswith('【部分修改，尚未解决】感谢审稿人3的建议，我已经将OpenRoboCare'));oldreply=target.text
    reply=('【已完成本轮阈值分析，真实视频标注评价待补】感谢审稿人3的建议，我已经在Supplementary Section S12及Tables S32–S33补充检测阈值0.10/0.20/0.30与初始化阈值0.50/0.60/0.70的九组敏感性分析，并同步方法、结果和讨论。采用单独几何参数与随机种子的开发输入，保存最低阈值以下的完整候选记录，固定其余追踪规则，同时报告轮椅覆盖、误报观察、无GT匹配轨迹、身份指标、区域转换和停留误差。检测阈值0.10时，初始化从0.60降至0.50，有效轮椅覆盖均为5/5，但无GT匹配轨迹由6增至12；升至0.70后有效轮椅覆盖为3/5。已解释0.547低于0.60的初始化门槛及降低门槛伴随的误报代价。该开发输入由GT几何与固定候选规则生成，分析用于阈值行为诊断，不作为原九段视频效果改善的证据。原阈值、原视频统计和全部原数值保留；OpenRoboCare继续定位为定性功能展示，真实移动设备、遮挡及区域转换的独立标注评价仍待补充。')
    set_text(target,reply)
    out=io.BytesIO();d.save(out);ro=io.BytesIO();r.save(ro);pres=package_preservation(before,out.getvalue())
    assert [p.text for p in Document(io.BytesIO(rbefore)).paragraphs if p.text!=oldreply]==[p.text for p in r.paragraphs if p.text!=reply]
    assert mp.read_bytes()==before and rp.read_bytes()==rbefore
    # Check both original files are writable before either mutation.
    with mp.open('r+b'),rp.open('r+b'):pass
    mp.write_bytes(out.getvalue());rp.write_bytes(ro.getvalue())
    q.dump(REC/'word_revision.json',dict(temp_dir=str(tmp),changes=changes,review_before=oldreply,review_after=reply,original_hashes={'manuscript':q.sha(tmp/'before_manuscript.bin'),'review':q.sha(tmp/'before_review.bin')},revised_hashes={'manuscript':q.sha(mp),'review':q.sha(rp)},preservation=pres,new_section='S12',new_tables=['S32','S33']))
    print(tmp)

if __name__=='__main__':main()
