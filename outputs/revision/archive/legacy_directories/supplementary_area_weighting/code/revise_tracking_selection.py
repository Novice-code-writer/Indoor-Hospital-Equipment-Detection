"""Scoped one-time in-place manuscript/reply update from verified Q materials."""
from pathlib import Path
from copy import deepcopy
import csv
import hashlib
import io
import json
import re
import tempfile
from zipfile import ZipFile
from docx import Document
from docx.shared import RGBColor, Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

PACKAGE=Path(__file__).resolve().parents[1]
PROJECT=PACKAGE.parent
BASE=PROJECT.parents[1]
RECORDS=PACKAGE/'records/tracking_selection'
MATERIALS=PACKAGE/'materials/tracking_selection'
RED=RGBColor(255,0,0)


def rows(name):
    with (MATERIALS/'tables'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_text(p,text):
    assert not p._p.xpath('.//m:oMath | .//w:drawing | .//w:fldChar | .//w:hyperlink')
    rpr=deepcopy(p.runs[0]._r.rPr) if p.runs and p.runs[0]._r.rPr is not None else None
    for c in list(p._p):
        if c.tag!=qn('w:pPr'):p._p.remove(c)
    run=p.add_run(text)
    if rpr is not None:run._r.insert(0,rpr)
    run.font.color.rgb=RED


def insert_after(p,text):
    node=deepcopy(p._p)
    p._p.addnext(node)
    from docx.text.paragraph import Paragraph
    result=Paragraph(node,p._parent);set_text(result,text)
    return result


def new_para(doc,text,style='Journal Normal',size=None,keep=False):
    p=doc.add_paragraph(style=style)
    p.paragraph_format.keep_with_next=keep
    p.paragraph_format.space_before=Pt(0)
    p.paragraph_format.space_after=Pt(6)
    p.paragraph_format.line_spacing=1
    r=p.add_run(text);r.font.color.rgb=RED
    r.font.name='Calibri'
    r._r.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'宋体')
    if size:r.font.size=Pt(size)
    return p


def table(doc,title,headers,data,widths,note):
    cap=new_para(doc,title,style='Normal',size=10,keep=True)
    cap.paragraph_format.first_line_indent=Inches(0)
    cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for col,width in zip(t.columns,widths):col.width=Inches(width)
    tblpr=t._tbl.tblPr
    layout=OxmlElement('w:tblLayout');layout.set(qn('w:type'),'fixed');tblpr.append(layout)
    borders=OxmlElement('w:tblBorders')
    for edge in ('top','left','bottom','right','insideH','insideV'):
        e=OxmlElement('w:'+edge);e.set(qn('w:val'),'nil');borders.append(e)
    tblpr.append(borders)
    for c,v in zip(t.rows[0].cells,headers):c.text=v
    for row in data:
        for c,v in zip(t.add_row().cells,row):c.text=str(v)
    repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for ri,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr();split=OxmlElement('w:cantSplit');trpr.append(split)
        for ci,cell in enumerate(row.cells):
            cell.width=Inches(widths[ci]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr=cell._tc.get_or_add_tcPr();b=OxmlElement('w:tcBorders')
            margins=OxmlElement('w:tcMar')
            for edge,value in [('top','20'),('bottom','20'),('left','40'),('right','40')]:
                e=OxmlElement('w:'+edge);e.set(qn('w:w'),value);e.set(qn('w:type'),'dxa');margins.append(e)
            tcpr.append(margins)
            if ri>0:tcpr.append(OxmlElement('w:noWrap'))
            for edge in ('top','left','bottom','right'):
                e=OxmlElement('w:'+edge);value='nil';size='0'
                if ri==0 and edge=='top':value='single';size='12'
                if ri==0 and edge=='bottom':value='single';size='8'
                if ri==len(t.rows)-1 and edge=='bottom':value='single';size='12'
                e.set(qn('w:val'),value);e.set(qn('w:sz'),size);e.set(qn('w:color'),'000000');b.append(e)
            tcpr.append(b)
            for p in cell.paragraphs:
                p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                f=p.paragraph_format;f.first_line_indent=Inches(0);f.space_before=Pt(0);f.space_after=Pt(3);f.line_spacing=1
                ind=p._p.get_or_add_pPr().get_or_add_ind()
                for key in ('firstLineChars','firstLine','left','right'):ind.set(qn('w:'+key),'0')
                f.keep_with_next=ri==0 or (len(t.rows)<=7 and ri<len(t.rows)-1)
                for r in p.runs:
                    r.font.name='Times New Roman';r.font.size=Pt(9);r.font.color.rgb=RED;r.font.bold=ri==0
    n=new_para(doc,note,style='Normal',size=9)
    n.paragraph_format.first_line_indent=Inches(0)
    return t


def picture(doc,path,caption):
    p=new_para(doc,'',style='Normal',keep=True);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent=Inches(0)
    p.add_run().add_picture(str(path),width=Inches(6.1))
    c=new_para(doc,caption,style='Normal',size=9)
    c.paragraph_format.first_line_indent=Inches(0)
    c.paragraph_format.keep_together=True


def package_preservation(before,after):
    old=Document(io.BytesIO(before));new=Document(io.BytesIO(after))
    oldmath=old._element.xpath('.//m:oMath')
    # Prefix declarations can change on a new image relationship; compare canonical math trees.
    from lxml import etree
    def clean(e):
        copy=deepcopy(e)
        etree.cleanup_namespaces(copy)
        return etree.tostring(copy,method='c14n',exclusive=True)
    assert [clean(e) for e in old._element.xpath('.//m:oMath')]==[clean(e) for e in new._element.xpath('.//m:oMath')]
    assert len(old.tables)<=len(new.tables)
    for a,b in zip(old.tables,new.tables):assert [[c.text for c in r.cells] for r in a.rows]==[[c.text for c in r.cells] for r in b.rows]
    with ZipFile(io.BytesIO(before)) as za,ZipFile(io.BytesIO(after)) as zb:
        media=[n for n in za.namelist() if n.startswith('word/media/') and not n.endswith('/')]
        assert all(za.read(n)==zb.read(n) for n in media)
    return {'native_math_objects_retained':len(oldmath),'original_tables_retained':len(old.tables),'original_media_retained':len(media)}


def main():
    source=BASE/'翟博明JoVE manuscript.docx';review=BASE/'翟博明 JoVE一修 请于12.19修回.docx'
    before=source.read_bytes();review_before=review.read_bytes()
    d=Document(io.BytesIO(before));r=Document(io.BytesIO(review_before))
    assert not any(p.text.startswith('Supplementary Section S9.') for p in d.paragraphs),'Already applied; inspect records instead of repeating.'
    tmp=Path(tempfile.mkdtemp(prefix='jove_tracking_selection_revision_'))
    (tmp/'before_manuscript.bin').write_bytes(before);(tmp/'before_review.bin').write_bytes(review_before)
    ps=list(d.paragraphs);changes=[]
    def replace(i,text):
        changes.append({'index_before':i,'before':ps[i].text,'after':text});set_text(ps[i],text)
    replace(45,ps[45].text+' Retain A4 as the full-component workflow configuration; assess detector suitability through identity continuity, strict region coverage, event recovery and dwell error rather than the number of architectural components.')
    insert_after(ps[45],'Apply the same candidate filtering, class-separated ByteTrack settings and region rules in the B0-full, A2 and A4 input comparison described in Supplementary Section S9. Preserve the existing A4 candidate stream. Define B0-full and A2 candidate streams from visible GT coordinates and fixed response parameters, with shared temporal and coordinate draws. Report input-conditioned results separately from the independent-image detector metrics.')
    insert_after(ps[80],'In the common candidate-input comparison (Supplementary Section S9), B0-full and A2 inputs use fixed GT-conditioned response rules, while A4 retains the existing detections. IDF1 was 32.11%, 25.51% and 13.49%, respectively; strict region accuracy was 28.65%, 20.66% and 8.09%. The first two input conditions recovered seven and six of 24 region events, compared with three for A4, but each produced 114 false-positive observations compared with 24 for A4. These results describe coverage–false-positive trade-offs under the specified candidate inputs; actual detector ranking requires outputs from the three detector weights.')
    replace(104,'The workflow produces within-clip equipment trajectories and image-region records. A4 was selected to evaluate the full-component configuration. Its test AP50–95 was 17.25%, below A2 at 17.40%, and equipment-specific AP declined for several tracked categories. The candidate-input comparison in Supplementary Section S9 gives higher coverage and event recovery for the B0-full and A2 input conditions, with more false positives. Their GT-conditioned construction limits the comparison to the specified inputs. The present evidence does not establish A4 as the preferred tracking detector; local small-target recall gains require interpretation alongside category AP and downstream coverage.')
    replace(105,'Critical operations are preserving the image split and class mapping, restoring box coordinates, resetting category-specific trackers and freezing region polygons before inference. Record detection thresholds, trajectory lifecycle settings and event-adjacency rules with each output. Supplementary Sections S1–S5 and S9 report weighting, background, augmentation, component and candidate-input diagnostics, with their inputs and interpretation scopes.')
    replace(106,ps[106].text+' Supplementary Table S22 separates candidate matches, returned-track matches and correct region assignments under a common denominator.')
    replace(312,'Table 3 reports the submitted aggregate detector metrics. Table 4 and Supplementary Table S16 describe equipment-specific and scale-specific behavior. The existing detector-generated tracking and region experiments evaluate A4. Supplementary Section S9 adds a common candidate-input comparison for B0-full, A2 and A4; the first two candidate streams depend on GT geometry and fixed response rules.')
    replace(313,ps[313].text+' Supplementary Section S9 evaluates the resulting selection criteria under fixed candidate-input conditions.')
    replace(325,ps[325].text.replace('stage-wise diagnostic outputs are needed to separate detector, threshold, initialization, and association losses.','Supplementary Table S22 reports stage-wise candidate, track and region matches to distinguish observation losses under the fixed processing rules.'))

    head=new_para(d,'Supplementary Section S9. Detector selection and common candidate-input comparison',style='Heading 2',keep=True)
    head.paragraph_format.page_break_before=True
    new_para(d,'The comparison uses the same six controlled sequences, 1,080 frames, 12 identities, 2,115 visible GT boxes and 2,160 latent-presence records as the existing tracking evaluation. Seven trajectories are hospital beds and five are wheelchairs. The same-class crossing sequence contains two beds. A4 candidates are preserved byte for byte from the existing controlled-sequence record. B0-full and A2 candidates are constructed from visible GT coordinates and fixed response parameters; their names identify input conditions rather than outputs obtained by running their detector weights. The original independent-image AP values remain unchanged.')
    new_para(d,'Use seed 20261216 and 20-frame blocks. B0-full bed/wheelchair block-retention probabilities are 0.50/0.24, within-block frame retention is 0.94, and coordinate perturbation scale is 0.025 of the corresponding box dimension. A2 values are 0.38/0.16, 0.92 and 0.035, respectively. Both inputs share block-retention draws, confidence draws and per-target coordinate draws. Candidate confidence is 0.45 plus 0.40 times the block confidence draw. Each stream receives the same 120 background candidates across six sequences. These response settings are fixed independently of the reported AP values; no search for a preferred metric ranking is performed.')
    new_para(d,'Apply confidence ≥0.10, same-class NMS IoU 0.70 and max_det 100 to every input. Run the same Ultralytics v8.3.0 ByteTrack classes with NumPy box inputs and a threshold-limited SciPy assignment adapter. Reset class-specific pools for each sequence. High/low/new-track thresholds are 0.50/0.10/0.60, matching threshold 0.80 and score fusion is enabled. The track_buffer parameter of 30 gives a 15-frame lost-track lifetime at 15 FPS. The adapter retains the official state, lifecycle and Kalman classes. Candidate generation is separate from this common tracking implementation.')
    new_para(d,'Evaluate identity metrics using the existing TrackEval implementation. Report IDF1, HOTA, MOTA, false positives, false negatives and identity switches in Supplementary Table S20. Match same-class visible observations at IoU ≥0.50 for coverage and spatial diagnostics. Use the existing region point, normalized x boundaries 0.40/0.60 and five-frame event tolerance. The 24 true transitions and 36 identity–region cells remain fixed. Supplementary Table S21 reports both matched-observation coverage and all-GT spatial metrics.')
    pooled=rows('Q2_pooled_metrics.csv')
    f=lambda r,k:float(r[k])
    table(d,'Supplementary Table S20. Tracking metrics under common candidate-input conditions.',
          ['Input','IDF1','HOTA','MOTA','FP','FN','IDSW'],
          [[a['model'],f"{f(a,'IDF1'):.2f}",f"{f(a,'HOTA'):.2f}",f"{f(a,'MOTA'):.2f}",a['FP'],a['FN'],a['IDSW']] for a in pooled],
          [.80,.80,.80,.80,.80,.80,.80],
          'IDF1, HOTA and MOTA are percentages; FP, FN and IDSW are counts. All inputs use the same sequences and tracking settings. B0-full/A2 use GT-conditioned candidate rules; A4 uses the unchanged existing candidate stream.')
    table(d,'Supplementary Table S21. Coverage, region events and dwell-time error.',
          ['Input','Tracks','Matched boxes','Strict RA','Event precision','Event recall','Full MAE','Visible MAE'],
          [[a['model'],f"{a['matched_GT_tracks']}/12",f"{a['matched_GT_boxes']}/2115",f"{100*f(a,'Region_Accuracy_all_GT'):.2f}",f"{100*f(a,'Region_Switch_Precision'):.2f}",f"{100*f(a,'Region_Switch_Accuracy'):.2f}",f"{f(a,'Dwell_time_MAE_seconds'):.3f}",f"{f(a,'Visible_dwell_time_MAE_seconds'):.3f}"] for a in pooled],
          [.70,.55,.90,.65,.80,.80,.65,.65],
          'Tracks counts GT identities matched at least once; full trajectory continuity is not implied. Strict RA and event metrics are percentages. Strict RA uses 2,115 visible GT boxes; event recall uses 24 GT transitions. Full/Visible MAE are seconds averaged over 36 identity–region cells.')
    new_para(d,'B0-full, A2 and A4 input conditions returned IDF1 of 32.11%, 25.51% and 13.49%, respectively, with HOTA of 23.82%, 17.13% and 16.64% (Supplementary Table S20; Supplementary Figure S8). They matched 611, 444 and 173 visible observations. Strict region accuracy was 28.65%, 20.66% and 8.09%; event recovery was seven, six and three of 24 transitions. Event precision was 70.00%, 60.00% and 100.00%, respectively. A4 precision therefore describes three returned events, while its event recall was 12.50%.')
    new_para(d,'Full-GT dwell MAE was 3.156, 3.369 and 3.674 s for B0-full, A2 and A4 input conditions, respectively. Relative to the 4.000-s zero-observation reference, error reductions were 0.844, 0.631 and 0.326 s. Visible-GT errors were 3.072, 3.285 and 3.591 s. One-to-one identity mapping determines the predicted durations; unmatched identities and discarded fragments do not contribute their full duration as additional occupancy error. Region-wide occupancy accuracy requires a separate evaluation.')
    stage=[a for a in rows('Q5_stage_counts.csv') if a['sequence']=='ALL']
    table(d,'Supplementary Table S22. Candidate, track and region observation counts.',
          ['Input','Candidate TP','Candidate FP','Track TP','Track FP','Correct region','Lost matches'],
          [[a['model'],a['candidate_TP'],a['candidate_FP'],a['tracker_TP'],a['tracker_FP'],a['region_correct'],a['candidate_only_GT']] for a in stage],
          [.80,.80,.80,.80,.80,.80,.80],
          'Counts use same-class IoU ≥0.50 and a fixed denominator of 2,115 visible GT observations. Lost matches counts GT observations matched at candidate stage but unmatched at returned-track stage. Tracker-only GT matches were zero in all three conditions.')
    new_para(d,'Candidate matches were 811, 629 and 629, while returned-track matches were 611, 444 and 173 for B0-full, A2 and A4 inputs, respectively (Supplementary Table S22; Supplementary Figure S9). The corresponding candidate-to-track losses were 200, 185 and 456 observations. Returned-track FP counts were 114, 114 and 24. A4 therefore suppresses more returned observations under the fixed rules, with lower coverage. The stage counts aggregate confidence filtering, initialization, confirmation and association behavior; they do not isolate a single causal contribution.')
    seq=rows('Q3_sequence_metrics.csv')
    table(d,'Supplementary Table S23. Sequence-specific tracking and region results.',
          ['Input','Sequence','IDF1','HOTA','Strict RA','Event recall','Full MAE'],
          [[a['model'],a['sequence'],f"{f(a,'IDF1'):.2f}",f"{f(a,'HOTA'):.2f}",f"{100*f(a,'Region_Accuracy_all_GT'):.2f}",f"{100*f(a,'Region_Switch_Accuracy'):.2f}",f"{f(a,'Dwell_time_MAE_seconds'):.3f}"] for a in seq],
          [.80,.70,.80,.80,.80,.90,.80],
          'IDF1, HOTA, strict RA and event recall are percentages; Full MAE is seconds. S01–S06 denote translation, scale variation, partial occlusion, short disappearance, re-entry and same-class crossing. Each sequence has 180 frames; visible-GT counts follow Supplementary Table S14. Results are paired by sequence, without treating correlated frames as independent replicates.')
    cls=[a for a in rows('Q4_class_metrics.csv') if a['sequence']=='ALL']
    table(d,'Supplementary Table S24. Hospital-bed and wheelchair results by input condition.',
          ['Input','Class','GT boxes','IDF1','HOTA','Matched boxes','Strict RA','Event recall'],
          [[a['model'],'Bed' if a['class_id']=='21' else 'Wheelchair',a['GT_boxes'],f"{f(a,'IDF1'):.2f}",f"{f(a,'HOTA'):.2f}",a['matched_GT_boxes'],f"{100*f(a,'Region_Accuracy_all_GT'):.2f}",f"{100*f(a,'Region_Switch_Accuracy'):.2f}"] for a in cls],
          [.70,.80,.65,.65,.65,.80,.75,.80],
          'IDF1, HOTA, strict RA and event recall are percentages. Class-specific GT counts sum to 2,115. The controlled dataset contains seven bed trajectories and five wheelchair trajectories; these counts differ from the independent-image test split.')
    new_para(d,'The six paired sequence results and equipment-specific results are reported in Supplementary Tables S23 and S24. Replayed A4 results matched the existing entries for identity metrics, false positives and false negatives, matched-box counts, region events and dwell error. The common implementation therefore preserves the existing A4 result while extending the candidate-input comparison.')
    new_para(d,'Detector selection should consider identity continuity, strict region coverage, event recovery and dwell error together with false positives. The input-conditioned comparison gives higher coverage for B0-full and A2 rules, while A4 returns fewer false-positive observations. These results do not establish the ranking of the trained detectors because B0-full and A2 candidates are conditioned on GT geometry. A4 remains the evaluated full-component workflow configuration. Its application-level superiority requires all three detector weights to generate candidates on the same frozen videos. Repeated training-source appearances and correlated controlled sequences restrict conclusions about unseen hospital equipment.')
    picture(d,MATERIALS/'figures/Q1_tracking_and_region.png','Supplementary Figure S8. Common candidate-input tracking and region comparison. (a) Identity F1; (b) HOTA; (c) strict region accuracy over 2,115 visible GT observations. B0-full and A2 use fixed GT-conditioned response inputs; A4 uses the unchanged existing candidates. All three inputs share tracking and region rules.')
    picture(d,MATERIALS/'figures/Q2_stages_and_dwell.png','Supplementary Figure S9. Observation coverage and dwell error under common processing rules. (a) Candidate matches, returned-track matches and correct region assignments, each divided by 2,115 visible GT observations. (b) Full-GT and Visible-GT dwell MAE over 36 identity–region cells. The dotted line denotes the 4.000-s Full-GT zero-observation reference. Input conditions follow Supplementary Section S9.')

    reply=next(p for p in r.paragraphs if p.text.startswith('【部分修改，尚未解决】感谢审稿人3的建议，我已经明确A4仅是现有跟踪实验'))
    oldreply=reply.text
    newreply='【已完成本轮模板修改】感谢审稿人3的建议，我已经明确A4用于评价完整组件配置下的检测、追踪与区域记录流程，未将其表述为已证实的最佳追踪检测器。原有A2与A4总体指标、五类设备AP及病床和轮椅下降结果全部保留。新增Supplementary Section S9、Tables S20–S24及Figures S8–S9，在同一六组序列、ByteTrack参数、区域规则和评价分母下补充三组候选输入比较。B0-full与A2采用固定GT条件响应输入，A4沿用既有候选；三组IDF1分别为32.11%、25.51%和13.49%，严格区域准确率分别为28.65%、20.66%和8.09%，事件恢复分别为7/24、6/24和3/24；A4误报24个，其他两组各114个。正文Protocol、Results与Discussion同步说明输入依赖、覆盖率与误报取舍及A4选择依据，A4回放与原记录逐项一致。新增结果用于输入条件分析，真实三检测器优劣仍需三组权重在相同视频上的检测输出验证，未将候选输入比较写作三权重实测完成。'
    set_text(reply,newreply)
    after=io.BytesIO();d.save(after);review_after=io.BytesIO();r.save(review_after)
    preservation=package_preservation(before,after.getvalue())
    # Preserve all original reference entries and unedited review paragraphs verbatim.
    olddoc=Document(io.BytesIO(before));newdoc=Document(io.BytesIO(after.getvalue()))
    oldrefs=[p.text for p in olddoc.paragraphs if re.match(r'^\d+\.\s',p.text)]
    newrefs=[p.text for p in newdoc.paragraphs if re.match(r'^\d+\.\s',p.text)]
    assert oldrefs==newrefs
    assert [p.text for p in Document(io.BytesIO(review_before)).paragraphs if p.text!=oldreply]==[p.text for p in r.paragraphs if p.text!=newreply]
    # Original paragraphs remain in order; only enumerated replacements and insertions differ.
    modified={c['before'] for c in changes};newtexts=[p.text for p in newdoc.paragraphs]
    assert all(p.text in newtexts for p in olddoc.paragraphs if p.text not in modified)
    expected=[('S20','S20'),('S21','S21'),('S22','S22'),('S23','S23'),('S24','S24')]
    assert all(sum(p.text.startswith('Supplementary Table '+a+'.') for p in newdoc.paragraphs)==1 for a,b in expected)
    # Prevent overwriting a file that changed while the edits were prepared.
    assert source.read_bytes()==before and review.read_bytes()==review_before
    source.write_bytes(after.getvalue());review.write_bytes(review_after.getvalue())
    log={'temp_dir':str(tmp),'changed_paragraphs':changes,'review_reply_before':oldreply,'review_reply_after':newreply,
         'preservation':preservation,'reference_entries_retained':len(oldrefs),
         'new_tables':5,'new_figures':2,'new_section':'S9','source_input_data_unchanged':True,
         'original_hashes':{'manuscript':hashlib.sha256(before).hexdigest(),'review':hashlib.sha256(review_before).hexdigest()},
         'revised_hashes':{'manuscript':digest(source),'review':digest(review)}}
    (RECORDS/'word_revision.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8')
    (tmp/'paths.json').write_text(json.dumps({'manuscript':str(source),'review':str(review),'temp_dir':str(tmp)},ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'temp_dir':str(tmp),'preservation':preservation,'tables':len(newdoc.tables),'references':len(oldrefs)},ensure_ascii=False))


if __name__=='__main__':main()
