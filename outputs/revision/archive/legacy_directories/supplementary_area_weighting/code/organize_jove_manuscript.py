"""Consolidate original manuscript; archive removed appendix without losing data."""
from pathlib import Path
from copy import deepcopy
from zipfile import ZipFile,ZIP_DEFLATED
import io,json,os,re,csv,html,shutil
from lxml import etree as E
from docx import Document
from docx.shared import RGBColor
from docx.oxml.ns import qn
from revise_tracking_selection import set_text,new_para
from dataset_reliability import PROJECT,PACKAGE,load,read,write,dump,sha

REC=PACKAGE/'records/jove_consolidation'
SUB=PROJECT/'jove_submission'
TMP=Path(r'C:\Users\wenq\AppData\Local\Temp\jove_cleanup_a9bje9r2')
BASE=PROJECT.parents[1]
MP=BASE/'翟博明JoVE manuscript.docx';RP=BASE/'翟博明 JoVE一修 请于12.19修回.docx'

def mm(e):
    tag=E.QName(e).localname;c=list(e)
    if tag.endswith('Pr'):return ''
    if tag=='t':return '<mi>'+html.escape(e.text or '')+'</mi>'
    s=''.join(mm(x) for x in c)
    op={'f':'mfrac','sSub':'msub','sSup':'msup','sSubSup':'msubsup','rad':'msqrt'}
    if tag in op:
        kids=[x for x in c if not E.QName(x).localname.endswith('Pr')]
        if tag=='rad':kids=[x for x in kids if E.QName(x).localname=='e']
        return '<'+op[tag]+'>'+''.join('<mrow>'+mm(x)+'</mrow>' for x in kids)+'</'+op[tag]+'>'
    if tag=='d':return '<mrow><mo>(</mo>'+s+'<mo>)</mo></mrow>'
    if tag=='eqArr':return '<mtable>'+''.join('<mtr><mtd>'+mm(x)+'</mtd></mtr>' for x in c if E.QName(x).localname=='e')+'</mtable>'
    return s

def archive(before,d,start):
    REC.mkdir(parents=True,exist_ok=True);SUB.mkdir(parents=True,exist_ok=True)
    body=list(d._element.body);first=d.paragraphs[start]._p;idx=body.index(first)
    nodes=[deepcopy(x) for x in body[idx:] if x.tag!=qn('w:sectPr')]
    wrapper=E.Element('archivedAppendix',nsmap=d._element.nsmap)
    for x in nodes:wrapper.append(deepcopy(x))
    contents=['<!doctype html><html><meta charset="utf-8"><title>Archived supplementary content</title><style>body{font:16px Arial;max-width:1100px;margin:40px auto;line-height:1.45}table{border-collapse:collapse;width:100%;margin:16px 0}td{border:1px solid #ccc;padding:5px}img{max-width:100%}math{font-size:110%}</style><body>']
    with ZipFile(io.BytesIO(before)) as z:
        def para(p):
            out=[]
            for child in p:
                tag=E.QName(child).localname
                if tag in ['oMath','oMathPara']:out.append('<math xmlns="http://www.w3.org/1998/Math/MathML">'+mm(child)+'</math>')
                elif tag!='pPr':out.append(html.escape(''.join(x.text or '' for x in child.iter(qn('w:t')))))
            for img in p.iter(qn('a:blip')):
                rid=img.get(qn('r:embed'));target=d.part.rels[rid].target_ref
                out.append('<img src="'+html.escape(target)+'">')
            return '<p>'+''.join(out)+'</p>'
        for x in nodes:
            if x.tag==qn('w:p'):contents.append(para(x))
            elif x.tag==qn('w:tbl'):
                contents.append('<table>')
                for row in x.findall(qn('w:tr')):
                    contents.append('<tr>'+''.join('<td>'+''.join(para(p) for p in cell.findall(qn('w:p')))+'</td>' for cell in row.findall(qn('w:tc')))+'</tr>')
                contents.append('</table>')
        contents.append('</body></html>')
        with ZipFile(REC/'appendix_archive.zip','w',ZIP_DEFLATED) as out:
            out.writestr('removed_content.xml',E.tostring(wrapper,encoding='UTF-8',xml_declaration=True))
            out.writestr('index.html',''.join(contents))
            out.writestr('README.txt','Archived pre-consolidation appendix. index.html provides a reading view. removed_content.xml preserves every original OOXML block and editable OMML formula. Old S1–S16/S1–S44 labels identify archival locations only. Existing code, records and materials remain in their original package paths. \n')
            for name in z.namelist():
                if name.startswith('word/media/') and not name.endswith('/'):out.writestr(name[5:],z.read(name))
    dump(REC/'removed_paragraphs.json',[dict(index=i,text=p.text) for i,p in enumerate(d.paragraphs) if i>=start])
    dump(REC/'removed_tables.json',[[[c.text for c in row.cells] for row in t.rows] for t in d.tables])
    return nodes

def prepare_tables(d):
    items=[]
    for num,source in [(1,'table_01.csv'),(2,'table_03.csv'),(3,'table_06.csv'),(4,'table_07.csv'),(5,'table_10.csv'),(6,'table_11.csv')]:
        p=PROJECT/'data/paper_tables'/source
        with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
        if num==2:
            # Correct protocol metadata against the retained manuscript/full-pool manifest.
            assert rows[1]==['Train images','1546','1546','1546'];rows[1][1]='3091'
        items.append(dict(id=f'Table_{num}',folder='main_tables',source=p.relative_to(PROJECT).as_posix(),rows=rows))
    for num,source in [(1,'table_02.csv'),(2,'table_04.csv'),(3,'table_05.csv'),(4,'table_08.csv'),(5,'table_09.csv'),(7,'table_13.csv')]:
        p=PROJECT/'data/paper_tables'/source
        with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
        items.append(dict(id=f'Table_S{num}',folder='supplementary_tables',source=p.relative_to(PROJECT).as_posix(),rows=rows))
    p=PACKAGE/'materials/region_boundary/tables/B5_S18_output_statistics.csv'
    with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
    items.append(dict(id='Table_S6',folder='supplementary_tables',source=p.relative_to(PROJECT).as_posix(),rows=rows))
    rows=[['Split','Metric','A2 replay (%)','A4 replay (%)','A4 minus A2 (pp)','95% lower (pp)','95% upper (pp)','Replicates']]
    for x in read(PACKAGE/'materials/dataset_reliability/tables/R4_paired_bootstrap.csv'):
        rows.append([x['split'],'AP50' if x['metric']=='AP50' else 'AP50–95',x['A2'],x['A4'],x['delta_A4_minus_A2_pp'],x['CI_low_pp'],x['CI_high_pp'],x['replicates']])
    items.append(dict(id='Table_S8',folder='supplementary_tables',source='supplementary_area_weighting/materials/dataset_reliability/tables/R4_paired_bootstrap.csv',rows=rows))
    dump(REC/'table_exports.json',items)
    for folder in ['main_figures','main_tables','supplementary_figures','supplementary_tables','supplemental_files']:(SUB/folder).mkdir(parents=True,exist_ok=True)
    for num,p in [(1,PROJECT/'paper_reference/image1.png'),(2,PROJECT/'outputs/figures/class_ap.png'),(3,PROJECT/'outputs/figures/controlled_tracking.png'),(4,PROJECT/'paper_reference/image6.png'),(5,PROJECT/'outputs/figures/deployment.png')]:shutil.copyfile(p,SUB/f'main_figures/Figure_{num}.png')
    for num,name in [(1,'size_recall.png'),(2,'fixed_cases.png')]:shutil.copyfile(PROJECT/'outputs/figures'/name,SUB/f'supplementary_figures/Figure_S{num}.png')
    return items

def main():
    before=MP.read_bytes();rbefore=RP.read_bytes();(TMP/'before_manuscript.bin').write_bytes(before);(TMP/'before_review.bin').write_bytes(rbefore)
    d=Document(io.BytesIO(before));r=Document(io.BytesIO(rbefore));ps=list(d.paragraphs)
    assert ps[168].text=='SUPPLEMENTARY MATERIAL' and len(d.tables)==38
    archive(before,d,168);items=prepare_tables(d)
    changes=[]
    def replace(i,text):
        assert not ps[i]._p.xpath('.//m:oMath')
        changes.append(dict(index=i,before=ps[i].text,after=text));set_text(ps[i],text)
    def remove(i):changes.append(dict(index=i,before=ps[i].text,after=None));ps[i]._p.getparent().remove(ps[i]._p)
    def tail(i,old,new):
        p=ps[i];assert old in p.text
        # Preserve citation runs and their superscript formatting.
        before_text=p.text;offset=before_text.index(old);end=offset+len(old);pos=0;inserted=False
        for run in p.runs:
            text=run.text;a=pos;b=pos+len(text);pos=b
            if b<=offset or a>=end:continue
            left=text[:max(0,offset-a)];right=text[min(len(text),end-a):]
            run.text=left+(new if not inserted else '')+right;run.font.color.rgb=RGBColor(255,0,0);inserted=True
        assert p.text==before_text.replace(old,new,1)
        changes.append(dict(index=i,before=before_text,after=p.text))
    replace(21,'Patients + Equipment in Hospital contains 4,415 images: 3,091 training, 882 validation and 442 test images, with 36,383, 10,195 and 5,259 valid boxes after removal of zero-area annotations. Select 1,546 training images and 18,203 boxes with seed 42 by iterative multilabel stratification and class-coverage repair. A2 and A4 share this subset; B0-full uses the full training pool as a reference. Preserve validation/test membership and all 58 output indices. Training and selected training contain 56 GT-present classes. Validation and test each contain 57; their absent classes are hs (22) and tv (50), respectively. Macro mAP averages GT-present classes, assigning zero AP to represented classes without detections and excluding classes without GT. Supplemental File 1 retains split identities, class counts and archived hashes.')
    replace(23,'Analyze hospital beds, bedside monitors, infusion pumps, ventilators and wheelchairs separately (Table S1). Use the six controlled conditions in Table S2 for identity and region evaluation, and the fixed OpenRoboCare windows in Table S3 for qualitative functional inspection.')
    replace(25,'Compare B0-full (YOLOv8n), A2 (P2 and bidirectional fusion), and A4 (A2 with attention and area weighting) as grouped detector configurations. Interpret adjacent differences as combined configuration effects.')
    tail(27,'; Supplementary Section S6 gives the calculations.','.')
    tail(29,'; Supplementary Section S5 compares their separate response switches.','.')
    replace(34,'Set area gain to 1 and stability term to 10⁻⁶. A single valid target receives unit weight; batch size 1 denotes one image containing one or more targets. Background locations retain unit classification weights. Area-based weighting depends on relative target size; its independent contribution requires a complete-detector loss-only comparison.')
    replace(44,'Initialize independent bed and wheelchair tracker pools for every clip. Restore detection coordinates, derive timestamps from frame index and source frame rate, and pass class, box and score to the tracker. Maintain a constant-velocity Kalman state comprising box center, aspect ratio, height and their velocities.')
    remove(46)
    replace(58,'Save frame index, timestamp, class, track key, box, representative point and region. Count controlled transitions only across consecutive frames of the same returned track. Nursing-video summaries use successive valid returns; missing intervals leave transition time unresolved. Freeze polygon order and the boundary-point rule. Examine label changes against box position before interpreting them as movement; Supplemental File 1 records fixed-output boundary checks.')
    replace(61,'Generate six controlled conditions from training-partition equipment crops and backgrounds: translation, scale change, partial occlusion, disappearance, re-entry and crossing. Each sequence has 180 frames at 15 FPS, two identities and 640×480 pixels; together they contain 12 trajectories, 2,115 visible boxes and 2,160 latent-presence records (Table S2). Retain visible-box GT separately from latent presence. Four equipment appearances and one background recur across conditions, restricting conclusions to these source appearances and motion patterns.')
    replace(62,'Use TrackEval for identity F1 (IDF1), Higher Order Tracking Accuracy (HOTA) and Multiple Object Tracking Accuracy (MOTA). Match same-class visible boxes one to one at IoU ≥0.5. IDF1 summarizes identity precision and recall; HOTA combines detection accuracy (DetA) and association accuracy (AssA) over its IoU thresholds. MOTA subtracts normalized false negatives, false positives and identity switches from one. Calculate conditional region accuracy over matched pairs and strict region accuracy over all visible GT. Recover an event only when identity, source/destination regions and transition time agree within five frames; report event precision and recall. Count visible-target match–miss–rematch episodes as the custom fragmentation diagnostic.')
    replace(63,'Calculate Full-GT and Visible-GT dwell MAE over 36 identity–region pairs using latent-presence and visible-box references, respectively. Map predicted and true identities one to one by their matched observations within each sequence. Assign zero duration to unmatched true identities and retain separate predicted fragments. Average absolute duration errors equally across the identity–region pairs. Unmatched predicted identities are outside this identity-linked MAE; report false-positive observations separately. Use zero-observation references of 4.000 s and 3.917 s for the two dwell definitions.')
    replace(64,'Use frozen A4 weights and predefined tracking thresholds. Maintain separate category pools and freeze polygons before prediction. The short-test continuation criterion requires wheelchair detections and at least 15 consecutive returned observations for both tracked classes. Retain failed 200-frame tests and analyze GoPro full clips separately from Camera2 short tests.')
    replace(65,'Process the fixed OpenRoboCare windows in Table S3. Save predicted track counts, consecutive-return length, frame coverage, cumulative track-observation time, label changes and maximum wheelchair score. Interpret these as returned-output statistics; equipment-identity and region-event GT are unavailable for these clips.')
    remove(69)
    replace(72,'Table 3 reports aggregate validation and independent-test metrics. A2 test mAP@0.5/mAP@0.5:0.95 is 29.98%/17.40%, and A4 is 29.69%/17.25%. A4 precision/recall is 37.63%/33.17%, compared with A2 at 40.10%/31.62%. In a secondary coordinate replay, 1,000 paired image-bootstrap draws give a test AP50–95 difference of −0.131 percentage points for A4 minus A2, with a 95% percentile interval of [−0.990, 0.942] (Table S8). The largest point-replay offset from the archived AP is 0.0180 percentage points. The interval concerns fixed-checkpoint image sampling; training-seed and training-size variation remain unevaluated.')
    replace(76,'Small-monitor fixed-threshold recall was 75.97% for A4 and 62.99% for the baseline; small-pump recall was 55.00% and 45.00%. These local coverage gains accompany lower A4 AP50–95 in all five equipment categories. Figure S1 and Table S4 retain category–scale denominators; Figure S2 and Table S5 show the fixed-sample overlap diagnostics.')
    remove(77)
    replace(79,'Table 5 and Figure 3 compare Oracle GT-box input with A4 end-to-end input under the six controlled conditions. Oracle ByteTrack achieved IDF1 96.71%, HOTA 98.25% and MOTA 99.91%, with one identity switch. End-to-end IDF1, HOTA and MOTA were 13.49%, 16.64% and 7.00%. Only two of 12 true trajectories and 173 of 2,115 visible boxes were matched. These results concern the repeated source appearances and specified controlled conditions.')
    tail(80,' (Supplementary Table S27)','')
    replace(82,'Full-GT dwell MAE was 0.213 s for Oracle ByteTrack and 3.674 s for end-to-end ByteTrack; Visible-GT values were 0.130 and 3.591 s. The end-to-end errors improve zero-observation references of 4.000 and 3.917 s by approximately 0.326 s. Sparse coverage therefore accounts for much of the apparent proximity to the zero-observation reference (Table 6).')
    remove(83)
    replace(85,'OpenRoboCare nursing demonstration footage provides qualitative functional inspection of frozen A4 under different views. Device identity, region-event and precise dwell-time annotations are unavailable. Figure 4 and Table S6 describe predicted outputs and failure cases.')
    replace(87,'No Camera2 window formed a valid wheelchair trajectory. The maximum wheelchair candidate score was 0.547 in OT11 Task 9, below the 0.60 new-track threshold (Figure 4d). A lower threshold requires false-positive evaluation. The 90 reported region-label changes comprise 83 consecutive-frame and seven gap-spanning changes, all between Bed Zone and Outside. Box fluctuations and image-perimeter boundaries affect these labels; fixed-output boundary checks in Supplemental File 1 describe sensitivity without establishing physical region accuracy.')
    tail(89,'accuracy and speed are reported for all configurations.','accuracy and speed are reported for all configurations (Table S7 and Figure 5).')
    replace(107,'The workflow produces within-clip equipment trajectories and image-region records. A4 evaluates the full-component configuration. Its test AP50–95 was 17.25%, compared with A2 at 17.40%, and equipment-specific AP declined for several tracked categories. The evidence supports evaluating category AP, fixed-threshold recall and downstream observation coverage together. A4 suitability for a particular tracking task requires its corresponding category and video evaluation.')
    replace(108,'Critical operations are preserving split membership and class mapping, restoring box coordinates, resetting category-specific trackers and freezing region polygons. The high-resolution branch, cross-scale fusion, attention and area weighting form grouped configurations, restricting attribution to individual components. The batch-mean area rule changes relative foreground contributions, while object difficulty also depends on prediction error. Independent loss and architectural effects require complete-detector controlled comparisons.')
    replace(109,'The controlled comparison identifies an observation-coverage limitation: ByteTrack IDF1 changed from 96.71% with GT boxes to 13.49% with A4 detections. Logged A4 stages matched 629 visible GT observations at candidate input, 176 after update or initialization and 173 after confirmation (Supplemental File 1). These snapshots describe observed losses without isolating causal contributions. The wheelchair maximum score of 0.547 in the nursing-window example lies below the 0.60 initialization threshold. Annotated moving-equipment video and false-positive evaluation are required to assess threshold changes.')
    # Preserve the existing 49th citation in the main discussion after citations 1–48.
    p=ps[111];p.add_run(' Hospital-asset pipelines also examine GAN inpainting with YOLOv8 for occluded equipment').font.color.rgb=RGBColor(255,0,0)
    run=p.add_run('49');run.font.superscript=True;run.font.color.rgb=RGBColor(255,0,0)
    p.add_run('; comparative ranking requires matched training data and measured pipeline costs.').font.color.rgb=RGBColor(255,0,0)
    changes.append(dict(index=111,before=Document(io.BytesIO(before)).paragraphs[111].text,after=p.text))
    # Remove the complete appendix only after preserving all original XML/tables/media.
    body=d._element.body;first=ps[168]._p;children=list(body);cut=children.index(first)
    for node in children[cut:]:
        if node.tag!=qn('w:sectPr'):body.remove(node)
    # JoVE uses numbered, actionable protocol sections. Keep native math runs intact.
    groups=[(18,24),(24,42),(42,48),(48,59),(59,70)]
    removed={46,69}
    for n,(start,end) in enumerate(groups,1):
        p=ps[start];run=p.add_run();run.text=f'{n}. ';run.font.color.rgb=RGBColor(255,0,0);p._p.insert(1 if p._p.pPr is not None else 0,run._r)
        step=0
        for i in range(start+1,end):
            if i in removed or not ps[i].text.strip() or ps[i]._p.xpath('.//m:oMath'):continue
            step+=1;p=ps[i];run=p.add_run(f'{n}.{step}. ');run.font.color.rgb=RGBColor(255,0,0);p._p.insert(1 if p._p.pPr is not None else 0,run._r)
    # Legends remain in the main document; figures and tables are exported separately.
    anchor=ps[105]
    def legend(text,heading=False):
        nonlocal anchor
        p=new_para(d,text,style='Heading 2' if heading else 'Normal',size=None if heading else 10,keep=heading)
        anchor._p.addnext(p._p);anchor=p
    legend('SUPPLEMENTARY FIGURE AND TABLE LEGENDS',True)
    for old_prefix,new_prefix in [('Supplementary Figure S6.','Figure S1.'),('Supplementary Figure S7.','Figure S2.')]:
        oldp=next(p for p in Document(io.BytesIO(before)).paragraphs if p.text.startswith(old_prefix))
        legend(oldp.text.replace(old_prefix,new_prefix,1))
    texts={1:'Valid GT box counts for five equipment categories. Class ID is the original source index. Counts refer to annotated instances in selected training, validation and test partitions. The test wheelchair denominator is three.',2:'Controlled sequence conditions and GT counts. Six sequences contain 12 identities, 2,115 visible boxes and 2,160 latent-presence records. Each sequence has 180 frames at 15 FPS and 640×480 pixels; fully hidden targets are excluded from visible GT.',3:'Fixed OpenRoboCare analysis windows. GP denotes GoPro and C2 Camera2. OT/task labels identify source sessions. Window bounds are source-video seconds, processed frames are counts and FPS is the source frame rate. Camera2 entries process the first 200 frames.',4:'Independent-test recall by category and relative-area stratum. Small is area ≤1%, Medium >1% and ≤5%, and Large >5% of original-image area. Matching uses confidence ≥0.25, same-class IoU ≥0.5 and one-to-one assignment. Recall is a percentage; N/A denotes zero GT.',5:'Fixed independent-test overlap diagnostics. Cases Q01–Q05 use identical crops across models. Area share is GT box area as a percentage of original-image area; the 0.752% case is the bedside monitor. IoU is maximum same-class overlap at confidence ≥0.25; zero denotes no overlapping candidate.',6:'Qualitative nursing demonstration output statistics. Frames, bed tracks, bed-run length and switches are counts. Coverage is returned-frame percentage; cumulative track-observation time is seconds and adds returned track–frame observations. Wheel max conf. is the maximum wheelchair score. Switches use successive valid returns; these statistics lack equipment-identity and region-event GT.',7:'Single-run processing throughput, latency and complete-validation AP. Det, Track and E2E denote detection, association and end-to-end throughput in FPS. Mean/P50/P95 latency is milliseconds. AP50 and AP50–95 are percentages. Runs share the fixed 200-frame input; FP32/FP16 dates differ. Each configuration has one timing run.',8:'Paired fixed-checkpoint image-bootstrap AP differences. AP values are percentages, differences and interval endpoints are percentage points. Each partition uses 1,000 shared image draws across A2/A4. Macro AP uses classes with GT in each draw. The secondary coordinate replay differs from archived AP by at most 0.0180 percentage points; primary Table 3 values are retained. Intervals exclude training-run variability.'}
    for n,text in texts.items():legend(f'Table S{n}. '+text)
    legend('Supplemental File 1. Dataset and evaluation records. Selected-split identities, class mapping, archived source hashes, controlled sequence and nursing-window definitions, A4 stage counts, fixed-output boundary checks and paired image-bootstrap records. Analysis code and its dependency specifications accompany the records; access to the original images and archived detector predictions follows their respective sources.')
    # Reconcile replies with current locations; do not turn archived exercises into completed experiments.
    replies={
      33:'【已整理答复】感谢编辑的建议，我已经保留图1–5及补充图S1–S2的独立图文件，图注集中在主稿，说明分图、缩写、单位、匹配规则与评价范围。原补充图S6/S7现为S1/S2，其余辅助计算图移至外部归档。',
      37:'【已整理答复】感谢编辑的建议，我已经保留主表1–6及补充表S1–S8的独立XLSX文件，主稿仅保留题注和必要引用。原补充表S13–S19依次调整为S1–S7，固定预测配对分析为S8；原表数据保留。表2中B0-full训练图像数按正文全训练池说明列为3,091，原CSV中的1,546另保存在归档并记录差异。',
      41:'【已补材料表，个别来源信息待核】感谢编辑的建议，我已经按现有Excel模板补充设备、软件及数据来源，共22项，保留原四列、字体与页面格式。版本说明区分依赖配置和环境记录；工作站/CPU型号、GPT具体版本及数据集数字版本等未记录信息保持待核。',
      43:'【已完成材料表整理】感谢编辑的建议，我已经将设备厂家、软件版本和材料来源集中于独立材料表，文章保留复现流程所需的参数与数据划分，详细材料目录不再扩入文章。',
      61:'【方法范围已明确，完整检测器验证待补】感谢审稿人1的建议，我已经在Protocol说明面积权重的前景作用、单目标权重和背景单位权重，并在Discussion区分面积补偿与预测困难度。原面积损失及核心公式保留。旧S1的65参数头、梯度份额与联合权重计算移至外部归档A01，其数值和程序保留，未作为完整检测器独立损失收益；完整A4对照训练仍待完成。',
      63:'【损失定义已明确，完整检测器验证待补】感谢审稿人1的建议，我已经保留前景面积倍率、背景单位权重和原BCE/CIoU/DFL定义。旧S2局部困难背景计算移至外部归档A02，原指标与梯度记录保留；主稿不再以预测头计算支撑完整检测器效果。背景加权的实际检测收益仍需完整训练对照。',
      65:'【方法与参数已说明，增强收益待验证】感谢审稿人1的建议，我已经保留P2、面积损失、无锚框检测头和正文增强设置，说明网格参考点与传统锚框聚类的区别。旧S3几何增强计算移至外部归档A03，变换图像、标注与统计保留。几何保留率和检测召回率分开解释，现有训练参数与原检测结果保留。',
      67:'【外部归档保留，实际复现待完成】感谢审稿人1的建议，我已经将旧S4的参数回放、候选评价和虚拟耗时移至外部归档A04，原文件及数字保留。主稿Discussion保留医院资产GAN补全方法的相关文献和匹配数据/计时要求。YOLO11n及代表方法的真实训练复现仍待完成，未用GT条件候选与虚拟耗时补足该证据。',
      69:'【外部归档保留，实际消融待完成】感谢审稿人1的建议，我已经将旧S5的端点分配及F0–F4参数响应移至外部归档A05，原候选、参数和统计完整保留。主稿保留B0-full/A2/A4组合配置结果，Discussion明确其组件归因范围。实际完整检测器的单组件消融训练仍待完成。',
      82:'【主稿已精简，源采集信息待核】感谢审稿人2的建议，我已经将文章按JoVE流程组织，Protocol采用编号步骤，代表性结果保留检测、追踪、护理视频输出与计时四条主线，Discussion保留5段。原5幅主图、6张主表、4组核心公式及原结果保留，图表单独提供；主稿删除原16个追加补充章节，必要资料以2幅补充图、8张补充表和Supplemental File 1提供。辅助计算与旧编号材料集中外部归档，返修答复和README定位同步更新。未公开的源采集信息继续待核。',
      93:'【选择依据已收紧，三模型视频验证待补】感谢审稿人3的建议，我已经在结果与Discussion保留A2/A4及设备类别差异，明确A4用于完整配置流程评价，检测指标与追踪需求需共同判断。旧S9的GT条件候选对照移至外部归档A09，原统计保留，主稿移除其三模型追踪排序。三组实际权重在同一视频上的比较仍待补。',
      100:'【配置归因范围已明确，独立消融待补】感谢审稿人3的建议，我已经保留P2、双向融合、注意力与面积权重的方法定义，并明确A2/A4是组合配置比较。旧S5的中间端点和参数开关计算移至外部归档A05，原数值保留。独立组件收益仍需完整检测器实际训练评价。',
      108:'【已整理阶段分析】感谢审稿人3的建议，我已经在Discussion保留629→176→173个GT匹配观察的阶段计数，并以Supplemental File 1提供旧S10的候选去向和DetA/AssA记录。原指标不变，阶段快照用于描述观察损失，不作为独立因果贡献。',
      129:'【归档保留，独立泛化评价待完成】感谢审稿人3的建议，我已经在Protocol及Discussion保留原受控序列的素材复用与泛化限制。旧S11的来源图像留出及几何响应诊断移至外部归档A11，其图像来源、配置和指标保留。真实未见设备、独立物理设备和标注视频上的检测泛化仍待验证。',
      136:'【阈值限制已说明，实际视频评价待补】感谢审稿人3的建议，我已经在结果保留0.547低于0.60初始化门槛的观察，并说明降低阈值需要误报评价。旧S12九组GT条件阈值诊断移至外部归档A12，原规则与结果保留。原九段视频的阈值和统计不变，实际移动设备标注评价仍待补。',
      144:'【已整理事件与边界解释】感谢审稿人3的建议，我已经保留90次标签变化、83次连续帧及7次跨缺失区间的划分，明确它们均为Bed Zone/Outside标签变化。固定输出边界检查及原多边形规则列入Supplemental File 1，正文解释限定为标签敏感性。原补充表S18现为独立表S6，时间列统一为累计轨迹观测时间，九行原值保留。',
      151:'【权重规则已说明，实际训练记录待补】感谢审稿人3的建议，我已经保留batch=1含多目标、单目标单位权重和原面积权重定义；尺度GT和召回率列于表S4。旧S14的几何/Mosaic权重分布和配对计算移至外部归档A14，16,000个输入与196,356条权重记录完整保留。实际训练权重日志与完整检测器独立损失对照仍待补。',
      157:'【划分与配对分析已整理，其余证据待补】感谢审稿人3的建议，我已经在数据准备中保留1,546张子集、3,091张原训练池、训练56类/验证测试各57类及58输出映射，并说明GT缺失类的宏平均处理。划分/哈希核对与固定预测重采样列入Supplemental File 1及表S8。A4−A2测试AP50–95重算差值为−0.131个百分点，95%区间[−0.990,0.942]，最大点重算偏差0.0180个百分点，原表3值保留。旧S16训练量/种子参数响应移至外部归档A16，40组条件与960项响应保留，未作为实际重复训练证据。数据集数字版本、原图视觉近重复、完整训练池清单及实际训练量/种子敏感性仍待核或待完成。',
      200:'【图表与术语已整理，其他证据待核】感谢审稿人3的建议，我已经保留已改正的框坐标、区域事件、AP下降解释和评价分母，并统一主表1–6、补充表S1–S8及补充图S1–S2的独立文件和图注。原补充表S15/S19现为S3/S7，原值保留；旧追加章节与辅助计算移出主稿，旧编号见外部归档索引。固定样例0.752%面积仍对应监护仪。'
    }
    review_changes=[]
    for i,text in replies.items():
        p=r.paragraphs[i];assert p.text.startswith('【');review_changes.append(dict(index=i,before=p.text,after=text));set_text(p,text)
    # Two remaining source replies need the retained supplementary numbering.
    for i in [35]:
        p=r.paragraphs[i];old=p.text;new=old.replace('补充图S7','补充图S2').replace('补充表S15','补充表S3');set_text(p,new);review_changes.append(dict(index=i,before=old,after=new))
    for rid,rel in list(d.part.rels.items()):
        if rel.reltype.endswith('/image'):d.part.drop_rel(rid)
    out=io.BytesIO();d.save(out);ro=io.BytesIO();r.save(ro)
    (TMP/'manuscript_draft.bin').write_bytes(out.getvalue());(TMP/'review_draft.bin').write_bytes(ro.getvalue())
    dump(REC/'revision_plan.json',dict(temp_dir=str(TMP),manuscript_changes=changes,review_changes=review_changes,old_tables=38,old_native_math=74,retained_math=len(d._element.xpath('.//m:oMath')),new_tables=0,new_inline_images=len(d.inline_shapes),table_exports=len(items),original_hashes={'manuscript':sha(MP),'review':sha(RP),'materials':sha(BASE/'翟博明JoVE_Materials.xlsx')},archive_sha256=sha(REC/'appendix_archive.zip')))
    print('Draft prepared:',len(d.paragraphs),'paragraphs;',len(d._element.xpath('.//m:oMath')),'native math objects;',len(items),'table files')

if __name__=='__main__':main()
