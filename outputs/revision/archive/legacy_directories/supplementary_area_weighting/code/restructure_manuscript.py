"""One-time in-place manuscript reorganization; preserve source equations and data."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
from zipfile import ZipFile
from lxml import etree as E
from docx import Document
import csv,json,re,tempfile,uuid

ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent;BASE=PROJECT.parents[1]
MP=BASE/'翟博明JoVE manuscript.docx';RP=BASE/'翟博明 JoVE一修 请于12.19修回.docx'
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M='{http://schemas.openxmlformats.org/officeDocument/2006/math}'
NS={'w':W[1:-1],'m':M[1:-1]}
FM={1:('Figure','1'),2:('Figure','2'),3:('Supplementary Figure','S6'),4:('Supplementary Figure','S7'),5:('Figure','3'),6:('Figure','4'),7:('Figure','5')}
TM={1:('Table','1'),2:('Supplementary Table','S13'),3:('Table','2'),4:('Supplementary Table','S14'),5:('Supplementary Table','S15'),6:('Table','3'),7:('Table','4'),8:('Supplementary Table','S16'),9:('Supplementary Table','S17'),10:('Table','5'),11:('Table','6'),12:('Supplementary Table','S18'),13:('Supplementary Table','S19')}
EM={1:'S1',2:'S2',3:'1',4:'2',5:'S3',6:'S4',7:'S5',8:'S6',9:'S7',10:'3',11:'S8',12:'4',13:'S9',14:'S10',15:'S11'}

def para(s,source=None,bold=False,size=None,center=False,page=False,keep=False):
    source=source if source is not None else template
    p=E.Element(W+'p');p.set('{http://schemas.microsoft.com/office/word/2010/wordml}paraId',uuid.uuid4().hex[:8].upper())
    pp=source.find(W+'pPr');pp=deepcopy(pp) if pp is not None else E.Element(W+'pPr');p.append(pp)
    for name in ['numPr','pageBreakBefore','keepNext']:
        for x in pp.findall(W+name):pp.remove(x)
    if page:E.SubElement(pp,W+'pageBreakBefore')
    if keep:E.SubElement(pp,W+'keepNext')
    if center:
        jc=pp.find(W+'jc')
        if jc is None:jc=E.SubElement(pp,W+'jc')
        jc.set(W+'val','center')
    r=E.SubElement(p,W+'r');pr=source.find('./'+W+'r/'+W+'rPr');pr=deepcopy(pr) if pr is not None else E.Element(W+'rPr')
    for name in ['color','vertAlign','b','bCs']:
        for x in pr.findall(W+name):pr.remove(x)
    E.SubElement(pr,W+'color').set(W+'val','FF0000')
    if bold:E.SubElement(pr,W+'b')
    if size:
        for name in ['sz','szCs']:
            x=pr.find(W+name)
            if x is None:x=E.SubElement(pr,W+name)
            x.set(W+'val',str(int(size*2)))
    r.append(pr);E.SubElement(r,W+'t').text=s
    return p

def ptext(p):return ''.join(t.text or '' for t in p.iter(W+'t'))

def red(p):
    for pr in p.iter(W+'rPr'):
        for x in pr.findall(W+'color'):pr.remove(x)
        E.SubElement(pr,W+'color').set(W+'val','FF0000')
    for r in p.iter(W+'r'):
        if r.find(W+'rPr') is None:
            pr=E.Element(W+'rPr');E.SubElement(pr,W+'color').set(W+'val','FF0000');r.insert(0,pr)

def patches(nodes,replacements):
    # Replace across text runs while retaining native runs, math and reference styling.
    for start,end,value in sorted(replacements,reverse=True):
        offsets=[];n=0
        for t in nodes:offsets.append((n,n+len(t.text or ''),t));n=offsets[-1][1]
        relevant=[(a,b,t) for a,b,t in offsets if b>start and a<end]
        if not relevant:continue
        for j,(a,b,t) in enumerate(relevant):
            s=t.text or '';left=max(0,start-a);right=min(len(s),end-a)
            t.text=s[:left]+(value if j==0 else '')+s[right:]

def patch_text(p,pattern,fn,math=False):
    nodes=list(p.iter(M+'t' if math else W+'t'));s=''.join(t.text or '' for t in nodes)
    changes=[(m.start(),m.end(),fn(m)) for m in re.finditer(pattern,s)]
    changes=[x for x in changes if s[x[0]:x[1]]!=x[2]]
    if changes:patches(nodes,changes);red(p)

def ref_string(kind,nums,chinese=False):
    mapping=FM if kind.startswith('Fig') else TM
    groups={}
    for n in nums:
        typ,label=mapping.get(n,(kind.rstrip('s'),str(n)));groups.setdefault(typ,[]).append(label)
    parts=[]
    for typ,labels in groups.items():
        if chinese:
            typ=('补充图' if typ=='Supplementary Figure' else '图') if kind.startswith('Fig') else ('补充表' if typ=='Supplementary Table' else '表')
            parts.append(typ+'、'.join(labels))
        else:
            parts.append(typ+('s' if len(labels)>1 else '')+' '+(', '.join(labels[:-1])+' and '+labels[-1] if len(labels)>1 else labels[0]))
    return ('及' if chinese else ' and ').join(parts)

def update_refs(p,chinese=False):
    def transform(m):
        a=int(m[2]);b=int(m[4]) if m[4] else None
        nums=list(range(a,b+1)) if b and m[3]!='and' else ([a,b] if b else [a])
        return ref_string(m[1],nums)
    patch_text(p,r'\b(Figures?|Tables?)\s+(\d+)(?:\s*(–|—|-|and)\s*(\d+))?',transform)
    # Formula references are text; native equation expressions remain editable.
    patch_text(p,r'\((\d+)\)',lambda m:'('+EM[int(m[1])]+')' if 'Equation' in ptext(p) and int(m[1]) in EM else m[0])
    if chinese:
        def zh(m):
            a=int(m[2]);b=int(m[3]) if m[3] else None
            nums=list(range(a,b+1)) if b else [a]
            return ref_string('Figure' if m[1]=='图' else 'Table',nums,True)
        patch_text(p,r'(?<!补充)(图|表)(\d+)(?:[—–-](?:图|表)?(\d+))?',zh)

def eq_fingerprint(node):
    clone=deepcopy(node)
    for t in clone.iter(M+'t'):
        if t.text and re.fullmatch(r'（S?\d+）',t.text):t.text='（N）'
    # One old equation number is split between math runs; normalize the joined text.
    texts=list(clone.iter(M+'t'));joined=''.join(t.text or '' for t in texts)
    for match in reversed(list(re.finditer(r'（S?\d+）',joined))):patches(texts,[(match.start(),match.end(),'（N）')])
    for x in list(clone.iter(W+'color')):x.getparent().remove(x)
    return E.tostring(clone,method='c14n')

def main():
    global template
    OUT=Path(tempfile.mkdtemp(prefix='jove_readability_revision_'));print('WORK',OUT,flush=True)
    for p in [MP,RP]:(OUT/(p.stem+'.bin')).write_bytes(p.read_bytes())
    doc=Document(MP);ps=list(doc.paragraphs);body=doc.element.body
    assert ps[125].text=='RESULTS' and ps[252].text=='SUPPLEMENTARY MATERIAL'
    assert not any('Supplementary Section S6. Technical definitions' in p.text for p in ps)
    template=ps[128]._p
    original_math=Counter(eq_fingerprint(x) for x in body.xpath('.//m:oMath'))
    original_tables=[ptext(x) for x in body.findall(W+'tbl')]
    original_refs=[ps[i].text for i in range(203,252)]
    rec=ROOT/'records/manuscript_reorganization';rec.mkdir(parents=True,exist_ok=True)
    (rec/'original_paragraphs.json').write_text(json.dumps([dict(index=i,text=p.text) for i,p in enumerate(ps)],ensure_ascii=False,indent=2),encoding='utf-8')
    used=set();protocol=[];results=[];discussion=[]
    def new(s,heading=False):return para(s,source=ps[18]._p if heading else template,bold=heading,keep=heading)
    def take(i):used.add(i);red(ps[i]._p);return ps[i]._p
    def add(s):protocol.append(new(s))
    def heading(s):protocol.append(new(s,True))
    heading('Prepare data and define the workflow')
    add('Use the workflow to detect equipment in video, associate observations within each clip, and record membership in fixed image regions. The outputs are equipment boxes, within-clip track keys, region labels and observed durations (Figure 1). Prepare the three data inputs before running detection or tracking (Table 1).')
    add('Reuse the released Patients + Equipment in Hospital images and their existing axis-aligned annotations. Record the dataset version, source image lists and label hashes. Read each label as class ID and normalized center, width and height; convert boxes to original-image pixels. Preserve the released class mapping and independent validation/test partitions.')
    protocol.extend([take(88),take(90)])
    add('Analyze hospital beds, bedside monitors, infusion pumps, ventilators and wheelchairs separately. Equipment counts are provided in Supplementary Table S13. Use controlled sequences for identity and region errors and OpenRoboCare nursing clips for functional output inspection. Source windows and sequence definitions are provided in Supplementary Section S7.')
    heading('Configure and train the detector')
    protocol.extend([take(94),take(30)])
    add('Align feature scales to 64 channels. Apply two synchronous fusion rounds: read neighboring features from the preceding round, resize them to the current scale, and retain a same-scale residual. Figure 1 shows the feature paths. Supplementary Section S6 provides the complete fusion and attention calculations.')
    # Transfer citation 35 to a concise main-text sentence; retain math definitions below.
    cited=new('Application-specific YOLOv8 studies also modify backbone and neck features')
    for r in list(ps[34]._p.findall(W+'r')):
        va=r.find('./'+W+'rPr/'+W+'vertAlign')
        if va is not None and va.get(W+'val')=='superscript':ps[34]._p.remove(r);cited.append(r)
    tail=E.SubElement(cited,W+'r');E.SubElement(tail,W+'t').text='.';red(cited);protocol.append(cited)
    protocol.append(take(35))
    add('Use an anchor-free Detect head with unchanged class, box and score outputs. Feed enhanced P2 and fused P3–P5 features to the four-scale head. Grid reference points generated by make_anchors are distinct from anchor-width/height clusters. Restore output boxes to original-image coordinates before tracking.')
    protocol.extend([take(41),take(42),take(43)])
    add('Set area gain to 1 and stability term to 10⁻⁶. A single valid target receives unit weight; batch size 1 denotes one image containing one or more targets. Background locations retain unit classification weights. Supplementary Sections S1–S3 examine weighting, background gradients and augmentation geometry.')
    protocol.extend([take(45),take(46),take(47),take(50),take(98),take(100),take(101)])
    heading('Run category-specific tracking')
    protocol.append(take(52))
    add('Initialize independent bed and wheelchair tracker pools for every clip. Restore detection coordinates, derive timestamps from frame index and source frame rate, and pass class, box and score to the tracker. Maintain an eight-component constant-velocity box state; its prediction and update equations are provided in Supplementary Section S6.')
    protocol.extend([take(108),take(68)])
    heading('Assign regions and accumulate observations')
    protocol.extend([take(70),take(71),take(72),take(73),take(74)])
    add('Freeze Bed Zone, Wheelchair Zone and Transfer Zone polygons before nursing-video inference. Assign Outside when the box point lies in no polygon. Accept boundary points and use the first polygon in configuration order for overlaps. Controlled sequences use normalized x boundaries 0.4 and 0.6 for Zone A, Transfer Zone and Zone B.')
    protocol.extend([take(78),take(79),take(80)])
    add('Save frame index, timestamp, class, track key, box, representative point and region. Count controlled transitions only across consecutive frames of the same returned track. Nursing-video summaries use successive valid returns; missing intervals leave transition time unresolved. Preserve the event-adjacency rule with each output. Inspect box fluctuations near polygon boundaries.')
    heading('Evaluate outputs and processing time')
    protocol.append(take(102))
    add('Generate the six fixed controlled conditions from training-partition equipment crops and backgrounds: translation, scale change, partial occlusion, disappearance, re-entry and crossing. Retain visible-box GT and latent-presence records separately. Supplementary Table S14 and Section S7 specify frame ranges, occlusion geometry, timestamps and sequence counts.')
    add('Use TrackEval for IDF1, HOTA and MOTA. Match same-class visible boxes one to one at IoU ≥0.5. Calculate conditional region accuracy over matched pairs and strict accuracy over all visible GT. Require the correct identity, source/destination labels and transition time within five frames for event recovery. Report event precision and recall separately.')
    add('Calculate Full-GT and Visible-GT dwell MAE over the same 36 identity–region pairs using latent-presence and visible-box references, respectively. Map predicted and true identities one to one, assign zero duration to unmatched true identities, and retain separate fragments. Supplementary Section S6 defines the complete metrics and the unmatched-prediction scope.')
    protocol.append(take(118))
    add('Process the fixed OpenRoboCare windows listed in Supplementary Table S15. Save predicted track counts, consecutive-return length, frame coverage, cumulative observation time, label changes and maximum wheelchair score. Interpret these as returned-output statistics; equipment-identity and region-event GT are unavailable for these clips.')
    protocol.extend([take(122),take(123),take(124)])
    add('Use Supplementary Sections S4–S5 for the cross-detector protocol, component path and response-condition diagnostics. Their input dependencies and evaluation scopes are defined within those sections. Keep the B0-full/A2/A4 detector records identifiable when reading these additional analyses.')
    # Results: keep the main observations; full numerical diagnostics remain together below.
    results.append(new('Detection and equipment-specific behavior',True))
    for i in [128,134,137,138]:results.append(take(i))
    results.append(new('Small-monitor fixed-threshold recall was 75.97% for A4 and 62.99% for the baseline; small-pump recall was 55.00% and 45.00%. These local coverage gains accompany lower A4 AP50–95 in all five equipment categories. Supplementary Figure S6 and Table S16 report category–scale denominators; Supplementary Figure S7 and Table S17 give fixed-sample overlap diagnostics.'))
    results.append(new('Tracking and region-recording outcomes',True))
    results.append(new('Table 10 and Figure 5 compare Oracle GT-box input with A4 end-to-end input under the six controlled conditions. Oracle ByteTrack achieved IDF1 96.71%, HOTA 98.25% and MOTA 99.91%, with one identity switch. End-to-end IDF1, HOTA and MOTA were 13.49%, 16.64% and 7.00%. Only two of 12 true trajectories and 173 of 2,115 visible boxes were matched.'))
    results.append(new('Relative to FrameIoU under end-to-end input, ByteTrack reduced false positives from 86 to 24 while false negatives increased from 1,917 to 1,942 and fragmentation increased from two to five. Low identity-switch counts accompany sparse recovered observations. Oracle scores of 0.99 assess tracking under accurate, high-confidence input and leave low-score association untested.'))
    results.append(take(151))
    results.append(new('Full-GT dwell MAE was 0.213 s for Oracle ByteTrack and 3.674 s for end-to-end ByteTrack; Visible-GT values were 0.130 and 3.591 s. The end-to-end errors improve zero-observation references of 4.000 and 3.917 s by approximately 0.326 s. Supplementary Section S8 retains all configuration values, identity-mapping definitions and reference calculations.'))
    results.append(new('Outputs on nursing demonstration footage',True))
    results.extend([take(155),take(156),take(157)])
    results.append(new('Processing speed and operating conditions',True))
    results.extend([take(162),take(163),take(164)])
    discussion_text=[
        'The workflow produces within-clip equipment trajectories and image-region records. A4 test AP50–95 was 17.25%, below A2 at 17.40%, and equipment-specific AP declined for several tracked categories. Its grouped detector comparison establishes configuration-level behavior; the present evidence does not establish A4 as the preferred tracking detector. Local small-target recall gains require interpretation alongside category AP and downstream coverage.',
        'Critical operations are preserving the image split and class mapping, restoring box coordinates, resetting category-specific trackers and freezing region polygons before inference. Record detection thresholds, trajectory lifecycle settings and event-adjacency rules with each output. Supplementary Sections S1–S5 retain the weighting, background, augmentation and component diagnostics with their respective inputs and interpretation scopes.',
        'The controlled comparison identifies an observation-coverage limitation: ByteTrack IDF1 changed from 96.71% with GT boxes to 13.49% with A4 detections. Inspect detector misses, confidence filtering, new-track thresholds and association separately when few tracks are returned. The wheelchair maximum candidate score of 0.547 in the nursing-window example lies below the 0.60 initialization threshold; evaluating a lower threshold requires corresponding false-positive assessment.',
        'Region labels identify parts of a camera image. Box fluctuations, missing observations and gap-spanning label changes affect the records. Conditional region accuracy describes matched observations, whereas strict accuracy and event recall expose lost coverage. Physical coordinates and asset-specific identity linkage require calibration and independent validation. Reused training-source appearances and the absence of equipment-identity GT in nursing clips limit generalization assessment.',
        'The 640-pixel FP16 configuration averaged 17.65 FPS on a fixed 200-frame input, supporting short-run processing at the nominal 15 FPS rate. Each configuration has one timing run, FP32/FP16 dates differ, and the workload contains few tracks. Repeated timing, sustained acquisition and FP16 temporal-accuracy evaluation remain necessary. The protocol supports inspection of detection, association and region-recording failures under the reported conditions.'
    ]
    discussion=[new(s) for s in discussion_text]
    # Move the native source nodes into the new order, retaining every existing math object.
    anchor=ps[17]._p
    for p in protocol:anchor.addnext(p);anchor=p
    for i in range(18,125):
        if i not in used and ps[i]._p.getparent() is body:body.remove(ps[i]._p)
    ps[125].runs[0].text='REPRESENTATIVE RESULTS';red(ps[125]._p)
    anchor=ps[125]._p
    for p in results:anchor.addnext(p);anchor=p
    for i in range(126,165):
        if i not in used and ps[i]._p.getparent() is body:body.remove(ps[i]._p)
    anchor=ps[188]._p
    for p in discussion:anchor.addnext(p);anchor=p
    for i in range(189,196):body.remove(ps[i]._p)
    def append(p):body.insert(len(body)-1,p)
    def supphead(s):append(para(s,source=ps[253]._p,bold=True,page=True,keep=True))
    supphead('Supplementary Section S6. Technical definitions and equations')
    append(new('The following definitions retain the feature-fusion, attention, tracking-state, assignment and region-event calculations. Main-text Equations (3), (4), (10) and (12) retain the area weights, detection loss, representative point and observed duration, respectively.'))
    technical=[i for i in range(23,85) if i not in used]
    technical += [109,110,111,112,113,114,115]
    for i in technical:
        if ps[i].text or ps[i]._p.xpath('.//m:oMath'):
            red(ps[i]._p);append(ps[i]._p)
    supphead('Supplementary Section S7. Data preparation and execution records')
    for i in range(18,125):
        if i in used or i in technical:continue
        if i in [18,23,29,51,69,85,86,93,103,116,121]:continue
        if ps[i].text:red(ps[i]._p);append(ps[i]._p)
    supphead('Supplementary Section S8. Extended outcome diagnostics')
    for i in range(126,165):
        if i in used or i in [126,135,145,154,160]:continue
        red(ps[i]._p);append(ps[i]._p)
    for i in [190,191,192]:red(ps[i]._p);append(ps[i]._p)
    # Move non-core legends after existing supplementary figure/table series.
    main_fig_indices=[168,169,172,173,174];main_table_indices=[175,177,180,181,184,185]
    legend_anchor=ps[167]._p
    for i in main_fig_indices+main_table_indices:
        legend_anchor.addnext(ps[i]._p);legend_anchor=ps[i]._p
    moved_legends=[170,171,176,178,179,182,183,186,187]
    supphead('Supplementary figure and table legends')
    for i in moved_legends:red(ps[i]._p);append(ps[i]._p)
    # Globally update main/supplement cross references in a single mapping pass.
    for p in list(body.iter(W+'p')):update_refs(p)
    for p in list(body.iter(W+'p')):
        patch_text(p,r'（(\d+)）',lambda m:'（'+EM[int(m[1])]+'）' if int(m[1]) in EM else m[0],math=True)
    # Main-text figure numbers already in the new numbering need no second pass.
    assert Counter(eq_fingerprint(x) for x in body.xpath('.//m:oMath'))==original_math
    assert [ptext(x) for x in body.findall(W+'tbl')]==original_tables
    assert [ptext(p._p) for p in doc.paragraphs if re.match(r'^(?:[1-9]|[1-4]\d)\. ',ptext(p._p))]==original_refs
    # Check original numerical result statements retain an exact paragraph somewhere.
    retained_data=[i for i in range(126,165) if re.search(r'\d',ps[i].text) and i not in used]
    assert all(ps[i]._p.getparent() is body for i in retained_data)
    doc.save(MP)
    review=Document(RP);old_review=[p.text for p in review.paragraphs]
    target=next(p for p in review.paragraphs if p.text.startswith('【部分修改，尚未解决】感谢审稿人2'))
    response='【已完成结构与可读性修改，源采集细节保留待核】感谢审稿人2的建议，我已经按数据准备、检测配置、分类追踪、区域记录及评价顺序重组Protocol，提前说明公开数据及既有轴对齐标注，并明确本文输出为设备轨迹与二维图像区域记录。正文保留5幅图、6张表和4组核心公式，详细推导、序列设置及扩展结果移入补充部分，原有数值、公式和近期计算材料均保留。结果压缩为检测、追踪与区域记录、异源视频输出和运行速度四条主线；Discussion整理为5段。原数据提供者未公开的摄像机、采样和标注工具等信息仍待核，未写成作者自行采集。'
    old=target._p;old.getparent().replace(old,para(response,source=old))
    for p in review.paragraphs:
        if p.text.startswith('【'):update_refs(p._p,True)
    payload={'path':str(RP),'changes':[dict(old=a,new=b.text) for a,b in zip(old_review,review.paragraphs) if a!=b.text]}
    (OUT/'review_changes.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        with RP.open('r+b'):pass
        review.save(RP);print('REVIEW SAVED',flush=True)
    except PermissionError:print('REVIEW LOCKED; LIVE PAYLOAD READY',flush=True)
    # Save exact index mapping rather than renaming archived experimental files.
    mapping=[]
    figure_paths={1:'paper_reference/image1.png',2:'outputs/figures/class_ap.png',3:'outputs/figures/size_recall.png',4:'outputs/figures/fixed_cases.png',5:'outputs/figures/controlled_tracking.png',6:'paper_reference/image6.png',7:'outputs/figures/deployment.png'}
    for n,(kind,label) in FM.items():mapping.append(dict(type='figure',original=n,current=kind+' '+label,path=figure_paths[n],role='architecture/output/evaluation graphic'))
    for n,(kind,label) in TM.items():mapping.append(dict(type='table',original=n,current=kind+' '+label,path=f'data/paper_tables/table_{n:02d}.csv',role='original numeric table; values unchanged'))
    for n,label in EM.items():mapping.append(dict(type='equation',original=n,current='Equation '+label,path=MP.name,role='native editable OMML object'))
    with (rec/'number_mapping.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(mapping[0]));w.writeheader();w.writerows(mapping)
    words=lambda paras:len(re.findall(r"[A-Za-z]+(?:[-’'][A-Za-z]+)*",' '.join(ptext(p) for p in paras)))
    report={'protocol_words_before':words([ps[i]._p for i in range(18,125)]),'protocol_words_after':words(protocol),
        'results_words_after':words(results),'discussion_paragraphs_after':len(discussion),'main_figures':5,'main_tables':6,
        'main_numbered_equations':4,'editable_math_objects':sum(original_math.values()),'reference_entries':49,
        'native_table_values_preserved':True,'recent_replay_materials_retained_in_manuscript':True,
        'source_collection_details_status':'unavailable details remain unverified',
        'review_response_changes':len(payload['changes']),'work_directory':str(OUT)}
    (rec/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'render.ps1').write_text("$word=New-Object -ComObject Word.Application\n$word.Visible=$false\n$word.DisplayAlerts=0\ntry {\n"+''.join("$d=$word.Documents.Open('"+str(path)+"',$false,$true,$false)\n$d.ExportAsFixedFormat('"+str(OUT/(label+'.pdf'))+"',17)\n$d.Close(0)\n" for path,label in [(MP,'manuscript'),(RP,'review')])+"} finally {$word.Quit()}\n",encoding='utf-8-sig')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
