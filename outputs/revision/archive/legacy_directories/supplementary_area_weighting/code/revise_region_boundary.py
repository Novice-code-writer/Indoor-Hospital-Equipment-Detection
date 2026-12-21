"""Scoped region-event revision; restore native S18 without changing its numbers."""
from pathlib import Path
import io,json,tempfile,os,subprocess
from docx import Document
import tracking_selection as q
from region_boundary import REC,MAT
from revise_tracking_selection import set_text,new_para,table,package_preservation

def main():
    base=q.PROJECT.parents[1];mp=base/'翟博明JoVE manuscript.docx';rp=base/'翟博明 JoVE一修 请于12.19修回.docx'
    before=mp.read_bytes();rbefore=rp.read_bytes();d=Document(io.BytesIO(before));r=Document(io.BytesIO(rbefore))
    assert not any(p.text.startswith('Supplementary Section S13.') for p in d.paragraphs)
    assert json.loads((REC/'verification.json').read_text('utf-8'))['passed']
    tmp=Path(tempfile.mkdtemp(prefix='jove_region_boundary_',dir=Path(os.environ['LOCALAPPDATA'])/'Temp'));(tmp/'before_manuscript.bin').write_bytes(before);(tmp/'before_review.bin').write_bytes(rbefore)
    changes=[]
    def update(prefix,text=None,append=None):
        p=next(p for p in d.paragraphs if p.text.startswith(prefix));old=p.text;set_text(p,text if text is not None else old+' '+append);changes.append(dict(before=old,after=p.text));return p
    update('Save frame index, timestamp, class, track key, box, representative point and region.',append='Supplementary Section S13 separates continuous-frame and gap-spanning changes and evaluates internal-boundary shifts separately from shifts that include image-perimeter edges, with returned boxes and identities held fixed.')
    update('No Camera2 window formed a valid wheelchair trajectory.',append='The 90 reported region-label changes comprise 83 consecutive-frame changes and seven gap-spanning changes, all between Bed Zone and Outside (Supplementary Section S13). These label changes require interpretation with image-perimeter sensitivity rather than as confirmed movement between equipment zones.')
    update('Raw point-to-polygon assignment',append='') if any(p.text.startswith('Raw point-to-polygon assignment') for p in d.paragraphs) else None
    update('The consecutive-frame rule evaluates transitions with direct observations',append='On the archived nine-clip outputs, all 90 label-change pairs have an endpoint within 10 pixels of an original polygon boundary, while none has an endpoint within 10 pixels of an internal region divider. Supplementary Section S13 reports the corresponding perturbation analysis.')
    mention=update('In Supplementary Table S18, Stay seconds denotes',text='Supplementary Table S18 reports cumulative track-observation time (s): valid returned frames summed across predicted identities and divided by source FPS. It can exceed clip duration when multiple identities are returned. Region-wise time allocations include Outside and sum to this total. Camera2 reports maximum wheelchair candidate scores; GoPro entries are N/A. None of the nine clips formed a valid wheelchair trajectory.')
    oldcap=next(p for p in d.paragraphs if p.text.startswith('Supplementary Table S18.'));oldcaptext=oldcap.text
    s18=q.read(MAT/'tables/B5_S18_output_statistics.csv')
    t=table(d,'Supplementary Table S18. Qualitative nursing demonstration output statistics.',
        ['Clip','Frames','Bed tracks','Bed run','Coverage','Cumulative track-observation time (s)','Switches','Wheel max conf.'],
        [[a[k] for k in ('Clip','Frames','Bed tracks','Bed run','Coverage','Cumulative track-observation time (s)','Switches','Wheel max conf.')] for a in s18],
        [.85,.50,.50,.50,.60,1.20,.65,.80],
        'All values retain the existing output statistics. Coverage is a percentage; frames and predicted identities are counts. Bed run is the longest consecutive return. Cumulative track-observation time sums returned observations across identities using source FPS. Switches counts successive-valid-observation label changes; gap-spanning changes have unknown transition time. Wheel max conf. is a score on 0–1. These clips have no equipment-identity, region-event or dwell GT.')
    for i,row in enumerate(t.rows):
        for cell in row.cells:
            for p in cell.paragraphs:p.paragraph_format.keep_with_next=i<len(t.rows)-1
    nodes=[t._tbl.getprevious(),t._tbl,t._tbl.getnext()];anchor=mention._p
    for node in nodes:anchor.addnext(node);anchor=node
    oldcap._p.getparent().remove(oldcap._p)
    h=new_para(d,'Supplementary Section S13. Region-event adjacency and boundary sensitivity',style='Heading 2',keep=True);h.paragraph_format.page_break_before=True
    new_para(d,'Replay the saved returned observations from the three GoPro windows and six Camera2 tests without changing boxes, identities, confidence thresholds or tracker output. Use the archived region_tracks files and polygon configurations; for Camera2 13-1-9 use the GPU benchmark output selected by the original screening record. The nine clips contain 2,977 returned observations. Compare original labels against the saved assignments before perturbation. Keep the original polygon order, inclusive boundary test, overlaps and gaps. The existing polygons are axis-aligned rectangles, allowing exact closed-rectangle membership checks. Points outside all polygons receive Outside. Missing frames contribute no observation time.')
    new_para(d,'Partition successive-valid-observation label changes within each predicted identity into consecutive-frame changes and gap-spanning changes. Retain both endpoint frames and the number of missing frames; the transition time within a gap remains unresolved. Mark a change as near-boundary when either endpoint lies within 10 image pixels of an original polygon segment. Record proximity to internal dividers separately from proximity to the image perimeter. Counts concern predicted labels rather than GT regional events.')
    base_rows=[a for a in q.read(MAT/'tables/B1_clip_sensitivity.csv') if a['family']=='baseline']
    table(d,'Supplementary Table S34. Temporal adjacency and boundary proximity of original label changes.',
        ['Clip','All changes','Consecutive','Across gap','Near boundary','Bed / Outside'],
        [[a['clip'],a['successive_valid_changes'],a['consecutive_changes'],a['gap_spanning_changes'],a['near_boundary_changes'],a['outside_label_changes']] for a in base_rows],
        [1.15,.85,.90,.85,.90,.75],
        'All entries are counts from the original returned predictions. All changes equals consecutive plus across-gap changes. Near boundary uses either endpoint within 10 pixels of an original polygon boundary. Bed/Outside counts changes involving Outside; all original non-Outside labels are Bed Zone. No endpoint of an original change lies within 10 pixels of an internal divider.')
    new_para(d,'The original outputs contain 90 label changes: 83 consecutive-frame changes and seven changes across missing observations. All 90 involve Bed Zone and Outside and have an endpoint within 10 pixels of the original polygon boundary. These observations localize the reported switching behavior to the perimeter assignment in this sample. The counts supply no independent evidence of actual equipment movement or transfer between the named equipment zones.')
    new_para(d,'Use offsets of −10, −5, +5 and +10 pixels along each image axis. In the internal-divider analysis, move only interior vertex coordinates and keep the image perimeter fixed. In the all-edge analysis, translate every polygon vertex along the selected axis, preserving the shape, ordering and original gaps. All-edge perturbations also move the outer limits of the lookup domain; retain unmodified representative points without clipping. Positive x and y shifts move polygons rightward and downward, respectively. The original condition plus eight internal-only and eight all-edge conditions gives 17 settings. At 1920×1080, 5/10 pixels correspond to 0.260/0.521% of width and 0.463/0.926% of height; at 640×480, they correspond to 0.781/1.563% of width and 1.042/2.083% of height. These are image-coordinate perturbations rather than calibrated physical displacements.')
    pooled=q.read(MAT/'tables/B2_pooled_sensitivity.csv');selected=[a for a in pooled if a['family']!='internal']
    def name(a):return 'Original' if a['family']=='baseline' else a['axis']+' '+a['offset_pixels']+' px'
    cap='Supplementary Table S35. Sensitivity to all-edge polygon translations with fixed returned observations.'
    table(d,cap,['Offset','Relabeled observations','All changes','Consecutive','Across gap'],
        [[name(a),a['label_changes_from_original'],a['successive_valid_changes'],a['consecutive_changes'],a['gap_spanning_changes']] for a in selected],
        [1.15,1.40,1.0,1.0,.85],
        'All entries after Offset are counts. Every condition uses the same 2,977 observations. Internal-divider shifts at the same eight offsets change zero labels and retain 90/83/7 all/consecutive/gap-spanning changes. All-edge shifts include the outer lookup-domain edges; reduced switch counts do not establish improved regional accuracy.')
    next(p for p in d.paragraphs if p.text==cap).paragraph_format.page_break_before=True
    times=[a for a in q.read(MAT/'tables/B4_pooled_region_times.csv') if a['family']!='internal']
    table(d,'Supplementary Table S36. Regional allocation of cumulative track-observation time under all-edge shifts.',
        ['Offset','Bed Zone','Outside','Total'],
        [[name(a),f"{float(a['Bed Zone']):.3f}",f"{float(a['Outside']):.3f}",f"{float(a['Bed Zone'])+float(a['Outside']):.3f}"] for a in times],
        [1.40,1.30,1.30,1.40],
        'Times are seconds, summing each clip observation count divided by its own source FPS across predicted identities. Wheelchair Zone and Transfer Zone receive zero observations in these settings. The unrounded total remains 163.721282 s in every condition; displayed components may differ by 0.001 s through rounding. This total is independent of region allocation and is not equipment occupancy or utilization time.')
    new_para(d,'Internal-divider shifts and all-edge horizontal shifts leave labels unchanged. All-edge vertical shifts of −10, −5, +5 and +10 pixels relabel 2,499, 2,465, 456 and 456 observations and yield 10, 17, zero and zero label changes, respectively. The original Bed Zone/Outside time allocation is 133.299/30.422 s; moving all polygons downward by five pixels assigns all 163.721 s to Bed Zone without adding returned observations. Moving them upward by ten pixels assigns 1.468 s to Bed Zone and 162.254 s to Outside. These changes reflect the domain-edge convention applied to fixed predictions. A lower switch count under translated polygons cannot be treated as improved equipment tracking or regional accuracy. The original polygons and reported outputs are retained; temporal smoothing and hysteresis remain outside this analysis.')
    target=next(p for p in r.paragraphs if p.text.startswith('【部分修改，尚未解决】感谢审稿人3的建议，我已经解释两种事件邻接规则'));oldreply=target.text
    reply='【已完成本轮修改】感谢审稿人3的建议，我已经在Supplementary Section S13及Tables S34–S36补充固定追踪输出下的边界敏感性分析，并同步方法、结果及事件解释。原九段视频共2,977个返回观察、90次标签变化，分为83次连续帧变化及7次跨缺失区间变化；90次均发生在Bed Zone与Outside之间，均有端点距原多边形边界不超过10像素，内部区域分界附近未发现此类变化。分别考察内部边界与全部边界沿两个方向偏移±5、±10像素，保留原优先级、边界点规则及全部原数据。内部边界偏移不改变标签；全部边界纵向偏移会改变Outside判定，已说明切换次数下降不能解释为真实区域准确性改善。累计观测时间在各组均为163.721282秒，区域分配发生变化。已补齐可编辑表S18，将原Stay seconds列正式改为Cumulative track-observation time (s)，九行原数值逐项保留，并统一正文及表注名称。两种邻接规则、缺失区间时间未知和不同口径不直接比较的说明保留，原区域配置和统计不变。'
    set_text(target,reply)
    out=io.BytesIO();d.save(out);ro=io.BytesIO();r.save(ro)
    comparison=Document(io.BytesIO(out.getvalue()));new_s18=next(t for t in comparison.tables if t.rows[0].cells[0].text=='Clip');new_s18._tbl.getparent().remove(new_s18._tbl);co=io.BytesIO();comparison.save(co)
    pres=package_preservation(before,co.getvalue())
    assert mp.read_bytes()==before and rp.read_bytes()==rbefore;mp.write_bytes(out.getvalue())
    try:rp.write_bytes(ro.getvalue());save_mode='disk'
    except PermissionError:
        (tmp/'reply.json').write_text(json.dumps(dict(old=oldreply,new=reply),ensure_ascii=False),encoding='utf-8')
        script="$app=[Runtime.InteropServices.Marshal]::GetActiveObject('kwps.Application')\n$doc=$null\nforeach($item in $app.Documents){if($item.FullName -eq '"+str(rp)+"'){$doc=$item;break}}\nif($null -eq $doc){throw 'Target document not open'}\n$reply=Get-Content -LiteralPath '"+str(tmp/'reply.json')+"' -Raw -Encoding UTF8 | ConvertFrom-Json\n$found=0\nforeach($p in $doc.Paragraphs){if($p.Range.Text.TrimEnd([char]13,[char]7) -eq $reply.old){$range=$p.Range.Duplicate;$range.End=$range.End-1;$range.Text=$reply.new;$range.Font.Color=255;$found++}}\nif($found -ne 1){throw 'Target reply mismatch'}\n$doc.Save()\n"
        (tmp/'patch_review.ps1').write_text(script,encoding='utf-8-sig');subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(tmp/'patch_review.ps1')],check=True);save_mode='existing WPS exact target paragraph'
    final_r=Document(rp);assert [p.text for p in Document(io.BytesIO(rbefore)).paragraphs if p.text!=oldreply]==[p.text for p in final_r.paragraphs if p.text!=reply]
    q.dump(REC/'word_revision.json',dict(temp_dir=str(tmp),changes=changes,old_S18_caption=oldcaptext,review_before=oldreply,review_after=reply,original_hashes={'manuscript':q.sha(tmp/'before_manuscript.bin'),'review':q.sha(tmp/'before_review.bin')},revised_hashes={'manuscript':q.sha(mp),'review':q.sha(rp)},preservation=pres,new_section='S13',new_tables=['S18','S34','S35','S36'],review_save=save_mode))
    print(tmp)

if __name__=='__main__':main()
