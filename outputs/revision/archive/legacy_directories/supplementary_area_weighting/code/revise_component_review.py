"""Integrate existing S5 evidence for reviewer 3 comment 2; no new data."""
from pathlib import Path
from copy import deepcopy
from zipfile import ZipFile
import hashlib,io,json,re,tempfile,csv
from lxml import etree
from docx import Document
from docx.text.paragraph import Paragraph
from docx.shared import RGBColor

PACK=Path(__file__).resolve().parents[1]
ROOT=PACK.parent
BASE=ROOT.parents[1]
REC=PACK/'records/component_review'
RED=RGBColor(255,0,0)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def edit(p,text):
    assert not p._p.xpath('.//m:oMath | .//w:drawing | .//w:hyperlink | .//w:fldChar')
    assert not any(r.font.superscript for r in p.runs)
    rpr=deepcopy(p.runs[0]._r.rPr) if p.runs and p.runs[0]._r.rPr is not None else None
    for c in list(p._p):
        if c.tag.endswith('}pPr'):continue
        p._p.remove(c)
    r=p.add_run(text)
    if rpr is not None:r._r.insert(0,rpr)
    r.font.color.rgb=RED


def canonical(e):
    c=deepcopy(e);etree.cleanup_namespaces(c)
    return etree.tostring(c,method='c14n',exclusive=True)


def main():
    REC.mkdir(parents=True,exist_ok=True)
    manuscript=BASE/'翟博明JoVE manuscript.docx';review=BASE/'翟博明 JoVE一修 请于12.19修回.docx'
    before=manuscript.read_bytes();rbefore=review.read_bytes()
    d=Document(io.BytesIO(before));r=Document(io.BytesIO(rbefore));ps=list(d.paragraphs)
    assert not any('The methodological scope is a four-scale equipment detector' in p.text for p in ps),'Already applied.'
    tmp=Path(tempfile.mkdtemp(prefix='jove_component_scope_revision_'))
    (tmp/'before_manuscript.bin').write_bytes(before);(tmp/'before_review.bin').write_bytes(rbefore)
    changes=[]
    def change(i,text):
        changes.append(dict(index_before=i,before=ps[i].text,after=text));edit(ps[i],text)
    def runs_change(i,updates):
        old=ps[i].text
        for j,text in updates.items():ps[i].runs[j].text=text;ps[i].runs[j].font.color.rgb=RED
        changes.append(dict(index_before=i,before=old,after=ps[i].text))
    change(25,'Compare B0-full (YOLOv8n), A2 (P2 and bidirectional fusion), and A4 (A2 with attention and area weighting) as grouped detector configurations. Supplementary Section S5 separates the five-step component path, arithmetic endpoint allocation and paired GT-conditioned candidate-output comparison.')
    runs_change(26,{0:'Extract P2, P3, P4, and P5 backbone features at strides 4, 8, 16, and 32. The P2 branch retains higher-resolution features for small equipment. Attention and multi-scale fusion have been examined in remote-sensing and UAV detection',2:'. The present four-scale configuration uses a stride-4 output, 64-channel alignment and two synchronous neighboring-scale rounds.'})
    change(27,'Align features to 64 channels. Apply two synchronous neighboring-scale fusion rounds using previous-round inputs and same-scale residuals. Add adjacent-scale features after resizing; share each scale-specific convolution across rounds. Cross-scale paths have no learned normalized edge weights. Figure 1 shows the paths; Supplementary Section S6 gives the calculations.')
    runs_change(28,{0:'YOLOv8 raisin detection has combined feature changes with EIoU regression',2:'. This configuration retains BCE/CIoU/DFL and adds foreground area weights.'})
    runs_change(29,{2:'. Related studies address hospital vision',4:' and application-specific detector modification',0:'Generate channel weights using global average pooling and two channel mappings on fused P3. Generate spatial weights from channel-wise mean and maximum responses on aligned P2 with a 7×7 convolution. Channel–spatial feature reweighting has been used in small-target detection',6:'. Here, P3 channel weights and P2 spatial weights jointly gate upsampled P3, followed by P2 residual addition and 3×3 refinement. The A2–A4 detector records combine attention and area weighting; Supplementary Section S5 compares their separate response switches.'})
    change(31,'Use relative GT area as an additional foreground multiplier while retaining the existing classification and localization losses. Compute each valid ground-truth box area relative to the training image and average the relative areas over valid targets in the current batch. Increase the weight for targets below that mean; retain unit weight for targets at or above it. Transfer the matched target weight to each assigned foreground location:')
    result='Supplementary Tables S11–S12 and Figure S5 report GT-conditioned candidate comparisons along the P2, fusion, attention and area-weighting path. Adjacent AP50–95 changes were 1.14, 2.03, 1.66 and 0.09 percentage points. The area step raised recall by 1.59 points and reduced precision by 0.18 points. These differences depend on response rules and component order; trained-detector effects require their corresponding evaluation.'
    node=deepcopy(ps[76]._p);ps[76]._p.addnext(node);inserted=Paragraph(node,ps[76]._parent);edit(inserted,result)
    changes.append(dict(index_before=None,before=None,after=result,insert_after=76))
    change(107,'The methodological scope is a four-scale equipment detector and observation workflow assembled from established fusion, attention and weighting operations. Supplementary Section S5 reports conditional component changes and precision–recall trade-offs. Preserve image splits, class mapping, restored box coordinates, class-specific tracker resets and fixed region polygons. Record thresholds, trajectory lifecycle and event rules with each output. Supplementary Sections S1–S5 and S9 define diagnostic inputs and interpretation scopes.')
    change(230,ps[230].text+' The same component order is used for the F0–F4 response conditions. Each adjacent comparison concerns one listed switch conditional on all preceding switches.')
    change(240,'The allocation analysis establishes that the existing grouped values do not identify unique P2, fusion, attention or area-loss effects. Actual evaluation of P2-only and A2 plus attention would supply the missing detector observations. F0–F4 provide a separate comparison of annotation-conditioned output rules along the same component order. Their differences concern those response inputs. Component interactions and alternative orders require additional configurations. The auxiliary loss diagnostic in Supplementary Section S1 retains its 65-parameter prediction-head scope.')
    change(246,'Mean test AP50–95 increased from 8.96% for F0 to 13.88% for F4, a 4.92-percentage-point change under the response rules. Fixed-threshold recall increased from 41.75% to 51.55%, a 9.80-point change. Supplementary Tables S11–S12 use the same five seeds and matching definitions. The response-generator operations govern these differences; five-seed dispersion describes candidate-generation conditions. These rows remain separate from the original B0-full, A2 and A4 detector results.')
    change(249,'Paired AP50–95 changes were 1.14, 2.03, 1.66 and 0.09 percentage points for the P2, fusion, attention and area switches. Their corresponding fixed-threshold recall changes were 3.84, 3.55, 0.82 and 1.59 points. The area step decreased precision by 0.18 points, reflecting the joint adjustment of foreground and small-background proposal confidence in the generator. Each step is conditional on its predecessor; the paired calculation preserves the sum of adjacent changes for every seed (Supplementary Figure S5). These response-switch differences do not establish architecture-specific causal effects in an image-trained detector.')
    target=next(p for p in r.paragraphs if p.text.startswith('【部分修改，尚未解决】感谢审稿人3的建议，我已经明确P2/融合'))
    oldreply=target.text
    reply='【已完成本轮模板修改】感谢审稿人3的建议，我已经将现有组件材料整理为“基础配置—P2—双向融合—注意力—面积加权”的五级路径，并在Protocol、Results、Discussion及Supplementary Section S5中同步说明。Tables S9–S10区分组件路径与成组端点分配；Tables S11–S12和Figure S5提供五种子配对候选条件及相邻差值。四步AP50–95变化分别为1.14、2.03、1.66和0.09个百分点；面积步骤召回率提高1.59个百分点、精确率下降0.18个百分点，答复和正文均保留该取舍。已经结合既有文献与实现代码澄清高分辨率输出、多尺度融合、通道—空间注意力及损失加权属于已有技术范畴，本文改动限定于四尺度结构、同步融合连接、跨尺度注意力作用位置及前景面积权重配置。原有检测器数值、公式和参考文献保留。新增论述明确相邻变化依赖组件顺序和候选规则，未将响应条件差值写成真实完整网络独立增益；真实单组件训练效果仍需相应网络评价。'
    edit(target,reply)
    original=Document(io.BytesIO(before));oldreview=Document(io.BytesIO(rbefore))
    checks={
      'all_17_table_values_unchanged':[[[c.text for c in row.cells] for row in t.rows] for t in original.tables]==[[[c.text for c in row.cells] for row in t.rows] for t in d.tables],
      'all_74_math_objects_unchanged':[canonical(e) for e in original._element.xpath('.//m:oMath')]==[canonical(e) for e in d._element.xpath('.//m:oMath')],
      'all_49_references_unchanged':[p.text for p in original.paragraphs if re.match(r'^\d+\. ',p.text)]==[p.text for p in d.paragraphs if re.match(r'^\d+\. ',p.text)],
      'superscript_citations_unchanged':[run.text for p in original.paragraphs for run in p.runs if run.font.superscript]==[run.text for p in d.paragraphs for run in p.runs if run.font.superscript],
      'only_target_review_reply_changed':[p.text for p in oldreview.paragraphs if p.text!=oldreply]==[p.text for p in r.paragraphs if p.text!=reply],
      'review_reply_immediately_below_comment':r.paragraphs[100].text==reply,
      'new_result_red':all(str(run.font.color.rgb)=='FF0000' for run in inserted.runs if run.text),
      'all_modified_prose_red':all(all(str(run.font.color.rgb)=='FF0000' for run in ps[c['index_before']].runs if run.text and not run.font.superscript) for c in changes if c['index_before'] is not None),
    }
    assert all(checks.values()),checks
    out=io.BytesIO();d.save(out);rout=io.BytesIO();r.save(rout)
    with ZipFile(io.BytesIO(before)) as a,ZipFile(io.BytesIO(out.getvalue())) as b:
        names=[n for n in a.namelist() if n.startswith('word/media/')]
        checks['all_7_existing_images_unchanged']=all(a.read(n)==b.read(n) for n in names)
    assert manuscript.read_bytes()==before and review.read_bytes()==rbefore
    manuscript.write_bytes(out.getvalue());review.write_bytes(rout.getvalue())
    log=dict(temp_dir=str(tmp),changes=changes,review_before=oldreply,review_after=reply,checks=checks,
             original_hashes={'manuscript':hashlib.sha256(before).hexdigest(),'review':hashlib.sha256(rbefore).hexdigest()},
             revised_hashes={'manuscript':sha(manuscript),'review':sha(review)},
             sources={'F_series_summary':'materials/detector_ablation/tables/F4_test_summary.csv','paired_differences':'materials/detector_ablation/tables/F8_difference_summary.csv','implementation':'experiments/scripts/hospital_models.py'},
             data_recomputed=False,new_references=0,new_tables=0,new_figures=0)
    (REC/'revision.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8')
    protected=[PACK/'materials/detector_ablation/tables/F4_test_summary.csv',PACK/'materials/detector_ablation/tables/F8_difference_summary.csv',ROOT/'experiments/scripts/hospital_models.py']
    (REC/'source_hashes.json').write_text(json.dumps({str(p):sha(p) for p in protected},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'temp_dir':str(tmp),'checks':checks,'changed_paragraphs':len(changes)},ensure_ascii=False))


if __name__=='__main__':main()
