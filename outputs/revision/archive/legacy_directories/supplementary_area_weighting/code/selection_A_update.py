from pathlib import Path
from copy import deepcopy
import hashlib, json, tempfile
from docx import Document
from docx.shared import RGBColor
from lxml import etree

base=Path.cwd().parents[1]
mp=next(base.glob('*manuscript.docx'))
rp=next(base.glob('*一修*.docx'))
materials=next(base.glob('*.xlsx'))
rec=Path('supplementary_area_weighting/records/jove_consolidation')
tmp=Path(tempfile.mkdtemp(prefix='jove_selection_A_'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
record={'choice':'A','scope':'positioning and interpretation only; actual three-detector video comparison remains pending','original_hashes':{'manuscript':sha(mp),'review':sha(rp),'materials':sha(materials)},'temp_dir':str(tmp),'changes':[]}
docs={'manuscript':Document(mp),'review':Document(rp)}
math_before=[etree.tostring(x) for x in docs['manuscript']._element.xpath('//m:oMath')]
old=[p.text for p in docs['manuscript'].paragraphs]
oldr=[p.text for p in docs['review'].paragraphs]

def replace_span(p,old,new):
    assert sum(r.text.count(old) for r in p.runs)==1
    for r in p.runs:
        if old in r.text:
            r.text=r.text.replace(old,new)
            r.font.color.rgb=RGBColor(255,0,0)
            return

tail='Retain A4 as the full-component workflow configuration; assess detector suitability through identity continuity, strict region coverage, event recovery and dwell error rather than the number of architectural components.'
newtail='Use A4 to characterize the full-component workflow under the specified conditions. This choice defines the configuration evaluated for detection-to-tracking failure analysis; comparative detector selection requires the same videos, tracking settings and evaluation rules for B0-full, A2 and A4.'
replace_span(docs['manuscript'].paragraphs[45],tail,newtail)
p=docs['manuscript'].paragraphs[73]
replace_span(p,p.text,p.text+' Higher aggregate recall for A4 therefore requires separate downstream verification in the tracked equipment categories. The present video results characterize A4 workflow behavior and leave the downstream ranking of B0-full, A2 and A4 unresolved.')
p=docs['manuscript'].paragraphs[115]
replace_span(p,p.text,'The workflow produces within-clip equipment trajectories and image-region records. A4 was retained to examine the full-component configuration and its detection-to-tracking failure modes. Its test AP50–95 was 17.25%, compared with A2 at 17.40%, and all five equipment categories had lower A4 test AP50–95 than B0-full. These observations limit the interpretation of A4 as a preferred detector for hospital equipment tracking. The controlled video evaluation characterizes A4 coverage, identity continuity and region records under the reported conditions. Establishing comparative suitability requires B0-full, A2 and A4 predictions on the same videos with identical tracking settings and evaluation procedures. The current evidence supports a diagnostic interpretation of the evaluated workflow.')
p=docs['review'].paragraphs[93]
replace_span(p,p.text,'【方案A已落实：定位与表述已修改，三模型视频验证待补】感谢审稿人3的建议，我已经在Protocol第3.3步、代表性检测结果和Discussion中明确：A4用于完整组件配置的流程诊断及检测—跟踪失效分析，其选用不构成最优检测器结论。我已保留A2部分整体指标更高、A4五类设备AP50–95均低于B0-full的结果，删除依据完整组件配置推断跟踪优势的表述，并将研究结论限定于现有A4流程的观测覆盖、身份连续性和区域记录。本文数值结果保持不变。B0-full、A2和A4在相同视频、跟踪设置和评价规则下的实际端到端对照仍待补充，因此本条完成研究定位与表述修改，尚未完成审稿人要求的比较验证。旧S9计算材料继续外部归档，不作为该比较验证的依据。')

for key, indices, originals in [('manuscript',[45,73,115],old),('review',[93],oldr)]:
    d=docs[key]
    assert all(p.text==originals[i] for i,p in enumerate(d.paragraphs) if i not in indices)
    for i in indices:record['changes'].append({'document':key,'paragraph_index':i,'before':originals[i],'after':d.paragraphs[i].text})
assert math_before==[etree.tostring(x) for x in docs['manuscript']._element.xpath('//m:oMath')]
for key,path in [('manuscript',mp),('review',rp)]:
    (tmp/(key+'_before.bin')).write_bytes(path.read_bytes())
    docs[key].save(path)
    record.setdefault('revised_hashes',{})[key]=sha(path)
assert sha(materials)==record['original_hashes']['materials']
record['checks']={'unrelated_paragraphs_unchanged':True,'native_math_unchanged':True,'materials_unchanged':True,'no_new_experiment_or_metric':True}
(rec/'selection_A_revision.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
v=json.loads((rec/'word_revision.json').read_text('utf-8'))
v['followup_selection_A']={'record':'selection_A_revision.json','previous_revised_hashes':v['revised_hashes']}
v['revised_hashes']=record['revised_hashes']
(rec/'word_revision.json').write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'temp_dir':str(tmp),'changed_paragraphs':4,'status':'saved original Word files'},ensure_ascii=False))
