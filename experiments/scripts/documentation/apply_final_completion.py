"""Complete original-source attribution and current-host metadata in place."""
from pathlib import Path
from copy import deepcopy
import csv,html,json,re,shutil,zipfile
from lxml import etree as E
from experiments.scripts.documentation.reference_sources import OUT
from experiments.scripts.documentation.complete_source_metadata import W,NS,txt,sha
from experiments.scripts.documentation.apply_source_metadata import readzip,savezip,xml,red,word_edit,S
from experiments.scripts.shared.revision_paths import PROJECT

XMLSPACE='{http://www.w3.org/XML/1998/namespace}space'
def run(text,properties,sup=False):
    r=E.Element('{'+W+'}r');pr=deepcopy(properties) if properties is not None else E.Element('{'+W+'}rPr')
    color=pr.find('{'+W+'}color')
    if color is None:color=E.SubElement(pr,'{'+W+'}color')
    color.set('{'+W+'}val','FF0000')
    va=pr.find('{'+W+'}vertAlign')
    if va is not None:pr.remove(va)
    if sup:E.SubElement(pr,'{'+W+'}vertAlign',attrib={'{'+W+'}val':'superscript'})
    r.append(pr);E.SubElement(r,'{'+W+'}t',attrib={XMLSPACE:'preserve'}).text=text
    return r
def insert(p,pos,segments):
    offset=0
    body_run=max(p.findall('{'+W+'}r'),key=lambda rr:len(txt(rr)))
    body_properties=body_run.find('{'+W+'}rPr')
    for r in list(p):
        if r.tag!='{'+W+'}r':continue
        ts=r.findall('{'+W+'}t');text=''.join(t.text or '' for t in ts)
        if offset<=pos<=offset+len(text) and ts:
            assert len(ts)==1
            before,after=text[:pos-offset],text[pos-offset:];pr=r.find('{'+W+'}rPr');i=p.index(r)
            ts[0].text=before
            for value,sup in segments:
                i+=1;p.insert(i,run(value,body_properties,sup))
            if after:i+=1;p.insert(i,run(after,pr))
            return
        offset+=len(text)
    raise ValueError((pos,txt(p)))
def ids(text):
    if text.startswith('@'):return text.split(',')
    values=[]
    for part in text.replace(' ','').split(','):
        span=re.split('[–-]',part)
        values.extend(range(int(span[0]),int(span[-1])+1))
    return values
def display(numbers):
    if len(numbers)>1 and numbers==list(range(numbers[0],numbers[-1]+1)):return f'{numbers[0]}–{numbers[-1]}'
    return ','.join(map(str,numbers))
def author_list(m):
    names=[]
    for a in m['author'][:6]:
        initial=''.join(x[0].upper() for x in re.findall(r'[^\W\d_]+',a.get('given',''),re.UNICODE))
        names.append(a['family']+' '+initial)
    return ', '.join(names)+(', et al' if len(m['author'])>6 else '')
def metadata(name):return json.loads((OUT/'crossref'/f'{name}.json').read_text('utf-8'))['message']

def main():
    before=json.loads((OUT/'before.json').read_text('utf-8'));assert all(sha(x['path'])==x['before_sha256'] for x in before),'Already applied or files changed; inspect audit.'
    mp=Path(before[0]['path']);rp=Path(before[1]['path']);mat=Path(before[2]['path'])
    entries=readzip(mp);r=E.fromstring(entries['word/document.xml'][1]);body=r.find('{'+W+'}body');ps=body.findall('{'+W+'}p');original=[txt(p) for p in ps]
    old_refs=json.loads((OUT/'original_references.json').read_text('utf-8'));assert len(ps)==176
    # Cite datasets once, after the paragraph identifying their secondary use.
    insert(ps[16],len(txt(ps[16]))-1,[('@setlabs,@openrobocare',True)])
    # The supplied step-number run has different formatting from its body.
    # Retain both, replacing only the substantive body run.
    body_text=ps[20].xpath('.//w:t',namespaces=NS);assert len(body_text)==2
    body_text[1].text='Reuse the released Patients + Equipment in Hospital images and their existing axis-aligned annotations. Identify the analysed snapshot through the archived image inventory, selected training list, class mapping and annotation hashes. Read each label as class ID and normalized center, width and height; convert boxes to original-image pixels. Preserve the released class mapping and independent validation/test partitions.'
    insert(ps[27],len('2.3. '),[('EfficientDet uses a weighted bidirectional feature pyramid',False),('@efficientdet',True),('. ',False)])
    insert(ps[29],len('2.5. '),[('CBAM combines channel and spatial attention',False),('@cbam',True),('. ',False)])
    insert(ps[43],txt(ps[43]).index('wheelchairs.')+len('wheelchairs'),[('@bytetrack',True)])
    insert(ps[61],txt(ps[61]).index('(MOTA).')+len('(MOTA)'),[('@trackeval,@hota',True)])
    mapping={};citation_audit=[]
    for i,p in enumerate(ps[:126]):
        for rr in p.xpath('.//w:r[w:rPr/w:vertAlign[@w:val="superscript"]]',namespaces=NS):
            text=txt(rr)
            if text=='*':continue
            assert re.fullmatch(r'[0-9–, \-]+',text) or text.startswith('@'),text
            group=ids(text);assert len(group)<=3
            for key in group:
                assert key not in mapping,('duplicate citation',key)
                mapping[key]=len(mapping)+1
            value=display([mapping[x] for x in group]);ts=rr.findall('{'+W+'}t');ts[0].text=value
            for t in ts[1:]:t.text=''
            color=rr.find('{'+W+'}rPr/{'+W+'}color')
            if color is not None:color.set('{'+W+'}val','FF0000')
            citation_audit.append(dict(paragraph=i,keys=group,new=value))
    assert len(mapping)==56 and all(i in mapping for i in range(1,50))
    # Keep the supplied Vancouver convention. Correct authors from registered
    # records, retaining published volume years and official article identifiers.
    refs={};verification=[]
    for ref in old_refs:
        key=ref['old_number'];text=ref['text'].split('. ',1)[1]
        if ref['doi']:
            m=metadata(f'old_{key:02}');title=html.unescape(re.sub('<[^>]+>','',m['title'][0]));norm=lambda s:re.sub(r'[^a-z0-9]','',s.lower())
            assert norm(title) in norm(ref['text']),(key,title)
            text=author_list(m)+'. '+text.split('. ',1)[1]
            verification.append(dict(old_number=key,doi=ref['doi'],title_matches=True,authors=len(m['author']),published_print=m.get('published-print'),published_online=m.get('published-online'),volume=m.get('volume'),issue=m.get('issue'),page=m.get('page'),article_number=m.get('article-number')))
        refs[key]=text
    refs['@setlabs']='SETLabs. Patients + Equipment in Hospital dataset [dataset on the Internet]. Roboflow Universe; 2025 [cited 2026 Dec 18]. Available from: https://universe.roboflow.com/setlabs/patients-equipment-in-hospital-qxcib. License: CC BY 4.0.'
    refs['@openrobocare']=author_list(metadata('openrobocare'))+'. OpenRoboCare: a multimodal multi-task expert demonstration dataset for robot caregiving. In: 2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). IEEE; 2025. p. 2661–2668. doi: 10.1109/IROS60139.2025.11247516.'
    refs['@efficientdet']=author_list(metadata('efficientdet'))+'. EfficientDet: scalable and efficient object detection. In: 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). IEEE; 2020. p. 10778–10787. doi: 10.1109/CVPR42600.2020.01079.'
    refs['@cbam']=author_list(metadata('cbam'))+'. CBAM: convolutional block attention module. In: Computer Vision – ECCV 2018. Cham: Springer; 2018. p. 3–19. doi: 10.1007/978-3-030-01234-2_1.'
    refs['@bytetrack']=author_list(metadata('bytetrack'))+'. ByteTrack: multi-object tracking by associating every detection box. In: Computer Vision – ECCV 2022. Cham: Springer; 2022. p. 1–21. doi: 10.1007/978-3-031-20047-2_1.'
    hota=metadata('hota');hota['author'][1]['family']='Ošep'
    refs['@hota']=author_list(hota)+'. HOTA: a higher order metric for evaluating multi-object tracking. Int J Comput Vis. 2021;129(2):548–578. doi: 10.1007/s11263-020-01375-2.'
    refs['@trackeval']='TrackEval contributors. TrackEval [computer program on the Internet]. Commit 12c8791b303e0a0b50f753af204249e622d0281a [cited 2026 Dec 18]. Available from: https://github.com/JonathonLuiten/TrackEval/tree/12c8791b303e0a0b50f753af204249e622d0281a.'
    # Replace just the reference paragraphs, using the supplied reference style.
    templates={i:deepcopy(ps[126+i]) for i in range(1,50)}
    for p in ps[127:176]:body.remove(p)
    ref_audit=[]
    for key,n in sorted(mapping.items(),key=lambda x:x[1]):
        template=deepcopy(templates[key if isinstance(key,int) else 49]);red(template,f'{n}. '+refs[key]);body.insert(body.index(body.find('{'+W+'}sectPr')),template)
        ref_audit.append(dict(key=key,number=n,text=f'{n}. '+refs[key]))
    savezip(mp,entries,{'word/document.xml':xml(r)})
    (OUT/'reference_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'citation_map.json').write_text(json.dumps(dict(mapping={str(k):v for k,v in mapping.items()},citations=citation_audit,references=ref_audit),ensure_ascii=False,indent=2),encoding='utf-8')
    # Apply artifact-authored values while retaining all unrelated XLSX parts.
    plan=json.loads((OUT/'material_plan.json').read_text('utf-8'));m_entries=readzip(mat);mr=E.fromstring(m_entries['xl/worksheets/sheet1.xml'][1]);auth=readzip(OUT/'materials_authored.xlsx');ar=E.fromstring(auth['xl/worksheets/sheet1.xml'][1]);cells=[]
    for edit in plan['edits']:
        c=mr.find('.//{'+S+'}c[@r="'+edit['cell']+'"]')
        if c is None:
            row=mr.find('.//{'+S+'}row[@r="'+edit['cell'][1:]+'"]');c=E.SubElement(row,'{'+S+'}c',r=edit['cell'])
            neighbor=row.find('{'+S+'}c[@r="B'+edit['cell'][1:]+'"]')
            if neighbor is not None and neighbor.get('s'):c.set('s',neighbor.get('s'))
            row[:]=sorted(row,key=lambda el:el.get('r',''))
        ac=ar.find('.//{'+S+'}c[@r="'+edit['cell']+'"]');assert ac is not None
        if ac.get('t')=='s':
            st=E.fromstring(auth['xl/sharedStrings.xml'][1]);value=''.join(st[int(ac.find('{'+S+'}v').text)].itertext())
        elif ac.get('t')=='inlineStr':value=''.join(ac.find('{'+S+'}is').itertext())
        else:value=ac.find('{'+S+'}v').text
        assert value==edit['value']
        cells.append(dict(cell=edit['cell'],before_xml=E.tostring(c,encoding='unicode'),after=value))
        for ch in list(c):c.remove(ch)
        c.set('t','inlineStr');E.SubElement(E.SubElement(c,'{'+S+'}is'),'{'+S+'}t').text=value
    for rownum in [3,6]:
        row=mr.find('.//{'+S+'}row[@r="'+str(rownum)+'"]');row.set('ht','66');row.set('customHeight','1')
    savezip(mat,m_entries,{'xl/worksheets/sheet1.xml':xml(mr)})
    new_numbers={str(k):v for k,v in mapping.items()}
    replies={
    19:'【数据入口与本地快照记录已补充；上游历史版号未留存】感谢编辑的建议，我已补充SETLabs项目与OpenRoboCare原始论文的直接引用，保留官方入口、图像数量、58类映射及分析窗口。本地已核对1,546张训练名单与2,870条图像清单（训练1,546、验证882、测试442），训练名单和data.yaml哈希均与归档manifest相符；相关文件路径、哈希与记录快照标识保存于dataset_snapshot_receipt.json。完整3,091张可用训练池的名单及原始像素未在该清单中保留，公开项目当前版本数量也不能推断历史下载版号，故仍保留该项来源限制。',
    41:'【本机CPU和当前模型配置已补充】感谢编辑的建议，我已按当前环境补充Intel Core i5-4590、3.30 GHz、4核4线程，并读取本地Codex配置中的gpt-6.1-sol标识；材料表明确其属于本次整理与分析环境，原GPU训练/计时记录另行保留，未由当前CPU推定历史训练主机。GPT条目区分当前配置与已有图像素材的生成记录。材料官方入口及固定提交继续保留；按作者确认，draw.io版本不再列为待办。',
    50:f'【Vancouver格式及引用顺序已整理】感谢编辑的建议，我已逐项读取原有48条DOI文献的Crossref记录，核对题名与DOI并统一作者截断格式；原软件条目保留正式软件来源。补入数据集、融合、注意力、ByteTrack、HOTA及评价软件7项直接出处后，现稿共56条，正文按首次出现顺序重排为1–56，每处至多3篇且各条仅引用一次。HOTA采用正式卷年2021，EfficientDet采用IEEE DOI登记页码10778–10787；原始会议论文、旧年份和软件/数据来源均按真实类型著录，未改称近期英文期刊论文。所有实验结果与图保持原值。',
    52:'【已解决答复】感谢编辑的建议，YOLOv8官方软件来源仍为第31条；本轮补充其他原始出处后，正文引用及文后56项条目已按首次出现顺序统一核对。实际运行版本继续在独立材料表记录，原始发布来源与实验环境版本分别表述。',
    71:'Thank you for your comment. The archived detector/video benchmark reports a GPU with 2 GiB of memory, and its execution settings are retained. The current revision-analysis workstation was identified separately as an Intel Core i5-4590 system. This current-host identification does not establish the CPU used for the archived detector runs. The added numerical analyses and the archived GPU measurements retain their respective execution scope.',
    157:'【训练名单与快照记录已核对；历史版本及视觉近重复仍待核】感谢审稿人3的建议，三组训练量已据归档运行与原表3统一为1,546张，3,091为可用训练池。现有1,546张训练名单与清单训练项逐名相符，名单和data.yaml的SHA-256与归档manifest相符，2,870条清单及其记录快照标识已存dataset_snapshot_receipt.json。历史manifest中B0_training_data的全量训练文字与所选B0_half运行不一致，已在来源记录单独保留并依据该运行的args.yaml和模型审计解释，未覆盖历史文件。完整3,091张训练池名单和源像素仍缺，未以文件名或哈希检查替代视觉近重复。表16、22继续分别保留固定预测抽样和训练量/种子响应材料的统计范围；实际训练敏感性实证仍待执行。',
    186:f'【原始方法出处与正文引用已补齐】感谢审稿人3的建议，我已在正文直接引用SETLabs数据源（第{mapping["@setlabs"]}条）、OpenRoboCare原始论文（第{mapping["@openrobocare"]}条）、EfficientDet（第{mapping["@efficientdet"]}条）、CBAM（第{mapping["@cbam"]}条）、ByteTrack（第{mapping["@bytetrack"]}条）、TrackEval（第{mapping["@trackeval"]}条）和HOTA（第{mapping["@hota"]}条），并重排现稿56条文献。方法2.3、2.5保留本文同步相邻尺度轮次、跨轮卷积共享、无学习归一化边权，以及P3通道门控与P2空间门控的实现描述，区分其与原始BiFPN、CBAM结构。原有DOI文献题名、作者和出版元数据已通过Crossref核对，完整记录与编号映射随项目保留。'}
    reply_audit=word_edit(rp,replies)
    manuscript_changes=[dict(paragraph=i,before=original[i],after=txt(ps[i])) for i in range(126) if original[i]!=txt(ps[i])]
    audit=dict(files=[dict(x,after_sha256=sha(x['path'])) for x in before],manuscript_changes=manuscript_changes,references=ref_audit,review_changes=reply_audit,material_changes=cells,results_and_figures_unchanged=True,uploaded=False)
    (OUT/'change_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text('''# 本机信息与原始出处补齐

`current_environment.json`记录CIM读取的CPU和本地配置中的模型标识，不记录密钥或其他配置内容。

`crossref/`为48条既有DOI文献及5条原始方法/数据论文的正式登记记录；`reference_verification.json`记录核验字段，`citation_map.json`定位正文引用与56项文献。

`dataset_snapshot_receipt.json`记录现有训练名单、图像清单、配置和模型审计的路径/哈希及历史文字矛盾。该记录不替代缺失源图像的视觉近重复扫描。

`material_plan.json`记录材料表逐单元格修改；`change_audit.json`和`before.json`记录三份原文件修改前后哈希；`before_*`为内部备份，预览及PDF仅作内部排版核对。

活动程序位于`experiments/scripts/documentation/reference_sources.py`、`prepare_final_completion.py`、`apply_final_completion.py`及`experiments/scripts/reporting/complete_material_metadata.mjs`。补齐已执行，回放前须核对备份与审计，避免覆盖后续修改。

来源许可核对采用OpenRoboCare官方下载页；允许研究用途并要求署名、隐私保护，另有再分发限制。图4既有截图的单独发表授权和本机构二次使用依据仍缺记录。代码仓库最终发布时只纳入具备分发依据的材料。


''',encoding='utf-8')
    print('Updated manuscript citations (56 references), eight replies and six material cells. Measurements unchanged.')

if __name__=='__main__':main()
