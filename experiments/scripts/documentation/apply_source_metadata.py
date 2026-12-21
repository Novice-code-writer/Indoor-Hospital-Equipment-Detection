"""Apply authored workbook cells and red Word corrections with a change audit."""
from pathlib import Path
from copy import deepcopy
import json, zipfile, shutil
from lxml import etree as E
from experiments.scripts.documentation.complete_source_metadata import OUT, NS, W, txt, sha
from experiments.scripts.shared.revision_paths import BASE, PROJECT
S='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
P='http://schemas.openxmlformats.org/package/2006/relationships'

def readzip(f):
    with zipfile.ZipFile(f) as z:return {i.filename:(i,z.read(i.filename)) for i in z.infolist()}
def savezip(f,entries,replacements):
    temp=OUT/'scoped_update.zip'
    with zipfile.ZipFile(temp,'w') as z:
        for n,(info,data) in entries.items():z.writestr(info,replacements.get(n,data))
        for n,data in replacements.items():
            if n not in entries:z.writestr(n,data)
    assert zipfile.ZipFile(temp).testzip() is None
    shutil.copyfile(temp,f);temp.unlink()
def xml(r):return E.tostring(r,encoding='UTF-8',xml_declaration=True,standalone=True)
def red(p,new):
    nodes=p.xpath('.//w:t',namespaces=NS);assert nodes
    nodes[0].text=new
    for t in nodes[1:]:t.text=''
    for run in p.xpath('.//w:r',namespaces=NS):
        prop=run.find('{'+W+'}rPr')
        if prop is None:prop=E.Element('{'+W+'}rPr');run.insert(0,prop)
        c=prop.find('{'+W+'}color')
        if c is None:c=E.SubElement(prop,'{'+W+'}color')
        c.set('{'+W+'}val','FF0000')
def word_edit(f,updates):
    entries=readzip(f);r=E.fromstring(entries['word/document.xml'][1]);ps=r.xpath('/w:document/w:body/w:p',namespaces=NS)
    audit=[];orig=[txt(p) for p in ps]
    for i,new in updates.items():audit.append(dict(paragraph=i,before=txt(ps[i]),after=new));red(ps[i],new)
    assert all(txt(p)==orig[i] for i,p in enumerate(ps) if i not in updates)
    savezip(f,entries,{'word/document.xml':xml(r)})
    return audit

def main():
    manifest=json.loads((OUT/'before.json').read_text('utf-8'))
    assert all(sha(x['path'])==x['before_sha256'] for x in manifest),'Already changed; inspect audit rather than replaying.'
    plans=json.loads((OUT/'spreadsheet_plan.json').read_text('utf-8'))
    changes=[]
    for n,p in enumerate(plans):
        f=Path(p['path']);entries=readzip(f);root=E.fromstring(entries['xl/worksheets/sheet1.xml'][1])
        authored=readzip(OUT/f'authored_{n}.xlsx');a=E.fromstring(authored['xl/worksheets/sheet1.xml'][1])
        strings=[]
        if 'xl/sharedStrings.xml' in authored:
            st=E.fromstring(authored['xl/sharedStrings.xml'][1]);strings=[''.join(t.itertext()) for t in st]
        replacements={};audit=[]
        for ed in p['edits']:
            cell=root.find(f'.//{{{S}}}c[@r="{ed["cell"]}"]')
            if cell is None:
                row=root.find(f'.//{{{S}}}row[@r="{ed["cell"][1:]}"]');cell=E.SubElement(row,'{'+S+'}c',r=ed['cell'])
                # Match the neighboring catalog style, including wrapping and font.
                neighbor=row.find(f'{{{S}}}c[@r="B{ed["cell"][1:]}"]')
                if neighbor is not None and neighbor.get('s'):cell.set('s',neighbor.get('s'))
                row[:]=sorted(row,key=lambda c: (len(''.join(x for x in c.get('r','') if x.isalpha())),''.join(x for x in c.get('r','') if x.isalpha())))
            authored_cell=a.find(f'.//{{{S}}}c[@r="{ed["cell"]}"]');assert authored_cell is not None
            value=ed['value']
            if authored_cell.get('t')=='s':actual=strings[int(authored_cell.find('{'+S+'}v').text)]
            elif authored_cell.get('t')=='inlineStr':actual=''.join(authored_cell.find('{'+S+'}is').itertext())
            elif authored_cell.get('t')=='str':actual=authored_cell.find('{'+S+'}v').text
            else:actual=float(authored_cell.find('{'+S+'}v').text)
            assert actual==value,(actual,value)
            audit.append(dict(cell=ed['cell'],previous_xml=E.tostring(cell,encoding='unicode'),value=value,url=ed.get('url')))
            for child in list(cell):cell.remove(child)
            if isinstance(value,str):
                cell.set('t','inlineStr');E.SubElement(E.SubElement(cell,'{'+S+'}is'),'{'+S+'}t').text=value
                if n==0:cell.set('s',root.find('.//{'+S+'}c[@r="F5"]').get('s'))
            else:
                cell.attrib.pop('t',None);E.SubElement(cell,'{'+S+'}v').text=str(value)
                if n==1:
                    styles=E.fromstring(entries['xl/styles.xml'][1]);xfs=styles.find('{'+S+'}cellXfs')
                    style=deepcopy(xfs[int(root.find('.//{'+S+'}c[@r="G7"]').get('s','0'))])
                    style.set('numFmtId','2');style.set('applyNumberFormat','1')
                    cell.set('s',str(len(xfs)));xfs.append(style);xfs.set('count',str(len(xfs)))
                    replacements['xl/styles.xml']=xml(styles)
            if ed.get('url'):
                h=root.find('{'+S+'}hyperlinks')
                if h is None:
                    h=E.Element('{'+S+'}hyperlinks')
                    # Place after sheet data/merges, before page and drawing settings.
                    following=next((i for i,x in enumerate(root) if E.QName(x).localname in ['printOptions','pageMargins','pageSetup','headerFooter','drawing','extLst']),len(root));root.insert(following,h)
                relname='xl/worksheets/_rels/sheet1.xml.rels'
                rel=E.fromstring(replacements.get(relname,entries.get(relname,(None,b'<Relationships xmlns="'+P.encode()+b'"/>'))[1]))
                rid='rIdSource'+str(len(rel)+1)
                E.SubElement(rel,'{'+P+'}Relationship',Id=rid,Type=R+'/hyperlink',Target=ed['url'],TargetMode='External')
                E.SubElement(h,'{'+S+'}hyperlink',ref=ed['cell'],attrib={'{'+R+'}id':rid})
                replacements[relname]=xml(rel)
        replacements['xl/worksheets/sheet1.xml']=xml(root);savezip(f,entries,replacements)
        changes.append(dict(path=str(f),cells=audit))
    mp=Path(manifest[0]['path']);rp=Path(manifest[1]['path'])
    with zipfile.ZipFile(mp) as z:r=E.fromstring(z.read('word/document.xml'))
    ps=r.xpath('/w:document/w:body/w:p',namespaces=NS)
    old='A2 and A4 share this subset; B0-full uses the full training pool as a reference.'
    assert old in txt(ps[21])
    updates={21:txt(ps[21]).replace(old,'B0-full, A2 and A4 share this 1,546-image subset. The retained B0-full display label corresponds to the archived B0_half run; the 3,091-image count describes the available training pool.'),
      175:'49. Suakanto S, Hidayat MF, Hamami F, Raffei AFM, Nuryatno E. Object detection of hospital assets using computer vision with generative adversarial networks method. Jurnal Infotel. 2025;17(1):17–37. doi: 10.20895/infotel.v17i1.1277.'}
    changes.append(dict(path=str(mp),paragraphs=word_edit(mp,updates)))
    with zipfile.ZipFile(rp) as z:r=E.fromstring(z.read('word/document.xml'))
    ps=r.xpath('/w:document/w:body/w:p',namespaces=NS)
    updates={
    35:'【来源和使用条款已补充；截图发表授权待核】感谢编辑的建议，我已补充OpenRoboCare官方下载页的使用依据：该页标注BSD-3-Clause，同时列出研究用途、署名、隐私保护及未经许可不得再分发等条件。来源页面为https://emprise.cs.cornell.edu/robo-care/docs/download.html，具体会话与分析窗口继续保留。图1为作者在draw.io中绘制的方法图，GPT参考插图与数据集输入图像用途已区分。图4截图的单独发表许可仍缺明确记录，画面不出现可识别人脸也不替代该项许可；本轮未把研究使用条件写成已取得截图发表或再分发授权。',
    41:'【版本标识和官方入口已补充；缺失历史信息保留待核】感谢编辑的建议，我已在原材料表Catalog Number栏补充21项软件、设备及数据来源的版本或标识，并设置通向官方产品、项目、版本标签或固定提交的链接。原有22项材料、说明和环境区分保留，TrackEval固定到12c8791b303e0a0b50f753af204249e622d0281a。未记录的GPT型号、draw.io版本和原始Python环境未据当前软件版本回填；工作站CPU型号及数据下载历史版本仍缺来源记录。',
    37:'【图表说明与训练口径已整理】感谢编辑的建议，我已保留主表1–6及补充表S1–S8的独立XLSX文件，主稿保留题注和必要引用，详细材料继续在文章外按功能整理。投稿表2及正文1.3依据原表3和归档训练配置统一为B0-full、A2、A4均使用1,546张；3,091为可用训练池。B0-full为保留显示标签，其对应归档运行B0_half。全部检测、追踪、计时结果与图片保持原值。',
    50:txt(ps[50]).replace('当前第49条与其他条目的格式仍需统一','当前第49条已按现有Vancouver格式统一，删除[J]并调整年份、卷期、页码和doi的排列；全表作者、刊名及原始方法来源仍需最终核对'),
    157:'【训练量冲突已消除；历史版本、视觉近重复及训练敏感性实证待核】感谢审稿人3的建议，我已依据原表3、B0_half训练args.yaml及closed_loop_20261026/audit_details.json核清训练量：三组均为1,546张，3,091为可用训练池。正文1.3及投稿表2已同步修正，B0-full显示标签保留并解释其对应归档运行B0_half，全部性能数值保持原值。划分名单、58输出索引和GT缺失类别规则继续保留；表16报告固定预测的配对图像抽样不确定性，A4−A2测试AP50–95差值为−0.131个百分点，95%区间为[−0.990,0.942]。表22所列773、1,546、2,319和3,091训练量条件为参数响应设定，不能替代重复网络训练或训练种子变化。完整原始训练名单、历史下载版本及跨划分视觉近重复证据仍缺直接记录，未据后补材料宣布这些项已完成。',
    179:'【官方使用条款和训练记录已补充；历史版本及发表许可待核】感谢审稿人3的建议，我已补充SETLabs公开项目入口和CC BY 4.0标识，保留OpenRoboCare官方项目、会话和分析窗口，并核对官方下载页的研究使用、署名、隐私及再分发限制。相关出处及适用范围已写入项目来源记录。源数据采集审批与本文二次设备分析仍分别表述；原始下载版本、截图发表/再分发许可及本机构二次使用依据仍缺直接记录。训练量冲突已据归档配置修正为三组共享1,546张，未改变结果数值或图片。本轮未执行DOI发布。',
    186:'【原始出处已归档；正文直接著录与全表核验待完成】感谢审稿人3的建议，我已核对ByteTrack原始论文DOI 10.1007/978-3-031-20047-2_1、HOTA原始论文DOI 10.1007/s11263-020-01375-2及TrackEval固定提交入口，并将这些记录与两项数据集官方来源归入source_provenance.json。现稿49条文献中的第49条已按现有Vancouver格式统一；原第15、30条和原第32条残缺条目此前已处理。原始ByteTrack属于会议论文、HOTA正式卷年为2021，数据和软件属于独立来源类型，未把它们改称近期英文期刊论文。原始方法直接编号著录、融合与注意力的源方法辨析及全表作者/刊名/卷期页核验仍保留待完成，不把来源归档等同完成正文引用。',
    200:'【原表类型错误已修正】感谢审稿人3的建议，我已依据原始CSV修正Table 5的F8–F13，将10-1-15、10-1-9、11-1-15、11-1-9、13-1-15和13-1-9恢复为文本任务标识；Table 13的G8恢复为数值21.30 FPS，避免显示为21:30时间。上述校正恢复原记录的字符和数值含义，未重新估计或调整任何实验指标。原表结构、其他单元格、文章图片及性能数据保留。'}
    changes.append(dict(path=str(rp),paragraphs=word_edit(rp,updates)))
    audit=dict(passed=True,changes=changes,files=[dict(x,after_sha256=sha(x['path'])) for x in manifest],result_measurements_unchanged=True,figures_unchanged=True,doi_uploaded=False)
    (OUT/'change_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    readme='''# 来源与记录补齐（2026-12-18）

- `source_provenance.json`：官方数据入口、使用条款、原始算法出处及训练量依据；未知版本保留为空。
- `spreadsheet_plan.json`：四份工作簿逐单元格修改计划，材料链接指向固定版本或官方入口。
- `change_audit.json`：六份原文件修改前后哈希、单元格与段落差异。
- `before_*.docx`、`before_*.xlsx`：内部备份；`before.json`记录各备份对应原路径。
- `before_*.png`、`after_*.png`：Excel修改前后预览；`authored_*.xlsx`为内部中间文件。

生成程序：`experiments/scripts/documentation/complete_source_metadata.py`准备计划；`experiments/scripts/reporting/repair_source_workbooks.mjs`用artifact-tool编写；`experiments/scripts/documentation/apply_source_metadata.py`仅回写目标单元格与段落，保留原ZIP其他部件。

未执行DOI上传。
'''
    (OUT/'README.md').write_text(readme,encoding='utf-8')
    print('Applied six scoped file updates; audit saved. No repository upload.')

if __name__=='__main__':main()
