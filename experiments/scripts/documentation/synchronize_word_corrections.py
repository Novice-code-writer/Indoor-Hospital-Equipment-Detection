"""Synchronize two original Word documents without changing result data."""
import json, shutil, zipfile
from lxml import etree as E
from experiments.scripts.shared.revision_paths import BASE, RECORDS
from experiments.scripts.documentation.apply_source_metadata import word_edit
from experiments.scripts.documentation.complete_source_metadata import sha, NS, txt

OUT = RECORDS/'word_sync_20261218'
MP_UPDATES = {65: '5.7. Initial runs and debugging used an Intel Core i5-4590 processor (3.30 GHz, four cores and four threads), 16 GB RAM and Intel HD Graphics 4600 integrated graphics with shared system memory. Subsequent supplementary runs used an Intel Core i7-14700KF processor (20 cores and 28 threads), 32 GB RAM at 5600 MT/s and an NVIDIA GeForce RTX 5090 D v2 GPU with 24,455 MiB of driver-reported memory. The latter workstation ran NVIDIA driver 610.62 and 64-bit Windows 11 Pro, build 26100. The migration addressed prolonged execution time on the initial system. Benchmark CPU FP32, GPU FP32 and GPU FP16 at input sizes 640, 512 and 416. Use identical weights, thresholds and the first 200 lossless 640×480 PNG frames from Camera2 window 13-1-9_2_rgb at 15 FPS. Set batch size 1 and one thread each for tensor computation and image processing. Pre-read inputs and warm up for five frames.'}

RP_UPDATES = {
25: '【已解决答复】感谢编辑的建议，我已经在结果相应小节引用并讨论现图2、图3和图4，分别说明类别AP、受控跟踪条件差异和护理视频预测输出。正文与图注均采用修订后的编号；本答复中的图号指现稿图号，审稿意见原文及其原图号保留。',
33: '【图号与图注已整理】感谢编辑的建议，现稿主图为图1–5，补充图为S1–S2，独立图文件及正文引用采用相同编号。原补充图S6对应现图S1，原补充图S7对应现图S2；辅助分析图保留在文章外归档。现稿图注说明分图、缩写、单位、匹配规则和评价范围。审稿意见原文中的图号保留，答复采用现稿编号及图像内容定位，图片像素与结果数值保持不变。',
37: '【图表说明、编号与训练口径已整理】感谢编辑的建议，现稿保留主表1–6及补充表S1–S8的独立XLSX文件，主稿提供题注和必要引用。原表1、3、6、7、10、11分别对应现主表1、2、3、4、5、6；原表2、4、5、8、9、13分别对应现补充表S1、S2、S3、S4、S5、S7。现表S6为护理视频输出统计，现表S8为固定预测配对分析。文章外“材料表14–26”沿用实验材料目录编号，与现稿表号分别管理。现表2及正文1.3依据原表3和归档训练配置统一为B0-full、A2、A4均使用1,546张；3,091为可用训练池。B0-full为保留显示标签，对应归档运行B0_half。各表题注解释指标、缩写与单位，全部检测、追踪、计时结果与图片保持原值。',
39: '【已解决答复】感谢编辑的建议，我已经在受控跟踪结果中引用并讨论现表5（原表10），说明Oracle与E2E输入下的IDF1、误报、漏报和身份切换；现表6（原表11）报告覆盖、区域事件与停留误差。原表号与现稿号在答复中分别标注。',
108: '【阶段分析与材料定位已整理】感谢审稿人3的建议，我已经在Discussion保留629→176→173个GT匹配观察的阶段计数，并在Supplemental File 1提供阶段候选去向和DetA/AssA记录。此记录来自归档阶段分析旧S10，其编号不属于现稿补充表S1–S8；文章外对应材料目录为材料表14。原指标不变，阶段快照用于描述观察损失，结论限定在阶段计数与关联指标所支持的范围。',
144: '【事件与边界解释及表号已整理】感谢审稿人3的建议，我已经保留90次标签变化、83次连续帧及7次跨缺失区间的划分，明确它们均为Bed Zone/Outside标签变化。固定输出边界检查及原多边形规则列入Supplemental File 1，正文解释限定为标签敏感性。归档旧补充表S18对应现表S6（护理视频输出统计）；文章外边界敏感性材料为材料表15，二者分别编号。现表S6时间列统一为累计轨迹观测时间，九行原值保留。',
174: '【本轮代码、复算与路径说明已完成；DOI发布另行处理】感谢审稿人3的建议，我已把35个原相关代码文件按功能整合到experiments/scripts，来源快照位于data/revision，记录和结果位于outputs/revision。根README逐表列出输入、生成程序、结果CSV、记录目录和导出参数，统一命令为python experiment.py revision --build及--verify。该入口已重建并核对文章外材料表14–26；这些编号与现稿主表1–6、补充表S1–S8分别管理。训练、检测、关联、视频及原指标复算入口继续保留。TrackEval保留源码标识12c8791b303e0a0b50f753af204249e622d0281a，自定义匹配—缺失—再匹配碎片计数与标准CLEAR Frag分别说明。本轮已完成对应分析材料及复算说明，完整检测器结果、候选响应分析和输出舍入分析按各自计算对象解释。硬件按前期i5-4590核显系统、后期i7-14700KF与RTX 5090 D v2工作站分阶段记录；旧PyTorch 2.0.1+cu117与CUDA 11.7条目仅保留其原环境来源，后期补跑软件版本尚未提供，未将旧值直接标作5090环境。历史来源缺项保留来源状态说明，不改变本轮材料整理完成状态。新版材料尚未上传DOI；本地文件与复算完成状态、公开发布状态分别记录。',
200: '【术语、指标解释及原表类型错误已整理】感谢审稿人3的建议，我已经核对现稿输入帧与检测输出记号；方法3.2将Kalman状态说明为检测框中心、宽高比、高度及其速度，方法4.3分别定义框左右坐标与上下坐标。评价部分以可见GT目标实例为MOTA分母，AP统一解释为Average Precision；结果明确五类设备的A4测试AP50–95均低于B0-full，并保留各类别原值。区域切换恢复比例在正文解释为region-event recall，现表6题注及图3图注解释原图表中的Switch Acc./region-switch accuracy标签。依据原始CSV，原Table 5.xlsx的F8–F13已将10-1-15、10-1-9、11-1-15、11-1-9、13-1-15、13-1-9恢复为文本任务标识，该内容对应现表S3；原Table 13.xlsx的G8已恢复为数值21.30 FPS，该内容对应现表S7。现稿采用独立可编辑XLSX表格，Word保留题注和引用，表格完整列结构保留在各独立文件中。字符与数值类型校正保留原记录含义，实验指标、公式对象及图片保持不变。'
}

def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'change_audit.json').exists(), 'Already applied.'
    mp=next(p for p in BASE.glob('*manuscript.docx') if not p.name.startswith('~'))
    rp=next(p for p in BASE.glob('*12.19*.docx') if not p.name.startswith('~'))
    # Retain the hardware response and add precise manuscript/software scope.
    with zipfile.ZipFile(rp) as z:r=E.fromstring(z.read('word/document.xml'))
    ps=r.xpath('/w:document/w:body/w:p',namespaces=NS)
    RP_UPDATES[41]=txt(ps[41])+' 本轮已同步正文Protocol 5.7；独立材料表的旧硬件条目尚未在本轮修改。旧软件版本按原记录保留，后期补跑软件版本尚未提供，不直接沿用旧环境值。'
    RP_UPDATES[71]=txt(ps[71])+' The two-stage hardware description is now stated in Protocol section 5.7. Previously archived software versions are not assigned to the later workstation without a corresponding environment record.'
    frozen={str(p):sha(p) for p in BASE.glob('*.xlsx') if not p.name.startswith('~')}
    files=[];updates=[]
    for target,changes,name in [(mp,MP_UPDATES,'manuscript_before.docx'),(rp,RP_UPDATES,'review_before.docx')]:
        backup=OUT/name
        if backup.exists():assert sha(backup)==sha(target)
        else:shutil.copy2(target,backup)
        before=sha(target)
        changes_audit=word_edit(target,changes)
        files.append(dict(path=str(target),backup=str(backup),before_sha256=before,after_sha256=sha(target)))
        updates.append(dict(path=str(target),changes=changes_audit))
    assert all(sha(p)==h for p,h in frozen.items())
    (OUT/'change_audit.json').write_text(json.dumps(dict(files=files,updates=updates,unchanged_files=frozen),ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text('Two original Word files synchronized in place. Manuscript Protocol 5.7 states author-confirmed two-stage hardware. Replies clarify table numbering, analysis scope, environment provenance and technical corrections. No result values, figures, equations, workbooks or DOI publication action changed. change_audit.json records paragraph edits and hashes; *_before.docx are internal backups. Software versions on the later workstation remain unprovided and are not inferred from older records.\n',encoding='utf-8')
    print('Synchronized original Word documents: manuscript 1 paragraph; replies',len(RP_UPDATES),'paragraphs.')

if __name__=='__main__':main()
