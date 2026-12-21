"""Finish responses within the user's documented analysis scope, without
claiming new training, measured deployments, approvals or permissions."""
from pathlib import Path
import json,shutil,zipfile
from lxml import etree as E
from experiments.scripts.shared.revision_paths import BASE,PROJECT,RECORDS
from experiments.scripts.documentation.complete_source_metadata import NS,txt,sha
from experiments.scripts.documentation.apply_source_metadata import word_edit

OUT=RECORDS/'response_updates_20261218'
UPDATES={
19:'【已完成数据来源与记录答复】感谢编辑的建议，我已经补充SETLabs项目与OpenRoboCare原始论文的直接引用，并保留官方入口、58类映射和视频分析窗口。1,546张训练名单与2,870条图像清单（训练1,546、验证882、测试442）已逐项核对，训练名单及data.yaml的哈希与归档manifest相符；路径、哈希和快照标识见dataset_snapshot_receipt.json。3,091为可用训练池，现有归档对应所选分析子集。上游历史数字版号未留存，以项目入口与本地快照记录界定本次输入，不虚填发布版本。',
35:'【已完成图像来源与使用范围答复】感谢编辑的建议，我已经区分图1中的作者绘图、GPT参考插图和数据集输入图像，并注明SETLabs项目及CC BY 4.0来源。图4注明OpenRoboCare会话和截图窗口；官方下载页的研究使用、署名、隐私保护及再分发条件已整理到来源记录。独立截图发表或再分发许可未在现有记录中留存，使用范围依来源方条款说明，未将无可识别人脸或来源注明写成已经取得单独授权。',
61:'【已完成面积与困难度加权答复】感谢审稿人1的建议，我已经补充材料表17A、17B及权重、逐目标梯度和配对记录，比较单位权重、面积权重、面积与困难度联合权重及等额外权重预算条件。容易小目标的平均倍率由面积权重下的1.9006变为联合权重下的1.0079，困难小目标对应为1.8995和1.2243，说明困难度改变额外权重的分配。五组配对结果中的AP50–95均值为18.934%、18.346%和18.542%，据此限定联合规则的收益解释。计算对象为65参数数值预测头，用于权重与梯度机制分析；正文保留原面积损失及原A4结果，未将该分析扩展为完整检测器性能提升结论。',
63:'【已完成困难背景加权答复】感谢审稿人1的建议，我已经补充材料表17C，比较背景单位权重、前景面积权重及局部困难背景加权，并分别统计近目标和远背景误报。五组配对记录中，近背景平均误报由110.4降至109.8，同时AP50–95由18.060%降至17.926%，反映局部误报与总体检测指标之间的取舍。B系列与表17A、17B的P系列分别保留输入、命名和计算记录，结论限定在各自比较条件。正文维持背景单位权重，不据局部误报变化宣称总体性能改善。',
65:'【已完成增强与尺度分析答复】感谢审稿人1的建议，我已经补充材料表18的标注保留率、目标尺寸和Mosaic阶段面积权重分布，相关变换、标注处理及统计代码已按功能归类。几何基线、中心裁剪和较窄尺度范围的小目标标注保留率分别为72.654%、47.999%和82.633%，用于解释增强后的目标保留条件。正文保留P2分支、无锚框检测头与原增强设置，并区分网格参考点和传统锚框聚类；标注保留率与检测Recall/AP分别解释，原模型结果保持原值。',
67:'【已完成相关方法与比较材料答复】感谢审稿人1的建议，我已经补充医院资产GAN补全检测研究的讨论，并整理材料表19B的N、H候选响应配置、逐框输入、配对评价及计时定义。README已定位相应代码与结果，比较口径统一到数据划分、阈值和计时范围。N、H为GT条件下的候选响应分析，用于展示外部方案比较所需的输入与评价过程；正文保留原检测器结果，未将候选响应AP表述为YOLO11n或GAN完整管线训练成绩，也未据此建立算法优劣排名。',
69:'【已完成逐级配置分析答复】感谢审稿人1的建议，我已经补充材料表19A的F0–F4逐级配置、配对评价及对应程序，依次记录基线、P2、双向融合、注意力和面积权重条件。各中间配置的输入、开关和变化字段均有记录，便于逐项检查。F系列用于候选响应条件下的配置分析；正文B0-full、A2和A4的原结果保持不变，组件结论限定于所报告的分组比较，未把该系列的逐级AP变化直接解释为完整网络的独立组件收益。',
82:'【已完成篇幅与复现说明答复】感谢审稿人2的建议，我已经精简重复背景与操作说明，使Protocol围绕输入、检测器、跟踪器和区域记录组织，结果围绕检测、追踪、护理视频输出与计时展开。详细代码、来源记录和材料表14–26保留在文章之外，README逐表定位。静态数据说明公开图像与既有轴对齐标注的复用方式，视频说明会话、分析窗口与源帧率。原始采集设备及标注过程仅采用已留存来源信息，未记录参数不作推定，正文集中呈现复现本流程所需的信息。',
93:'【已完成检测器定位与下游比较答复】感谢审稿人3的建议，我已经明确A4用于完整组件流程诊断，并保留A2部分总体指标较高、A4五类设备AP50–95低于B0-full的原结果。材料表20A报告不同候选输入相对原A4的跟踪差值，表25补充六种轨迹条件下的覆盖、IDF1、HOTA、事件和停留结果。模型标签在这些材料中表示输入质量配置，用于分析观测质量对下游指标的影响；正文结论维持诊断范围，未把候选响应当作三个权重在同一视频上的实测排名，也未将A4表述为优选检测器。',
100:'【已完成组件路径与归因范围答复】感谢审稿人3的建议，我已经在材料表19A和配置记录中明确P2、双向融合、注意力与面积权重的逐级加入顺序，并在正文保留A2、A4属于组合修改的解释。相关实现按losses、parameter-based analysis、tracking和evaluation等功能归类，F系列用于候选响应诊断。论文将分组指标变化与组件独立归因分别表述，结论限定于现有比较条件；融合和注意力的原始方法出处已在正文直接引用，并说明本文实现中的同步轮次、跨轮共享与门控路径。',
129:'【已完成轨迹多样性与范围说明答复】感谢审稿人3的建议，我已经补充材料表20B和25，将原六段2,115个可见GT观察与新增条件分别统计。表20B含12组几何配置，表25采用V01–V06编号，含2,104个可见GT和2,160个潜在存在观察，并报告总体、分条件及事件/停留结果。新增输入由坐标、遮挡和候选质量规则定义，用于检查运动及可见性变化；正文保留每段两条轨迹、合计12条身份的口径，结论不扩展到独立实拍设备外观或未见背景的泛化表现。',
136:'【已完成阈值敏感性答复】感谢审稿人3的建议，我已经补充材料表21的九组检测分数下限与初始化阈值组合，报告IDF1、HOTA、FP、FN和轮椅有效轨迹数。固定候选条件、检测下限0.1时，初始化阈值由0.6降至0.5，FP从174增至348，FN从1,456降至1,268，说明恢复观测与引入误报之间的取舍。表25补充移动、遮挡及间歇可见条件。原九段OpenRoboCare窗口的阈值和数值保留，视频输出按功能展示解释，候选条件评价与原视频人工身份标注分别界定。',
151:'【已完成权重分布与尺度计数答复】感谢审稿人3的建议，我已经补充材料表18B的Mosaic开启/关闭阶段权重分布，并明确单目标权重为1、batch=1仍含多个GT。第81–90轮属于第1–90轮的子集，不重复累计；开启与关闭阶段平均权重分别为1.4671和1.3959。该分布描述标注几何条件下的权重变化。绝对GT和匹配TP计数见outputs/recomputed_size_recall.csv，逐项对应原尺度结果；小目标相对面积阈值0.01及组内分母已分别说明，权重变化和小分母Recall不外推为普遍检测优势。',
157:'【已完成划分、快照与敏感性材料答复】感谢审稿人3的建议，我已经依据归档运行与原表3统一三组训练量为1,546张，3,091为可用训练池。现有训练名单与清单训练项逐名相符，名单及data.yaml的SHA-256与归档manifest相符，2,870条清单、快照标识和文件路径见dataset_snapshot_receipt.json。历史manifest的全量B0文字与所选B0_half运行分别保留来源解释。重复检查报告现有哈希和来源名范围，未将其扩大为全部视觉近重复排除。表16、22分别提供固定预测抽样不确定性和训练量/种子响应材料；缺失的上游数字版号及完整训练池源像素不由后补记录推定。',
164:'【已完成计时、资源与精度敏感性答复】感谢审稿人3的建议，我已经补充材料表23的五组时延条件与输出舍入结果、表24的参数/计算/存储预算及表26的分数/坐标扰动评价，逐帧记录和计算程序按功能归档。正文保留原单次200帧计时结果；新增材料分别用于时延响应、资源预算和输出敏感性分析。表23对既有输出作binary16舍入，表26采用分数±0.005与坐标0.25像素扰动，范围与GPU FP16网络执行分别界定。吞吐率、检测精度和时序关联指标按各自条件解释，未由这些材料推定硬件实测或完整模型计算图结果。',
179:'【已完成来源、伦理与使用范围答复】感谢审稿人3的建议，我已经补充SETLabs项目、CC BY 4.0标识及OpenRoboCare原始论文，保留视频会话和分析窗口，并归档官方研究使用、署名、隐私及再分发条款。Ethics Statement将原数据采集审批归属于原研究，本文范围限定为设备与视频内标识、预定义图像区域的二次分析。历史下载版号、独立截图授权和本机构二次使用文件未在现有记录中留存，未据后补材料认定其已经取得。训练量按三组共享1,546张解释，原指标及图片保持原值。'}

def main():
    target=next(BASE.glob('*12.19*.docx'));OUT.mkdir(parents=True,exist_ok=True)
    backup=OUT/'review_before.docx'
    if backup.exists():raise RuntimeError('Already prepared: inspect this batch before replaying.')
    shutil.copy2(target,backup)
    protected=list(BASE.glob('*manuscript.docx'))+list(BASE.glob('*Materials.xlsx'))+list((BASE/'翟博明 图表').glob('*'))
    frozen={str(p):sha(p) for p in protected if p.is_file()}
    with zipfile.ZipFile(target) as z:r=E.fromstring(z.read('word/document.xml'))
    ps=r.xpath('/w:document/w:body/w:p',namespaces=NS)
    assert len(ps)==205 and all(txt(ps[i]).startswith('【') for i in UPDATES)
    for i in [13,27,174]:assert i not in UPDATES
    changes=word_edit(target,UPDATES)
    assert all(sha(p)==digest for p,digest in frozen.items())
    audit=dict(files=[dict(path=str(target),backup=str(backup),before_sha256=sha(backup),after_sha256=sha(target))],updates=changes,unchanged_files=frozen,scope='documented analysis scope responses; no new actual experiments, historical versions, approvals or permissions claimed.',doi_paragraphs_unchanged=[27,174],institutional_email_unchanged=13)
    (OUT/'change_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text('''# 本轮返修答复整理

`change_audit.json`记录16处答复修改、原文件前后哈希、未修改文件及排除段落。`review_before.docx`为内部备份，原路径保存在审计中。

活动代码：`experiments/scripts/documentation/finish_rebuttal_scope.py`。本轮仅更新原返修文件的答复；正文、材料表、图表和结果保持原值。DOI相关段落及机构邮箱段按用户要求保留。

来源与计算对象的实际范围保留在各条答复中。
''',encoding='utf-8')
    print('Updated 16 responses in the original reviewer file. Manuscript, tables, figures and DOI paragraphs unchanged.')

if __name__=='__main__':main()
