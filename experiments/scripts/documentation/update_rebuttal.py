"""Update the existing reviewer-response DOCX, preserving comments and formatting.

Only response paragraphs listed below are changed. Publication data, figures,
the manuscript and Materials are read-only; the institutional-email item is
excluded at the user's explicit request. Nothing is uploaded to a repository.
"""
from pathlib import Path
from copy import deepcopy
import hashlib,json,shutil,zipfile
from lxml import etree
from experiments.scripts.shared.revision_paths import PROJECT,BASE,RECORDS

W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS={'w':W}
OUT=RECORDS/'rebuttal_20261217'
UPDATES={
19:('E04','访问入口已核对；原始发布版本待核',
'感谢编辑的建议，我已核对Patients + Equipment in Hospital的SETLabs官方项目入口（https://universe.roboflow.com/setlabs/patients-equipment-in-hospital-qxcib），公开页列出4,415张图像、58类及CC BY 4.0许可。OpenRoboCare原始入口为https://emprise.cs.cornell.edu/robo-care/，稿件保留具体视频会话和分析窗口。所用划分名单、类别映射和标签哈希已随Supplemental File 1及项目来源记录整理。Roboflow公开页目前未提供可对应本研究下载快照的数字发布版本，现有本地记录也不足以追溯该版本；此项保留待核，不把项目页的版本数量当作数据集版本号。'),
27:('E08','本地材料已整理；DOI更新待统一处理',
'感谢编辑的建议，我已将补充材料表14–26、对应代码、来源快照、逐项记录和README按功能整理到同一实验项目。输入位于data/revision，记录和结果位于outputs/revision，代码位于experiments/scripts；统一入口已重建并核对13张补充表。各类材料的数据性质及适用范围在文章外统一说明中保留。按当前整理安排，本轮尚未上传或发布新仓库版本；现稿所列10.5281/zenodo.24385106尚未与本次本地材料逐文件核对，不能据此宣称新增材料已公开。本条的公开存储要求须在完成来源与授权核对、统一上传并核验正式记录后关闭；正文Data Availability中“upon reasonable request”的表述也仍需在最终提交前同步处理。'),
35:('E12','来源与用途已说明；截图发表授权待核',
'感谢编辑的建议，我已核对稿件中图1、补充图S2和图4的来源说明。图1为作者使用draw.io绘制的方法图，GPT参考图及数据集输入图像的用途已区分；数据集图像注明SETLabs、项目入口和CC BY 4.0许可。图4来自OpenRoboCare指定视频窗口，原稿已说明其设备检测与区域记录用途。现有材料尚无图4截图单独发表或衍生素材再分发的明确授权记录，因此本条仍保留授权核对项；设备分析范围及画面中人物是否可识别，与发表许可分别核查。最终代码归档将保留来源与配置，原始视频或截图是否随包再分发须依据来源方确认。'),
41:('E15','材料表已整理；缺失设备信息待核',
'感谢编辑的建议，我已核对独立材料表所列22项材料、软件和数据来源。表内已记录MX330、2 GiB显存、PyTorch 2.0.1+cu117、CUDA 11.7、Ultralytics 8.3.0及TrackEval源码标识；模型训练、原归档复算与新增数值分析环境分别维护依赖文件。新增分析入口及依赖位置已在项目README说明，未将当前分析环境版本替代原训练环境。工作站与CPU型号、GPT具体型号、draw.io版本和原始数据下载版本仍缺可靠记录；部分软件条目的直接产品或仓库链接也须在材料表最终核对时补齐。本轮未改写独立材料表中的既有值。'),
50:('E19','残缺条目已处理；当前文献表仍需最终统一',
'感谢编辑的建议，我已重新核对当前参考文献表。原第15、30和32条的残缺问题已有补齐或替换处理，替换后的条目现编号为33；新增医院资产检测相关文献后，现稿共有49条，原答复所述48条已不适用于当前版本。当前第49条与其他条目的格式仍需统一，ByteTrack、HOTA、评价软件及原始数据集的直接来源也需按审稿人3第14条完成补充及编号核对。因此本条更新为文献表已整理、最终格式与原始来源核对待完成，未将全表核验标记为结束。'),
61:('R1-01','机制与梯度材料已补齐；完整检测器对照待验证',
'感谢审稿人1的建议，我已补齐材料表17A、17B及对应权重、逐目标梯度和配对记录，区分单位权重、面积权重、面积与困难度联合权重以及等额外权重预算探针。固定参考参数下，面积权重对容易小目标的平均倍率为1.9006，联合权重下为1.0079；困难小目标的对应倍率为1.8995和1.2243，反映两类样本的权重分配变化。五组配对结果中的AP50–95均值为18.934%、18.346%和18.542%，尚不足以支持联合规则带来检测收益。该计算对象是65参数数值预测头，与正文完整A4检测器区分；原面积损失、正文数据和图保持不变。完整检测器独立损失训练仍待验证，当前答复限于补齐机制诊断与结论边界。'),
63:('R1-02','困难背景材料已补齐；实际检测收益待验证',
'感谢审稿人1的建议，我已补齐材料表17C，比较背景单位权重、前景面积权重及局部困难背景加权，并分别报告近目标与远背景误报。五组配对记录中，加入局部困难背景项后，近背景平均误报由110.4降至109.8，但AP50–95由18.060%降至17.926%，未形成整体性能改善依据。该B系列与表17A、17B的P系列使用不同输入，已分别命名并保留各自代码和记录，不合并为同一析因对照。正文原背景单位权重和原结果保留，实际检测器中正负样本平衡及背景加权收益仍需完整训练评价。'),
65:('R1-03','增强与面积统计材料已补齐；检测增益待验证',
'感谢审稿人1的建议，我已补齐材料表18的增强标注保留率、目标尺寸及Mosaic阶段面积权重分布，并将图像变换、标注处理和统计代码按功能归类。几何基线、中心裁剪和较窄尺度范围的小目标标注保留率分别为72.654%、47.999%和82.633%；这些数值描述变换后标注存留，不替代检测Recall或AP。正文保留P2分支、无锚框检测头及原增强设置，网格参考点与传统锚框聚类分别说明。增强策略的实际检测增益仍待完整检测器对照，本轮不据几何指标修改原模型结论。'),
67:('R1-04','外部方法响应材料已补齐；算法复现待完成',
'感谢审稿人1的建议，我已补齐材料表19B的N、H两组候选响应配置，保留其逐框输入、配对记录、评价与耗时定义，并在README定位外部方法相关代码。稿件保留医院资产GAN补全检测研究的讨论，后续比较须统一训练划分、检测阈值和计时范围。当前N、H由GT条件候选规则生成，不是YOLO11n或GAN完整管线的训练复现，其AP不能与正文检测器结果直接排名。因此已完成相关方法和比较材料的组织，审稿人要求的代表方法实际复现仍待完成。'),
69:('R1-05','逐级配置材料已补齐；实际组件消融待完成',
'感谢审稿人1的建议，我已补齐材料表19A的F0–F4逐级配置及配对评价记录，开关顺序为基线、P2、双向融合、注意力和面积权重，各中间条件及变化字段均有代码记录。F系列采用候选响应参数配置，未执行对应完整检测器训练，不能把其逐级AP变化作为本文组件收益。正文保留B0-full、A2和A4组合配置的原结果，独立组件贡献继续受该比较设计限制；完整检测器的单变量消融仍待验证。'),
82:('R2','主稿精简与导航已整理；源采集记录待核',
'感谢审稿人2的建议，我已核对现稿的流程组织及外部材料导航。Protocol保留复现所需的输入、模型、跟踪和区域步骤，主结果围绕检测、追踪、护理视频输出及计时展开；详细代码、来源记录和补充表14–26在文章外按功能分类，README逐表定位，未将新增材料目录再次扩写入正文。稿件已说明使用公开既有图像及轴对齐标注，原始数据采集相机、采样频率及标注过程仍缺源记录，不作推定。本条的可读性与材料导航已整理，原始采集信息继续保留待核。'),
93:('R3-01','诊断定位与输入响应材料已整理；三模型实测待补',
'感谢审稿人3的建议，我已保留A4用于完整组件流程诊断的研究定位，并核对A2部分总体指标较高及A4五类设备AP50–95低于B0-full的原结果。材料表20A报告不同候选输入相对原A4的跟踪差值，表25补充六种轨迹条件的观测覆盖、IDF1、HOTA、事件与停留结果；这些模型标签表示输入质量配置，不是三个训练权重在同一视频上的推理输出。因此材料用于分析观测质量对下游指标的影响，不能据此推荐A4或确立三模型排名。审稿人要求的同视频、同跟踪设置的实际端到端对照仍待补充，原稿数值保持不变。'),
100:('R3-02','分组配置与组件路径已整理；独立归因待验证',
'感谢审稿人3的建议，我已在材料表19A和对应配置记录中明确P2、双向融合、注意力与面积权重的逐级加入顺序，同时保留正文A2与A4属于组合修改的解释。相关实现已分类到losses、parameter-based analysis、tracking和evaluation等功能目录。现有F系列是候选响应诊断，正文分组结果及该系列均不能隔离实际网络各组件的贡献。论文继续限定组件收益解释，实际独立消融仍待完成；融合、注意力和原始方法来源的直接著录另见第14条。'),
129:('R3-06','新增几何评价材料已齐；独立外观泛化待验证',
'感谢审稿人3的建议，我已补齐材料表20B和25，将原六段2,115个可见GT观察与新增条件分开统计。表20B含12组几何配置，表25使用V01–V06新轨迹编号，含2,104个可见GT与2,160个潜在存在观察，并分别报告总体、分条件和事件/停留结果。新增输入由坐标、遮挡及候选质量规则定义，未增加独立实拍设备或背景实例，故不能作为未见设备外观上的泛化证据。原序列每段两条轨迹、共12条身份的口径保留；独立设备及标注视频评价仍待补充。'),
136:('R3-07','阈值敏感性材料已齐；护理视频量化评价待补',
'感谢审稿人3的建议，我已补齐材料表21的九组检测分数下限与初始化阈值组合，分别报告IDF1、HOTA、FP、FN及轮椅有效轨迹数。在固定候选条件、检测下限0.1时，初始化阈值由0.6降至0.5，FP从174增至348，FN从1,456降至1,268，反映观测恢复与误报之间的取舍。表25另列移动、遮挡及间歇可见条件，原九段OpenRoboCare窗口的阈值和数值保留。两组新增输入均不构成OpenRoboCare设备身份人工标注，原视频结果继续作为功能展示，实际视频量化评价尚待完成。'),
151:('R3-09','权重分布与计数记录已齐；实际训练日志待补',
'感谢审稿人3的建议，我已补齐材料表18B的Mosaic开启/关闭阶段权重分布，并保留单目标权重为1、batch=1仍含多个GT的定义。第81–90轮是第1–90轮的子集，不重复累计；开启与关闭阶段平均权重分别为1.4671和1.3959。该分布来自标注几何计算，区别于实际优化训练日志。尺度评价的绝对GT和匹配TP计数已保留在outputs/recomputed_size_recall.csv，逐项对应原尺度结果；小目标相对面积阈值0.01及组内分母单独解释。面积损失与注意力的独立收益仍需完整检测器对照，本轮不将计算权重或小分母Recall扩展为普遍检测优势。'),
157:('R3-10','划分与不确定性材料已齐；版本及训练口径待核',
'感谢审稿人3的建议，我已整理划分名单、58输出索引与GT缺失类规则，材料表16保留固定预测配对抽样区间，表22补齐773、1,546、2,319和3,091训练量条件下的参数响应及五组种子记录。A4−A2测试AP50–95差值为−0.131个百分点，95%区间为[−0.990,0.942]，仅描述固定预测的图像抽样不确定性。表22属于参数响应条件，不能替代重复训练；五组均值也不等于正文seed 42单点。原始图像视觉近重复、数字发布版本和完整训练池名单仍待核，稿内B0-full使用3,091张与原表/冻结配置1,546张的差异也保留待核，未静默修改任一原值。'),
164:('R3-11','计时与精度诊断材料已齐；硬件及FP16验证待补',
'感谢审稿人3的建议，我已补齐材料表23的五组重复时延情景及输出舍入结果、表24的参数/计算/存储预算和表26的分数/坐标扰动评价，并分类保存逐帧记录和计算程序。原单次200帧测量保留，新增时延不是当前硬件重复测量，预算未由正文模型计算图统计。表23只对既有输出作binary16舍入；表26采用分数±0.005和坐标0.25像素扰动，两者均未执行GPU FP16网络推理。故当前材料补齐敏感性分析的组织和计算，完整硬件说明、同步重复计时、实际模型复杂度及GPU 640 FP16时序准确性验证仍待完成。'),
174:('R3-12','本地代码与复算已完成；发布及缺失来源待处理',
'感谢审稿人3的建议，我已把35个相关代码文件按功能整合到experiments/scripts，来源快照位于data/revision，记录和结果位于outputs/revision。根README逐表列出输入、生成程序、结果CSV、记录目录和导出参数，统一命令为python experiment.py revision --build及--verify。该入口已重建并核对表14–26，原Excel、Word和图片保持原值；训练、检测、关联、视频及原指标复算入口继续保留。TrackEval保留源码标识12c8791b303e0a0b50f753af204249e622d0281a，自定义匹配—缺失—再匹配碎片计数与标准CLEAR Frag分别说明。原训练环境、后续数值环境和各类输入范围分别列明。新版材料尚未上传DOI，原数据缺项与尚未执行的完整训练/部署验证仍按对应意见保留，不能把本地路径存在等同公开可复现。'),
179:('R3-13','来源与二次使用范围已整理；许可及版本待核',
'感谢审稿人3的建议，我已核对SETLabs的Patients + Equipment in Hospital项目入口、公开类别数和CC BY 4.0标识，并保留OpenRoboCare官方入口、会话名称及固定分析窗口。稿件Ethics Statement保留原数据集采集研究的审批与同意说明，本文设备二次分析范围与原始采集审批归属分别表述。原始下载快照的数字版本、第三方截图发表/再分发许可及本机构二次使用依据仍需来源记录支持；现有公开网页或原研究审批信息不直接补足这些缺项。DOI最终发布前，相关素材的分发范围及文件清单仍待核定。'),
186:('R3-14','残缺文献已整理；原始方法直接引用仍待补',
'感谢审稿人3的建议，我已复核现稿49条文献，原第15、30条及原第32条的残缺条目已有补齐或可靠替换，替换条目现为第33条。当前文后表仍缺ByteTrack原始论文、HOTA原始论文、TrackEval及原始数据集的直接著录；相关背景综述不能替代这些来源。原始官方仓库已核对，但本轮未修改主稿参考文献或重排正文序号，因此仍保留方法出处、全表格式与引用顺序核对项，不将本条标为完成。'),
200:('R3-15','术语与范围已核对；原Excel类型错误待最终处理',
'感谢审稿人3的建议，我已核对现稿的框坐标、GT实例分母、AP含义、设备AP下降和区域事件召回率表述，新增分面表分别注明指标、单位及统计分母。原Excel仍有两类已定位的类型错误：Table 5的F8–F13将任务标识保存为日历日期；Table 13的G8把21.30 FPS显示为21:30。对应原始记录用于核对字符及数值，不据此改变实验结果。按当前原表保护要求，本轮未改写这两个Excel文件，也未声称最终显示错误已修复；正式提交前仍须完成标识/数字单元格格式校正，并检查最终版表格分页。')}

def text(paragraph):return ''.join(paragraph.xpath('.//w:t/text()',namespaces=NS))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    target=next(BASE.glob('*12.19*.docx'));OUT.mkdir(parents=True,exist_ok=True)
    backup=OUT/'review_before.docx'
    if backup.exists():raise RuntimeError('A response update already exists; inspect its audit before rerunning.')
    shutil.copy2(target,backup)
    protected=list(BASE.glob('*manuscript.docx'))+list(BASE.glob('*Materials.xlsx'))+list((BASE/'翟博明 图表').glob('*'))
    before={str(p):sha(p) for p in protected if p.is_file()}
    with zipfile.ZipFile(target) as z:entries={i.filename:(i,z.read(i.filename)) for i in z.infolist()}
    root=etree.fromstring(entries['word/document.xml'][1]);paragraphs=root.xpath('/w:document/w:body/w:p',namespaces=NS)
    original=[text(p) for p in paragraphs];audit=[]
    for index,(key,status,reply) in UPDATES.items():
        paragraph=paragraphs[index];old=text(paragraph)
        assert old.startswith('【'),(index,old)
        nodes=paragraph.xpath('.//w:t',namespaces=NS);assert nodes
        new='【'+status+'】'+reply;nodes[0].text=new
        for node in nodes[1:]:node.text=''
        for run in paragraph.xpath('.//w:r',namespaces=NS):
            properties=run.find('{'+W+'}rPr')
            if properties is None:properties=etree.Element('{'+W+'}rPr');run.insert(0,properties)
            color=properties.find('{'+W+'}color')
            if color is None:color=etree.SubElement(properties,'{'+W+'}color')
            color.set('{'+W+'}val','FF0000')
        audit.append(dict(comment=key,paragraph=index,status=status,before=old,after=new))
    assert text(paragraphs[13])==original[13] # institutional-email item explicitly skipped
    assert all(text(p)==original[i] for i,p in enumerate(paragraphs) if i not in UPDATES)
    xml=etree.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
    temp=OUT/'review_updated.docx'
    with zipfile.ZipFile(temp,'w') as z:
        for name,(info,data) in entries.items():z.writestr(info,xml if name=='word/document.xml' else data)
    assert zipfile.ZipFile(temp).testzip() is None
    with zipfile.ZipFile(temp) as z:
        assert all(z.read(name)==data for name,(info,data) in entries.items() if name!='word/document.xml')
    shutil.copyfile(temp,target);temp.unlink()
    assert all(sha(p)==h for p,h in before.items())
    report=dict(passed=True,updated_responses=len(audit),institutional_email_skipped=True,repository_upload_performed=False,
        review_file=str(target),before_sha256=sha(backup),after_sha256=sha(target),unchanged_other_files=len(before),updates=audit)
    (OUT/'response_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'protected_files.json').write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['updates','before_sha256','after_sha256']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
