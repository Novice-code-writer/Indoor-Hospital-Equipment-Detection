"""Build maintained navigation from current manuscript and material registries."""
from pathlib import Path
import csv, hashlib, json, re, shutil
from urllib.parse import quote, unquote
from experiments.scripts.shared.revision_paths import PROJECT,BASE,CODE,INPUTS,PACKAGE,RECORDS
from experiments.scripts.shared.table_registry import build_registry

OUT=RECORDS/'readme_index_20261218'
LINKS=[]
def link(path,label=None):
    p=Path(path)
    if not p.is_absolute():p=PROJECT/p
    assert p.exists(),p
    relative=__import__('os').path.relpath(p,PROJECT).replace('\\','/')
    LINKS.append(str(p))
    return '['+(label or relative)+']('+quote(relative,safe='/.:')+')'
def lines(paths):return '<br>'.join(link(p) for p in dict.fromkeys(paths))
def save(p,text):
    p=Path(p)
    if p.exists():
        dest=OUT/'before'/p.relative_to(PROJECT)
        if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    p.write_text(text,encoding='utf-8')

REVIEW={14:'审稿人3第3条：检测到关联的阶段损失、DetA/AssA',15:'审稿人3第8条：区域边界与事件定义',16:'审稿人3第10条：固定预测配对不确定性',17:'审稿人1第1、2条；审稿人3第9条：面积/困难度、背景与梯度',18:'审稿人1第3条；审稿人3第9条：增强与Mosaic权重',19:'审稿人1第4、5条；审稿人3第2条：外部方案与逐级配置',20:'审稿人3第1、6条：下游输入质量与几何多样性',21:'审稿人3第7条：检测/初始化阈值',22:'审稿人3第10条：训练量与种子响应',23:'审稿人3第11条：时延与输出舍入',24:'审稿人3第11条：参数、计算与存储预算',25:'审稿人3第1、6、7条：新增轨迹条件',26:'审稿人3第11条：分数/坐标扰动'}

def main():
    OUT.mkdir(parents=True,exist_ok=True);LINKS.clear()
    rows=build_registry()
    mp=next(p for p in BASE.glob('*manuscript.docx') if not p.name.startswith('~'))
    rp=next(p for p in BASE.glob('*12.19*.docx') if not p.name.startswith('~'))
    mat=next(p for p in BASE.glob('*Materials.xlsx') if not p.name.startswith('~'))
    from docx import Document
    docs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [mp,rp,mat]}
    captions={}
    for p in Document(mp).paragraphs:
        m=re.match(r'((?:Figure|Table) (?:S)?\d+)\. (.*)',p.text)
        if m:captions[m[1]]=m[2].split('. ')[0]
    text=f'''# 医院设备检测与二维区域追踪：文章、返修与文件导航

本README按当前文章和返修答复建立索引。项目内路径均相对本目录；`../../`指向文章所在目录。最近核对日期：2026-12-18。统一用途与资料范围见本README末尾说明。

## 三份作者文件

| 文件 | 职责 |
|---|---|
| {link(mp,'文章原稿')} | JoVE论文正文、原生公式、图注、表注和参考文献 |
| {link(rp,'返修意见及逐条答复')} | 编辑21条、审稿人1的6项问题、审稿人2的可读性意见、审稿人3的15条意见 |
| {link(mat,'材料表')} | 设备、软件、数据来源及官方入口；独立于论文章节与实验结果表 |

这三份文件各司其职。表格文件、代码及记录通过下列路径定位，根README更新不改写Word或Excel。

## 四个工作目录

| 目录 | 内容与维护位置 |
|---|---|
| {link('experiments')} | `scripts/`活动代码，`data/`归档划分，`reports/`报告与冻结权重，`runs/`预测和评价，`vendor/`依赖源码 |
| {link('data')} | `paper_tables/`原表CSV、`revision/`返修输入与迁移映射、验证/测试GT、固定样例图像 |
| {link('outputs')} | 复算结果与图片；`revision/records/`逐项记录，`revision/materials/`表格与图片，`revision/archive/`历史归档 |
| {link('jove_submission')} | `main_figures/`现图1–5，`main_tables/`现表1–6，补充图S1–S2、补充表S1–S8及Supplemental File 1 |

## 文章章节对应的代码、输入与结果

| 文章位置／功能 | 代码入口 | 输入、配置或已有结果 |
|---|---|---|
'''
    chapter_rows=[
    ('Protocol 1：数据审计、划分与58类映射',['experiments/scripts/audit_dataset.py','experiments/scripts/prepare_data.py','experiments/scripts/prepare_half_dataset.py'],['experiments/data/hospital58_half_seed42','data/val_ground_truth.json','data/test_ground_truth.json','outputs/revision/records/completion_20261218/dataset_snapshot_receipt.json']),
    ('Protocol 2：P2、双向融合、注意力与面积损失',['experiments/scripts/hospital_models.py','experiments/scripts/ablation_worker.py'],['experiments/closed_loop_20261026/model_architecture_audit.json','experiments/data/hospital58_half_seed42/data.yaml']),
    ('Protocol 2：训练、冻结权重与检测评价',['experiment.py','experiments/scripts/train.py','experiments/scripts/evaluate.py','experiments/scripts/matched_detection_worker.py'],['experiments/weights','experiments/reports/matched_detection/20261020_115646','experiments/runs/matched_detection/20261020_115646/evaluation']),
    ('Protocol 3、5.2–5.4：受控序列、Oracle/E2E关联与指标',['experiments/closed_loop_20261026/prepare_controlled.py','experiments/closed_loop_20261026/run_controlled.py'],['experiments/closed_loop_20261026/controlled_tracking_gt.csv','experiments/closed_loop_20261026/controlled_tracking_oracle_results.csv','experiments/closed_loop_20261026/controlled_tracking_e2e_results.csv','outputs/recomputed_tracking.csv']),
    ('Protocol 4：区域多边形、边界和停留时间',['experiment.py','experiments/scripts/tracking/region_boundaries.py'],['data/regions_example.json','experiments/openrobocare_tracking/functional_tracking_20261020/region_polygons.json','outputs/revision/records/region_boundary']),
    ('Protocol 5.1：类别/尺度召回率及固定样例',['experiment.py','experiments/scripts/matched_detection_worker.py'],['experiments/paper_chapter4','data/case_images','outputs/recomputed_size_recall.csv','outputs/recomputed_fixed_cases.csv']),
    ('Protocol 5.5–5.6：护理视频功能输出',['experiment.py'],['experiments/openrobocare_tracking/functional_tracking_20261020','experiments/openrobocare_tracking/camera2_supplement_20261020']),
    ('Protocol 5.7–5.9：200帧计时、FP32/FP16、输入尺寸',['experiment.py','experiments/closed_loop_20261026/run_deployment.py'],['experiments/closed_loop_20261026/deployment_speed_accuracy_tradeoff.csv','outputs/recomputed_runtime.csv','outputs/revision/records/word_sync_20261218']),
    ('Representative Results：图表复算与绘制',['experiment.py','experiments/closed_loop_20261026/build_reports.py','experiments/closed_loop_20261026/plot_evidence.py'],['data/paper_tables','outputs/figures','jove_submission']),
    ('Discussion：观察损失、边界、比较范围与局限',['experiments/scripts/tracking/attribution.py','experiments/scripts/tracking/region_boundaries.py','experiments/scripts/evaluation/dataset_reliability.py'],['outputs/revision/records/tracking_attribution','outputs/revision/records/region_boundary','outputs/revision/records/dataset_reliability']),
    ]
    for title,codes,artifacts in chapter_rows:text+=f'| {title} | {lines(codes)} | {lines(artifacts)} |\n'
    text+='''
`hospital_models.py`是完整检测器结构及损失实现；`losses/numerical_head.py`是权重/梯度分析所用的65参数数值预测头，两者计算对象不同。`experiments/weights/yolov8n.pt`为初始权重，归档训练结果与冻结权重通过`experiments/reports/matched_detection/20261020_115646/`定位。存在权重文件不等于本轮执行了训练或推理。

## 现稿图表编号与独立文件

现稿主表1–6、补充表S1–S8，与文章外材料表14–26属于不同编号体系。原表1–13的原始CSV保存在`data/paper_tables`；指定Excel原文件仍在文章目录的“翟博明 图表”内。

| 现稿编号 | 内容 | 当前独立文件 | 原始记录／编号 |
|---|---|---|---|
'''
    original={'1':1,'2':3,'3':6,'4':7,'5':10,'6':11,'S1':2,'S2':4,'S3':5,'S4':8,'S5':9,'S7':13}
    for n in ['1','2','3','4','5','6','S1','S2','S3','S4','S5','S6','S7','S8']:
        folder='main_tables' if not n.startswith('S') else 'supplementary_tables'
        dest=f'jove_submission/{folder}/Table_{n}.xlsx'
        source=link(f'data/paper_tables/table_{original[n]:02}.csv',f'原表{original[n]} CSV') if n in original else link('outputs/revision/materials/region_boundary/tables/B5_S18_output_statistics.csv','旧S18输出统计') if n=='S6' else link('outputs/revision/materials/dataset_reliability/tables/R4_paired_bootstrap.csv','配对抽样记录')
        text+=f'| Table {n} | {captions["Table "+n]} | {link(dest)} | {source} |\n'
    for n in ['1','2','3','4','5','S1','S2']:
        folder='main_figures' if not n.startswith('S') else 'supplementary_figures'
        source='原补充图S6' if n=='S1' else '原补充图S7' if n=='S2' else '现稿同号主图'
        text+=f'| Figure {n} | {captions["Figure "+n]} | {link(f"jove_submission/{folder}/Figure_{n}.png")} | {source} |\n'
    text+=f'| Supplemental File 1 | 划分、指标、阶段/边界记录及代码 | {link("jove_submission/supplemental_files/Supplemental_File_1.zip")} | {link("outputs/revision/records/jove_consolidation/current_number_mapping.csv","完整编号映射")} |\n'
    text+='''
## 返修意见定位

下表的E表示编辑意见，R1/R2/R3表示审稿人。完成情况以原返修Word为准；此处说明文件定位与功能。

| 意见 | 内容 | 对应文件或下节材料编号 |
|---|---|---|
'''
    editorial=[
    ('E01','作者机构邮箱','作者信息；按作者要求暂不处理'),('E02','研究问题与研究缺口','文章Introduction'),('E03','正文上标引用及标点位置','文章正文及参考文献；见文献核验记录'),('E04','数据集入口与划分快照','数据清单记录、来源条款记录'),('E05','Protocol篇幅','文章Protocol 1–5'),('E06','GT统一定义','文章评价方法与结果'),('E07','结果中的图引用','现图2、3、4及对应结果小节'),('E08','公开存储与DOI','按作者要求暂缓发布；不据本地目录宣称已上传'),('E09','方法图素材与输出性质','现图1及图注；正文Protocol 2'),('E10','验证/测试图例','现图2图注'),('E11','分图、缩写与单位','现图1–5、补充图S1–S2图注'),('E12','第三方图像来源与使用范围','来源条款记录及现图1、图4、图S2图注'),('E13','表格说明与单位','现表1–6、补充表S1–S8题注；新旧编号见上节'),('E14','原表10讨论','现表5及受控跟踪结果'),('E15','材料设备、链接及环境标识','独立材料表；两阶段硬件见本README环境小节'),('E16','产品详情移至材料表','独立材料表；文章保留方法所需参数'),('E17','利益冲突','文章Disclosures'),('E18','GPT辅助绘图披露','返修E18及现图1图注'),('E19','Vancouver参考文献','文章56项参考文献及Crossref核验记录'),('E20','YOLOv8原始来源','文章第31条软件引用、材料表Ultralytics版本'),('E21','伦理声明','文章Ethics Statement；来源条款记录')]
    for i,title,where in editorial:text+=f'| {i} | {title} | {where} |\n'
    reviewer=[('R1-01','面积与困难度联合权重','材料17A、17B'),('R1-02','困难背景与前景/背景权衡','材料17C'),('R1-03','小目标增强、无锚框与面积分布','材料18；正文Protocol 2'),('R1-04','医院设备外部方案比较','材料19B；Discussion'),('R1-05','逐级组件配置','材料19A'),('R1-06','硬件选择与2 GiB误写','正文Protocol 5.7及两阶段硬件记录'),('R2','可读性、数据描述、技术细节与篇幅','正文Protocol、独立图表；细节在项目文件保留'),('R3-01','A4定位与下游比较','材料20A、25；正文结果与Discussion'),('R3-02','组件路径、独立归因与原方法来源','材料19A；正文Protocol 2.3、2.5'),('R3-03','检测到关联的损失与DetA/AssA','材料14；阶段记录'),('R3-04','Oracle高置信度与二次关联解释','正文Protocol 3.3、结果及Discussion'),('R3-05','条件/严格区域准确率与零观测参照','现表6、正文Protocol 5.4与结果'),('R3-06','轨迹多样性与评价范围','材料20B、25；现表S2'),('R3-07','阈值敏感性与外部视频输出','材料21、25；现图4和表S6'),('R3-08','区域事件、边界与累计轨迹时间','材料15；现表S6；Supplemental File 1'),('R3-09','Mosaic面积权重与尺度分母','材料17、18B；现图S1和表S4'),('R3-10','数据划分、重复检查与训练量/种子','材料16、22；划分快照记录'),('R3-11','时延、资源和精度敏感性','材料23、24、26；现图5和表S7'),('R3-12','代码、环境、入口与复算','本README、代码功能目录、逐表注册；DOI暂缓'),('R3-13','数据来源、伦理与使用范围','来源条款记录、文章Ethics Statement'),('R3-14','参考文献完整性与方法出处','文献核验记录、文章参考文献'),('R3-15','术语、AP、事件召回率及表格类型','返修逐项说明；原表5→现S3，原表13→现S7；格式修正审计')]
    for i,title,where in reviewer:text+=f'| {i} | {title} | {where} |\n'
    text+='\n## 材料表14–26：代码、输入、记录与结果逐表对应\n\n下面每个路径均已检查存在。表号为文章外材料目录号，A/B/C为同一Excel中的分面。\n'
    for row in rows:
        n=row['table'];text+=f'\n### 材料表{n}：{row["title"].split(". ",1)[-1]}\n\n'
        text+=f'- 对应意见：{REVIEW[n]}。\n- 功能代码：{lines(row["generator_files"])}\n'
        if row['source_csv']:text+='- 来源输入：'+lines(row['source_csv'])+'\n'
        else:
            extra={23:['outputs/revision/records/generated/runtime','outputs/revision/records/generated/fp16_output_rounding'],24:['outputs/revision/records/supplementary_completion_20261217/resource_budget'],25:['outputs/revision/records/supplementary_completion_20261217/video_inputs','outputs/revision/records/supplementary_completion_20261217/video_candidates','outputs/revision/records/supplementary_completion_20261217/video_tracks'],26:['outputs/revision/records/supplementary_completion_20261217/video_inputs','outputs/revision/records/supplementary_completion_20261217/video_evaluation','outputs/revision/records/supplementary_completion_20261217/precision_response']}[n]
            text+='- 参数／中间输入：'+lines(extra)+'\n'
        text+='- 实验记录：'+lines(row['record_directories'])+'\n- 分面结果CSV：'+lines(row['result_csv'])+'\n- Excel：'+link(row['excel'])+'\n'
    text+=f'''
统一导出器：{link('experiments/scripts/reporting/export_revision_tables.mjs')}；载荷：{lines(['outputs/revision/materials/table_payload.json','outputs/revision/materials/completion_payload.json'])}。逐值核对：{link('experiments/scripts/verification/revision_tables.py')}。机器可读索引：{link('outputs/revision/records/table_workflow/table_registry.json')}。

材料17分析权重和梯度；材料19为候选响应配置比较；材料20/25为输入质量及轨迹条件分析；材料22为训练量/种子响应；材料23为时延及输出舍入；材料24为资源预算；材料26为输出扰动。各自结论按返修答复给出的计算对象解释。原A4模型结果、原受控2,115个可见GT、材料25新增2,104个可见GT分别保留；3,091张为可用训练池，B0-full、A2、A4共享1,546张训练子集，B0-full对应归档B0_half运行。

## 来源、文献、环境与文档修改记录

| 文件／目录 | 功能及对应意见 |
|---|---|
| {link('outputs/revision/records/source_completion_20261218/source_provenance.json')} | 数据项目入口、署名、许可和使用范围；E04/E12/E21、R3-13 |
| {link('outputs/revision/records/completion_20261218/dataset_snapshot_receipt.json')} | 1,546训练名单、2,870图像清单与哈希核对；E04、R3-10 |
| {link('outputs/revision/records/completion_20261218/reference_verification.json')} | 原始方法与既有DOI文献核验；E19/E20、R3-14 |
| {link('outputs/revision/records/completion_20261218/citation_map.json')} | 当前参考文献编号与来源映射 |
| {link('outputs/revision/records/source_completion_20261218/change_audit.json')} | 材料链接、原表5任务标识和原表13的21.30 FPS类型校正审计 |
| {link('outputs/revision/records/hardware_reply_correction_20261218/change_audit.json')} | 作者确认硬件后，三处硬件答复的更正记录 |
| {link('outputs/revision/records/word_sync_20261218/change_audit.json')} | 两份Word硬件、表号与技术答复同步记录 |
| {link('outputs/revision/records/completion_20261218/current_environment.json')} | 当次本机CPU及本地GPT配置读取记录；与后期补跑环境分开 |
| {link('outputs/revision/records/completion_20261218/validation_readiness.json')} | 归档权重容器、数据可访问性和本机依赖状态核查快照 |

硬件按作者确认分为两个阶段：前期i5-4590、16 GB内存、HD Graphics 4600核显；后期i7-14700KF、32 GB内存（5600 MT/s）、RTX 5090 D v2（驱动报告24,455 MiB）、驱动610.62、Windows 11 Pro 64位build 26100。原“2 GiB GPU”描述已在两份Word更正。独立材料表的旧硬件条目尚需同步；后期PyTorch/CUDA等软件版本尚未提供，不把旧环境PyTorch 2.0.1+cu117、CUDA 11.7直接记作5090环境，也不据硬件更正重新分配历史计时结果。

依赖文件：{lines(['requirements.txt','requirements-ml.txt','experiments/requirements-revision.txt','experiments/requirements-revision-plots.txt'])}。基础复算、完整检测器训练/推理、返修数值流程及绘图依赖分别维护。

## 运行方式及文件写入范围

在项目根目录执行，先用`python experiment.py --help`查看入口。

```powershell
# 核对13张补充材料表；生成核查日志，不改Word/Excel/图片
python experiment.py revision --verify

# 重新生成返修数值CSV、载荷与记录，并核对已有Excel
python experiment.py revision --build

# 更新本README和功能目录索引，不运行实验
python -m experiments.scripts.documentation.revision_readme
```

`tables`导出原表CSV和检测汇总；`recall`复算尺度召回率；`controlled`复算归档受控跟踪指标；`runtime`复算原计时；`associate`重放关联并写入`outputs/association`。这些入口通过`python experiment.py <名称>`调用，结果写入`outputs`。

`plots`和`cases`会重写`outputs/figures`内对应图片；`all`会连续执行多项复算与绘图，故日常核查使用`revision --verify`。Excel导出命令`python -m experiments.scripts.reporting.export_tables --tables all`会覆盖选中的补充Excel，按需单独执行。

`prepare-data`接收`--source`原数据目录并在`outputs/dataset`生成列表；`train`、`evaluate`需要`--data`、`--model`、`--device`；`video`需要`--input`和`--regions`，支持`--imgsz`、`--half`、`--frames`。原数据图像、视频、适配的训练依赖及运行硬件按对应命令准备；本README不将数值重建视为重新训练完整检测器。

## 迁移、归档与维护

旧根目录已迁入统一结构。{link('data/revision/directory_migration.json','目录迁移映射')}提供新旧位置；{link('outputs/revision/records/root_consolidation_20261218/migration.json','逐文件迁移清单')}记录7,940个文件及SHA-256。历史记录中的旧路径字符串按来源原样保留，查找文件时用迁移映射转换。

{link('outputs/revision/archive/legacy_directories','历史来源归档')}仅保留与文章相关的原始图像及独有方法/配置来源；已被当前实现替代的两套独立旧包及旧路径兼容目录已清理。活动实现以`experiments/scripts`为准。`maintenance/`保存一次性维护脚本，日常运行使用根入口。`records/*_before.docx`为文档恢复备份，修改审计JSON保留；Word/Excel排版过程中生成的临时PDF、PNG和作者工具暂存文件已清理，论文结果图片未改。

清理清单、文件哈希和核对结果见`outputs/revision/records/cleanup_20261218/`。该清理仅移除失效入口、旧包、字节码缓存及排版临时产物，完整检测器实现、原数据、权重、逐框/逐帧结果和参考来源均保留。

文档导航生成器：{link('experiments/scripts/documentation/project_readme.py')}，兼容入口：{link('experiments/scripts/documentation/revision_readme.py')}。README链接核查结果写入{link(OUT,'本轮导航核查目录')}。后续增补表格时同步逐表注册与README；DOI上传按作者要求暂不处理，作者机构邮箱项暂保留。
'''
    save(PROJECT/'README.md',text)
    code='# 活动代码功能目录\n\n完整章节、返修及图表对应见[根README](../../README.md)。统一入口为`python experiment.py revision --verify`。\n\n| 子目录 | 功能 | 当前文件 |\n|---|---|---|\n'
    groups={'shared':'公共路径、读写与逐表注册','losses':'面积/困难度与数值预测头','data_processing':'标注与面积权重','response_models':'权重、增强、候选配置与训练量响应','tracking':'关联、阈值、阶段、区域与精度分析','evaluation':'划分、AP与配对抽样','analysis':'结果整合及资源预算','reporting':'结果、图片及Excel导出','verification':'逐值与文件一致性核查','workflows':'统一复算流程','documentation':'README、来源和文档维护','maintenance':'一次性迁移与维护'}
    for name,role in groups.items():
        files=[p.name for p in sorted((CODE/name).iterdir()) if p.is_file() and p.suffix in ['.py','.mjs'] and p.name!='__init__.py']
        code+=f'| `{name}/` | {role} | '+'<br>'.join(f'[{p}]({name}/{p})' for p in files)+' |\n'
    code+='\n目录顶层`hospital_models.py`为完整模型实现，`train.py`、`ablation_worker.py`为训练相关入口，`evaluate.py`与`matched_detection_worker.py`为评价脚本，`prepare_data.py`、`prepare_half_dataset.py`、`audit_dataset.py`为数据处理。训练参数与归档结果通过根README定位。\n'
    save(CODE/'README.md',code)
    save(INPUTS/'README.md','# 返修输入与参数\n\n完整对应见[根README](../../README.md)。\n\n| 路径 | 内容 |\n|---|---|\n| `configs/area_weighting.json` | 权重数值分析参数 |\n| `imported/` | 既有分支来源CSV快照 |\n| `table_sources/` | 阶段、HOTA、边界与配对区间输入 |\n| `source_snapshots/` | 历史源码快照，非活动实现 |\n| `code_layout.json` | 旧代码名到当前功能文件映射 |\n| `directory_migration.json` | 旧根目录到当前位置映射 |\n\n原数据训练名单仍位于`experiments/data/hospital58_half_seed42`，相对路径从项目根目录解析。原分支记录位于`outputs/revision/records`，来源表和图片位于`outputs/revision/materials`。\n')
    save(PACKAGE/'README.md','# 返修结果与记录\n\n完整返修意见及逐表对应见[根README](../../README.md)。\n\n| 路径 | 功能 |\n|---|---|\n| `records/` | 各分支输入、逐框/逐帧结果、参数、复算、来源与Word修改审计 |\n| `records/table_workflow/` | 逐表注册、统一运行日志与数值核查 |\n| `records/generated/` | 时延及输出舍入记录 |\n| `records/supplementary_completion_20261217/` | 材料24–26输入、轨迹、资源与精度分析 |\n| `materials/<分支>/` | 来源表、图片与分支结果 |\n| `materials/tables/` | 材料14–26最终分面CSV |\n| `materials/excel/` | 补充Excel副本 |\n| `materials/*payload.json` | 数值及排版载荷 |\n| `records/legacy_metadata/`、`materials/legacy_metadata/` | 迁移时与当前文件同名的历史信息，分别保留 |\n| `archive/legacy_directories/` | 旧根目录归档 |\n\n原受控GT和新增条件分开统计，现稿表号与材料编号分开。历史备份及排版截图不作为现稿使用。\n')
    save(PROJECT/'jove_submission/README.md','# 现稿独立图表文件\n\n图表含义、原始CSV和返修对应见[根README](../README.md)。\n\n- `main_figures/Figure_1.png`至`Figure_5.png`：现稿主图。\n- `main_tables/Table_1.xlsx`至`Table_6.xlsx`：数据、配置、检测、设备类别、跟踪、区域/停留结果。\n- `supplementary_figures/Figure_S1.png`和`Figure_S2.png`：尺度召回与固定样例。\n- `supplementary_tables/Table_S1.xlsx`至`Table_S8.xlsx`：设备GT、序列、视频窗口、尺度召回、样例、视频输出、计时及配对抽样。\n- `supplemental_files/Supplemental_File_1.zip`：划分、GT、指标和分析记录及代码。\n\n主表2中三组训练量为1,546张，3,091为可用训练池；性能数值按原记录保留。材料14–26使用另一套目录编号。新旧映射位于`../outputs/revision/records/jove_consolidation/current_number_mapping.csv`，移出内容归档位于同目录`appendix_archive.zip`。DOI公开状态按原返修答复另行处理。\n')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in docs.items())
    (OUT/'verification.json').write_text(json.dumps(dict(passed=True,checked_unique_paths=len(set(LINKS)),all_links_exist=True,manuscript_captions=len(captions),registered_material_tables=len(rows),author_files_unchanged=docs,updated_readmes=['README.md','experiments/scripts/README.md','data/revision/README.md','outputs/revision/README.md','jove_submission/README.md']),ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Updated 5 README indexes; checked {len(set(LINKS))} unique paths and 13 material-table mappings. Author Word/Excel unchanged.')

if __name__=='__main__':main()
