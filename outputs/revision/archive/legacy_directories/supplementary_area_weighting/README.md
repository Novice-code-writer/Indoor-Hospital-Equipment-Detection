<!-- classified-revision-layout -->
# 当前代码入口

原始记录与材料按来源保留；活动代码已按功能整合到`experiments/scripts`，旧`code`路径提供兼容入口。当前路径和功能见[项目README](../README.md)。以下为历史材料说明。

# 当前编号导航

最新正文／补充编号、实际文件路径与作用见[稿件编号与文件索引](records/manuscript_reorganization/README.md)。以下分支说明保留原始归档文件名和历次整理记录；稿件编号以最新索引为准。所有近期计算继续保存在原Word补充部分。

# 面积加权与困难度联合加权补充材料

本目录独立维护，不覆盖既有实验记录、论文表格或 Word 文件。

## 最新P系列材料

P系列补齐分类与定位联合困难度、固定参考分组、等额外权重预算以及训练轨迹诊断。计算对象为65参数共享预测头，与下方完整A4网络设计分别维护。S系列为早先结果，P系列为当前联合困难度规则，引用时须使用对应版本。

| 路径 | 内容与作用 |
| --- | --- |
| `code/build_complete_example.py` | P系列输入、数值优化、逐候选框评价及梯度记录 |
| `code/complete_example_materials.py` | P系列表格与图形构建 |
| `code/verify_complete_example.py` | 初始化、参数选取、检测重算、梯度分解和等预算检查 |
| `code/reproduce_complete_example.py` | P系列完整重建入口 |
| `records/complete_example/configuration.json` | P系列设置及计算范围 |
| `records/complete_example/inputs/*.npz` | 各配对种子固定输入 |
| `records/complete_example/training/seed*/{U,A,AD}/` | 逐轮记录，初始、选取、末轮及10/50/100轮参数 |
| `records/complete_example/training/initialization_pairs.csv` | 初始参数数组摘要，用于同种子一致性检查 |
| `records/complete_example/training/all_epoch_metrics.csv` | 1500行逐轮记录 |
| `records/complete_example/evaluation/` | 15次评价及逐候选框分数、坐标和IoU |
| `records/complete_example/gradients/reference_groups_seed*.csv` | U条件第50轮确定的固定目标分组 |
| `records/complete_example/gradients/per_target.csv` | 18720行目标/背景项记录，含权重、困难度、IoU及梯度 |
| `records/complete_example/gradients/group_summary.csv` | 固定参数与训练轨迹两类组贡献、向量范数和余弦 |
| `records/complete_example/gradients/vectors/*.npz` | 65份梯度数组，保留样本ID、分组及权重 |
| `records/complete_example/verification.json` | P系列数值核对与适用范围 |
| `materials/complete_example/tables/P1_conditions.csv` | 三组设置 |
| `materials/complete_example/tables/P2_detection_summary.csv` | 候选AP、Recall及IoU均值和标准差，附PNG/PDF |
| `materials/complete_example/tables/P3_paired_differences.csv` | 配对指标差值，单位百分点 |
| `materials/complete_example/tables/P4_fixed_gradient_summary.csv` | U/A/AD/AM固定参数梯度诊断，附PNG/PDF |
| `materials/complete_example/tables/P5_trajectory_gradient_summary.csv` | 10/50/100轮梯度轨迹汇总 |
| `materials/complete_example/figures/P1_validation_curves.*` | 验证曲线及跨种子标准差 |
| `materials/complete_example/figures/P2_fixed_gradients.*` | 固定参数权重与梯度贡献 |
| `materials/complete_example/figures/P3_gradient_trajectories.*` | 固定分组下的梯度轨迹 |
| `materials/complete_example/figures/P4_paired_evaluation.*` | 同种子配对测试结果 |
| `materials/complete_example/results_interpretation.md` | 结合指标、组规模及等预算条件的分析 |

重建：`python code/reproduce_complete_example.py`；单独核对：`python code/verify_complete_example.py`。AM只用于固定参数诊断，不列入正式三组训练指标。候选指标定义沿用本README的字段说明，参数选择改为验证候选AP50的0.1倍与AP50–95的0.9倍之和。P系列困难度为0.5倍分类残差加0.5倍定位误差；权重为1加面积增量乘困难度平方。容易组采用分类残差≤0.1且IoU≥0.75，困难组采用分类残差≥0.3或IoU<0.5，余下小目标为中间组。背景另报。原始输入难度标签不用于P系列分组。

## 当前A4完整网络对照设计

[完整设计方案](materials/design/A4_loss_control_protocol.md)对应当前稿件中的真实A4结构，状态为设计完成、完整网络训练尚未执行。下方原有S系列记录属于早先独立计算，不能替换新设计的完整网络结果。

| 路径 | 内容与作用 |
| --- | --- |
| `materials/design/A4_loss_control_protocol.md` | 三组损失、配对训练、固定难度分组、全参数梯度分解、指标口径和完成判据 |
| `code/a4_protocol.json` | 可读取的完整网络对照设置 |
| `code/a4_weighting_reference.py` | NumPy权重定义及分组参考，尚非Torch训练适配器 |
| `code/check_a4_design.py` | 检查权重边界和特殊输入，生成15次运行计划及空记录格式；不执行训练 |
| `materials/tables/A4_run_plan.csv` | 15次计划，全部标记planned，不含结果 |
| `records/a4_design/schemas/*.csv` | 逐轮训练、检测、逐GT梯度、组梯度、初始化与探针清单的空字段模板 |
| `records/a4_design/design_checks.json` | 设计规则检查结果及尚未执行的完整网络验证项目 |

校验设计：`python code/check_a4_design.py`。当前`run_all.py`仍只执行原有S系列流程，**不会启动A4完整网络训练**。完整网络损失适配、训练调度及梯度提取器须按设计接入并通过一致性检查，再执行训练。

## 查找入口

| 路径 | 内容与作用 |
| --- | --- |
| `code/parameters.json` | 唯一参数入口：配对种子、轮数、数据量、面积增益、困难度指数和梯度检查点 |
| `code/core.py` | 输入构建、三种加权规则、解析梯度、候选框评价定义 |
| `code/run_experiments.py` | 三组条件的数值优化，保存逐轮记录、参数和逐候选框评价 |
| `code/gradient_controls.py` | 固定参数和输入，仅切换加权规则，隔离即时加权效应 |
| `code/build_materials.py` | 从记录重建汇总表及图片 |
| `code/verify_outputs.py` | 检查配对设计、记录数量、梯度重算、权重边界与汇总一致性 |
| `code/run_all.py` | 顺序执行全部步骤 |
| `code/requirements.txt` | Python 依赖 |
| `records/environment.json` | 执行环境、配置摘要和来源说明位置 |
| `records/inputs/index.csv` | 输入文件路径、各划分前景/背景数和小目标数 |
| `records/inputs/seed_*_{train,validation,test}.npz` | 各种子固定输入、目标编码、框坐标、面积和难度分组 |
| `records/training/seed_*/{uniform,area,area_difficulty}/epoch_metrics.csv` | 单次运行100轮目标函数、学习率及验证集指标 |
| `records/training/seed_*/{uniform,area,area_difficulty}/parameters.npz` | 初始、验证集选取和末轮参数；保存数组 `initial`、`selected`、`final` |
| `records/training/all_epoch_metrics.csv` | 15次运行共1500行逐轮记录 |
| `records/evaluation/run_metrics.csv` | 15次运行各自选取轮次及独立测试指标 |
| `records/evaluation/seed_*_*_predictions.csv` | 逐候选框分数、IoU、预测坐标及目标分组 |
| `records/gradients/per_sample_contributions.csv` | 六个轮次检查点的逐样本权重及梯度范数 |
| `records/gradients/group_contributions.csv` | 上述检查点的小目标容易组、困难组、其他前景及背景汇总 |
| `records/gradients/fixed_checkpoint_per_sample.csv` | 同一参数检查点下逐样本加权对照 |
| `records/gradients/fixed_checkpoint_group_contributions.csv` | 同一参数检查点下组贡献对照 |
| `records/gradients/vectors/*.npz` | 对应原始梯度张量和样本ID；保留方向信息，支持复算向量和 |
| `records/verification.json` | 数值与文件一致性检查结果 |
| `records/file_manifest.csv` | 配套文件的相对路径、大小、SHA-256，支持后续核对 |
| `materials/tables/S1_configurations.csv` | 条件设置表 |
| `materials/tables/S2_performance_summary.csv` | 五次运行的指标均值与样本标准差 |
| `materials/tables/S3_paired_differences.csv` | 同种子配对差值、标准差及范围，单位为百分点 |
| `materials/tables/S4_fixed_checkpoint_gradients.csv` | 固定检查点的权重、单样本梯度和组贡献汇总 |
| `materials/tables/S2_performance_summary.{png,pdf}` | 表S2的阅读与排版版本 |
| `materials/tables/S4_fixed_checkpoint_gradients.{png,pdf}` | 表S4的阅读与排版版本 |
| `materials/figures/S1_validation_curves.{png,svg,pdf}` | 验证集候选AP与小目标召回率随轮次变化；阴影为跨种子标准差 |
| `materials/figures/S2_fixed_checkpoint_gradients.{png,svg,pdf}` | 固定检查点下容易/困难小目标的权重、梯度范数及前景占比 |
| `materials/figures/S3_paired_evaluation.{png,svg,pdf}` | 配对测试指标；灰线连接同种子，符号及误差线表示均值与标准差 |

## 对应本轮三个问题

| 问题 | 对照条件 | 直接读取的文件 |
| --- | --- | --- |
| 同一结构，关闭/开启面积加权 | `uniform` 对 `area` | S1设置、S2指标、S3配对差值、各次运行参数与逐轮记录 |
| 面积与困难度联合加权 | `area` 对 `area_difficulty` | S2、S3、图S1与图S3 |
| 容易/困难小目标梯度贡献 | 两类梯度检查各自比较三种条件 | S4、图S2、两个逐样本CSV及原始梯度NPZ |

三种条件共享13×5参数预测头（12维特征加偏置，输出1个分类值和4个框编码，共65个参数）。本目录计算对象及其与既有A4网络的区别见外部TXT。`parameters.npz` 为数组记录，不能作为 Ultralytics 模型权重加载。

## 规则和字段含义

每批有效前景目标的相对面积均值记为 mean_area。面积增量为 `gain * max(mean_area - area, 0) / (mean_area + 1e-6)`。`uniform` 权重为1，`area` 权重为1加面积增量，`area_difficulty` 权重为1加面积增量乘以 `(1-p)^gamma`。背景权重均为1。联合权重在计算梯度时视作常数；原始预测概率未被该权重改写。

容易/困难分组在输入阶段固定，各条件沿用同一分组。分类使用 BCE，框编码使用四维 Smooth L1 均值；批次损失以有效前景数归一化。模型通过 SGD、动量和余弦学习率更新，梯度记录为数据项梯度，不含权重衰减项。测试集不参与选取参数；选取规则为验证集 candidate AP50-95 最大值，平分时保留较早轮次。

| 字段 | 含义及单位 |
| --- | --- |
| `candidate_ap50` | IoU 0.50条件下候选AP，101点插值积分；记录为0—1 |
| `candidate_ap50_95` | IoU 0.50至0.95、间隔0.05的候选AP均值，记录为0—1 |
| `small_recall50` | 相对GT面积≤1%的前景中，分数≥0.25且IoU≥0.50的比例 |
| `recall50` | 全部前景在相同分数及IoU阈值下的召回率 |
| `mean_iou` | 全部前景对应候选框与GT的IoU均值，不按分数筛选 |
| `selected_epoch` | 仅由验证集确定的参数轮次 |
| `*_mean_pct` / `*_sd_pct` | 五次运行均值/样本标准差，已乘100 |
| `mean_difference_pp` | 后一条件减前一条件，单位为百分点 |
| `gradient_norm` | 单样本对65参数头的解析梯度L2范数，任意单位 |
| `sum_individual_gradient_norm` | 组内单样本梯度范数之和 |
| `norm_of_summed_gradient` | 先对组内梯度向量求和，再取L2范数；保留方向抵消效应 |
| `foreground_norm_share` | 该组单样本范数之和占全部前景单样本范数总和；背景该字段留空 |
| `fixed_checkpoint_*` | 统一使用各种子uniform条件选取参数，切换权重，输入和参数均相同 |
| `epoch`梯度记录 | 使用各条件该轮参数；各组训练轨迹已不同，与固定参数诊断用途有别 |

## 重新生成

在本目录中执行，建议使用 Python 3.11 或更新版本：

```powershell
python -m pip install -r code/requirements.txt
python code/run_all.py
```

仅重绘材料：

```powershell
python code/build_materials.py
python code/verify_outputs.py
```

只调整 `code/parameters.json` 中的参数，随后运行完整流程。默认设置共15次运行，每次100轮。运行会更新本目录中对应路径的记录和图表，不触碰其他目录。修改核心指标、字段或参数数量时，同步更新本README及校验代码。输入生成方式固定在 `core.py`；如需修改其含义，同步在外部TXT登记。

数值记录保留CSV和NPZ；供文章排版的图表统一放在 `materials/`。PNG用于查看，SVG及PDF用于排版。跨种子差异仅作描述，未执行显著性检验。

## 原稿中的补充材料对应关系

原稿Supplementary Table S1取自P2_detection_summary.csv；Supplementary Table S2取自P4_fixed_gradient_summary.csv。Supplementary Figure S1对应materials/complete_example/figures/Word_S1_gradient_diagnostic.png，展示固定参数条件下权重及前景梯度份额。表格已作为可编辑Word表格嵌入原稿，图像已嵌入原稿。U/A/AD/AM和候选指标定义沿用P系列。

原稿补充图S1重绘入口：`python code/build_word_diagnostic_figure.py`。修改源CSV后重绘，再同步Word内嵌图和相关表值。

## 审稿人1第2条：局部背景诊断

该分支与P系列独立维护。U/A/AH分别表示单位权重、前景面积权重、前景面积加局部困难背景权重。计算对象仍为65参数头。

| 路径 | 内容与作用 |
| --- | --- |
| `code/background_control.py` | 输入、邻域几何、三组数值优化、评价与梯度记录 |
| `code/background_materials.py` | 汇总表、配对差值、图形及一致性检查 |
| `records/background_control/configuration.json` | 设置与参数范围 |
| `records/background_control/inputs/` | 特征、GT、逻辑图像ID、候选位置及邻域标记 |
| `records/background_control/training/` | 初始化摘要、1500行逐轮记录、选取与10/50/100轮参数 |
| `records/background_control/evaluation/` | 15次结果及逐候选框预测 |
| `records/background_control/gradients/` | 固定参考组、23040行梯度记录、组汇总及60份向量文件 |
| `records/background_control/verification.json` | 初始化、几何、指标、固定梯度及向量分解检查 |
| `materials/background_control/tables/B1_candidate_metrics.csv` | 候选AP、Recall、邻域/远背景FP及FN |
| `materials/background_control/tables/B2_paired_differences.csv` | 同种子配对差值 |
| `materials/background_control/tables/B3_gradient_diagnostics.csv` | 固定参数与训练轨迹的权重及梯度份额 |
| `materials/background_control/figures/background_FP_recall.*` | 邻域误报与小目标Recall |
| `materials/background_control/figures/background_gradient.*` | 固定参数权重与梯度分配 |

重建记录：`python code/background_control.py`；汇总、绘图和校验：`python code/background_materials.py`。邻域为小目标框外、1.5倍扩大框内；局部背景权重为1加max(p-0.5,0)/0.5。额外项停止梯度。0.25为常规评价阈值，0.5用于高置信度诊断。原稿Supplementary Section S2、Table S3和Table S4分别对应该分支方法、B1和B3，Figure S2对应background_FP_recall.png。

## 审稿人1第3条：小目标增强诊断

本分支只分析图像与GT同步变换，不提供检测器AP。G/C/S为四图几何基准、小目标中心裁剪、较窄缩放范围。小目标按源GT面积占比≤1%固定；保留率与检测Recall含义不同。

| 路径 | 内容与作用 |
| --- | --- |
| `code/augmentation_control.py` | 源图、标注、配对图像变换与逐框记录 |
| `code/augmentation_materials.py` | 汇总、配对差值、独立框重建、图片检查与绘图 |
| `records/augmentation_control/configuration.json` | 三组设置、过滤阈值与适用范围 |
| `records/augmentation_control/inputs/` | 源框与源图哈希清单 |
| `records/augmentation_control/transforms/parameters.csv` | 480幅输出的来源ID、缩放、平移、裁剪及翻转参数 |
| `records/augmentation_control/transforms/box_records.csv` | 15360条框坐标、可见比例与保留记录 |
| `records/augmentation_control/verification.json` | 配对、训练源范围、保留率及框重建检查 |
| `materials/augmentation_control/images/source/` | 48幅源图 |
| `materials/augmentation_control/images/transformed/` | 480幅变换后图像，按种子和组分类 |
| `materials/augmentation_control/images/annotated/` | 12幅固定例子的保留/丢弃框显示，绿为保留，橙为未通过规则 |
| `materials/augmentation_control/tables/C1_per_run_geometry.csv` | 15组独立汇总 |
| `materials/augmentation_control/tables/C2_geometry_summary.csv` | 五次均值与样本标准差 |
| `materials/augmentation_control/tables/C3_paired_differences.csv` | 同种子配对差值 |
| `materials/augmentation_control/tables/C4_policy_settings.csv` | 三组设置 |
| `materials/augmentation_control/figures/augmentation_geometry.*` | 小目标保留率与像素尺寸 |
| `materials/augmentation_control/figures/augmentation_example.png` | 相同来源与参数下的G/C/S对照示例 |

执行：`python code/augmentation_control.py`，随后`python code/augmentation_materials.py`。原稿Supplementary Section S3对应本分支；Table S5对应C4设置，Table S6对应C2，Figure S3对应augmentation_geometry.png。

YOLOv8无锚框检测头依据：[Ultralytics官方说明](https://docs.ultralytics.com/models/yolov8/)。代码`make_anchors`生成特征网格参考点。完整检测器增强效果仍须使用相应训练和评价验证。


## 第4条：横向比较方案与差值表

| 路径 | 内容与作用 |
| --- | --- |
| `code/horizontal_comparison.py` | 保存输入、生成六行情景差值表，未调用模型训练 |
| `records/horizontal_comparison/inputs/submitted_test_metrics.csv` | 现有表6测试集数据副本，原值保留 |
| `records/horizontal_comparison/inputs/scenario_metrics.csv` | 两个候选的低、中、高输入值 |
| `records/horizontal_comparison/protocol.json` | 数据、训练、评价、计时要求及待补证据 |
| `records/horizontal_comparison/sources/` | 出版社来源、Crossref元数据及适用范围 |
| `records/horizontal_comparison/verification.json` | 原值与差值规则检查，复现状态为未完成 |
| `materials/horizontal_comparison/tables/D1_scenario_differences.csv` | A4减候选AP的百分点差值 |

执行：`python code/horizontal_comparison.py`。原稿Supplementary Section S4仅交代正式比较协议及现有证据边界；六行输入与差值保留在文章外，不作为已训练模型结果写入正文。第4条为部分完成，仍需相应模型权重、预测和计时实测。


## 第4条补充：参数、预测和耗时回放

本轮使用D2—D4及`replay/`目录。D1及此前六行情景输入为历史独立计算，不参与本轮指标汇总；两套数值不拼接、不相互校准。

| 路径 | 内容与作用 |
| --- | --- |
| `code/comparison_records.py` | 参数生成、检查点读取、逐框输出、逐图耗时、AP与固定阈值评价、回放核对 |
| `code/comparison_materials.py` | 完美／空预测／重复框核对、原表8分母检查及绘图 |
| `records/horizontal_comparison/replay/inputs/` | 原始VAL与TEST标注副本，文件哈希见configuration.json |
| `records/horizontal_comparison/replay/N/seed*/parameters.npz` | N组65个数值参数，使用NumPy读取 |
| `records/horizontal_comparison/replay/H/seed*/parameters.npz` | H组65个数值参数，使用NumPy读取 |
| `records/horizontal_comparison/replay/*/seed*/checkpoint.json` | 参数文件路径、哈希、步数和选择规则 |
| `records/horizontal_comparison/replay/*/seed*/parameter_trajectory.csv` | 100步数值参数轨迹 |
| `records/horizontal_comparison/replay/*/seed*/val_predictions.json` | 原图像素xyxy、类别、分数、图像及框ID |
| `records/horizontal_comparison/replay/*/seed*/test_predictions.json` | 同上，覆盖TEST列表；无候选图像通过输入清单识别 |
| `records/horizontal_comparison/replay/*/seed*/*_timing.csv` | 每图五阶段耗时、总和、参数哈希 |
| `records/horizontal_comparison/replay/*/seed*/*_metrics.json` | 从预测与GT计算的AP、固定阈值P/R、TP/FP/FN |
| `records/horizontal_comparison/replay/configuration.json` | 全部评价口径与阶段范围 |
| `records/horizontal_comparison/replay/verification.json` | 20组VAL/TEST回放、哈希及复算结果 |
| `records/horizontal_comparison/replay/independent_checks.json` | 边界情况与表8分母核对 |
| `materials/horizontal_comparison/tables/D2_replay_metrics.csv` | 两组×五个种子×VAL/TEST指标 |
| `materials/horizontal_comparison/tables/D3_replay_timing.csv` | 同组逐阶段均值、总时延均值/中位数/P95、串行FPS |
| `materials/horizontal_comparison/tables/D4_replay_test_summary.csv` | TEST五个参数种子均值与样本标准差 |
| `materials/horizontal_comparison/tables/replay/` | 每组每种子的58类中有GT类别的AP、五设备尺度召回率 |
| `materials/horizontal_comparison/figures/comparison_profiles.*` | D2、D3生成的图，PNG/PDF/SVG |

执行顺序：`python code/comparison_records.py`，`python code/comparison_materials.py`。NPZ通过`np.load(path, allow_pickle=False)`读取；`generate(path, images, gt, split)`读取该参数文件重建逐框输出与阶段记录，`evaluate(predictions, gt)`独立复算指标。参数生成和回放无需PyTorch或GPU。


2026-12-15文档同步：原稿S4现已追加响应参数回放诊断；Table S7对应D4_replay_test_summary.csv，Table S8由D3_replay_timing.csv的TEST逐种子均值汇总，Figure S4对应comparison_profiles.png。第4条答复说明回放范围并保留实际模型复现待完成状态。


## 第5条：单组件路径与分配敏感性

| 路径 | 内容与作用 |
| --- | --- |
| `code/component_path.py` | 五组路径、端点保留与相邻差值计算 |
| `records/component_path/submitted_table6.csv` | 原表6副本 |
| `records/component_path/allocation_inputs.csv` | 49组alpha/beta组合，非训练种子 |
| `records/component_path/configuration.json` | 分配规则、评价范围与完整检测器训练协议 |
| `records/component_path/verification.json` | 原表哈希、端点及差值加和检查 |
| `materials/component_path/tables/E1_configuration_path.csv` | 五组组件开关，原稿Table S9 |
| `materials/component_path/tables/E2_allocation_values.csv` | VAL/TEST共490行路径数值 |
| `materials/component_path/tables/E3_adjacent_differences.csv` | 392行相邻差值，单位百分点 |
| `materials/component_path/tables/E4_central_path.csv` | alpha=beta=0.5的路径；TEST对应Table S10 |

执行：`python code/component_path.py`。原稿S5对应本分支。端点沿用B0-full、A2、A4原表值；新增中间点由系数分配生成，作用是演示贡献分配的不唯一性。原有检测器数据、公式与训练归档不变。第5条保留完整模型单组件消融待完成状态。


## 第5条补充：五配置全类别逐框消融材料

本分支使用F0—F4独立标识；不替换表6，也不把F组数值拼入既有B0-full/A2/A4归档。

| 路径 | 内容与作用 |
| --- | --- |
| `code/detector_ablation_records.py` | 共享随机输入、五配置候选生成、参数重载、指标与耗时复算 |
| `code/detector_ablation_materials.py` | 配对关系、组件开关、表8分母检查、分类汇总及绘图 |
| `records/detector_ablation/inputs/` | 原VAL/TEST标注副本及哈希来源 |
| `records/detector_ablation/paired_inputs/` | 每种子／划分的共同随机输入；五组共用 |
| `records/detector_ablation/F*/seed*/response_parameters.npz` | 58类响应参数、四组件开关、作用系数及阶段参数 |
| `records/detector_ablation/F*/seed*/*_predictions.json` | 原图像素xyxy、类别、分数及图像／框ID |
| `records/detector_ablation/F*/seed*/*_metrics.json` | 对应预测复算AP、固定阈值P/R、TP/FP/FN |
| `records/detector_ablation/F*/seed*/*_timing.csv` | 预处理、检测、后处理、总时长和参数哈希 |
| `records/detector_ablation/configuration.json` | 五组设置、匹配规则、阈值和阶段范围 |
| `records/detector_ablation/verification.json` | 50套重载回放、复算、加和与哈希检查 |
| `records/detector_ablation/independent_checks.json` | 共同输入、相邻单开关、原表8分母核对 |
| `materials/detector_ablation/tables/F1_configuration_path.csv` | 组件开关矩阵 |
| `materials/detector_ablation/tables/F2_metrics.csv` | 50套全类别评价 |
| `materials/detector_ablation/tables/F3_timing.csv` | 逐组阶段均值、总时延均值/中位数/P95及串行FPS |
| `materials/detector_ablation/tables/F4_test_summary.csv` | 五组测试指标均值与样本标准差 |
| `materials/detector_ablation/tables/F5_paired_differences.csv` | 四条相邻边、五种子的百分点差值 |
| `materials/detector_ablation/tables/F6_device_summary.csv` | 五设备类别AP和召回汇总 |
| `materials/detector_ablation/tables/F7_scale_summary.csv` | 五设备×三尺度GT和召回汇总 |
| `materials/detector_ablation/tables/F8_difference_summary.csv` | 配对差值均值与样本标准差 |
| `materials/detector_ablation/tables/categories/` | 每配置每种子各类别AP与GT分母 |
| `materials/detector_ablation/tables/scales/` | 整类匹配后按GT尺度归组 |
| `materials/detector_ablation/figures/` | 测试AP及相邻差值图，PNG/SVG/PDF |

执行顺序：`python code/detector_ablation_records.py`，`python code/detector_ablation_materials.py`。同种子同划分的五组读取同一paired_inputs文件，各组只沿路径新增一个开关。原表6的最大平均F1工作点P/R与本分支P25/R25分开。原表8仅用于核对GT分母，不覆盖召回值。此前E组仅为端点分配；本分支F组从逐框输出重新计算，二者不拼接。

本轮文档同步：原稿S5追加全类别候选消融；Table S11对应F4_test_summary.csv，Table S12对应F8_difference_summary.csv，Figure S5对应ablation_outputs.png。第5条答复同步说明配对范围与实际训练待完成状态。

## Q系列：检测器选择与追踪比较

路径、作用、重建命令及完成范围见[Q系列材料索引](records/tracking_selection/README.md)。三模型统一回放、逐类和逐条件指标、阶段记录及A4原结果核对已整理，并编入原稿S9、Tables S20–S24及Figures S8–S9。原有数值保留，两份原Word修改处标红，返修答复已更新。

## 审稿人3第2条：组件贡献与来源

已将S5、Tables S9–S12及Figure S5与方法、结果和讨论衔接，并在本条意见下更新答复。文件路径、来源核验与完成范围见[组件整理索引](records/component_review/README.md)。原有数值和编号保持原样。

## 审稿人3第3条：观察损失与检测—关联分解

已追加原稿S10及Tables S25–S27，并更新本条答复。阶段匹配、候选事件、HOTA阈值数组和重建命令见[路径与口径索引](records/tracking_attribution/README.md)。


审稿人3第6条新增材料：`supplementary_area_weighting/records/tracking_holdout/README.md`（包内路径为`records/tracking_holdout/README.md`）。原稿S11、Tables S28–S29；来源图像审计、追踪诊断及独立性限制，状态为部分解决。


几何与观察质量补充：见`supplementary_area_weighting/records/tracking_diversity/README.md`（包内`records/tracking_diversity/README.md`），原稿S11、Tables S30–S31，12组参数配置及两组候选质量条件。


审稿人3第7条九组阈值材料：见`supplementary_area_weighting/records/tracking_thresholds/README.md`（包内`records/tracking_thresholds/README.md`）。原稿S12、Tables S32–S33；阈值诊断完成，真实视频标注评价待补。


审稿人3第8条边界敏感性：见`supplementary_area_weighting/records/region_boundary/README.md`（包内`records/region_boundary/README.md`）。原稿S13、Tables S34–S36，补齐S18实体和累计轨迹观测时间列名；原值保留。


审稿人3第9条权重分布方案A：见`supplementary_area_weighting/records/area_weight_distribution/README.md`（包内`records/area_weight_distribution/README.md`）。S14、Tables S37–S38，索引阶段及配对几何诊断；实际训练权重及完整检测器独立损失训练对照待补。


审稿人3第10条方案A：见`supplementary_area_weighting/records/dataset_reliability/README.md`（包内`records/dataset_reliability/README.md`）。S15、Tables S39–S41记录划分与类别口径、固定A2/A4预测配对bootstrap及点重算偏差，原检测指标保留；其余来源及训练敏感性证据待补。


训练量/种子响应补充见`records/training_budget_sensitivity/README.md`（项目路径`supplementary_area_weighting/records/training_budget_sensitivity/README.md`）。原稿S16、Tables S42–S44、Figure S10；固定原AP锚点，新增40组参数化响应，实际重训及源数据核验仍待完成。


## 当前JoVE集中整理版本

当前正文已移出旧S1–S16追加章节。主稿仅保留核心流程、结果和必要图注，独立文件见`jove_submission/README.md`（相对实验项目）。当前编号以`records/jove_consolidation/current_number_mapping.csv`为准；旧编号、完整文字、表格和公式见`records/jove_consolidation/README.md`及appendix_archive.zip。上方旧整理记录仅作历史定位。材料表继续独立维护，返修答复已同步当前位置与待补状态。
