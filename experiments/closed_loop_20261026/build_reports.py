from common_local import *
from collections import defaultdict
import shutil


def table(data,columns,formats=None):
    lines=['|'+'|'.join(columns)+'|','|'+'|'.join('---' for _ in columns)+'|']
    for r in data:
        vals=[]
        for c in columns:
            v=r.get(c,'')
            if formats and c in formats and v not in ('',None):
                v=formats[c](float(v))
            vals.append(str('NA' if v is None else v).replace('|','/').replace('\n',' '))
        lines.append('|'+'|'.join(vals)+'|')
    return '\n'.join(lines)+'\n'


def pct(v):
    return f'{v*100:.2f}%'


def detection():
    overall=rows(MATCH/'comparison_overall.csv')
    export(ROOT/'detection_three_stage_comparison.csv',overall)
    for src,dst in [('comparison_five_devices.csv','detection_five_devices.csv'),('comparison_size_recall.csv','detection_three_sizes.csv')]:
        shutil.copyfile(MATCH/src,ROOT/dst)
    size_data=rows(ROOT/'detection_three_sizes.csv')
    labels={'<=1%':'Small','(1%,5%]':'Medium','>5%':'Large'}
    for r in size_data:
        r['scale_label']=labels[r['size_group']]
    export(ROOT/'detection_three_sizes.csv',size_data)
    columns=['model','split','images','GT_boxes','metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)']
    text='# 三阶段检测结构比较\n\n'
    text+='B0-half为原始YOLOv8n半训练集基线；A2同时加入P2高分辨率分支与双向跨尺度融合；A4在A2基础上同时加入通道/空间注意力与面积自适应加权损失。本实验属于阶段性结构组合比较，未运行A1或A3正式训练，不作组件独立增益归因。\n\n'
    text+='三组共用1546张half-train、882张Validation、442张Test；seed=42、100 epochs、batch=1、imgsz=640、SGD、FP32。检查了学习率、动量、权重衰减、预热、余弦调度与增强参数，配置一致。最佳轮次分别为B0-half 89、A2 88、A4 89，仅由Validation fitness选择，Test未用于选权重或调阈值。清洗标签统计为train 18203框、Validation 10195框、Test 5259框。\n\n'
    text+=table(overall,columns,{c:pct for c in columns[4:]})
    text+='\n总体结果沿用原始58类标签体系，不把患者、家具及其他场景类别统称为医疗设备。P/R为评价器最大平均F1工作点，AP为完整置信度曲线积分。五类设备和Small/Medium/Large结果另存CSV；三尺度以相对GT框面积≤1%、1%–5%、>5%划分，不是COCO绝对像素定义。分组Recall固定conf≥0.25、同类IoU≥0.5，一对一匹配；与评价器P/R口径不同。无GT组留空。\n\n'
    text+='证据：'+str(MATCH)+'；完整性检查completion_checks.json通过6组独立评价。此次仅读取正式归档，未重新运行检测训练或已完成的640 FP32 Validation/Test。\n'
    note('detection_three_stage_comparison.md',text)
    five=rows(ROOT/'detection_five_devices.csv');sizes=rows(ROOT/'detection_three_sizes.csv')
    index={(r['model'],r['split']):r for r in overall}
    text='# 检测结果角色与解释\n\n'
    text+='## 总体检测表现\n\n'
    for split in ('val','test'):
        b,a,f=[index[(m,split)] for m in ('B0_half','A2','A4')]
        text+=f"{split}全类别mAP50：B0-half {pct(float(b['metrics/mAP50(B)']))}，A2 {pct(float(a['metrics/mAP50(B)']))}，A4 {pct(float(f['metrics/mAP50(B)']))}。A2相对B0-half变化{100*(float(a['metrics/mAP50(B)'])-float(b['metrics/mAP50(B)'])):+.2f}个百分点；A4相对A2变化{100*(float(f['metrics/mAP50(B)'])-float(a['metrics/mAP50(B)'])):+.2f}个百分点。\n\n"
    text+='B0-half在两套完整划分的总体AP上均占优，应作为当前整体检测性能参考。A2的组合结构未获得总体增益；A4的Validation mAP50略高于A2，但mAP50-95更低，Test两项AP均低于A2，不能用单一验证指标的微小提高认定完整结构更优。\n\n'
    text+='## 类别级变化\n\n'
    changes=[]
    for split in ('val','test'):
        for c in (21,2,24,52,55):
            v={r['model']:r for r in five if r['split']==split and int(r['class_id'])==c}
            b,a,f=[v[m] for m in ('B0_half','A2','A4')]
            changes.append({'Split':split,'Category':b['category'],'GT':b['GT'],
                'B0_AP50':float(b['AP50']),'A2_AP50':float(a['AP50']),'A4_AP50':float(f['AP50']),
                'A4_minus_B0_pp':100*(float(f['AP50'])-float(b['AP50'])),
                'A4_minus_A2_pp':100*(float(f['AP50'])-float(a['AP50']))})
    text+=table(changes,list(changes[0]),{**{k:pct for k in ('B0_AP50','A2_AP50','A4_AP50')},'A4_minus_B0_pp':lambda x:f'{x:+.2f}','A4_minus_A2_pp':lambda x:f'{x:+.2f}'})
    text+='\n## 小目标收益与退化\n\n'
    for split in ('val','test'):
        for c in (21,2,24,52,55):
            v={r['model']:r for r in sizes if r['split']==split and r['class_id']==str(c) and r['size_group']=='<=1%'}
            b,f=v['B0_half'],v['A4']
            if int(b['GT'])==0:
                text+=f"{split} {b['category']} Small无GT，无法评价。\n\n";continue
            bv=float(b['recall_conf025_iou050']);fv=float(f['recall_conf025_iou050'])
            text+=f"{split} {b['category']} Small共有{b['GT']}框，Recall由{pct(bv)}变为{pct(fv)}，变化{100*(fv-bv):+.2f}个百分点。\n\n"
    text+='尺度收益应按类别和数据划分逐项陈述。监护仪及输液泵若在Small档Recall增加，只证明固定阈值下相应类别的局部召回变化，不代表其AP、定位精度或全部尺度同时改善。轮椅Test总GT仅3框，不能将少数样本引起的波动外推成稳定泛化优势；零样本尺度不填0，也不解释为失败。\n\n'
    text+='## 原因与结论边界\n\nP2细节路径与重构的融合/检测头引入更多新初始化参数，固定半训练样本和100轮预算下的优化条件改变；面积加权也重分配前景梯度。这些机制为类别及尺度差异提供解释线索，尚无单组件对照、重复随机种子或优化诊断将下降归因于某个模块。注意力抑制背景、细节增强或过拟合只能列为待检验机制，不能写成已证实原因。\n\n'
    text+='当前A4的论文角色是“完整改进结构的受测实现”和局部尺度行为研究对象。总体检测结果不支持A4全面优于基线，也不支持改进结构整体提高检测性能；三阶段结果不支持P2、融合、注意力或损失的独立贡献量。\n'
    note('detector_result_interpretation.md',text)


def openrobocare():
    g=EXP/'openrobocare_tracking/functional_tracking_20261020'
    go=rows(g/'openrobocare_functional_metrics.csv')
    region=rows(g/'openrobocare_region_summary.csv')
    # Existing summaries retain the original statistic definitions.
    cams=rows(CAM/'camera2_smoke_metrics.csv')
    diag=rows(CAM/'wheelchair_score_diagnostics.csv')
    text='# OpenRoboCare最终功能验证报告\n\n'
    text+='仅汇总已有冻结归档。未更换GoPro C01/C02/C03或Camera2六段200帧smoke，未调阈值，未覆盖失败结果。A4 SHA256为cf1b46593a0b6f85ed06c25c02c49dcb10fca6bb6b8ef2ab8d368420b819c585。检测imgsz=640、FP32、conf=0.1、NMS IoU=0.7、max_det=100；ByteTrack按类别隔离，high=0.5、low=0.1、new=0.6、buffer=30、match=0.8、fuse_score=True。ID仅在片段内有效，无ReID。\n\n'
    text+='## 固定GoPro三段\n\n三段各899帧，共2697帧，29.97 FPS。C01未建立有效病床轨迹；C02病床连续返回883帧，观测停留29.463秒；C03为163帧，观测停留5.439秒。轮椅均无有效轨迹，预测区域切换合计为0。\n\n'
    text+=table(go,['clip_id','class_name','number_of_tracks','longest_track_length','tracked_frame_coverage','lost_to_reactivated_count'])
    text+='\nGoPro原归档未在功能汇总表单列longest_continuous_run；由逐帧tracked记录核查现有两条有效轨迹均无间断，最长连续返回分别为883/163。相关原报告明确continuity ratio不是GT身份准确率。\n\n'
    text+='## 固定Camera2六段smoke\n\n每段前200帧，六段共1200个不同输入帧。6段均未满足轮椅建轨与两类连续追踪门槛，未扩展至完整片段。\n\n'
    text+=table(cams,['clip_id','class_name','detection_boxes','number_of_tracks','longest_continuous_run','track_coverage','observed_stay_seconds','predicted_region_switches'])
    text+='\nCamera2的observed_stay_seconds为同类所有预测ID累计的资产秒数，多条轨迹同时存在时可能超过片段时长，不是单台真实设备的准确占用时长。旧归档的预测切换统计与新增受控实验的连续帧事件判据分别保留，不能跨协议直接比较。\n\n'
    text+='\n轮椅候选置信度诊断如下。检测候选不等于成功建轨，低于新轨阈值的候选不能被写成有效设备轨迹。\n\n'
    text+=table(diag,list(diag[0]))
    text+='\n## 证据范围\n\n以上是预测轨迹数量、连续返回长度、coverage、观测停留和预测区域切换等功能输出，不是GT追踪精度。没有真实Track ID GT、区域切换GT或米制位置GT，不输出真实视频IDF1/HOTA/MOTA，也不把区域边界抖动当作真实跨区移动。卧床患者、护理人员及移位器移动不能替代床体或轮椅运动真值。CPU 1.579 FPS、MX330 9.221 FPS是既有配对200帧测量，低于约15 FPS输入。\n\n'
    text+='本轮新增受控轨迹属于单独受控数据集，其真值不回填到OpenRoboCare。真实视频结论仍是部分病床功能链得到运行演示，轮椅、真实身份与真实跨区准确性尚无充分证据。\n\n原始证据目录：\n\n- '+str(g)+'\n- '+str(CAM)+'\n'
    note('openrobocare_final_report.md',text)


def controlled_report():
    oracle=rows(ROOT/'controlled_tracking_oracle_results.csv');e2e=rows(ROOT/'controlled_tracking_e2e_results.csv')
    pooled=[r for r in oracle+e2e if r['sequence']=='ALL']
    cols=['layer','association','IDF1','HOTA','MOTA','IDSW','Fragmentation','FP','FN','Track_Recall',
          'Region_Accuracy','Region_Accuracy_all_GT','Region_Switch_Accuracy','Dwell_time_MAE_seconds']
    text='# 受控连续设备追踪与区域统计实验报告\n\n'
    text+='六段受控受控序列共1080帧、12条GT轨迹，含2115条可见框记录和2160条完整潜在存在记录。实例和背景仅取固定训练子集；矩形剪贴、受控运动及已知归一化平面，不是实拍医院设备移动或物理标定。初版病床图像经推理前视觉检查修订，历史版本保留；正式GT、图像和协议均在推理前冻结。源代码与SHA见controlled/pre_inference_freeze.json。\n\n'
    text+='Oracle使用GT框和0.99置信度，端到端使用A4真实输出；两层分别对比无运动预测/无失配记忆的FrameIoU与既有ByteTrack。指标为官方TrackEval计算，IDF1/HOTA/MOTA单位为百分数，Recall及区域准确率为0—1，停留MAE为秒。总值由官方combine_sequences合并，不直接平均各段百分数。\n\n'
    text+=table(pooled,cols,{k:lambda x:f'{x:.4f}' for k in cols[2:] if k not in ('IDSW','Fragmentation','FP','FN')})
    text+='\n## 分条件结果\n\n'
    for layer,data in [('Oracle',oracle),('End-to-End',e2e)]:
        text+='### '+layer+'\n\n'
        text+=table([r for r in data if r['sequence']!='ALL'],['sequence','condition','association','IDF1','HOTA','IDSW','Fragmentation','Track_Recall','Region_Switch_Accuracy','Dwell_time_MAE_seconds'],
                    {k:lambda x:f'{x:.4f}' for k in ('IDF1','HOTA','Track_Recall','Region_Switch_Accuracy','Dwell_time_MAE_seconds')})
    for layer,data in [('Oracle',oracle),('End-to-End',e2e)]:
        a=next(r for r in data if r['sequence']=='ALL' and r['association']=='FrameIoU')
        b=next(r for r in data if r['sequence']=='ALL' and r['association']=='ByteTrack')
        text+=f"\n{layer}层：ByteTrack相对FrameIoU的IDF1变化{float(b['IDF1'])-float(a['IDF1']):+.3f}个百分点，ID切换由{a['IDSW']}变为{b['IDSW']}，Fragmentation由{a['Fragmentation']}变为{b['Fragmentation']}。这些数值只支撑当前受控条件下的关联行为，不能用Oracle指标证明检测器准确。\n"
    e=next(r for r in e2e if r['sequence']=='ALL' and r['association']=='ByteTrack')
    text+=f"\nA4端到端ByteTrack仅匹配到{e['GT_tracks']}条GT轨迹中的{e['matched_GT_tracks']}条，GT框级匹配Recall为{pct(float(e['Detection_Recall_IoU050']))}。区域条件准确率为{pct(float(e['Region_Accuracy']))}，但按全部可见GT计仅{pct(float(e['Region_Accuracy_all_GT']))}；24次GT切换中仅{e['correct_switches']}次满足事件判据。低检测覆盖主导整体链路误差，ID切换减少并未带来碎片数改善，不支持完整端到端资产追踪达到可靠精度。\n"
    text+='\n## 区域与停留解释\n\nRegion Accuracy同时给匹配框条件准确率及全GT严格正确率。条件准确率较高而严格正确率较低，表明已匹配位置多数落对区域，但存在漏检或未建轨，不能只摘录前者。Region Switch Accuracy使用GT身份、起止区域一致且时间误差≤5帧的一对一事件匹配。每段每条路径两次GT切换，共24次。仅连续两帧有效观测才产生预测事件，跨缺测时段不补切换。\n\n'
    text+='Dwell-time MAE按每段两个GT身份×三个区域汇总36个单元，用完整潜在轨迹存在秒数为真值；映射到GT身份的单个预测ID遗漏、断轨与不可见时段均计入误差。另列Visible_dwell_time_MAE_seconds，仅用于区分不可观测时段。即便Oracle框输入也有完全消失时段，不能自动记为零停留误差。\n\n'
    text+='位置经已知H=diag(1/640,1/480,1)转换至受控归一化平面，Zone A/Transfer Zone/Zone B边界0.4与0.6。该计算检验坐标转换和区域统计，不证明真实医院单应标定、实际功能区域语义或米制精度。受控矩形保留原图背景、遮挡简化、仅两类与两目标，必须在论文局限中说明。\n\n'
    text+='## 可复核文件\n\ncontrolled_tracking_protocol.md给出冻结协议；controlled_tracking_gt.csv给出可见真值；controlled/latent_presence_gt.csv给出潜在完整路径；controlled/e2e_detections.csv为真实检测缓存；controlled/*_tracks.csv保留两层、两方法的逐帧预测；各*_spatial_details.json保留身份映射、真值/预测区域事件。官方旧版CLEAR Frag与显式空帧修正计数分列，不篡改官方源码。\n'
    note('controlled_tracking_report.md',text)


def deployment_report():
    data=rows(ROOT/'deployment_speed_accuracy_tradeoff.csv')
    text='# 部署配置精度与速度报告\n\n'
    text+='冻结A4权重，固定Camera2 13-1-9_2_rgb原注册窗口前200帧，不换片段、不调conf=0.1或关联阈值。640 FP32复用完整归档的CPU/GPU测量及A4完整Validation精度，未重复跑已完成实验。640/512/416 FP16是本轮新增配置，各一次测量；5帧预热、batch=1、Torch/OpenCV单线程，GPU帧边界与检测阶段同步。Test未参与任何部署选择或重评价。\n\n'
    text+=table(data,['configuration','status','detection_fps','tracking_fps','end_to_end_fps','mean_latency_ms','p50_latency_ms','p95_latency_ms','mAP50','mAP50_95','validation_images'],
        {**{k:lambda x:f'{x:.3f}' for k in ('detection_fps','tracking_fps','end_to_end_fps','mean_latency_ms','p50_latency_ms','p95_latency_ms')},'mAP50':pct,'mAP50_95':pct})
    text+='\n每种新增配置在完整882张Validation上使用原生评价器、conf=0.001、NMS IoU=0.7、max_det=300、58类标签；速度片段仅处理病床与轮椅，速度和检测精度的输入及类别作用分别记录。FP16后端与实际参数dtype均核验；不支持或失败时保留异常，绝不以FP32替代后标为FP16。CPU行精度引用A4归档GPU FP32，未声称CPU另做完整精度实测。\n\n'
    completed=[r for r in data if r['status']=='completed']
    candidates=[r for r in completed if float(r['end_to_end_fps'])>=15]
    if candidates:
        best=max(candidates,key=lambda r:float(r['mAP50_95']))
        text+=f"新增配置中，{best['configuration']}在平均吞吐达到15 FPS的候选内具有最高Validation mAP50-95，为{pct(float(best['mAP50_95']))}，端到端{float(best['end_to_end_fps']):.3f} FPS。此为预先规定的Validation选择规则，不使用Test。\n\n"
    else:
        text+='所有新增成功配置均未达到平均端到端15 FPS；当前硬件与后端仍不支撑该Camera2输入条件下的持续15 FPS处理主张。\n\n'
    for r in completed:
        text+=f"{r['configuration']}：平均吞吐达15 FPS={r.get('mean_throughput_at_least_15FPS')}，P95延迟不超过66.67 ms={r.get('p95_within_15FPS_budget')}，所有完整15帧窗口吞吐达15 FPS={r.get('each_nonoverlapping_15_frame_window_at_least_15FPS')}。\n\n"
    text+='平均吞吐达到输入速率与每帧时延预算不同，均值通过不代表无瞬时排队或丢帧；只有200帧短测，也不替代长时间现场持续性测试。Tracking FPS单列关联阶段，不能当作端到端实时性；轮椅零轨迹下关联负载偏低，速度不证明有效轮椅追踪。\n\n'
    text+='计时范围为PNG读/解码、预处理与推理、NMS及框取回、两类追踪、区域判断、叠加及一路MP4写入；不含模型加载/预热、最终CSV序列化、最终编码器关闭及摄像头采集/网络传输。归档640 FP32与新配置测试日期不同，逐帧记录开销也有差别，不作为严格同次配对因果加速比。视频仍按15 FPS播放，回放时基不是处理FPS。\n\n'
    for r in data:
        if r['status']!='unsupported_or_failed':
            continue
        text+='### '+r['configuration']+'失败记录\n\n```text\n'+r.get('error','')+'\n```\n'
    note('deployment_runtime_report.md',text)


def audit():
    detail=read(ROOT/'audit_details.json')
    specs=[]
    def add(item,source,inputs,method,params,metrics,file,completed,usable):
        specs.append(dict(zip(['Experiment','Data Source','Training/Test Input','Model/Algorithm','Main Parameters','Metrics','Result Files','Completed','Paper Use'],[item,source,inputs,method,params,metrics,file,completed,usable])))
    add('Patients image inventory','Patients + Equipment in Hospital','4415 original images; clean full train3091; half1546; val882; test442','seed42 multilabel stratification + class-coverage repair','half train18203 boxes; val10195; test5259','counts/hashes',str(ROOT/'data_inventory.csv'),'Yes','Yes; 58 labels are not all equipment')
    for m,desc in [('B0_half','YOLOv8n'),('A2','P2 + bidirectional synchronous fusion'),('A4','A2 + channel/spatial attention + area-weighted foreground loss')]:
        entry=read(MATCH/'frozen_models.json')[m]
        add(m,'fixed Patients half-train','1546 train / 882 val / 442 test',desc,'100 epochs; batch1; 640 FP32; seed42; SGD','P/R/AP50/AP50-95 + five devices + three scales',str(entry['source_run'])+'; '+str(MATCH),'Yes','Yes; staged combination comparison')
    add('GoPro C01 C02 C03','OpenRoboCare','3 x899 chronological frames','A4 + class-separated ByteTrack + image polygons','conf0.1/high0.5/low0.1/new0.6','tracks/longest run/coverage/observed stay/predicted switches',str(EXP/'openrobocare_tracking/functional_tracking_20261020'),'Yes','Functional only; no Track ID/region GT')
    add('Camera2 six smoke clips','OpenRoboCare','6 x200 fixed frames','same frozen A4 + ByteTrack','no new full runs after smoke failure','functional outputs / wheelchair candidate confidence',str(CAM),'Yes; 0/6 gates passed','Yes; preserve failure cases, not GT accuracy')
    add('CPU/GPU paired timing','fixed Camera2 clip','same 200 PNG frames','A4 640 FP32 + tracking/regions/MP4','CPU 1 thread / MX330 / batch1','Detection/Tracking/E2E FPS; mean/P50/P95',str(CAM/'paired_benchmark.json'),'Yes; archived','Yes; 1.579/9.221 E2E FPS below15')
    add('Controlled tracking','train-only real crops + backgrounds','6 x180 controlled frames; 2115 visible GT;12 tracks','Oracle and A4 E2E; FrameIoU vs ByteTrack','seed42; pre-inference GT freeze; known normalized plane','TrackEval + region switches + dwell error',str(ROOT/'controlled_tracking_report.md'),read(ROOT/'controlled/run_status.json')['state'],'Controlled evidence only; not real hospital video GT')
    add('Deployment tradeoff','same Camera2 200 + full Validation','200 fixed frames each; val882; no Test','A4 640 FP32 archived; 640/512/416 FP16 new','no training; frozen weights/thresholds','FPS/latency + Validation mAP',str(ROOT/'deployment_speed_accuracy_tradeoff.csv'),read(ROOT/'deployment/run_status.json')['state'],'Yes; single short run per configuration; limits explicit')
    add('Current architecture/source','actual frozen checkpoints + hospital_models.py','B0/A2/A4 weights','module counts + strides + criterion inspection','source SHA256; original weights unchanged','implementation parity',str(ROOT/'model_architecture_audit.json'),'Yes','A4 full architecture; no claim of overall best')
    text='# 当前实验审计\n\n审计时间：'+now()+'。本轮不新增A1/A3、不重训B0/A2/A4、不重复完整归档检测评价、不改Test结果、不改当前Word第二章、第五章或摘要。已有正式归档为只读输入；新代码、输入、日志和报告全部位于D盘3.实验/closed_loop_20261026。\n\n'
    text+=table(specs,list(specs[0]))
    text+='\n## 数据与公平性\n\n'+json.dumps(detail['counts'],ensure_ascii=False)+'\n\n'
    text+='三个正式模型训练设置逐项相同：\n\n```json\n'+json.dumps(detail['shared_training_configuration'],ensure_ascii=False,indent=2)+'\n```\n\n'
    text+='half名单SHA256：'+sha(EXP/'data/hospital58_half_seed42/train.txt')+'。三组同一data.yaml指向此名单，Validation与Test未减半。best.pt分别选自89/88/89轮，完整权重哈希已比对。源数据图片/标签逐文件哈希记录在data_inventory.csv。完整原始3091训练B0仅作历史参考，不混入半量三模型公平比较。\n\n'
    text+='## 当前文章核对\n\n底稿为Hospital_YOLOv8_ClosedLoop_Final_v2_20261026.docx，已提取正文用于核对；原文档未修改。当前第二章融合表述为自上而下再自下而上的顺序两阶段，而实际SynchronousFusion执行两轮同步邻尺度更新、共享算子并保留上一轮同尺度残差；此差异登记供后续统一修改，不在本轮直接改第二章。现有论文区域方法是固定二维图像polygon，未执行医院单应标定；新增受控已知H属于受控归一化坐标实验，不能倒写成已完成真实医院地面标定。原文中的GoPro已下载6视频与正式3片段需在第三章分别写清，不能把6个源视频写成6个正式GoPro实验。\n\n'
    text+='实际权重检测头：B0为8/16/32三尺度；A2/A4含4/8/16/32。A4内含真实SmallAttention和SynchronousFusion，init_criterion为AreaWeightedDetectionLoss。训练损失只对匹配前景加面积权重，背景权重1，box/cls/dfl实际系数7.5/0.5/1.5；融合两轮、width64、attention r16，参数定义以源码和确认配置为准。\n\n'
    text+='## 解释边界\n\n阶段性组合结构对比不能推导单组件独立贡献；A4总体AP低于B0-half。受控真值只支撑受控场景；OpenRoboCare无真实身份、区域切换、米制位置GT。实际ByteTrack没有外观余弦相似度/ReID或单独Mahalanobis门控。运行速度结论以端到端测量为准，不能以追踪阶段FPS替代。\n'
    note('experiment_audit_current.md',text)


def plans():
    note('chapter3_rewrite_plan.md','''# 第三章实验设置重构计划

以当前Word为底稿，本轮只交付计划，待证据核对后统一改写第二、三、四章，不改摘要和第五章。

## 3.1 数据集 标签与任务划分

第一段说明Patients图像承担单帧检测精度，OpenRoboCare承担真实跨域连续视频功能，Controlled Benchmark承担有已知身份和区域GT的受控验证，三者不得混称真实医院追踪精度。数据表写4415、3091/882/442、half1546、seed42、58类，五类名称使用hospital bed、bedside monitor、infusion pump、ventilator、wheelchair。有效标签框18203/10195/5259，half抽样算法及名单哈希入可复现附件。受控实例仅来自train，不使用Validation/Test，也不作为新检测训练数据；6×180帧、12轨迹、2115可见框、2160潜在存在记录。明确矩形裁剪、简化遮挡与已知归一化平面，不宣称采集或米制GT。

## 3.2 检测阶段性结构对比实验

仅设B0-half、A2、A4三行配置，分别写原始YOLOv8n、P2+融合、再加注意力+面积损失；称阶段性结构组合比较。共同参数表给100 epochs、batch1、640、seed42、SGD、学习率0.01、momentum0.937、weight_decay0.0005、warmup3、cos_lr、close_mosaic10、增强设置。checkpoint仅用Validation fitness选择，Test冻结后独立评价。P/R为最大平均F1工作点，AP跨置信度；三尺度Recall另用conf0.25、IoU0.5，Small≤1%、Medium为1%—5%、Large>5%，无GT留空。

## 3.3 受控连续设备追踪与区域定位实验

按controlled_tracking_protocol.md描述六条件、预先GT冻结、源样本视觉筛选发生于预测前、初版归档保留。Oracle输入GT框，不评价检测器；End-to-End输入冻结A4真实检测，不称其精度最佳。两层均比较FrameIoU与ByteTrack，注明参数、15FPS导致buffer换算为15帧、分类别ID、clip内身份，无ReID。列标准TrackEval提交与IoU，HOTA阈值平均，Frag官方/修正分列。说明Track Recall、匹配条件区域准确率/全GT严格准确率、区域事件±5帧与一对一匹配、36个身份×区域单元的Dwell MAE，消失时段纳入潜在存在真值。H为预知受控归一化映射，不叫医院地面标定。

## 3.4 OpenRoboCare真实连续视频功能验证

区分已下载源视频与正式运行片段。固定GoPro C01/C02/C03各899帧、Camera2六段各前200帧；原阈值和区域不改。报告轨迹数、最长连续返回、coverage、observed stay、predicted switches、wheelchair confidence和失败案例。没有人工Track ID/区域GT，不计算真实IDF1/HOTA/MOTA，零轨迹不推断设备缺席；ID不跨片段。源FPS与处理FPS分开。

## 3.5 实时性能与部署配置

明确CPU/GPU既有640FP32与新增640/512/416FP16，固定同一200帧；5次预热、batch1、单线程、GPU同步和计时起止。新增三配置分别在完整Validation882评价，Test不调参。报告实际dtype，失败不替代。平均FPS、P50/P95和完整15帧窗口均列；达到平均15FPS不等于逐帧无排队。旧FP32与新增FP16日期不同，不作严格同次因果加速比较。中文表题、英文全宽三线表，沿用底稿其他格式。
''')
    note('chapter4_rewrite_plan.md','''# 第四章结果与分析重构计划

所有数字从本目录CSV自动读取，保留失败与空GT，不补造图表。原始实验不覆盖。第二章方法一致性在后续统一改写时处理，本轮不改原Word。

## 4.1 三阶段检测结构比较与独立测试结果

表：三模型×Validation/Test六行，P/R/AP50/AP50-95，训练样本与100轮在表注说明。图：两套划分各两AP对比，不把训练曲线代替最终独立评价。结论写B0-half总体占优，A2/A4无总体增益；A4相对A2的Validation AP50微升不外推全面改善。注明阶段性组合变化，不作独立组件增益。

## 4.2 五类医院设备与目标尺度结果分析

表：五类在两套划分的AP50/AP50-95/Recall及GT数量；图：类别×三尺度Recall变化热图，单独标明无GT；局部收益与退化并列。Small监护仪与输液泵若提升，以CSV实数及GT数量解释，不能取代类别AP或整体AP。轮椅Test仅3框，单列样本限制。固定可视化样本按GT/文件名规则选，不按预测成功挑图。

## 4.3 受控设备连续追踪与区域定位结果

主表四行：Oracle/E2E各配FrameIoU与ByteTrack，IDF1/HOTA/MOTA/IDSW/Frag/Track Recall；辅助表给区域条件准确率、全GT严格正确率、事件准确率/Precision、Dwell MAE与可见GT MAE。图：六实验条件的差异，而非扩展几个相似指标；配固定帧GT/预测ID与区域轨迹示意。以实际降低/升高讨论短消失、入场、交会，未改善也如实写。Oracle是关联上界验证，不是实测检测精度。所有图题或表注标注Controlled controlled benchmark，禁止以真实医院精度名义展示。

## 4.4 OpenRoboCare真实护理视频泛化结果

保留3段GoPro及6段Camera2失败：C01无轨迹，C02/C03病床883/163帧，轮椅未建轨；Camera2轮椅候选未到0.6新建阈值的实际诊断。图用原固定窗口，不替换视频。文字区分观测停留与真实停留、预测边界切换与真实搬运、片段内ID与资产编号。与受控结果并列讨论受控到跨域视频的证据差距。

## 4.5 实时运行性能与精度速度权衡

表包含四GPU部署配置及CPU参考，三阶段FPS、均值/P50/P95延迟、Validation AP；FP16失败给原因。图横轴End-to-End FPS纵轴Validation AP50-95，点标输入尺寸/精度，15FPS竖线；不可用项不画推定点。报告预定选择规则及全部配置，不只展示最快者；不足15FPS如实说明，短测平均达到也不直接宣称医院长期实时部署完成。

## 写作校核

每节先介绍实验问题、结构/设置和指标，再引入图表，随后结合主要真实数值解释，最后限定结论适用范围。变化成因没有独立证据时写为机制解释或待检验假设，不写为已证明因果。Word表内英文、全宽三线、数值不转为公式；数学变量与公式使用可编辑OMML。结果章不新增未经运行的检测模型行，不撰写第五章或摘要最终数字。
''')


def evidence_matrix():
    run=rows(ROOT/'deployment_speed_accuracy_tradeoff.csv')
    ready=[r for r in run if r['status']=='completed' and float(r.get('end_to_end_fps') or 0)>=15]
    rt=('Partial; short fixed-input mean throughput reaches15, sustained field test absent' if ready else 'No; no new measured configuration reaches mean15FPS')
    items=[
        ['改进YOLOv8','P2/fusion/attention/area loss','Patients half-train','GT boxes/classes','B0-half/A2/A4','AP50/AP50-95','detection_three_stage_comparison.csv','Architecture implemented; overall superiority not supported'],
        ['医院室内设备检测','58-class training; five-device analysis','Patients Validation/Test','GT classes/boxes','three-stage held-out evaluation','AP/Recall','detection_five_devices.csv','Supported within dataset; not all58 labels are equipment'],
        ['小目标检测','P2 and combined enhancements','Patients Validation/Test','GT relative box area','five classes x three scales','fixed-conf Recall','detection_three_sizes.csv','Selective category/scale behavior only; no universal improvement'],
        ['连续设备追踪','class-separated ByteTrack','controlled + OpenRoboCare','controlled IDs; no real video ID GT','Oracle/E2E + archived real clips','IDF1/HOTA/MOTA; functional coverage','controlled_tracking_report.md; openrobocare_final_report.md','Controlled quantitative evidence; real video partly functional only'],
        ['Track ID','clip-local association','controlled controlled','known generated identity','FrameIoU vs ByteTrack','IDSW/IDF1/Frag','controlled_tracking_oracle_results.csv; controlled_tracking_e2e_results.csv','Clip-local identity only; no real asset ID or cross-camera identity'],
        ['区域定位','bottom center + known normalized H/polygons','controlled + OpenRoboCare','controlled region GT; real polygon conventions','coordinate transform and zone assignment','conditional/strict Region Accuracy','controlled_tracking_report.md','Controlled image/normalized region supported; real floor calibration/metres absent'],
        ['区域切换','adjacent tracked-region event','controlled controlled','24 generated transitions','event identity/direction/time matching','Region Switch Accuracy/Precision','controlled/*_spatial_details.json','Controlled evidence only; real hospital movement accuracy absent'],
        ['停留时间','tracked frame counts / FPS','controlled + real functional outputs','controlled latent/visible duration; no real duration GT','identity-region dwell comparison','Dwell MAE / observed stay','controlled_tracking_report.md; openrobocare_final_report.md','Controlled error evaluated; real observed time is not true occupancy'],
        ['实时处理','FP32/FP16 input-size deployment','fixed Camera2 200 + full Validation','frame timings and detection GT','four deployment configs + CPU reference','E2E FPS/P50/P95 + val AP','deployment_speed_accuracy_tradeoff.csv',rt],
    ]
    text='# 实验与论文证据矩阵\n\n'+table([dict(zip(['Title Keyword','Method','Dataset','Labels/GT','Experiment','Main Metric','Result Files','Support'],x)) for x in items],['Title Keyword','Method','Dataset','Labels/GT','Experiment','Main Metric','Result Files','Support'])
    text+='\n## 是否适合统一修订第二 三 四章\n\n是，现有真实结果与新增受控/部署证据已足够支撑一次事实一致性修订，但不等于题目所有强主张成立。第二章应在下一步统一对齐同步融合、真实损失实现及ByteTrack，无外观/ReID、米制标定或台账绑定。第三章区分三类数据与评价层级。第四章公开总体性能下降、真实视频轮椅失败及实时性限制。若保留“总体提高检测精度”“真实医院资产身份准确”“米制定位”或“持续现场实时”结论，仍需对应独立实验，不能由现有受控证据补写。\n'
    note('final_evidence_matrix.md',text)


def preservation():
    sources=read(ROOT/'archived_input_hashes.json')
    changed=[p for p,h in sources.items() if not Path(p).exists() or sha(p)!=h]
    data=rows(ROOT/'data_inventory.csv')
    changed_data=[]
    for r in data:
        if sha(r['image'])!=r['image_sha256'] or sha(r['label'])!=r['label_sha256']:
            changed_data.append(r['image'])
    freeze=read(ROOT/'controlled/pre_inference_freeze.json')
    changed_controlled=[p for p,h in freeze['files'].items() if sha(ROOT/p)!=h]
    result={'passed':not changed and not changed_data and not changed_controlled,'time':now(),
            'archived_files_checked':len(sources),'archived_files_changed':changed,
            'dataset_image_label_pairs_checked':len(data),'dataset_pairs_changed':changed_data,
            'controlled_frozen_files_checked':len(freeze['files']),'controlled_files_changed':changed_controlled,
            'paper_unchanged':sha(PROJECT/'Hospital_YOLOv8_ClosedLoop_Final_v2_20261026.docx')==sources[str(PROJECT/'Hospital_YOLOv8_ClosedLoop_Final_v2_20261026.docx')],
            'new_training_runs':0,'new_Test_evaluations':0}
    dump(ROOT/'final_preservation_checks.json',result)
    assert result['passed'],result


if __name__=='__main__':
    detection()
    openrobocare()
    controlled_report()
    deployment_report()
    audit()
    plans()
    evidence_matrix()
    preservation()
    print('All requested reports built and preservation checks passed',flush=True)
