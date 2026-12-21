"""Deliver content screening, honest smoke decisions and paired-device timing."""
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'experiment_20261020_A4'))
from common import *
import argparse
import cv2
import numpy as np

OUT=BASE/'camera2_supplement_20261020'


def table(rows,fields):
    def fmt(v):
        if isinstance(v,float): return f'{v:.3f}'
        return str(v)
    return '\n'.join(['|'+'|'.join(fields)+'|','|'+'|'.join(['---']*len(fields))+'|']+
        ['|'+'|'.join(fmt(r.get(k,'')) for k in fields)+'|' for r in rows])


def screening():
    inventory=read_csv(OUT/'camera2_inventory.csv');selected=read_csv(OUT/'selected_camera2_clips.csv')
    content=[]
    for v in inventory:
        s=next(c for c in selected if c['clip_id']==v['video_id'])
        content.append(dict(video=v['video_id'],resolution=f'{v["width"]}x{v["height"]}',fps=v['fps'],
            duration_s=round(float(v['duration']),2),selected=f'{s["start_seconds"]}–{s["end_seconds"]} s',
            bed='visible, partly cropped/occluded',wheelchair='empty chair clearer after transfer' if '-15_' in v['video_id'] else 'empty chair visible before seating',
            true_device_motion='not confirmed',selection_basis='visual only'))
    text=['# OpenRoboCare 相机2内容筛查','',
        '## 筛查范围与结论','',
        '本项目已下载相机2 RGB共6段：OT10、OT11、OT13的Task9/Task15。本次全部检查；先看源视频代表帧，再固定窗口，最后运行模型。第一次GoPro实验及其全部结果保留不动。',
        '相机2均为640×480、约14.97–15.00 FPS，分辨率低于先前1920×1080的GoPro裁剪。它有不同视场、透视、压缩和清晰度表现，不能设定一定更容易检出。',
        '病床位于前景，部分边界被画面裁切；黑色轮椅位于左后方，空椅时靠背、扶手、底座更清楚。患者和吊带坐具不能当作轮椅；白色有脚轮的移位器也不是本次目标类。',
        '所见明显运动主要属于护理人员、患者及移位器。没有确认病床或轮椅本体真实跨区。Task9/15动作名称不是设备移动真值，也不是设备Track ID。','',
        table(content,['video','resolution','fps','duration_s','selected','bed','wheelchair','true_device_motion']),
        '', '## 视觉证据与预先登记','',
        '每段全程均匀取18张代表帧供视觉检查；每个候选30秒窗口再按约2秒间隔检查。选中连续原视频按原FPS完整解码为无损PNG，未用静态图片拼接替代视频。',
        '此为助手视觉核查，不伪称用户已人工确认。抽查未确认真实设备位移不等于逐帧证明整段绝对静止；结果边界限定现有保留内容和本次协议。',
        '最终窗口和输入路径见[selected_camera2_clips.csv](selected_camera2_clips.csv)；每帧来源索引与SHA256在inputs下frame_manifest.csv。',
        'OT13 Task9曾在任何模型调用之前，经密集原图复查从240–270 s调整为260–290 s，原因是初选起点轮椅仍被遮挡；初稿保存于pre_prediction_visual_revision_v1。此后不再换窗口、不调阈值。',
        '', '## 固定区域与停止规则','',
        '预测前固定三个图像polygon：Bed Zone为下方床位带（y≥345），Wheelchair Zone为左上轮椅侧（x≤220，y≤345），Transfer Zone为其余右上通道。边界按Bed→Wheelchair→Transfer优先，完整坐标见preregistered_regions.json。',
        '区域为640×480像素图像约定，不是地面标定区域。当前没有经视觉确认的真实设备跨区视频，因此不把患者/移位器跨区替换为目标设备跨区。区域尚待用户一次性确认，但本轮不在看预测后反向修改。',
        '每段固定前200帧smoke。若wheelchair检测为0，立即停止该片段，不做全量、不换时段重试。正式追踪设定门槛为两类都至少形成15帧连续预测轨迹，且轮椅候选框经视觉核查确为轮椅；不以零星单框作为通过。',
        '实际检测参数、权重和区域的预登记哈希在pre_inference_freeze.json/model_identity.json；选片不看模型预测。']
    for c in selected:
        cid=c['clip_id'];sheet=cid+'_final_selected_review.jpg' if cid=='13-1-9_2_rgb' else cid+'_selected_review.jpg'
        text+=['',f'### {cid}','',f'[全程代表帧]({cid}_screen.jpg) · [候选窗口密集代表帧]({sheet}) · [连续候选视频](inputs/{Path(c["input_directory"]).name}/selected_clip.mp4)']
    (OUT/'openrobocare_camera2_screening.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def final():
    screening()
    decisions=json.loads((OUT/'smoke_decisions.json').read_text(encoding='utf-8'))
    paired=json.loads((OUT/'paired_benchmark.json').read_text(encoding='utf-8'))
    identity=json.loads((OUT/'model_identity.json').read_text(encoding='utf-8'))
    hardware=json.loads((OUT/'hardware.json').read_text(encoding='utf-8'))
    if not hardware['cpu']:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                hardware['cpu']=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
            dump(OUT/'cpu_identification.json',{'cpu':hardware['cpu'],'source':'Windows hardware registry, read only'})
        except OSError:
            hardware['cpu']='CPU型号未能读取'
    selected=read_csv(OUT/'selected_camera2_clips.csv')
    assert len(decisions)==6
    metrics=[r for d in decisions for r in d['metrics']]
    write_csv(OUT/'camera2_smoke_metrics.csv',list(metrics[0]),metrics)
    allruntime=[dict(run['runtime'],stage='paired_benchmark',physical_device='CPU' if device=='cpu' else hardware['gpu'])
                for device,run in paired['runs'].items()]
    for d in decisions:
        if Path(d['directory']).name not in ('benchmark_cpu','benchmark_gpu'):
            run=json.loads((Path(d['directory'])/'summary.json').read_text(encoding='utf-8'))
            allruntime.append(dict(run['runtime'],stage='smoke',physical_device=hardware['gpu'] if d['device']=='0' else 'CPU'))
    write_csv(OUT/'camera2_runtime_metrics.csv',list(allruntime[0]),allruntime)
    accepted=[]
    if (OUT/'visual_acceptance.json').exists():
        accepted=json.loads((OUT/'visual_acceptance.json').read_text(encoding='utf-8'))['accepted_clips']
    full=[]
    for cid in accepted:
        result=json.loads((OUT/'full'/cid/'summary.json').read_text(encoding='utf-8'))
        full.extend(result['metrics'])
    if full: write_csv(OUT/'camera2_full_metrics.csv',list(full[0]),full)
    no_wheel=not any(m['number_of_tracks'] for m in metrics if m['class_id']==1)
    scores=read_csv(OUT/'wheelchair_score_diagnostics.csv')
    for r in scores:
        r['max_confidence']=float(r['max_confidence'])
    tracking=['# OpenRoboCare 相机2设备追踪补充报告','',
        '## 判定','',
        '该数据集不适合作为本论文实时资产定位追踪的最终验证数据。' if no_wheel else
        '已出现轮椅预测轨迹，但目标设备真实位置变化/跨区仍需由视觉证据确认，不能只看预测区域变化判定成功。',
        '结论限定本项目现有已下载视频、冻结A4权重及本次预先固定的协议，不声称OpenRoboCare所有官方视频或其他模型都不可能成功。',
        f'六段各测试200帧，共1200个不同相机2帧；CPU/GPU配对比较额外重复同一组200帧。通过数：{sum(d["passed"] for d in decisions)}/6；正式全段运行数：{len(full)//2}。',
        '未因检测失败调整片段、阈值、区域或结果；失败片段按规则停止。','',
        '## 权重、类别与方法','',
        f'权重：`{identity["weights"]}`。SHA256：`{identity["sha256"]}`。原日志最佳epoch为89（1起算，fitness依据），已裁剪checkpoint epoch=-1。',
        '每次加载均读model.names断言hospital_bed=21、wheel_chair=55；只将这两类送入追踪。CSV的class_id规范化为0/1，model_class_id保留21/55。参数与上轮相同：imgsz=640、conf=0.1、NMS IoU=0.7，不训练、不提高或降低阈值。',
        '使用现有ByteTrack：Kalman预测、高置信度关联、低置信度二次关联、IoU匹配、首次关联检测分数融合及tracked/lost/removed生命周期。每类独立tracker并加ID命名空间，ID仅在clip内有意义。无ReID，不声称外观融合、余弦距离或额外Mahalanobis关联门控。',
        '', '## 分视频、分类别smoke实测','',
        table(metrics,['clip_id','class_name','detection_boxes','detection_frames','number_of_tracks','longest_continuous_run','track_coverage','lost_to_reactivated','observed_stay_seconds','predicted_region_switches']),
        '', '检测数量为200帧中框的总数，不等于设备台数；detection_frames为至少有一个该类框的帧数。轨迹覆盖率为有有效tracked返回框的不同帧数/200。最长连续轨迹是同一预测ID相邻连续帧数，零轨迹不解释为画面里没有设备。',
        'lost→reactivated为预测状态变化，不是GT遮挡恢复成功率。停留仅累计有效返回框数/FPS，不填补lost；同一类多条预测轨迹的秒数可以相加，但不等于真实设备占用时长。无轨迹时不会推定区域位置、停留或离开。',
        '', '## 为什么不继续全量','',
        f'GPU六段合计产生{sum(m["detection_boxes"] for m in metrics if m["class_id"]==1)}个wheelchair类别候选框，但没有任何一个达到固定new_track_thresh=0.6；最大仅{max(r["max_confidence"] for r in scores):.3f}。high_thresh=0.5、low_thresh=0.1保持原值。低分第二次关联可以延续已有轨迹，但不能凭空初始化没有达到建轨门槛的轮椅身份。',
        table(scores,['clip_id','wheelchair_boxes','max_confidence','at_or_above_high_0_5','at_or_above_new_track_0_6','formed_tracks']),
        '保存预测后另作最高分候选视觉诊断，不改变片段或区域：[候选框对照图](wheelchair_best_candidate_review.jpg)。OT11 Task9的最高分候选位于右侧桌旁办公椅，并非左侧目标轮椅；其他若干大框覆盖轮椅、移位器及人员的混合范围。因此候选框数既不等于正确检出数，也不等于真实轮椅台数。',
        f'病床类别共形成{sum(m["number_of_tracks"] for m in metrics if m["class_id"]==0)}条预测ID，视觉复查发现同一床体的重复/重叠框、覆盖人员或器械的大框及位置漂移。这些ID不能直接当作不同资产。累计{sum(m["predicted_region_switches"] for m in metrics)}次预测区域切换属于未经真实移动验证的诊断数字，不作为真实跨区案例。',
        '部分片段的预测track-seconds超过smoke视频时长，正是多条重叠预测同时累计所致，不代表真实病床停留超过视频时长。不降低阈值来补造轮椅轨迹，也不修改区域来制造成功切换。',
        '', '## 继续/停止决策','',
        table(decisions,['clip_id','device','passed','decision','reason']),
        '', '通过门槛在推理前已固定：两类分别至少15帧连续轨迹，且轮椅检测数量>0，再经视觉核查排除把移位器误作轮椅。仅通过并获视觉接受者可进入full；未通过不做全量。',
        '', '## 区域与真实位置变化','',
        '坐标见筛查报告及preregistered_regions.json。定位点为((x1+x2)/2,y2)，区域统计只使用有效tracked框。停留、预测切换及轨迹表在各smoke目录保留，供失败诊断，不将smoke当正式长段验证。',
        '六段全程代表帧及固定窗口密集视觉检查未确认病床/轮椅本体的真实跨区；所见患者和移位器明显移动不属于这两类资产的移动证据。任何预测区域跳动都不能替代这一内容核查。',
        '', '## 目标完成情况','',
        ('病床类别形成达到15帧门槛的连续预测轨迹，但存在重复框/漂移问题，不能全部视为真实有效资产轨迹。' if any(m['longest_continuous_run']>=15 for m in metrics if m['class_id']==0) else '病床未形成达到设定15帧门槛的连续轨迹。'),
        ('轮椅无有效连续轨迹，目标未达成。' if no_wheel else '轮椅预测情况见表，需结合框的视觉真实性判断。'),
        '真实设备位置变化/跨区案例：未确认，目标未达成。GPU实测见独立速度报告；GPU运行不等于检测或身份连续性有效。',
        '因此不能写成“两类设备连续追踪、区域级资产移动与实时性均得到验证”。不计算IDF1/HOTA/MOTA/IDSW，不支持真实资产编号、米制定位、跨摄像头身份或全院泛化结论。',
        '', '## 文件索引','',
        '[筛查报告](openrobocare_camera2_screening.md) · [GPU速度报告](openrobocare_gpu_runtime_report.md) · [分类别smoke统计](camera2_smoke_metrics.csv) · [运行时间表](camera2_runtime_metrics.csv)',
        '每个smoke目录含detections.csv、tracks.csv、region_tracks.csv、region_summary.csv、functional_metrics.csv、逐帧耗时、带ID及区域视频和代表帧。首轮GoPro结果没有改动。']
    for d in decisions:
        relative=Path(d['directory']).relative_to(OUT).as_posix()
        tracking+=['',f'[{d["clip_id"]} 预测代表帧]({relative}/contact_sheet.jpg) · [连续smoke视频]({relative}/region_tracking.mp4)']
    (OUT/'openrobocare_camera2_tracking_report.md').write_text('\n'.join(tracking)+'\n',encoding='utf-8')
    pairedrows=[dict(result['runtime'],physical_device='CPU' if device=='cpu' else hardware['gpu']) for device,result in paired['runs'].items()]
    gpu=paired['runs'].get('gpu');cpu=paired['runs']['cpu']
    gpu_text=['# OpenRoboCare 冻结A4 CPU/GPU实时性实测','',
        '## 同输入配对协议','',
        '固定相机2 OT13 Task9 260–290秒窗口的前200帧，输入640×480无损PNG，源FPS=15。CPU与GPU均逐帧、batch=1、imgsz=640、FP32、conf=0.1，使用同一冻结A4和同一追踪阈值。精度和推理后端保持一致。',
        '输入与区域在模型运行前冻结，input frame_manifest哈希见paired_benchmark.json；CPU和GPU均使用同样的1..200帧。先预读全部输入暖文件缓存，设备各预热5帧再计时，模型加载及预热不计。CPU先运行，GPU随后运行，未重复多次挑选最快结果。',
        f'CPU：{hardware["cpu"]}，Torch/OpenCV均1线程；GPU：{hardware["gpu"]}，显存{hardware["gpu_total_memory"]/1024**3:.2f} GiB；Torch={hardware["torch"]}，CUDA runtime={hardware["cuda_version"]}。',
        '这不是独占机器基准；未中止其他程序。CPU/GPU对比只能解释本次相同输入的测量，不能把它与上轮1920×1080、三路视频输出直接当作纯GPU加速比。','',
        '## 实测结果','',table(pairedrows,['physical_device','frames','detection_fps','tracking_fps','end_to_end_fps','mean_latency_ms','p50_latency_ms','p95_latency_ms']),
        '', (f'GPU端到端相对CPU加速比：{gpu["runtime"]["end_to_end_fps"]/cpu["runtime"]["end_to_end_fps"]:.3f}×。'
              if gpu else 'GPU实测未完成，未用CPU结果冒充GPU速度。错误：'+str(paired['gpu_error'])),
        (('GPU吞吐达到本相机约15 FPS的输入速率。' if gpu['runtime']['end_to_end_fps']>=15 else 'GPU吞吐低于本相机约15 FPS的输入速率，当前配置不能宣称实时。') if gpu else ''),
        '', '## 计时口径','',
        'Detection FPS=N/检测阶段累计秒数，含预处理、前向、NMS和框取回CPU；GPU前后显式synchronize，避免只统计异步提交时间。',
        'Tracking FPS=N/两类CPU追踪阶段累计秒数，含框筛选、检测记录及tracker.update/状态记录；不是检测+追踪总FPS。GPU方案的ByteTrack仍在CPU执行。',
        '端到端从PNG读取解码开始，到检测、两类关联、区域判断、轨迹/区域叠加及一路MP4写入结束，GPU在帧边界同步。mean/P50/P95为这一逐帧端到端耗时的毫秒统计。',
        '不含摄像头采集/网络传输、最终CSV序列化、代表帧截图、模型加载和最终编码器关闭。视频FPS是回放时基，不是实测处理FPS。CPU/GPU均执行相同可视化输出。',
        '', '## 检出与轨迹诊断','',
        table([dict(m,device=device) for device,result in paired['runs'].items() for m in result['metrics']],
              ['device','class_name','detection_boxes','number_of_tracks','longest_continuous_run','track_coverage']),
        '', '检测为0或未形成轨迹时，Tracking FPS会因为空关联而偏高，不能作为有效多目标追踪速度。速度通过不能替代轮椅追踪、真实设备移动和区域切换证据；即使GPU比CPU快，也不能据此声称完整实时资产定位系统得到验证。',
        'FP32不同设备可能出现微小数值差异；本轮固定以GPU实测成功时的GPU结果作smoke决策，未挑选检出更多的设备结果。无GT准确率结论。',
        '', '[逐帧CPU耗时](benchmark_cpu/frame_timings.csv) · [全部运行速度CSV](camera2_runtime_metrics.csv)']
    if gpu: gpu_text+=['', '[逐帧GPU耗时](benchmark_gpu/frame_timings.csv)']
    (OUT/'openrobocare_gpu_runtime_report.md').write_text('\n'.join(gpu_text)+'\n',encoding='utf-8')
    # Verify first experiment, frozen registration, frame counts and all generated smoke videos.
    protected=json.loads((OUT/'protected_previous_results.json').read_text(encoding='utf-8'))
    assert all(sha(path)==expected for path,expected in protected.items()),'Previous result altered'
    freeze=json.loads((OUT/'pre_inference_freeze.json').read_text(encoding='utf-8'))
    assert sha(OUT/'selected_camera2_clips.csv')==freeze['selection_sha256']
    assert sha(OUT/'preregistered_regions.json')==freeze['regions_sha256']
    assert sha(OUT/'pre_inference_freeze.json')==identity['pre_inference_freeze_sha256']
    if not accepted:
        assert not (OUT/'full').exists()
    benchmark=next(c for c in selected if c['clip_id']=='13-1-9_2_rgb')
    for r in read_csv(Path(benchmark['input_directory'])/'frame_manifest.csv')[:200]:
        assert sha(Path(benchmark['input_directory'])/f'{int(r["frame_id"]):06d}.png')==r['sha256']
    for d in decisions:
        path=Path(d['directory']);timings=read_csv(path/'frame_timings.csv')
        assert len(timings)==200 and {int(r['frame_id']) for r in timings}==set(range(1,201))
        cap=cv2.VideoCapture(str(path/'region_tracking.mp4'));assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==200
        assert cap.read()[0];cap.set(cv2.CAP_PROP_POS_FRAMES,199);assert cap.read()[0];cap.release()
        tracks=read_csv(path/'tracks.csv');active=[r for r in tracks if r['track_state']=='tracked']
        regions=read_csv(path/'region_tracks.csv');assert len(active)==len(regions)
        assert sum(int(r['stay_frames']) for r in read_csv(path/'region_summary.csv'))==len(active)
        for r in tracks: assert (int(r['class_id']),int(r['model_class_id'])) in [(0,21),(1,55)]
    cpu_times=read_csv(OUT/'benchmark_cpu/frame_timings.csv');assert len(cpu_times)==200
    if gpu: assert len(read_csv(OUT/'benchmark_gpu/frame_timings.csv'))==200
    dump(OUT/'validation.json',{'passed':True,'previous_results_unchanged':True,'frozen_regions_unchanged':True,
        'frozen_selection_unchanged':True,'camera2_videos_screened':6,'smoke_unique_frames':1200,'GT_metrics_computed':False,
        'full_clips':len(full)//2,'cuda_measured':bool(gpu),'user_region_confirmation':'pending','real_device_motion_confirmed':False})
    print(json.dumps({'smoke_passed':sum(d['passed'] for d in decisions),'no_wheelchair_track':no_wheel,'paired_runtime':pairedrows},ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--screening-only',action='store_true');args=parser.parse_args()
    screening() if args.screening_only else final()
