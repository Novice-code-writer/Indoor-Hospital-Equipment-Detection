"""New deployment configurations only. Reuse archived 640 FP32 evidence."""
from common_local import *
from collections import defaultdict
from types import SimpleNamespace
import time
import traceback


def sync():
    torch.cuda.synchronize()


def benchmark(size,model,clip,dest):
    from ultralytics.trackers.byte_tracker import BYTETracker
    cfg=read(OLD/'config.json')
    polygons=read(CAM/'preregistered_regions.json')['regions'][clip['clip_id']]
    trackers={c:BYTETracker(SimpleNamespace(**cfg['tracker']),frame_rate=float(clip['fps'])) for c in (21,55)}
    writer=cv2.VideoWriter(str(dest/'region_tracking.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),float(clip['fps']),(640,480))
    assert writer.isOpened()
    history=defaultdict(list);timings=[];alltracks=[];alldetections=[]
    for fid in range(1,201):
        sync();start=time.perf_counter()
        image=cv2.imdecode(np.fromfile(str(Path(clip['input_directory'])/f'{fid:06d}.png'),np.uint8),1)
        sync();t=time.perf_counter()
        boxes=model.predict(image,device=0,imgsz=size,conf=.1,iou=.7,max_det=100,classes=[21,55],
                            half=True,augment=False,verbose=False,save=False)[0].boxes.cpu().numpy()
        sync();det=time.perf_counter()-t
        t=time.perf_counter();active=[]
        for c in (21,55):
            filtered=boxes[boxes.cls.astype(int)==c]
            for bb,conf in zip(filtered.xyxy,filtered.conf):
                alldetections.append({'frame_id':fid,'class_id':c,'score':float(conf),'x1':float(bb[0]),'y1':float(bb[1]),'x2':float(bb[2]),'y2':float(bb[3])})
            for arr in trackers[c].update(filtered,image):
                x1,y1,x2,y2,tid,score,cls=map(float,arr[:7])
                assert int(cls)==c
                tid=c*1000000+int(tid)
                active.append({'frame_id':fid,'class_id':c,'track_id':tid,'x1':x1,'y1':y1,'x2':x2,'y2':y2,'score':score})
        track=time.perf_counter()-t
        canvas=image.copy()
        for name,points in polygons.items():
            pts=np.asarray(points,np.int32);cv2.polylines(canvas,[pts],True,(190,160,70),1)
            cv2.putText(canvas,name,tuple(pts[0]+[5,18]),0,.45,(220,220,80),1)
        for r in active:
            point=((r['x1']+r['x2'])/2,r['y2']);z='Outside'
            for name,p in polygons.items():
                if cv2.pointPolygonTest(np.asarray(p,np.int32),point,False)>=0:
                    z=name;break
            r['region']=z;alltracks.append(r)
            key=(r['class_id'],r['track_id']);history[key].append(tuple(map(int,point)))
            color=(60,200,50) if r['class_id']==21 else (30,150,250)
            cv2.rectangle(canvas,(int(r['x1']),int(r['y1'])),(int(r['x2']),int(r['y2'])),color,2)
            cv2.putText(canvas,f'{r["class_id"]} {r["track_id"]} {r["score"]:.2f}',(max(0,int(r['x1'])),max(20,int(r['y1']))),0,.45,color,1)
            cv2.circle(canvas,history[key][-1],4,color,-1)
            if len(history[key])>1:
                cv2.polylines(canvas,[np.asarray(history[key],np.int32)],False,color,1)
        cv2.putText(canvas,f'{clip["clip_id"]} {fid}/200 GPU FP16 {size}',(8,470),0,.4,(255,255,255),1)
        writer.write(canvas);sync()
        timings.append({'frame_id':fid,'detection_seconds':det,'tracking_seconds':track,'end_to_end_seconds':time.perf_counter()-start})
    writer.release()
    export(dest/'frame_timings.csv',timings)
    export(dest/'tracks.csv',alltracks,fields=['frame_id','class_id','track_id','x1','y1','x2','y2','score','region'])
    export(dest/'detections.csv',alldetections,fields=['frame_id','class_id','score','x1','y1','x2','y2'])
    times=np.asarray([[t[k] for k in ('detection_seconds','tracking_seconds','end_to_end_seconds')] for t in timings])
    return {'detection_fps':200/times[:,0].sum(),'tracking_fps':200/times[:,1].sum(),
            'end_to_end_fps':200/times[:,2].sum(),'mean_latency_ms':times[:,2].mean()*1000,
            'p50_latency_ms':float(np.percentile(times[:,2],50))*1000,
            'p95_latency_ms':float(np.percentile(times[:,2],95))*1000,
            'observed_bed_tracks':len({r['track_id'] for r in alltracks if r['class_id']==21}),
            'observed_wheelchair_tracks':len({r['track_id'] for r in alltracks if r['class_id']==55}),
            'actual_fp16':bool(model.predictor.model.fp16),
            'actual_parameter_dtype':str(next(model.predictor.model.model.parameters()).dtype)}


def validation(size,dest,weights):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator
    captured=[]
    class Capture(DetectionValidator):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw);captured.append(self)
    model=YOLO(weights)
    metric=model.val(validator=Capture,data=str(EXP/'data/hospital58_clean/data.yaml'),split='val',
        device=0,imgsz=size,batch=1,workers=0,half=True,conf=.001,iou=.7,max_det=300,
        plots=False,save_json=False,augment=False,project=str(dest),name='validation',exist_ok=False)
    v=captured[0]
    assert v.seen==882 and int(v.nt_per_class.sum())==10195
    assert v.args.half
    result={'validation_images':v.seen,'GT_boxes':int(v.nt_per_class.sum()),
            'mAP50':float(metric.box.map50),'mAP50_95':float(metric.box.map),
            'precision':float(metric.box.mp),'recall':float(metric.box.mr),'actual_fp16':bool(v.args.half),
            'Test_used':False,'data':str(EXP/'data/hospital58_clean/data.yaml')}
    dump(dest/'validation_metrics.json',result)
    return result


def main():
    from ultralytics import YOLO
    dest=ROOT/'deployment';dest.mkdir(exist_ok=True)
    frozen=dest/'pre_inference_freeze.json'
    clips=rows(CAM/'selected_camera2_clips.csv');clip=next(c for c in clips if c['clip_id']=='13-1-9_2_rgb')
    weights=read(MATCH/'frozen_models.json')['A4']
    assert sha(weights['frozen_weights'])==weights['sha256']
    if not frozen.exists():
        dump(frozen,{'time':now(),'configurations':[[640,'FP32','archived'],[640,'FP16','new'],[512,'FP16','new'],[416,'FP16','new']],
                     'weights':weights,'fixed_clip':clip,'frames':list(range(1,201)),
                     'input_hashes':{str(i):sha(Path(clip['input_directory'])/f'{i:06d}.png') for i in range(1,201)},
                     'regions_sha256':sha(CAM/'preregistered_regions.json'),
                     'conf':.1,'NMS_iou':.7,'max_det':100,'warmup':5,'threads':1,'batch':1,
                     'validation_only':True,'no_Test_tuning':True,'no_repeated_fastest_selection':True,
                     'scope':'PNG decode + detect/D2H + class-separated ByteTrack + region mapping + overlay + one MP4 write; excludes loading/warmup/final CSV and final encoder close',
                     'source_frame_rate':15.,'run_order':'640 FP16, 512 FP16, 416 FP16',
                     'selection_rule':'report all; among mean FPS>=15 choose highest validation mAP50-95, otherwise no sustained-15FPS candidate',
                     'timing_caveat':'640 FP32 reused archived measurement on same machine/input; different date and implementation overhead, not paired same-session causal speedup',
                     'unsupported_policy':'record actual failure; never silently fall back to FP32'})
    freeze=read(frozen)
    assert all(sha(Path(clip['input_directory'])/f'{i:06d}.png')==freeze['input_hashes'][str(i)] for i in range(1,201))
    gpu=read(CAM/'benchmark_gpu/summary.json')['runtime'];cpu=read(CAM/'benchmark_cpu/summary.json')['runtime']
    original=read(EXP/'runs/matched_detection/20261020_115646/evaluation/A4_val/metrics_summary.json')['metrics']
    def archived_row(name,r):
        return {'configuration':name,'status':'archived_completed','imgsz':640,'precision':'FP32','device':r['device'],
                'frames':200,**{k:r[k] for k in ('detection_fps','tracking_fps','end_to_end_fps','mean_latency_ms','p50_latency_ms','p95_latency_ms')},
                'mAP50':original['metrics/mAP50(B)'],'mAP50_95':original['metrics/mAP50-95(B)'],
                'validation_images':882,'actual_fp16':False,'actual_parameter_dtype':'torch.float32',
                'observed_bed_tracks':1,'observed_wheelchair_tracks':0,
                'accuracy_evidence':'archived A4 GPU FP32 Validation; CPU is configuration reference, not separately validated',
                'runtime_evidence':str(CAM/('benchmark_cpu' if r['device']=='cpu' else 'benchmark_gpu')/'summary.json'),
                'error':''}
    output=[archived_row('CPU_640_FP32_reference',cpu),archived_row('GPU_640_FP32',gpu)]
    for size in (640,512,416):
        name=f'GPU_{size}_FP16';d=dest/name;d.mkdir(exist_ok=True)
        if (d/'result.json').exists():
            output.append(read(d/'result.json'));continue
        row={'configuration':name,'status':'running','imgsz':size,'precision':'FP16','device':'0','frames':200}
        try:
            assert torch.cuda.is_available(), 'CUDA unavailable'
            if (d/'frame_timings.csv').exists() and (d/'validation_metrics.json').exists():
                # Recover completed measurement after report serialization failure, without inference repetition.
                saved=rows(d/'frame_timings.csv');assert len(saved)==200
                tr=rows(d/'tracks.csv')
                timing=np.array([[float(t[k]) for k in ('detection_seconds','tracking_seconds','end_to_end_seconds')] for t in saved])
                runtime={'detection_fps':float(200/timing[:,0].sum()),'tracking_fps':float(200/timing[:,1].sum()),
                    'end_to_end_fps':float(200/timing[:,2].sum()),'mean_latency_ms':float(timing[:,2].mean()*1000),
                    'p50_latency_ms':float(np.percentile(timing[:,2],50)*1000),'p95_latency_ms':float(np.percentile(timing[:,2],95)*1000),
                    'observed_bed_tracks':len({r['track_id'] for r in tr if r['class_id']=='21'}),
                    'observed_wheelchair_tracks':len({r['track_id'] for r in tr if r['class_id']=='55'}),
                    'actual_fp16':True,'actual_parameter_dtype':'torch.float16'}
                val=read(d/'validation_metrics.json');assert val['actual_fp16']
                row['recovery_note']='Reconstructed from saved 200-frame timings and completed Validation after numpy bool JSON error; original inference dtype assertions had passed; no inference repeated.'
            else:
                runtime,val=new_measurement(size,d,weights,clip)
            row.update(runtime)
            row.update({k:val[k] for k in ('validation_images','mAP50','mAP50_95')})
            row.update(status='completed',accuracy_evidence=str(d/'validation_metrics.json'),runtime_evidence=str(d/'frame_timings.csv'),error='')
            window=rows(d/'frame_timings.csv')
            row['p95_within_15FPS_budget']=bool(row['p95_latency_ms']<=1000/15)
            row['mean_throughput_at_least_15FPS']=bool(row['end_to_end_fps']>=15)
            row['each_nonoverlapping_15_frame_window_at_least_15FPS']=all(15/sum(float(t['end_to_end_seconds']) for t in window[i:i+15])>=15 for i in range(0,186,15))
        except Exception:
            row.update(status='unsupported_or_failed',error=traceback.format_exc())
            dump(d/'failure.json',row)
            torch.cuda.empty_cache()
        dump(d/'result.json',row);output.append(row)
        fields=list(dict.fromkeys(k for r in output for k in r))
        export(ROOT/'deployment_speed_accuracy_tradeoff.csv',output,fields)
        print(name,row['status'],row.get('end_to_end_fps'),row.get('mAP50'),flush=True)
    dump(dest/'run_status.json',{'state':'completed','time':now(),'training_performed':False,'Test_evaluations':0,
        'results':output,'input_hashes_verified':True,'weights_sha256':weights['sha256'],
        'hardware':{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}})


def new_measurement(size,d,weights,clip):
    from ultralytics import YOLO
    assert not (d/'frame_timings.csv').exists(), 'Partial run requires explicit recovery; do not overwrite'
    for i in range(1,201):
        cv2.imdecode(np.fromfile(str(Path(clip['input_directory'])/f'{i:06d}.png'),np.uint8),1)
    model=YOLO(weights['frozen_weights'])
    for _ in range(5):
        model.predict(np.zeros((480,640,3),np.uint8),device=0,imgsz=size,classes=[21,55],conf=.1,
                      iou=.7,max_det=100,half=True,verbose=False,save=False)
    sync();assert model.predictor.model.fp16
    dump(d/'actual_backend.json',{'fp16':bool(model.predictor.model.fp16),
         'parameter_dtype':str(next(model.predictor.model.model.parameters()).dtype),'time':now()})
    runtime=benchmark(size,model,clip,d)
    assert runtime['actual_fp16'] and runtime['actual_parameter_dtype']=='torch.float16'
    dump(d/'runtime_metrics.json',runtime)
    del model;torch.cuda.empty_cache()
    val=validation(size,d,weights['frozen_weights'])
    return runtime,val


if __name__=='__main__':
    torch,cv2,np=setup_ml()
    main()
