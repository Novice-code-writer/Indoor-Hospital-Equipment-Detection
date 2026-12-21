"""Paired FP32 CPU/GPU timing and preregistered camera-2 smoke/full runs."""
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'experiment_20261020_A4'))
from common import *
import argparse
import time
from collections import defaultdict
from types import SimpleNamespace
import cv2
import numpy as np
import torch

OUT=BASE/'camera2_supplement_20261020'
CF=config()
TF=['clip_id','frame_id','source_frame_id','timestamp','source_timestamp','class_id','model_class_id',
    'class_name','track_id','x1','y1','x2','y2','confidence','track_state']


def sync(device):
    if device!='cpu': torch.cuda.synchronize()


def model_for(device):
    import hospital_models
    from ultralytics import YOLO
    assert sha(CF['weights'])==CF['source_sha256']
    model=YOLO(CF['weights'])
    names=model.names
    assert names[21]=='hospital_bed' and names[55]=='wheel_chair',names
    identity=OUT/'model_identity.json'
    if not identity.exists():
        dump(identity,{'weights':CF['weights'],'source_weights':CF['source_weights'],
            'sha256':sha(CF['weights']),'model_names':names,'model_class_mapping':MODEL_CLASSES,
            'best_epoch_1based_logged_fitness':CF['best_epoch_1based_from_logged_fitness'],
            'checkpoint_epoch':(model.ckpt or {}).get('epoch'),'configuration':CF,
            'pre_inference_freeze_sha256':sha(OUT/'pre_inference_freeze.json'),'created_at':now()})
    for _ in range(5):
        model.predict(np.zeros((480,640,3),np.uint8),device=device,imgsz=640,classes=[21,55],conf=CF['conf'],
                      half=False,augment=False,verbose=False,save=False)
    sync(device)
    return model


def predict(model,image,device):
    return model.predict(image,device=device,imgsz=640,conf=CF['conf'],iou=CF['iou'],max_det=CF['max_det'],
                         classes=[21,55],half=False,augment=False,verbose=False,save=False)[0].boxes.cpu().numpy()


def run(model,device,clip,n,dest):
    from ultralytics.trackers.byte_tracker import BYTETracker
    dest.mkdir(parents=True,exist_ok=False)
    cid=clip['clip_id']; fps=float(clip['fps']); first=int(clip['start_frame0'])
    polygons=json.loads((OUT/'preregistered_regions.json').read_text(encoding='utf-8'))['regions'][cid]
    trackers={c:BYTETracker(SimpleNamespace(**CF['tracker']),frame_rate=fps) for c in (0,1)}
    writer=cv2.VideoWriter(str(dest/'region_tracking.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(640,480))
    assert writer.isOpened()
    trackrows=[]; detections=[]; time_rows=[]; regionrows=[]; history=defaultdict(list)
    state_before={}; removed=set(); reactivated=defaultdict(int); seen_classes={}; panels=[]
    samples=set(np.linspace(1,n,12,dtype=int))
    for fid in range(1,n+1):
        sync(device); start=time.perf_counter()
        image=cv2.imdecode(np.fromfile(str(Path(clip['input_directory'])/f'{fid:06d}.png'),np.uint8),1)
        assert image is not None and image.shape[:2]==(480,640)
        if fid==1: background=image.copy()
        sync(device); td=time.perf_counter(); boxes=predict(model,image,device);sync(device)
        dsec=time.perf_counter()-td
        assert set(boxes.cls.astype(int)).issubset({21,55})
        ts=time.perf_counter(); current_rows=[]
        for original,c in MODEL_CLASSES.items():
            filtered=boxes[boxes.cls.astype(int)==original]
            for bb,conf in zip(filtered.xyxy,filtered.conf):
                detections.append(dict(clip_id=cid,frame_id=fid,model_class_id=original,class_id=c,
                    x1=float(bb[0]),y1=float(bb[1]),x2=float(bb[2]),y2=float(bb[3]),confidence=float(conf)))
            active=trackers[c].update(filtered,image)
            current={}
            for obj in trackers[c].tracked_stracks:
                if obj.is_activated: current[obj.track_id]='tracked'
            for obj in trackers[c].lost_stracks: current[obj.track_id]='lost'
            for obj in trackers[c].removed_stracks:
                key=(c,obj.track_id)
                if key not in removed: removed.add(key); current[obj.track_id]='removed'
            for tid,state in current.items():
                key=(c,tid)
                if state=='tracked' and state_before.get(key)=='lost': reactivated[c]+=1
                state_before[key]=state
            for arr in active:
                x1,y1,x2,y2,tid,score,cls=map(float,arr[:7]); assert int(cls)==original
                tid=(c+1)*1000000+int(tid)
                assert tid not in seen_classes or seen_classes[tid]==c
                seen_classes[tid]=c
                row=dict(zip(TF,[cid,fid,first+fid,(fid-1)/fps,(first+fid-1)/fps,c,original,
                    CLASSES[c],tid,x1,y1,x2,y2,score,'tracked']))
                trackrows.append(row); current_rows.append(row)
            for obj in trackers[c].lost_stracks:
                trackrows.append(dict(zip(TF,[cid,fid,first+fid,(fid-1)/fps,(first+fid-1)/fps,c,original,
                    CLASSES[c],(c+1)*1000000+obj.track_id,*map(float,obj.xyxy),float(obj.score),'lost'])))
        tsec=time.perf_counter()-ts
        canvas=image.copy()
        for name,points in polygons.items():
            pts=np.array(points,np.int32); cv2.polylines(canvas,[pts],True,(190,160,70),1)
            cv2.putText(canvas,name,tuple(pts[0]+[5,18]),0,.45,(220,220,80),1)
        for row in current_rows:
            c=row['class_id'];color=(60,200,50) if c==0 else (30,150,250)
            point=((row['x1']+row['x2'])/2,row['y2']); zone='Outside'
            for name,p in polygons.items():
                if cv2.pointPolygonTest(np.array(p,np.int32),point,False)>=0: zone=name;break
            regionrows.append(dict(row,point_x=point[0],point_y=point[1],region=zone))
            key=(c,row['track_id']); history[key].append((int(point[0]),int(point[1])))
            a=(int(row['x1']),int(row['y1']));b=(int(row['x2']),int(row['y2']))
            cv2.rectangle(canvas,a,b,color,2)
            cv2.putText(canvas,f'{CLASSES[c]} {row["track_id"]} {row["confidence"]:.2f}',(max(0,a[0]),max(20,a[1])),0,.45,color,1)
            cv2.circle(canvas,history[key][-1],4,color,-1)
            if len(history[key])>1: cv2.polylines(canvas,[np.array(history[key],np.int32)],False,color,1)
        cv2.putText(canvas,f'{cid} {fid}/{n} {device} FP32',(8,470),0,.4,(255,255,255),1)
        writer.write(canvas)
        sync(device); duration=time.perf_counter()-start
        time_rows.append(dict(clip_id=cid,device=device,frame_id=fid,detection_seconds=dsec,tracking_seconds=tsec,end_to_end_seconds=duration))
        if fid in samples:
            panels.append(canvas)
            cv2.imencode('.jpg',canvas)[1].tofile(str(dest/f'frame_{fid:06d}.jpg'))
        if fid%50==0 or fid==n:
            print(dest.name,cid,device,fid,n,round(len(time_rows)/sum(r['end_to_end_seconds'] for r in time_rows),2),'FPS',flush=True)
    writer.release()
    cv2.imencode('.jpg',np.vstack([np.hstack([cv2.resize(im,(320,240)) for im in panels[i:i+3]]) for i in range(0,12,3)]))[1].tofile(str(dest/'contact_sheet.jpg'))
    for (c,tid),points in history.items():
        pts=np.array([(np.clip(x,2,637),np.clip(y,2,477)) for x,y in points],np.int32)
        if len(points)>1: cv2.polylines(background,[pts],False,(60,200,50) if c==0 else (30,150,250),2)
    cv2.imencode('.jpg',background)[1].tofile(str(dest/'trajectory.jpg'))
    write_csv(dest/'tracks.csv',TF,trackrows)
    write_csv(dest/'detections.csv',['clip_id','frame_id','model_class_id','class_id','x1','y1','x2','y2','confidence'],detections)
    write_csv(dest/'region_tracks.csv',TF+['point_x','point_y','region'],regionrows)
    write_csv(dest/'frame_timings.csv',list(time_rows[0]),time_rows)
    metrics=[]; pooled=defaultdict(list); regional=[]
    for r in regionrows: pooled[(r['class_id'],r['track_id'])].append(r)
    for (c,tid),seq in pooled.items():
        switches=sum(a['region']!=b['region'] for a,b in zip(seq,seq[1:]))
        for name in list(polygons)+['Outside']:
            s=[r for r in seq if r['region']==name]
            matches=[i for i,r in enumerate(seq) if r['region']==name]
            last=matches[-1] if matches else -1
            exit_time=(seq[last+1]['timestamp'] if last>=0 and last+1<len(seq) and seq[last+1]['frame_id']==seq[last]['frame_id']+1 else '')
            regional.append(dict(clip_id=cid,class_id=c,track_id=tid,region=name,current_region=seq[-1]['region'],
                stay_frames=len(s),stay_seconds=len(s)/fps,region_switch_count=switches,
                first_enter_time=s[0]['timestamp'] if s else '',last_leave_time=exit_time,
                departure_censored=not bool(exit_time)))
    for c in (0,1):
        seqs=[seq for (cls,tid),seq in pooled.items() if cls==c]
        lengths=[len(seq) for seq in seqs]; gaps=[b['frame_id']-a['frame_id']-1 for seq in seqs for a,b in zip(seq,seq[1:])]
        runs=[]
        for seq in seqs:
            current=best=1
            for a,b in zip(seq,seq[1:]):
                current=current+1 if b['frame_id']==a['frame_id']+1 else 1
                best=max(best,current)
            runs.append(best)
        count=sum(r['class_id']==c for r in detections)
        metrics.append(dict(clip_id=cid,class_id=c,class_name=CLASSES[c],processed_frames=n,detection_boxes=count,
            detection_frames=len({r['frame_id'] for r in detections if r['class_id']==c}),number_of_tracks=len(seqs),
            tracked_frames=sum(lengths),longest_track_length=max(lengths,default=0),longest_continuous_run=max(runs,default=0),
            mean_track_length=float(np.mean(lengths)) if lengths else 0,
            track_coverage=len({r['frame_id'] for seq in seqs for r in seq})/n,
            continuity_ratio=sum(lengths)/sum(seq[-1]['frame_id']-seq[0]['frame_id']+1 for seq in seqs) if seqs else '',
            lost_to_reactivated=reactivated[c],removed_track_count=sum(cls==c for cls,tid in removed),
            longest_returned_track_gap=max(gaps,default=0),observed_stay_seconds=sum(lengths)/fps,
            predicted_region_switches=sum(sum(a['region']!=b['region'] for a,b in zip(seq,seq[1:])) for seq in seqs)))
    arr=np.array([[r['detection_seconds'],r['tracking_seconds'],r['end_to_end_seconds']] for r in time_rows])
    runtime=dict(clip_id=cid,device=device,frames=n,detection_fps=n/arr[:,0].sum(),tracking_fps=n/arr[:,1].sum(),
        end_to_end_fps=n/arr[:,2].sum(),mean_latency_ms=arr[:,2].mean()*1000,p50_latency_ms=float(np.percentile(arr[:,2],50))*1000,
        p95_latency_ms=float(np.percentile(arr[:,2],95))*1000,input_resolution='640x480',imgsz=640,precision='FP32',batch=1,
        warmup_frames=5,input_fps=fps,timing_scope='PNG read/decode + detection/D2H + class-separated trackers + region lookup + one overlay/video write')
    write_csv(dest/'functional_metrics.csv',list(metrics[0]),metrics)
    write_csv(dest/'region_summary.csv',list(regional[0]) if regional else ['clip_id','class_id','track_id','region','current_region','stay_frames','stay_seconds','region_switch_count','first_enter_time','last_leave_time','departure_censored'],regional)
    write_csv(dest/'runtime_metrics.csv',list(runtime),[runtime])
    result={'metrics':metrics,'runtime':runtime,'smoke_passed':all(m['longest_continuous_run']>=15 for m in metrics) and metrics[1]['detection_boxes']>0,
        'weights_sha256':sha(CF['weights']),'finished_at':now(),'cross_class_id_errors':0}
    dump(dest/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['smoke','full'],required=True);args=parser.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(42);np.random.seed(42)
    freeze=json.loads((OUT/'pre_inference_freeze.json').read_text(encoding='utf-8'))
    assert sha(OUT/'selected_camera2_clips.csv')==freeze['selection_sha256']
    assert sha(OUT/'preregistered_regions.json')==freeze['regions_sha256']
    selected=read_csv(OUT/'selected_camera2_clips.csv')
    if args.phase=='smoke':
        dump(OUT/'hardware.json',{'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),
            'cuda_version':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else '',
            'gpu_total_memory':torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0,
            'cpu':os.environ.get('PROCESSOR_IDENTIFIER',''),'threads':1,'created_at':now()})
        benchmark=next(c for c in selected if c['clip_id']==freeze['benchmark_clip'])
        # Read identical lossless inputs for both, also warming filesystem cache before CPU timing.
        for i in range(1,201):
            assert cv2.imdecode(np.fromfile(str(Path(benchmark['input_directory'])/f'{i:06d}.png'),np.uint8),1) is not None
        benchmarks={};gpu_error=None
        cpu=model_for('cpu');benchmarks['cpu']=run(cpu,'cpu',benchmark,200,OUT/'benchmark_cpu')
        del cpu
        try:
            assert torch.cuda.is_available(),'CUDA not available'
            gpu=model_for('0');benchmarks['gpu']=run(gpu,'0',benchmark,200,OUT/'benchmark_gpu')
        except Exception as error:
            gpu_error=f'{type(error).__name__}: {error}'
            dump(OUT/'gpu_error.json',{'error':gpu_error,'time':now(),'silent_cpu_fallback':False})
            print('GPU benchmark failed:',gpu_error,flush=True)
            gpu=None;torch.cuda.empty_cache()
        dump(OUT/'paired_benchmark.json',{'runs':benchmarks,'gpu_error':gpu_error,'benchmark_frame_manifest_sha256':sha(Path(benchmark['input_directory'])/'frame_manifest.csv')})
        device='0' if 'gpu' in benchmarks else 'cpu'
        model=gpu if device=='0' else model_for('cpu')
        summaries=[]
        for clip in selected:
            if clip['clip_id']==benchmark['clip_id']:
                result=benchmarks['gpu' if device=='0' else 'cpu']
                location=OUT/('benchmark_gpu' if device=='0' else 'benchmark_cpu')
            else:
                location=OUT/'smoke'/clip['clip_id']; result=run(model,device,clip,200,location)
            summaries.append({'clip_id':clip['clip_id'],'directory':str(location),'device':device,
                'passed':result['smoke_passed'],'metrics':result['metrics'],
                'decision':'candidate_for_visual_gate' if result['smoke_passed'] else 'STOP_NO_FULL_RUN',
                'reason':'wheelchair_zero' if result['metrics'][1]['detection_boxes']==0 else 'insufficient_continuous_two_class_tracks' if not result['smoke_passed'] else 'both_classes_15_frame_run'})
            dump(OUT/'smoke_decisions.json',summaries)
        print('ALL SIX PREREGISTERED SMOKES COMPLETED',flush=True)
    else:
        decisions=json.loads((OUT/'smoke_decisions.json').read_text(encoding='utf-8'))
        acceptance=json.loads((OUT/'visual_acceptance.json').read_text(encoding='utf-8'))
        accepted=set(acceptance['accepted_clips'])
        assert accepted.issubset({d['clip_id'] for d in decisions if d['passed']})
        if not accepted: print('NO FULL RUN: no visually accepted smoke-pass clips');return
        device=decisions[0]['device'];model=model_for(device)
        for clip in selected:
            if clip['clip_id'] in accepted:
                run(model,device,clip,int(clip['frames']),OUT/'full'/clip['clip_id'])
        print('ACCEPTED FULL CLIPS COMPLETED',flush=True)


if __name__=='__main__':main()
