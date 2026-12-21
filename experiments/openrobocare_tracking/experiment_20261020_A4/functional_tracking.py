"""Standalone functional study. No GT gate, evaluator, training or MOT17 imports."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import time
from collections import defaultdict
from types import SimpleNamespace
import cv2
import numpy as np
import torch

OUT = HERE.parent / 'functional_tracking_20261020'
TF = ['clip_id','frame_id','timestamp','class_id','class_name','track_id','x1','y1','x2','y2','confidence','track_state']


def region(point, polygons):
    for name, polygon in polygons.items():
        if cv2.pointPolygonTest(np.array(polygon, np.int32), point, False) >= 0:
            return name
    return 'Outside'


def main():
    OUT.mkdir(exist_ok=False)
    cfg = config()
    assert sha(cfg['weights']) == cfg['source_sha256']
    torch.set_num_threads(cfg['torch_threads'])
    cv2.setNumThreads(1)
    import hospital_models
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker
    model = YOLO(cfg['weights'])
    names = model.names
    mapping = {next(int(k) for k,v in names.items() if v == name): c
               for name,c in [('hospital_bed',0),('wheel_chair',1)]}
    assert mapping == {21:0,55:1}
    dump(OUT/'model_identity.json', dict(cfg, model_names=names, verified_mapping=mapping,
         checkpoint_epoch=(model.ckpt or {}).get('epoch'), cuda_available=torch.cuda.is_available(),
         method='class-separated ByteTrack; no appearance/ReID', weights_sha256=sha(cfg['weights'])))
    # Manually selected image-plane polygons after inspecting real clip contact frames.
    polygons = {c['ClipID']: {'Bed Zone': [[0,650],[1920,650],[1920,1080],[0,1080]],
                 'Wheelchair Zone': [[0,0],[600,0],[600,649],[0,649]],
                 'Transfer Zone': [[601,0],[1920,0],[1920,649],[601,649]]} for c in clips()}
    dump(OUT/'region_polygons.json', {'coordinate_system':'1920x1080 image pixels',
        'definition':'manual visual definition, fixed per clip, no metric calibration; shared boundaries use listed priority',
        'clips':polygons})
    model.predict(np.zeros((1080,1920,3),np.uint8),device=cfg['device'],imgsz=cfg['imgsz'],
                  classes=list(mapping),conf=cfg['conf'],verbose=False,save=False)
    trackrows=[]; regions=[]; frame_times=[]; functional=[]; summaries=[]; events=[]
    for clip in clips():
        cid=clip['ClipID']; fps=float(clip['FPS']); total=int(clip['Frames'])
        dest=OUT/cid; dest.mkdir()
        trackers={c:BYTETracker(SimpleNamespace(**cfg['tracker']),frame_rate=fps) for c in CLASSES}
        writers={name:cv2.VideoWriter(str(dest/(name+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,1080))
                 for name in ['detection_only','tracking_ids','region_overlay']}
        assert all(w.isOpened() for w in writers.values())
        history=defaultdict(list); bytrack=defaultdict(list); state_prev={}; removed=set(); reactivated=defaultdict(int)
        timers=[]; samplepanels=[]; first=None
        for fid in range(1,total+1):
            t0=time.perf_counter()
            image=cv2.imdecode(np.fromfile(str(Path(clip['FramesAbsolutePath'])/f'{fid:06d}.jpg'),np.uint8),1)
            assert image is not None and image.shape[:2]==(1080,1920)
            if first is None: first=image.copy()
            td=time.perf_counter()
            boxes=model.predict(image,device=cfg['device'],imgsz=cfg['imgsz'],conf=cfg['conf'],
                iou=cfg['iou'],max_det=cfg['max_det'],classes=list(mapping),verbose=False,save=False)[0].boxes.cpu().numpy()
            tdetect=time.perf_counter()-td
            det=image.copy(); tr=image.copy(); reg=image.copy(); local=[]
            for name,points in polygons[cid].items():
                p=np.array(points,np.int32); cv2.polylines(reg,[p],True,(200,200,80),3)
                cv2.putText(reg,name,tuple(p[0]+[15,35]),0,1,(220,220,80),2)
            tracking_seconds=0
            for original,c in mapping.items():
                color=(100,190,40) if c==0 else (20,150,250)
                filtered=boxes[boxes.cls.astype(int)==original]
                for bb,score in zip(filtered.xyxy,filtered.conf):
                    x1,y1,x2,y2=map(int,bb)
                    cv2.rectangle(det,(x1,y1),(x2,y2),color,3)
                    cv2.putText(det,f'{names[original]} {score:.2f}',(max(0,x1),max(25,y1)),0,.8,color,2)
                start=time.perf_counter(); active=trackers[c].update(filtered,image)
                tracking_seconds+=time.perf_counter()-start
                current={}
                for obj in trackers[c].tracked_stracks:
                    if obj.is_activated: current[obj.track_id]='tracked'
                for obj in trackers[c].lost_stracks: current[obj.track_id]='lost'
                for obj in trackers[c].removed_stracks:
                    key=(c,obj.track_id)
                    if key not in removed:
                        removed.add(key); current[obj.track_id]='removed'
                for tid,state in current.items():
                    key=(c,tid)
                    if state=='tracked' and state_prev.get(key)=='lost': reactivated[c]+=1
                    state_prev[key]=state
                active_ids=set()
                for arr in active:
                    x1,y1,x2,y2,tid,score,actual=map(float,arr[:7]); assert int(actual)==original
                    tid=(c+1)*1000000+int(tid); active_ids.add(tid)
                    row=dict(zip(TF,[cid,fid,(fid-1)/fps,c,CLASSES[c],tid,x1,y1,x2,y2,score,'tracked']))
                    trackrows.append(row); local.append(row); bytrack[(c,tid)].append(row)
                    point=((x1+x2)/2,y2); zone=region(point,polygons[cid])
                    regions.append(dict(row,point_x=point[0],point_y=point[1],region=zone))
                    history[(c,tid)].append((int(point[0]),int(point[1])))
                    for canvas in [tr,reg]:
                        cv2.rectangle(canvas,(int(x1),int(y1)),(int(x2),int(y2)),color,3)
                        cv2.putText(canvas,f'{CLASSES[c]} ID {tid} {score:.2f}',(max(0,int(x1)),max(25,int(y1))),0,.7,color,2)
                    cv2.circle(reg,history[(c,tid)][-1],7,color,-1)
                    if len(history[(c,tid)])>1: cv2.polylines(reg,[np.array(history[(c,tid)],np.int32)],False,color,2)
                    cv2.putText(reg,zone,(max(0,int(x1)),min(1050,int(y2)+25)),0,.7,color,2)
                for obj in trackers[c].lost_stracks + trackers[c].removed_stracks:
                    tid=(c+1)*1000000+obj.track_id
                    state=current.get(obj.track_id)
                    if tid not in active_ids and state in ('lost','removed'):
                        bb=list(map(float,obj.xyxy))
                        trackrows.append(dict(zip(TF,[cid,fid,(fid-1)/fps,c,CLASSES[c],tid,*bb,float(obj.score),state])))
            for key,canvas in [('detection_only',det),('tracking_ids',tr),('region_overlay',reg)]:
                cv2.putText(canvas,f'{cid} frame {fid}/{total}',(20,1050),0,.8,(255,255,255),2)
                writers[key].write(canvas)
            if fid in [1,100,200,300,400,500,600,700,800,899]:
                panel=cv2.resize(reg,(640,360)); samplepanels.append(panel)
                cv2.imencode('.jpg',reg)[1].tofile(str(dest/f'event_frame_{fid:06d}.jpg'))
            elapsed=time.perf_counter()-t0
            timers.append((tdetect,tracking_seconds,elapsed))
            frame_times.append(dict(clip_id=cid,frame_id=fid,detection_seconds=tdetect,tracking_seconds=tracking_seconds,end_to_end_seconds=elapsed))
            if fid%100==0 or fid==total:
                dump(OUT/'progress.json',dict(clip_id=cid,frame=fid,total=total,fps=len(timers)/sum(t[2] for t in timers)))
                print(cid,fid,total,round(len(timers)/sum(t[2] for t in timers),2),'FPS',flush=True)
        for writer in writers.values(): writer.release()
        trajectory=first.copy()
        for (c,tid),points in history.items():
            if len(points)>1: cv2.polylines(trajectory,[np.array(points,np.int32)],False,(100,190,40) if c==0 else (20,150,250),3)
        cv2.imencode('.jpg',trajectory)[1].tofile(str(dest/'trajectory_overlay.jpg'))
        cv2.imencode('.jpg',np.vstack([np.hstack(samplepanels[i:i+2]) for i in range(0,10,2)]))[1].tofile(str(dest/'event_contact_sheet.jpg'))
        for c in CLASSES:
            seqs=[r for (cls,tid),r in bytrack.items() if cls==c]
            lengths=[len(r) for r in seqs]; spans=[r[-1]['frame_id']-r[0]['frame_id']+1 for r in seqs]
            gaps=[b['frame_id']-a['frame_id']-1 for r in seqs for a,b in zip(r,r[1:])]
            functional.append(dict(clip_id=cid,class_id=c,class_name=CLASSES[c],number_of_tracks=len(seqs),
                mean_track_length=float(np.mean(lengths)) if lengths else 0,median_track_length=float(np.median(lengths)) if lengths else 0,
                longest_track_length=max(lengths,default=0),track_continuity_ratio=sum(lengths)/sum(spans) if spans else '',
                lost_to_reactivated_count=reactivated[c],removed_track_count=sum(cls==c for cls,tid in removed),
                average_tracked_duration=float(np.mean(lengths))/fps if lengths else 0,longest_detection_gap=max(gaps,default=0),
                tracked_frame_coverage=len({r['frame_id'] for seq in seqs for r in seq})/total))
        arr=np.array(timers)
        summaries.append(dict(clip_id=cid,frames=total,detection_fps=total/arr[:,0].sum(),tracking_fps=total/arr[:,1].sum(),
            end_to_end_fps=total/arr[:,2].sum(),mean_latency_ms=arr[:,2].mean()*1000,p50_latency_ms=float(np.percentile(arr[:,2],50))*1000,
            p95_latency_ms=float(np.percentile(arr[:,2],95))*1000,input_resolution='1920x1080',inference_imgsz=cfg['imgsz'],device=cfg['device'],
            timing_scope='JPEG read+decode+detection+2 trackers+region lookup+3 overlays+3 video writes; warmup excluded',cpu_threads=cfg['torch_threads']))
    write_csv(OUT/'openrobocare_tracks.csv',TF,trackrows)
    write_csv(OUT/'openrobocare_region_tracks.csv',TF+['point_x','point_y','region'],regions)
    write_csv(OUT/'openrobocare_runtime_metrics.csv',list(summaries[0]),summaries)
    write_csv(OUT/'openrobocare_functional_metrics.csv',list(functional[0]),functional)
    write_csv(OUT/'frame_timings.csv',list(frame_times[0]),frame_times)
    grouped=defaultdict(list)
    for row in regions: grouped[(row['clip_id'],row['class_id'],row['track_id'])].append(row)
    region_summary=[]; visits=[]
    for (cid,c,tid),rows in grouped.items():
        fps=29.97; switches=0; previous=None; visit=None
        for row in rows:
            name=row['region']
            if previous is not None and name!=previous: switches+=1
            if visit is None or name!=visit['region'] or row['frame_id']!=visit['last_frame']+1:
                if visit: visits.append(visit)
                visit=dict(clip_id=cid,class_id=c,track_id=tid,region=name,first_frame=row['frame_id'],last_frame=row['frame_id'])
            else: visit['last_frame']=row['frame_id']
            previous=name
        if visit: visits.append(visit)
        for name in list(polygons[cid])+['Outside']:
            subset=[r for r in rows if r['region']==name]
            if subset: region_summary.append(dict(clip_id=cid,class_id=c,class_name=CLASSES[c],track_id=tid,region=name,
                current_region=rows[-1]['region'],stay_frames=len(subset),stay_seconds=len(subset)/fps,region_switch_count=switches,
                first_enter_time=subset[0]['timestamp'],last_leave_time=(subset[-1]['frame_id']/fps if subset[-1]['frame_id']<899 else ''),
                last_observed_time=subset[-1]['timestamp'],leave_status='unobserved_after_last_box; not verified physical exit'))
    sf=['clip_id','class_id','class_name','track_id','region','current_region','stay_frames','stay_seconds','region_switch_count','first_enter_time','last_leave_time','last_observed_time','leave_status']
    write_csv(OUT/'openrobocare_region_summary.csv',sf,region_summary)
    write_csv(OUT/'region_visits.csv',['clip_id','class_id','track_id','region','first_frame','last_frame'],visits)
    # Clear metric provenance: a gap between two returned boxes of the same ID, not GT occlusion.
    dump(OUT/'definitions.json',{'class_id':'normalized output 0 bed / 1 wheelchair; model IDs 21/55 in model_identity.json',
        'lost_boxes':'Kalman state predictions, not observations; excluded from regions/dwell/lengths',
        'continuity_ratio':'sum returned tracked frame counts / sum first-to-last tracked spans; no GT accuracy',
        'longest_detection_gap':'max missing returned tracked frames within same predicted ID; excludes boundary gaps, not raw detector miss rate',
        'dwell':'observed tracked frames / original FPS; gaps never filled; no claims about true occupancy',
        'region_switch':'change between consecutive available predictions for same ID, including gaps; not verified real transition',
        'track_id':'prediction namespace, not physical asset ID or manual annotation ID',
        'runtime':'CPU synchronous; three visualization encoders included; CSV serialization after loop excluded'})
    dump(OUT/'completion.json',{'processed_frames':len(frame_times),'finished_at':now(),'weights_sha256':sha(cfg['weights'])})
    print('FUNCTIONAL INFERENCE COMPLETED',flush=True)


if __name__=='__main__': main()
