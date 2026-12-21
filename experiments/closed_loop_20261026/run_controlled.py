from common_local import *
from collections import Counter, defaultdict
from types import SimpleNamespace
import time


def iou_matrix(a,b):
    a=np.asarray(a,float).reshape(-1,4); b=np.asarray(b,float).reshape(-1,4)
    xy=np.maximum(0,np.minimum(a[:,None,:2]+a[:,None,2:],b[None,:,:2]+b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    inter=xy[...,0]*xy[...,1]
    return inter/np.maximum(a[:,2,None]*a[:,3,None]+b[None,:,2]*b[None,:,3]-inter,1e-12)


def input_boxes(data):
    from ultralytics.engine.results import Boxes
    return Boxes(np.array(data,dtype=np.float32).reshape(-1,6),(480,640))


class FrameIoU:
    def __init__(self):
        self.previous=[];self.next_id=0

    def update(self,boxes,image=None):
        from scipy.optimize import linear_sum_assignment
        raw=boxes.data.tolist(); assigned={}
        sim=iou_matrix([r[:4] for r in self.previous],[[b[0],b[1],b[2]-b[0],b[3]-b[1]] for b in raw])
        if sim.size:
            valid=sim>=.5
            a,b=linear_sum_assignment(-(valid.astype(float)*10000+sim))
            assigned={j:self.previous[i][4] for i,j in zip(a,b) if valid[i,j]}
        current=[]; out=[]
        for j,b in enumerate(raw):
            if j not in assigned and b[4]<.6:
                continue
            if j not in assigned:
                self.next_id+=1;assigned[j]=self.next_id
            tid=assigned[j]
            current.append([b[0],b[1],b[2]-b[0],b[3]-b[1],tid])
            out.append([*b[:4],tid,b[4],b[5]])
        self.previous=current
        return out


def predictions():
    dest=ROOT/'controlled/e2e_detections.csv'
    if dest.exists():
        assert read(ROOT/'controlled/prediction_identity.json')['sha256']==sha(dest)
        return rows(dest)
    freeze=read(ROOT/'controlled/pre_inference_freeze.json')
    assert all(sha(ROOT/p)==v for p,v in freeze['files'].items())
    from ultralytics import YOLO
    reg=read(MATCH/'frozen_models.json')['A4']
    assert sha(reg['frozen_weights'])==reg['sha256']
    model=YOLO(reg['frozen_weights'])
    assert model.names[21]=='hospital_bed' and model.names[55]=='wheel_chair'
    result=[]
    for seq in rows(ROOT/'controlled/sequence_manifest.csv'):
        name=seq['sequence']
        for fid in range(1,181):
            p=ROOT/f'controlled/frames/{name}/{fid:06d}.jpg'
            im=cv2.imdecode(np.fromfile(str(p),np.uint8),1)
            pred=model.predict(im,imgsz=640,conf=.1,iou=.7,max_det=100,classes=[21,55],
                               device=0,half=False,augment=False,verbose=False,save=False)[0].boxes.cpu().numpy()
            for box,conf,c in zip(pred.xyxy,pred.conf,pred.cls):
                x1,y1,x2,y2=map(float,box)
                result.append({'sequence':name,'frame_id':fid,'model_class_id':int(c),
                               'x':x1,'y':y1,'w':x2-x1,'h':y2-y1,'confidence':float(conf)})
            if fid%60==0:
                print('A4 controlled inference',name,fid,flush=True)
    export(dest,result,fields=['sequence','frame_id','model_class_id','x','y','w','h','confidence'])
    dump(ROOT/'controlled/prediction_identity.json',{'time':now(),'model':'A4','weights':reg,
        'sha256':sha(dest),'protocol_sha256':sha(ROOT/'controlled_tracking_protocol.md'),
        'pre_inference_freeze_sha256':sha(ROOT/'controlled/pre_inference_freeze.json')})
    return result


def run_tracker(source,algorithm):
    from ultralytics.trackers.byte_tracker import BYTETracker
    collected=[]
    by=defaultdict(list)
    for r in source:
        by[(r['sequence'],int(r['frame_id']),int(r['model_class_id']))].append(r)
    config=read(ROOT/'controlled/pre_inference_freeze.json')['tracker']
    for s in rows(ROOT/'controlled/sequence_manifest.csv'):
        seq=s['sequence']
        trackers={c:BYTETracker(SimpleNamespace(**config),frame_rate=15) if algorithm=='ByteTrack' else FrameIoU() for c in (21,55)}
        for fid in range(1,181):
            for c,tr in trackers.items():
                data=[[float(r['x']),float(r['y']),float(r['x'])+float(r['w']),float(r['y'])+float(r['h']),float(r['confidence']),c]
                      for r in by[(seq,fid,c)]]
                active=tr.update(input_boxes(data),None)
                for v in active:
                    x1,y1,x2,y2,tid,score,cls=map(float,v[:7])
                    assert int(cls)==c
                    point=np.array([(x1+x2)/2,y2,1.])
                    H=np.array(read(ROOT/'controlled/geometry.json')['H_image_to_plane'])
                    mapped=H@point;u=mapped[0]/mapped[2]
                    collected.append({'sequence':seq,'frame_id':fid,'track_id':c*1000000+int(tid),
                        'class_id':c,'x':x1,'y':y1,'w':x2-x1,'h':y2-y1,'score':score,
                        'point_x':point[0],'point_y':point[1],'plane_x':u,'plane_y':mapped[1]/mapped[2],
                        'region':'Zone A' if u<.4 else 'Transfer Zone' if u<.6 else 'Zone B'})
    return collected


def frame_matches(gt,pred):
    from scipy.optimize import linear_sum_assignment
    by=defaultdict(list)
    for p in pred:
        by[int(p['frame_id'])].append(p)
    match=[]
    for fid in range(1,181):
        a=[g for g in gt if int(g['frame_id'])==fid]
        b=by[fid]
        sim=iou_matrix([[g[k] for k in ('x','y','w','h')] for g in a],[[p[k] for k in ('x','y','w','h')] for p in b])
        if not sim.size:
            continue
        same=np.array([[int(g['model_class_id'])==int(p['class_id']) for p in b] for g in a])
        eligible=(sim>=.5)&same
        ii,jj=linear_sum_assignment(-(eligible.astype(float)*10000+sim*same))
        match.extend((a[i],b[j]) for i,j in zip(ii,jj) if eligible[i,j])
    return match


def spatial_metrics(gt,latent,pred):
    from scipy.optimize import linear_sum_assignment
    pairs=frame_matches(gt,pred)
    counts=Counter((int(g['gt_track_id']),int(p['track_id'])) for g,p in pairs)
    gids=sorted({int(g['gt_track_id']) for g in latent});pids=sorted({int(p['track_id']) for p in pred})
    matrix=np.array([[counts[g,p] for p in pids] for g in gids]).reshape(len(gids),len(pids))
    mapping={}
    if matrix.size:
        a,b=linear_sum_assignment(-matrix)
        mapping={pids[j]:gids[i] for i,j in zip(a,b) if matrix[i,j]>0}
    matchedgt={int(g['gt_track_id']) for g,p in pairs}
    good=sum(g['gt_region']==p['region'] for g,p in pairs)
    predicted_events=[];true_events=[];dwell=[];visible_dwell=[]
    for gid in gids:
        reference=sorted([g for g in latent if int(g['gt_track_id'])==gid],key=lambda r:int(r['frame_id']))
        for a,b in zip(reference,reference[1:]):
            if a['gt_region']!=b['gt_region']:
                true_events.append((gid,a['gt_region'],b['gt_region'],int(b['frame_id'])))
        for z in ('Zone A','Transfer Zone','Zone B'):
            estimate=sum(mapping.get(int(p['track_id']))==gid and p['region']==z for p in pred)/15
            truth=sum(g['gt_region']==z for g in reference)/15
            vistruth=sum(g['gt_region']==z and int(g['visible'])==1 for g in reference)/15
            dwell.append(abs(estimate-truth));visible_dwell.append(abs(estimate-vistruth))
    for pid in pids:
        seq=sorted([p for p in pred if int(p['track_id'])==pid],key=lambda r:int(r['frame_id']))
        for a,b in zip(seq,seq[1:]):
            if int(b['frame_id'])==int(a['frame_id'])+1 and a['region']!=b['region']:
                predicted_events.append((mapping.get(pid,-1),a['region'],b['region'],int(b['frame_id'])))
    used=set();hits=0
    for t in true_events:
        eligible=[(abs(t[3]-p[3]),j) for j,p in enumerate(predicted_events) if j not in used and t[:3]==p[:3] and abs(t[3]-p[3])<=5]
        if eligible:
            j=min(eligible)[1];used.add(j);hits+=1
    return {'GT_tracks':len(gids),'matched_GT_tracks':len(matchedgt),'matched_GT_boxes':len(pairs),
            'GT_boxes':len(gt),'region_correct':good,'GT_switches':len(true_events),
            'predicted_switches':len(predicted_events),'correct_switches':hits,
            'dwell_absolute_error_sum':sum(dwell),'visible_dwell_absolute_error_sum':sum(visible_dwell),
            'dwell_cells':len(dwell),'ID_mapping':mapping,'true_events':true_events,'predicted_events':predicted_events}


def scalar_spatial(items):
    sums={k:sum(i[k] for i in items) for k in ('GT_tracks','matched_GT_tracks','matched_GT_boxes','GT_boxes',
        'region_correct','GT_switches','predicted_switches','correct_switches','dwell_absolute_error_sum',
        'visible_dwell_absolute_error_sum','dwell_cells')}
    def ratio(a,b):
        return sums[a]/sums[b] if sums[b] else None
    return {**sums,'Track_Recall':ratio('matched_GT_tracks','GT_tracks'),
            'Detection_Recall_IoU050':ratio('matched_GT_boxes','GT_boxes'),
            'Region_Accuracy':ratio('region_correct','matched_GT_boxes'),
            'Region_Accuracy_all_GT':ratio('region_correct','GT_boxes'),
            'Region_Switch_Accuracy':ratio('correct_switches','GT_switches'),
            'Region_Switch_Precision':ratio('correct_switches','predicted_switches'),
            'Dwell_time_MAE_seconds':ratio('dwell_absolute_error_sum','dwell_cells'),
            'Visible_dwell_time_MAE_seconds':ratio('visible_dwell_absolute_error_sum','dwell_cells')}


def evaluate(layer,algorithm,pred):
    from trackeval_bridge import load_metrics,prepare_sequence,combine,metrics_row,fragmentation
    metrics=load_metrics(); gt=rows(ROOT/'controlled_tracking_gt.csv');latent=rows(ROOT/'controlled/latent_presence_gt.csv')
    all_results={};spatials=[];output=[];details={}
    for s in rows(ROOT/'controlled/sequence_manifest.csv'):
        seq=s['sequence'];a=[g for g in gt if g['sequence']==seq];b=[p for p in pred if p['sequence']==seq]
        frames={fid:{'frame_ignore':False,'boxes':[]} for fid in range(1,181)}
        for g in a:
            frames[int(g['frame_id'])]['boxes'].append({'class_id':int(g['model_class_id']),
                'track_id':int(g['gt_track_id']),'ignore':0,**{k:float(g[k]) for k in ('x','y','w','h')}})
        perclass={}
        for c in (21,55):
            data,_=prepare_sequence(frames,b,c)
            if data['num_gt_dets']==0 and data['num_tracker_dets']==0:
                continue
            result={name:m.eval_sequence(data) for name,m in metrics.items()}
            result['Fragmentation_canonical']=fragmentation(data)
            perclass[f'{seq}_{c}']=result;all_results[f'{seq}_{c}']=result
        result=combine(metrics,perclass)
        sp=spatial_metrics(a,[g for g in latent if g['sequence']==seq],b)
        spatials.append(sp);details[seq]=sp
        output.append({'layer':layer,'association':algorithm,'sequence':seq,'condition':s['condition'],
            **metrics_row(result),'Fragmentation_TrackEval_raw':int(result['CLEAR']['Frag']),**scalar_spatial([sp])})
    overall=combine(metrics,all_results)
    output.append({'layer':layer,'association':algorithm,'sequence':'ALL','condition':'pooled',
        **metrics_row(overall),'Fragmentation_TrackEval_raw':int(overall['CLEAR']['Frag']),**scalar_spatial(spatials)})
    dump(ROOT/f'controlled/{layer}_{algorithm}_spatial_details.json',details)
    return output


def main():
    dest=ROOT/'controlled/run_status.json'
    assert read(ROOT/'protocol_checks.json')['passed']
    dump(dest,{'state':'running','started':now()})
    from ultralytics import YOLO
    arch={}
    for name,entry in read(MATCH/'frozen_models.json').items():
        detector=YOLO(entry['frozen_weights'])
        model=detector.model
        arch[name]={'weights_sha256':sha(entry['frozen_weights']),'python_class':type(model).__name__,
                    'hospital_stage':getattr(model,'hospital_stage',None),
                    'stride':model.stride.tolist(),'classes':detector.names,
                    'custom_module_counts':dict(Counter(type(m).__name__ for m in model.modules() if type(m).__module__=='hospital_models')),
                    'training_criterion':type(model.init_criterion()).__name__,
                    'source_code_sha256':sha(EXP/'scripts/hospital_models.py')}
        del detector,model
    dump(ROOT/'model_architecture_audit.json',arch)
    gt=rows(ROOT/'controlled_tracking_gt.csv')
    oracle=[{'sequence':g['sequence'],'frame_id':g['frame_id'],'model_class_id':g['model_class_id'],
              **{k:g[k] for k in ('x','y','w','h')},'confidence':.99} for g in gt]
    e2e=predictions()
    for layer,source in [('oracle',oracle),('e2e',e2e)]:
        output=[]
        for alg in ('FrameIoU','ByteTrack'):
            pred=run_tracker(source,alg)
            export(ROOT/f'controlled/{layer}_{alg}_tracks.csv',pred,fields=['sequence','frame_id','track_id','class_id','x','y','w','h','score','point_x','point_y','plane_x','plane_y','region'])
            output.extend(evaluate(layer,alg,pred))
        export(ROOT/f'controlled_tracking_{layer}_results.csv',output)
        print(layer,'evaluated',flush=True)
    dump(dest,{'state':'completed','finished':now(),'frames':1080,'sequences':6,
               'GT_before_prediction':True,'TrackEval_commit':'12c8791b303e0a0b50f753af204249e622d0281a'})


if __name__=='__main__':
    torch,cv2,np=setup_ml()
    main()
