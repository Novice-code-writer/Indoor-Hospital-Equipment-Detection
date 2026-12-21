"""Instrument the unchanged A4 candidate replay and extract TrackEval HOTA components."""
from pathlib import Path
from collections import defaultdict,Counter
from types import SimpleNamespace
import functools,json
import numpy as np
from experiments.scripts.tracking import candidate_replay as q

REC=q.PACKAGE/'records/tracking_attribution'
MAT=q.PACKAGE/'materials/tracking_attribution'


def main():
    REC.mkdir(parents=True,exist_ok=True)
    config=q.configuration();gt=q.read(q.SOURCE/'controlled_tracking_gt.csv');seqs=q.read(q.SOURCE/'controlled/sequence_manifest.csv')
    candidates=q.read(q.RECORDS/'candidates/A4.csv');source_hash=q.sha(q.RECORDS/'candidates/A4.csv')
    Tracker=q.tracker_class();STrack=Tracker.update.__globals__['STrack'];context={};events=[]
    originals={n:getattr(STrack,n) for n in ('activate','update','re_activate')}
    def wrapped(name,fn):
        @functools.wraps(fn)
        def call(self,*args,**kwargs):
            old_active=self.is_activated
            det=self if name=='activate' else args[0]
            idx=int(det.idx);score=float(det.score)
            result=fn(self,*args,**kwargs)
            event=('initialize_active' if self.is_activated else 'initialize_tentative') if name=='activate' else ('reactivate' if name=='re_activate' else ('confirm' if not old_active else ('high_update' if score>=.5 else 'low_update')))
            x1,y1,x2,y2=map(float,self.xyxy)
            events.append(dict(sequence=context['sequence'],frame_id=context['frame_id'],class_id=context['class_id'],candidate_index=idx,
                               event=event,track_id=context['class_id']*1000000+int(self.track_id),x=x1,y=y1,w=x2-x1,h=y2-y1,score=score))
            return result
        return call
    for n,fn in originals.items():setattr(STrack,n,wrapped(n,fn))
    by=defaultdict(list)
    for c in candidates:by[c['sequence'],int(c['frame_id'])].append(c)
    post=[];eligible=[];returned=[];dispositions=[]
    H=np.asarray(json.loads((q.SOURCE/'controlled/geometry.json').read_text())['H_image_to_plane'])
    try:
        for seq in seqs:
            name=seq['sequence'];trackers={c:Tracker(SimpleNamespace(**config['tracker']),frame_rate=15) for c in (21,55)}
            for fid in range(1,181):
                active=q.nms(by[name,fid]);post.extend(active)
                for cls,tr in trackers.items():
                    group=[c for c in active if int(c['model_class_id'])==cls]
                    local_gt=[g for g in gt if g['sequence']==name and int(g['frame_id'])==fid and int(g['model_class_id'])==cls]
                    match_input=[dict(c,class_id=cls,candidate_index=idx) for idx,c in enumerate(group)]
                    gt_by_index={b['candidate_index']:int(a['gt_track_id']) for a,b in q.spatial.frame_matches(local_gt,match_input)}
                    context.update(sequence=name,frame_id=fid,class_id=cls)
                    xywh=np.asarray([[float(c['x'])+float(c['w'])/2,float(c['y'])+float(c['h'])/2,float(c['w']),float(c['h'])] for c in group],np.float32).reshape(-1,4)
                    scores=np.asarray([float(c['confidence']) for c in group],np.float32)
                    for c,score in zip(group,scores):
                        if score>.1 or score>=.5:eligible.append(c)
                    start=len(events)
                    output=tr.update(SimpleNamespace(xywh=xywh,conf=scores,cls=np.full(len(group),cls,np.float32)))
                    eventmap={e['candidate_index']:e for e in events[start:]}
                    returned_indices=set()
                    for v in output:
                        x1,y1,x2,y2,tid,score,c=map(float,v[:7]);idx=int(v[7]);returned_indices.add(idx)
                        point=np.array([(x1+x2)/2,y2,1.]);mapped=H@point;u=mapped[0]/mapped[2]
                        returned.append(dict(sequence=name,frame_id=fid,track_id=cls*1000000+int(tid),class_id=cls,
                                             x=x1,y=y1,w=x2-x1,h=y2-y1,score=score,point_x=point[0],point_y=point[1],plane_x=u,plane_y=mapped[1]/mapped[2],
                                             region='Zone A' if u<.4 else 'Transfer Zone' if u<.6 else 'Zone B'))
                    for idx,(c,score) in enumerate(zip(group,scores)):
                        e=eventmap.get(idx)
                        category=e['event'] if e else ('excluded_low_boundary' if score<=.1 else 'unassociated_low' if score<.5 else 'new_threshold_rejected' if score<.6 else 'unassigned_high')
                        dispositions.append(dict(sequence=name,frame_id=fid,class_id=cls,candidate_index=idx,confidence=float(score),
                                                 score_band='high' if score>=.5 else 'low' if score>.1 else 'boundary',
                                                 disposition=category,track_id=e['track_id'] if e else '',returned=int(idx in returned_indices),
                                                 candidate_TP=int(idx in gt_by_index),candidate_gt_track_id=gt_by_index.get(idx,'')))
    finally:
        for n,fn in originals.items():setattr(STrack,n,fn)
    q.write(REC/'current_frame_events.csv',events);q.write(REC/'candidate_dispositions.csv',dispositions);q.write(REC/'returned_tracks.csv',returned)
    baseline=q.read(q.RECORDS/'tracks/A4.csv')
    checks={}
    checks['same_A4_candidate_hash']=q.sha(q.RECORDS/'candidates/A4.csv')==source_hash
    checks['replay_rows_equal']=len(baseline)==len(returned)
    checks['replay_tracks_equal']=all(a['sequence']==b['sequence'] and int(a['frame_id'])==b['frame_id'] and int(a['track_id'])==b['track_id'] and all(np.isclose(float(a[k]),b[k],atol=1e-8) for k in ('x','y','w','h','score')) for a,b in zip(baseline,returned))
    stages={'saved_candidates':post,'tracker_score_eligible':eligible,'updated_or_initialized_states':events,'returned_confirmed_tracks':returned}
    stage_rows=[];pergt=[]
    for seq in seqs:
        name=seq['sequence'];g=[x for x in gt if x['sequence']==name];matches={}
        for stage,data in stages.items():
            subset=[dict(x,class_id=int(x.get('class_id',x.get('model_class_id')))) for x in data if x['sequence']==name]
            pairs=q.spatial.frame_matches(g,subset)
            keys={(int(a['frame_id']),int(a['gt_track_id'])) for a,b in pairs};matches[stage]=keys
            stage_rows.append(dict(sequence=name,stage=stage,GT=len(g),observations=len(subset),TP=len(pairs),FP=len(subset)-len(pairs),FN=len(g)-len(pairs),coverage_pct=100*len(pairs)/len(g)))
        for a in g:
            key=int(a['frame_id']),int(a['gt_track_id'])
            pergt.append(dict(sequence=name,frame_id=key[0],gt_track_id=key[1],class_id=int(a['model_class_id']),**{s:int(key in keys) for s,keys in matches.items()}))
    for stage in stages:
        subset=[a for a in stage_rows if a['stage']==stage]
        counts={k:sum(a[k] for a in subset) for k in ('GT','observations','TP','FP','FN')}
        stage_rows.append(dict(sequence='ALL',stage=stage,**counts,coverage_pct=100*counts['TP']/counts['GT']))
    q.write(MAT/'tables/T1_stage_coverage.csv',stage_rows);q.write(REC/'per_GT_stage_matches.csv',pergt)
    totals=Counter((a['disposition'],a['returned']) for a in dispositions)
    categories=sorted({a['disposition'] for a in dispositions})
    q.write(MAT/'tables/T2_candidate_dispositions.csv',[dict(disposition=c,count=sum(totals[c,k] for k in (0,1)),candidate_TP=sum(a['candidate_TP'] for a in dispositions if a['disposition']==c),returned=totals[c,1],not_returned=totals[c,0]) for c in categories])
    bands=[]
    for band in ('boundary','low','high'):
        subset=[a for a in dispositions if a['score_band']==band]
        bands.append(dict(band=band,count=len(subset),returned=sum(a['returned'] for a in subset)))
    q.write(MAT/'tables/T3_score_bands.csv',bands)
    metrics=q.load_metrics();component_rows=[];threshold_rows=[]
    for layer,association in [('oracle','FrameIoU'),('oracle','ByteTrack'),('e2e','FrameIoU'),('e2e','ByteTrack')]:
        pred=q.read(q.SOURCE/f'controlled/{layer}_{association}_tracks.csv');all_results={}
        for seq in seqs:
            name=seq['sequence'];frames={fid:{'frame_ignore':False,'boxes':[]} for fid in range(1,181)}
            for a in gt:
                if a['sequence']==name:frames[int(a['frame_id'])]['boxes'].append(dict(class_id=int(a['model_class_id']),track_id=int(a['gt_track_id']),ignore=0,**{k:float(a[k]) for k in ('x','y','w','h')}))
            results={}
            for cls in (21,55):
                data,_=q.prepare_sequence(frames,[a for a in pred if a['sequence']==name],cls)
                if not data['num_gt_dets'] and not data['num_tracker_dets']:continue
                result={key:metric.eval_sequence(data) for key,metric in metrics.items()}
                result['Fragmentation_canonical']=q.fragmentation(data);results[f'{name}_{cls}']=result;all_results[f'{name}_{cls}']=result
            pooled=q.combine(metrics,results)
            component_rows.append(dict(layer=layer,association=association,sequence=name,**q.metrics_row(pooled),DetA=100*float(np.mean(pooled['HOTA']['DetA'])),AssA=100*float(np.mean(pooled['HOTA']['AssA']))))
        overall=q.combine(metrics,all_results)
        component_rows.append(dict(layer=layer,association=association,sequence='ALL',**q.metrics_row(overall),DetA=100*float(np.mean(overall['HOTA']['DetA'])),AssA=100*float(np.mean(overall['HOTA']['AssA']))))
        for alpha,h,det,ass in zip(metrics['HOTA'].array_labels,overall['HOTA']['HOTA'],overall['HOTA']['DetA'],overall['HOTA']['AssA']):
            threshold_rows.append(dict(layer=layer,association=association,alpha=float(alpha),HOTA=float(h),DetA=float(det),AssA=float(ass)))
        existing=q.read(q.SOURCE/f'controlled_tracking_{layer}_results.csv')
        anchor=next(a for a in existing if a['association']==association and a['sequence']=='ALL')
        for key in ('HOTA','IDF1','MOTA','FP','FN','IDSW'):checks[f'{layer}_{association}_{key}_anchor']=bool(np.isclose(float(anchor[key]),component_rows[-1][key],atol=1e-9))
    q.write(MAT/'tables/T4_HOTA_components.csv',component_rows);q.write(REC/'HOTA_threshold_arrays.csv',threshold_rows)
    checks['all_candidate_dispositions_partition']=len(dispositions)==len(post)
    checks['event_per_candidate_unique']=len(events)==len({(a['sequence'],a['frame_id'],a['class_id'],a['candidate_index']) for a in events})
    checks['per_GT_rows_2115']=len(pergt)==2115
    checks['candidate_disposition_TP_sum']=sum(a['candidate_TP'] for a in dispositions)==629
    transitions=[]
    names=list(stages)
    for left,right in zip(names,names[1:]):
        lost=sum(a[left] and not a[right] for a in pergt);gained=sum(a[right] and not a[left] for a in pergt)
        transitions.append(dict(left=left,right=right,lost_GT_matches=lost,gained_GT_matches=gained,retained_GT_matches=sum(a[left] and a[right] for a in pergt)))
    q.write(MAT/'tables/T5_stage_transitions.csv',transitions)
    for a in stage_rows:
        checks[f"{a['sequence']}_{a['stage']}_identities"]=a['TP']+a['FN']==a['GT'] and a['TP']+a['FP']==a['observations']
    checks['threshold_HOTA_identity']=all(np.isclose(a['HOTA']**2,a['DetA']*a['AssA'],atol=1e-12) for a in threshold_rows)
    q.dump(REC/'configuration.json',dict(source_candidate_sha256=source_hash,candidate_floor=.1,score_high=.5,new_track=.6,tracker=config['tracker'],
                                       stage_matching='same-class IoU>=0.50; one-to-one Hungarian; Kalman-updated boxes at state stages',
                                       caveat='Candidates below the saved 0.10 floor are unavailable. Stages are state snapshots, not independent causal interventions. Threshold subsets can gain/lose GT matches after Kalman updates.',
                                       HOTA_aggregation='combine sequences/classes with TrackEval, then average each of 19 threshold arrays independently; do not multiply averaged DetA and AssA',
                                       instrumentation='STrack method wrappers log events without changing state updates; source files unchanged'))
    q.dump(REC/'verification.json',dict(passed=all(checks.values()),checks=checks))
    assert all(checks.values()),[k for k,v in checks.items() if not v]
    print('Stages',json.dumps([a for a in stage_rows if a['sequence']=='ALL']))
    print('Dispositions',json.dumps(q.read(MAT/'tables/T2_candidate_dispositions.csv')))
    print('HOTA components',json.dumps([a for a in component_rows if a['sequence']=='ALL']))
    print(len(checks),'checks passed')


if __name__=='__main__':main()
