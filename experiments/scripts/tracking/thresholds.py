"""Nine-cell threshold analysis on fixed GT-conditioned development inputs."""
from pathlib import Path
from collections import defaultdict
import json,math,copy
import numpy as np
from experiments.scripts.tracking import candidate_replay as q
from experiments.scripts.tracking.holdout import components,zone

REC=q.PACKAGE/'records/tracking_thresholds'
MAT=q.PACKAGE/'materials/tracking_thresholds'

def track_counts(gt,pred,seqs):
    false=0;false15=0;wheelcovered=0;wheelvalid=0;wheelobs=0;wheelgt=0;wheelids=0
    details=[]
    for s in seqs:
        name=s['sequence'];a=[g for g in gt if g['sequence']==name];b=[p for p in pred if p['sequence']==name]
        pairs=q.spatial.frame_matches(a,b);matched={int(p['track_id']) for g,p in pairs}
        ids=sorted({int(p['track_id']) for p in b})
        for tid in ids:
            frames=sorted(int(p['frame_id']) for p in b if int(p['track_id'])==tid);run=best=0;previous=-2
            for f in frames:run=run+1 if f==previous+1 else 1;best=max(best,run);previous=f
            isfalse=tid not in matched;false+=isfalse;false15+=isfalse and best>=15
            details.append(dict(sequence=name,track_id=tid,observations=len(frames),longest_return_run=best,no_GT_match=int(isfalse)))
        wg=[g for g in a if int(g['model_class_id'])==55];wp=[(g,p) for g,p in pairs if int(g['model_class_id'])==55]
        wheelgt+=len(wg);wheelobs+=len(wp)
        for gid in sorted({int(g['gt_track_id']) for g in wg}):
            wheelids+=1;observations=[(g,p) for g,p in wp if int(g['gt_track_id'])==gid];wheelcovered+=bool(observations);best=0
            for tid in {int(p['track_id']) for g,p in observations}:
                frames=sorted(int(g['frame_id']) for g,p in observations if int(p['track_id'])==tid);run=0;previous=-2
                for f in frames:run=run+1 if f==previous+1 else 1;best=max(best,run);previous=f
            wheelvalid+=best>=15
    return dict(false_tracks=false,false_tracks_15_frames=false15,wheelchair_GT_tracks=wheelids,wheelchair_covered_tracks=wheelcovered,wheelchair_valid_tracks_15_frames=wheelvalid,wheelchair_matched_GT=wheelobs,wheelchair_GT_boxes=wheelgt),details

def main():
    REC.mkdir(parents=True,exist_ok=True);config=q.configuration()
    config.update(series='T',seed=20261219,detection_floors=[.1,.2,.3],initialization_thresholds=[.5,.6,.7],saved_candidate_floor=.05,
        development_scope='separate parameter-defined geometry and random draws; shared visibility-condition template, no independently acquired video',
        candidate_source='GT-conditioned; no detector weights or image inference',
        response=dict(bed_block_retention=.72,wheelchair_block_retention=.55,frame_retention=.96,jitter=.02,confidence_base=.12,confidence_range=.78),
        selection='no threshold selected for deployment; original 0.10/0.60 retained')
    q.dump(REC/'configuration.json',config)
    source=q.PACKAGE/'records/tracking_diversity';latent=[];gt=[];seqs=[]
    for old in q.read(source/'latent_gt.csv'):
        if int(old['sequence'][1:])>6:continue
        g=dict(old);name='T'+old['sequence'][1:];f=int(old['frame_id']);gid=int(old['gt_track_id']);t=(f-1)/179
        u=.18+.64*t**1.2 if gid==1 else .82-.64*t**1.2
        w=round(float(old['w'])*.9);h=round(float(old['h'])*.9);x=round(u*640-w/2);y=round(float(old['gt_bottom_center_y'])+8)-h
        g.update(sequence=name,frame_id=f,gt_track_id=gid,model_class_id=int(old['model_class_id']),x=x,y=y,w=w,h=h,gt_bottom_center_x=x+w/2,gt_bottom_center_y=y+h,plane_x=(x+w/2)/640,plane_y=(y+h)/480,gt_region=zone((x+w/2)/640),visible=int(old['visible']),visibility=float(old['visibility']),timestamp_seconds=(f-1)/15)
        latent.append(g)
        if g['visible']:gt.append(g)
    for s in q.read(source/'sequence_manifest.csv')[:6]:seqs.append(dict(sequence='T'+s['sequence'][1:],condition=s['condition'],frames=180,fps=15,GT_detections=sum(g['sequence']=='T'+s['sequence'][1:] for g in gt),GT_tracks=2,geometry_source=s['sequence'],transform='width/height x0.90; bottom_y+8px; horizontal power1.2 path'))
    q.write(REC/'visible_gt.csv',gt);q.write(REC/'latent_gt.csv',latent);q.write(REC/'sequence_manifest.csv',seqs)
    rng=np.random.default_rng(config['seed']);blocks={(s['sequence'],j,k):rng.random(2) for s in seqs for j in (1,2) for k in range(9)};raw=[];draws=[]
    for g in gt:
        a,b=blocks[g['sequence'],g['gt_track_id'],(g['frame_id']-1)//20];u=rng.random();z=rng.normal(size=4)
        draws.append(dict(sequence=g['sequence'],frame_id=g['frame_id'],gt_track_id=g['gt_track_id'],keep_draw=a,score_draw=b,frame_draw=u,dx=z[0],dy=z[1],dw=z[2],dh=z[3]))
        if a>=(.72 if g['model_class_id']==21 else .55)*g['visibility'] or u>=.96:continue
        x=max(0,g['x']+z[0]*g['w']*.02);y=max(0,g['y']+z[1]*g['h']*.02);score=.12+.78*b
        # Explicit low-score continuation bands enable score-floor assessment.
        if 71<=g['frame_id']<=80:score=.15
        elif 81<=g['frame_id']<=90:score=.25
        raw.append(dict(sequence=g['sequence'],frame_id=g['frame_id'],model_class_id=g['model_class_id'],x=x,y=y,w=max(4,min(640-x,g['w']*(1+z[2]*.02))),h=max(4,min(480-y,g['h']*(1+z[3]*.02))),confidence=score))
    for si,s in enumerate(seqs):
        for j,score in enumerate((.08,.16,.26,.54,.74)):
            for f in range(31,61):raw.append(dict(sequence=s['sequence'],frame_id=f,model_class_id=55,x=12+j*58+si*2,y=12,w=42,h=30,confidence=score))
    raw.sort(key=lambda a:(a['sequence'],a['frame_id'],a['model_class_id'],a['x']))
    q.write(REC/'all_candidates.csv',raw);q.write(REC/'shared_draws.csv',draws)
    freeze=[REC/p for p in ('configuration.json','visible_gt.csv','latent_gt.csv','sequence_manifest.csv','all_candidates.csv','shared_draws.csv')]
    q.dump(REC/'pre_sweep_freeze.json',{str(p.relative_to(q.PACKAGE)):q.sha(p) for p in freeze})
    pooled=[];sequence_rows=[];classrows=[];counts=[];checks={}
    for floor in config['detection_floors']:
        filtered=[a for a in raw if a['confidence']>=floor]
        q.write(REC/f'filtered_candidates/conf_{floor:.2f}.csv',filtered)
        for init in config['initialization_thresholds']:
            name=f'C{floor:.2f}_N{init:.2f}';c=copy.deepcopy(config);c['tracker']['new_track_thresh']=init
            pred,post=q.run_tracker(c,filtered,seqs);q.write(REC/f'tracks/{name}.csv',pred)
            total,rows,cl,detail=q.evaluate(name,gt,latent,pred,seqs);extra,trackdetail=track_counts(gt,pred,seqs)
            total.update(detection_floor=floor,initialization_threshold=init,**components(gt,pred,seqs),**extra,saved_candidates=len(raw),eligible_saved_candidates=len(filtered),post_NMS_candidates=len(post));pooled.append(total);sequence_rows.extend(rows);classrows.extend(cl)
            q.dump(REC/f'evaluation/{name}.json',detail);q.write(REC/f'track_audit/{name}.csv',trackdetail)
            checks[name+'_MOTA']=bool(np.isclose(total['MOTA'],100*(1-(total['FP']+total['FN']+total['IDSW'])/len(gt))))
            checks[name+'_denominators']=total['GT_boxes']==2115 and total['GT_tracks']==12 and total['GT_switches']==24 and total['dwell_cells']==36 and extra['wheelchair_GT_tracks']==5 and extra['wheelchair_GT_boxes']==900
            checks[name+'_score_floor']=all(float(a['confidence'])>=floor for a in post)
            checks[name+'_unique_output']=len(pred)==len({(a['sequence'],a['frame_id'],a['class_id'],a['track_id']) for a in pred})
            for key in ('FP','FN','IDSW','GT_boxes','matched_GT_boxes','correct_switches'):checks[name+'_'+key+'_sum']=sum(a[key] for a in rows)==total[key]
            print(name,'IDF1',round(total['IDF1'],2),'HOTA',round(total['HOTA'],2),'false tracks',extra['false_tracks'],'valid wheel',extra['wheelchair_valid_tracks_15_frames'],flush=True)
    q.write(MAT/'tables/T1_pooled_metrics.csv',pooled);q.write(MAT/'tables/T2_sequence_metrics.csv',sequence_rows);q.write(MAT/'tables/T3_class_metrics.csv',classrows)
    for a in pooled:
        reference=next(r for r in pooled if r['detection_floor']==.1 and r['initialization_threshold']==.6)
        counts.append(dict(condition=a['model'],**{key:a[key]-reference[key] for key in ('IDF1','HOTA','FP','FN','false_tracks','wheelchair_valid_tracks_15_frames','Region_Accuracy_all_GT','correct_switches','Dwell_time_MAE_seconds')}))
    q.write(MAT/'tables/T4_differences_from_original_threshold.csv',counts)
    checks['nine_cells']=len(pooled)==9;checks['freeze_unchanged']=all(q.sha(q.PACKAGE/p)==h for p,h in json.loads((REC/'pre_sweep_freeze.json').read_text('utf-8')).items());checks['saved_below_lowest_floor']=min(a['confidence'] for a in raw)<.1
    q.dump(REC/'verification.json',dict(passed=all(checks.values()),checks=checks));assert all(checks.values()),[k for k,v in checks.items() if not v]
    print('Passed',len(checks),'checks',flush=True)

if __name__=='__main__':main()
