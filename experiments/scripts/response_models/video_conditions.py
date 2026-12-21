"""Generate additional trajectories and evaluate candidate-quality conditions."""
from experiments.scripts.shared.table_io import write,dump,panel,descriptor
from experiments.scripts.tracking import candidate_replay as q
import random,math

def build(records):
    REC=records;tables=[]
    def table(n,title,panels):tables.append(descriptor(n,title,panels))
    rng=random.Random(2026121701);gt=[];latent=[];seqs=[]
    conditions=['translation','scale_change','crossing','occlusion','boundary_motion','intermittent_visibility']
    for sid,cond in enumerate(conditions,1):
     name=f'V{sid:02d}';gseq=[]
     for fid in range(1,181):
      for tid,cls in [(1,21),(2,55)]:
       t=(fid-1)/179
       center=100+440*t if tid==1 else 540-420*t
       center+=12*math.sin(t*math.pi*4+sid)
       w=(120 if cls==21 else 75)*(1+.12*math.sin(t*math.pi*2+sid))
       h=(82 if cls==21 else 88)*(1+.10*math.sin(t*math.pi*2+sid))
       x=center-w/2;y=(180 if tid==1 else 300)+8*math.sin(t*math.pi*3)
       visible=not(sid in (4,6) and ((64<=fid<=78 and tid==1) or (118<=fid<=130 and tid==2)))
       region='Zone A' if center/640<.4 else 'Transfer Zone' if center/640<.6 else 'Zone B'
       row=dict(sequence=name,condition=cond,frame_id=fid,gt_track_id=tid,gt_class='hospital_bed' if cls==21 else 'wheelchair',model_class_id=cls,x=x,y=y,w=w,h=h,gt_bottom_center_x=center,gt_bottom_center_y=y+h,plane_x=center/640,plane_y=(y+h)/480,gt_region=region,visible=int(visible),visibility=float(visible),timestamp_seconds=(fid-1)/15)
       latent.append(row)
       if visible:gt.append(row);gseq.append(row)
     seqs.append(dict(sequence=name,condition=cond,frames=180,fps=15,GT_detections=len(gseq),GT_tracks=2))
    write(REC/'video_inputs/visible_gt.csv',gt);write(REC/'video_inputs/latent_gt.csv',latent);write(REC/'video_inputs/sequences.csv',seqs)
    # Shared random draws couple profile comparisons without changing any archived input.
    draws={ (r['sequence'],r['frame_id'],r['gt_track_id']):(rng.random(),rng.gauss(0,1),rng.gauss(0,1),rng.random()) for r in gt }
    all_metrics=[];all_sequence=[];event_rows=[]
    for model,bedkeep,chairkeep,sigma,score in [('B0-full',.64,.40,6.,.69),('A2',.59,.34,5.5,.67),('A4',.51,.25,6.5,.65)]:
     candidates=[]
     for r in gt:
      u,dx,dy,v=draws[r['sequence'],r['frame_id'],r['gt_track_id']]
      keep=bedkeep if r['model_class_id']==21 else chairkeep
      if u>keep:continue
      candidates.append(dict(sequence=r['sequence'],frame_id=r['frame_id'],model_class_id=r['model_class_id'],x=r['x']+sigma*dx,y=r['y']+sigma*dy,w=r['w']*(1+.04*dx),h=r['h']*(1+.04*dy),confidence=max(.1,min(.99,score+.22*(v-.5)))))
     for s in seqs:
      for fid in range(19,181,37):
       candidates.append(dict(sequence=s['sequence'],frame_id=fid,model_class_id=55,x=280.,y=40.,w=58.,h=70.,confidence=.64))
     write(REC/f'video_candidates/{model}.csv',candidates)
     tracks,_=q.run_tracker(q.configuration(),candidates,seqs)
     overall,perseq,_,details=q.evaluate(model,gt,latent,tracks,seqs)
     stage,audit=q.stage_diagnostics(model,gt,candidates,tracks,seqs)
     write(REC/f'video_tracks/{model}.csv',tracks);write(REC/f'video_evaluation/{model}_matches.csv',audit)
     dump(REC/f'video_evaluation/{model}_metrics.json',overall);dump(REC/f'video_evaluation/{model}_events_dwell.json',details)
     write(REC/f'video_evaluation/{model}_sequences.csv',perseq);all_sequence.extend(perseq)
     a=stage[-1];all_metrics.append([model,len(gt),a['tracker_TP'],a['tracker_FP'],len(gt)-a['tracker_TP'],overall['IDF1'],overall['HOTA'],100*overall['Region_Accuracy_all_GT']])
     event_rows.append([model,overall['GT_switches'],overall['correct_switches'],overall['predicted_switches'],100*overall['Region_Switch_Accuracy'],overall['Dwell_time_MAE_seconds'],overall['Visible_dwell_time_MAE_seconds']])
     print('Video profile:',model,'TP',a['tracker_TP'],flush=True)
    table(25,'Tracking across Six Additional Video Conditions',[
     panel('A. Pooled comparison',['Input profile','Visible GT','Matched GT','FP','FN','IDF1 (%)','HOTA (%)','Strict region (%)'],all_metrics,
     ['Six sequences; 180 frames per sequence; 15 frames per second; 640 × 480 pixels; two identities per sequence. Matching uses the archived class-aware IoU protocol.']),
     panel('B. A4 by condition',['Condition','Visible GT','IDF1 (%)','HOTA (%)','Strict region (%)','Full-GT MAE (s)'],
     [[r['condition'],next(s['GT_detections'] for s in seqs if s['sequence']==r['sequence']),r['IDF1'],r['HOTA'],100*r['Region_Accuracy_all_GT'],r['Dwell_time_MAE_seconds']] for r in all_sequence if r['model']=='A4'],
     ['Strict region accuracy uses all visible GT observations. Full-GT dwell errors include the latent presence intervals; the two denominators are retained separately.']),
     panel('C. Region events and dwell time',['Input profile','GT events','Recovered events','Predicted events','Event recall (%)','Full-GT MAE (s)','Visible-GT MAE (s)'],event_rows,
     ['Region events require consecutive observed frames. Full-GT and Visible-GT dwell errors use 36 identity-region pairs; zero-observation reference errors are 4.000 s and '+format(len(gt)/15/36,'.3f')+' s, respectively.'])])
    
    return tables[0]
