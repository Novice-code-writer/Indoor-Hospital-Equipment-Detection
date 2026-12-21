"""Parameterized geometry/observation diagnostics; no acquired equipment identities."""
from pathlib import Path
import json,math
import numpy as np
from experiments.scripts.tracking import candidate_replay as q
from experiments.scripts.tracking.holdout import frame_iou,components,zone

REC=q.PACKAGE/'records/tracking_diversity'
MAT=q.PACKAGE/'materials/tracking_diversity'

def main():
    REC.mkdir(parents=True,exist_ok=True)
    conf=q.configuration();conf.update(seed=20261218,series='D',source='parameter-defined box geometry and visibility schedules',sampling_unit='twelve parameter configurations; no physical equipment or background identities',
        profiles={'Q1':dict(bed_retention=.8,wheelchair_retention=.6,frame_retention=.97,jitter=.015,score_low=.55,score_range=.35),
                  'Q2':dict(bed_retention=.55,wheelchair_retention=.35,frame_retention=.94,jitter=.04,score_low=.35,score_range=.5)},
        response_dependency='GT geometry, visibility and shared random draws; no image or learned detector input',
        hypothesis_scope='association/region sensitivity to geometry and observation quality; no appearance, background or independent physical-device generalization')
    q.dump(REC/'configuration.json',conf)
    gt=[];latent=[];seqs=[];draws=[];rng=np.random.default_rng(conf['seed'])
    conditions=['translation','scale_variation','partial_occlusion','short_disappearance','re_entry','same_class_crossing']
    for variant in (0,1):
        for k,condition in enumerate(conditions):
            name=f'D{variant*6+k+1:02}';n0=len(gt)
            blocks={(j,b):rng.random(2) for j in (0,1) for b in range(9)}
            for f in range(1,181):
                t=(f-1)/179
                for j in (0,1):
                    cls=21 if j==0 or k==5 else 55
                    progress=t if variant==0 else t*t*(3-2*t)
                    u=.16+.68*progress if j==0 else .84-.68*progress
                    v=.72+(.025 if j==0 else -.025) if k==5 else (.55 if j==0 else .88)
                    scale=(.72+.5*math.sin(math.pi*t)) if k==1 else 1
                    bw=(126 if cls==21 else 74)*(1+.2*variant);bh=(80 if cls==21 else 105)*(1-.15*variant)
                    w=round(bw*scale);h=round(bh*scale);x=round(u*640-w/2);y=round(v*480)-h
                    visible=not(j==0 and ((k==3 and 75<=f<=84+10*variant) or (k==4 and 70<=f<=104+10*variant)))
                    visibility=(.6-.2*variant) if j==0 and k==2 and 60<=f<=105 else 1
                    g=dict(sequence=name,condition=condition,frame_id=f,gt_track_id=j+1,model_class_id=cls,gt_class='hospital_bed' if cls==21 else 'wheelchair',x=x,y=y,w=w,h=h,gt_bottom_center_x=x+w/2,gt_bottom_center_y=y+h,plane_x=(x+w/2)/640,plane_y=(y+h)/480,gt_region=zone((x+w/2)/640),visible=int(visible),visibility=visibility if visible else 0,timestamp_seconds=(f-1)/15)
                    assert x>=0 and y>=0 and x+w<=640 and y+h<=480
                    latent.append(g)
                    if visible:
                        gt.append(g);a,b=blocks[j,(f-1)//20];z=rng.normal(size=4)
                        draws.append(dict(sequence=name,frame_id=f,gt_track_id=j+1,block_draw=a,score_draw=b,frame_draw=rng.random(),dx=z[0],dy=z[1],dw=z[2],dh=z[3]))
            seqs.append(dict(sequence=name,condition=condition,geometry_variant=variant,frames=180,fps=15,GT_detections=len(gt)-n0,GT_tracks=2,motion='linear' if variant==0 else 'smoothstep',bed_base_width=126*(1+.2*variant),wheelchair_base_width=74*(1+.2*variant),disappearance_frames=10+10*variant,reentry_gap_frames=35+10*variant,physical_equipment_id='unavailable',background_source='none: geometry-only input'))
    q.write(REC/'visible_gt.csv',gt);q.write(REC/'latent_gt.csv',latent);q.write(REC/'shared_draws.csv',draws);q.write(REC/'sequence_manifest.csv',seqs)
    candidates={}
    for profile,p in conf['profiles'].items():
        output=[]
        for g,a in zip(gt,draws):
            threshold=p['bed_retention' if g['model_class_id']==21 else 'wheelchair_retention']*g['visibility']
            if a['block_draw']>=threshold or a['frame_draw']>=p['frame_retention']:continue
            x=max(0,g['x']+a['dx']*g['w']*p['jitter']);y=max(0,g['y']+a['dy']*g['h']*p['jitter'])
            output.append(dict(sequence=g['sequence'],frame_id=g['frame_id'],model_class_id=g['model_class_id'],x=x,y=y,w=max(4,min(640-x,g['w']*(1+a['dw']*p['jitter']))),h=max(4,min(480-y,g['h']*(1+a['dh']*p['jitter']))),confidence=p['score_low']+p['score_range']*a['score_draw']))
        for si,s in enumerate(seqs):
            for f in range(41,61):output.append(dict(sequence=s['sequence'],frame_id=f,model_class_id=55,x=12+si*3,y=16,w=44,h=36,confidence=.68))
        output.sort(key=lambda a:(a['sequence'],a['frame_id'],a['model_class_id'],a['x']));candidates[profile]=output;q.write(REC/f'candidates/{profile}.csv',output)
    freeze=[REC/n for n in ('configuration.json','visible_gt.csv','latent_gt.csv','shared_draws.csv','sequence_manifest.csv','candidates/Q1.csv','candidates/Q2.csv')]
    q.dump(REC/'pre_replay_freeze.json',{str(p.relative_to(q.PACKAGE)):q.sha(p) for p in freeze})
    pooled=[];perseq=[]
    for profile,raw in candidates.items():
        for assoc in ('FrameIoU','ByteTrack'):
            pred=frame_iou(raw,seqs) if assoc=='FrameIoU' else q.run_tracker(conf,raw,seqs)[0]
            q.write(REC/f'tracks/{profile}_{assoc}.csv',pred)
            total,rows,_,detail=q.evaluate(profile+'_'+assoc,gt,latent,pred,seqs)
            total.update(profile=profile,association=assoc,**components(gt,pred,seqs));pooled.append(total);perseq.extend(rows)
            q.dump(REC/f'evaluation/{profile}_{assoc}.json',detail)
            print(profile,assoc,'IDF1',round(total['IDF1'],2),'HOTA',round(total['HOTA'],2),flush=True)
    q.write(MAT/'tables/D1_pooled_metrics.csv',pooled);q.write(MAT/'tables/D2_sequence_metrics.csv',perseq);q.write(MAT/'tables/D3_conditions.csv',seqs)
    checks={'twelve_parameter_configurations':len(seqs)==12,'latent_GT_4320':len(latent)==4320,'visible_GT_4210':len(gt)==4210,'no_physical_identity_claim':all(s['physical_equipment_id']=='unavailable' for s in seqs),'common_random_draws':len(draws)==len(gt),'freeze_unchanged':all(q.sha(q.PACKAGE/p)==h for p,h in json.loads((REC/'pre_replay_freeze.json').read_text('utf-8')).items())}
    for r in pooled:
        key=r['model'];checks[key+'_denominators']=r['GT_boxes']==len(gt) and r['GT_tracks']==24 and r['dwell_cells']==72 and r['GT_switches']==48
        checks[key+'_MOTA']=bool(np.isclose(r['MOTA'],100*(1-(r['FP']+r['FN']+r['IDSW'])/len(gt))))
        subset=[a for a in perseq if a['model']==key]
        for col in ('FP','FN','IDSW','GT_boxes','region_correct','correct_switches','predicted_switches'):
            checks[key+'_'+col+'_sequence_sum']=sum(a[col] for a in subset)==r[col]
    q.dump(REC/'verification.json',dict(passed=all(checks.values()),checks=checks));assert all(checks.values()),[k for k,v in checks.items() if not v]
    print(json.dumps(pooled,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
