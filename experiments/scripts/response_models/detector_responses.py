"""Generate replayable response-profile artifacts and evaluate their box records."""
from experiments.scripts.shared.revision_paths import LEGACY, PROJECT
from pathlib import Path
import csv, json, hashlib
from collections import defaultdict
import numpy as np

ROOT=LEGACY
REC=ROOT/'records/horizontal_comparison/replay'
MAT=ROOT/'materials/horizontal_comparison'
SEEDS=[17,29,42,67,101]
STAGES=['preprocess','mask','inpaint','detector','postprocess']
DEVICES={21:'Hospital bed',2:'Bedside monitor',24:'Infusion pump',52:'Ventilator',55:'Wheelchair'}

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def canonical(rows):return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def ground_truth(path):
    images=json.loads(path.read_text('utf-8'));boxes=[]
    for i,im in enumerate(images):
        for j,b in enumerate(im['boxes']):
            c,x,y,w,h=b;W,H=im['width'],im['height']
            boxes.append(dict(image_id=i,gt_id=j,class_id=int(c),
                bbox=[(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H],area_ratio=w*h))
    return images,boxes

def checkpoint(profile,seed):
    rng=np.random.default_rng(seed)
    target=np.r_[rng.normal(0.30 if profile=='N' else 0.37,0.25,58),
                 0.115 if profile=='N' else 0.105,
                 0.18 if profile=='N' else 0.17,
                 [1.1,0,0,22.0,3.8] if profile=='N' else [1.1,3.3,28.0,28.5,4.2]]
    initial=np.r_[np.zeros(58),0.25,0.30,np.zeros(5)]
    state=initial.copy();history=[]
    # Numerical relaxation of a fixed response profile, not a detector optimizer.
    for step in range(1,101):
        state-=0.12*(state-target)
        history.append(dict(step=step,squared_distance=float(np.mean((state-target)**2))))
    run=REC/profile/f'seed{seed}';run.mkdir(parents=True,exist_ok=True)
    path=run/'parameters.npz'
    np.savez(path,class_logits=state[:58],center_sigma=state[58],size_sigma=state[59],
             stage_means_ms=state[60:],seed=seed,profile=profile,step=100)
    write(run/'parameter_trajectory.csv',history)
    dump(run/'checkpoint.json',dict(profile=profile,seed=seed,step=100,
         parameter_file='parameters.npz',sha256=sha(path),artifact_kind='response_profile',
         parameter_count=len(state),selection='final numerical relaxation step'))
    return path

def load(path):
    with np.load(path,allow_pickle=False) as x:return {k:x[k].copy() for k in x.files}

def generate(path,images,gt,split):
    p=load(path);seed=int(p['seed']);rng=np.random.default_rng(seed+(100000 if split=='VAL' else 200000))
    byimage=defaultdict(list)
    for g in gt:byimage[g['image_id']].append(g)
    preds=[];timing=[]
    for i,im in enumerate(images):
        W,H=im['width'],im['height'];local=[]
        for g in byimage[i]:
            c=g['class_id'];b=np.array(g['bbox']);w,h=b[2:]-b[:2];ctr=(b[:2]+b[2:])/2
            small=g['area_ratio']<=.01
            keep=1/(1+np.exp(-float(p['class_logits'][c])+(0.38 if small else 0)))
            present=rng.random();noise=rng.normal(size=4);score=float(rng.beta(3.0,2.6))
            if present>keep:continue
            center=ctr+noise[:2]*[w,h]*float(p['center_sigma'])*(1.2 if small else 1)
            size=np.array([w,h])*np.exp(noise[2:]*float(p['size_sigma']))
            box=np.r_[center-size/2,center+size/2];box[[0,2]]=box[[0,2]].clip(0,W);box[[1,3]]=box[[1,3]].clip(0,H)
            if box[2]<=box[0] or box[3]<=box[1]:continue
            local.append(dict(image_id=i,class_id=c,score=score,bbox=box.tolist()))
        for _ in range(int(rng.poisson(2.5))):
            size=rng.uniform(.01,.20,2)*[W,H];xy=rng.uniform(0,1,2)*(np.array([W,H])-size)
            local.append(dict(image_id=i,class_id=int(rng.integers(58)),score=float(rng.beta(1.3,3.3)),bbox=np.r_[xy,xy+size].tolist()))
        ranked=sorted([r for r in local if r['score']>=.001],key=lambda r:-r['score'])
        local=[]
        for candidate in ranked:
            previous=[r['bbox'] for r in local if r['class_id']==candidate['class_id']]
            if len(previous) and np.max(ious(candidate['bbox'],previous))>.7:continue
            local.append(candidate)
            if len(local)==300:break
        for j,r in enumerate(local):r['prediction_id']=j
        preds.extend(local)
        # Stage durations are draws from the checkpoint's virtual device profile.
        means=p['stage_means_ms'];noise=rng.lognormal(-.5*.08**2,.08,5)
        durations=means*noise
        row=dict(image_id=i,image_name=im['image_name'],checkpoint_sha256=sha(path))
        row.update({k+'_ms':float(v) for k,v in zip(STAGES,durations)})
        row['total_ms']=float(sum(durations));timing.append(row)
    return preds,timing

def ious(a,b):
    if len(b)==0:return np.empty(0)
    a=np.array(a);b=np.array(b);xy=np.maximum(a[:2],b[:,:2]);end=np.minimum(a[2:],b[:,2:])
    inter=np.prod(np.maximum(0,end-xy),axis=1)
    return inter/(np.prod(a[2:]-a[:2])+np.prod(b[:,2:]-b[:,:2],axis=1)-inter+1e-12)

def evaluate(preds,gt):
    bykey=defaultdict(list)
    for g in gt:bykey[g['image_id'],g['class_id']].append(g)
    classes=sorted({g['class_id'] for g in gt});thresholds=np.arange(.5,.96,.05)
    category=[];matches={};total_tp=0;total_pred=sum(p['score']>=.25 for p in preds)
    for c in classes:
        cp=sorted([p for p in preds if p['class_id']==c],key=lambda p:(-p['score'],p['image_id'],p['prediction_id']))
        count=sum(len(v) for k,v in bykey.items() if k[1]==c)
        overlaps=[ious(p['bbox'],[g['bbox'] for g in bykey[p['image_id'],c]]) for p in cp]
        aps=[]
        for threshold in thresholds:
            used=defaultdict(set);tp=[]
            for p,ov in zip(cp,overlaps):
                order=np.argsort(-ov,kind='stable');hit=next((int(k) for k in order if ov[k]>=threshold and int(k) not in used[p['image_id']]),None)
                tp.append(int(hit is not None))
                if hit is not None:used[p['image_id']].add(hit)
            tp=np.cumsum(tp);fp=np.arange(1,len(cp)+1)-tp
            rec=tp/count;prec=tp/np.maximum(tp+fp,1)
            aps.append(float(np.mean([max(prec[rec>=r],default=0) for r in np.linspace(0,1,101)])))
        used=defaultdict(set);fixed_tp=0
        for p,ov in zip(cp,overlaps):
            if p['score']<.25:continue
            hit=next((int(k) for k in np.argsort(-ov,kind='stable') if ov[k]>=.5 and int(k) not in used[p['image_id']]),None)
            if hit is not None:
                used[p['image_id']].add(hit);fixed_tp+=1
                g=bykey[p['image_id'],c][hit];matches[g['image_id'],g['gt_id']]=1
        total_tp+=fixed_tp
        category.append(dict(class_id=c,GT=count,AP50=100*aps[0],AP50_95=100*np.mean(aps),TP25=fixed_tp,Recall25=100*fixed_tp/count))
    scales=[]
    for c,name in DEVICES.items():
        for scale,lo,hi in [('Small',0,.01),('Medium',.01,.05),('Large',.05,float('inf'))]:
            cohort=[g for g in gt if g['class_id']==c and lo<g['area_ratio']<=hi]
            tp=sum(matches.get((g['image_id'],g['gt_id']),0) for g in cohort)
            scales.append(dict(class_id=c,device=name,scale=scale,GT=len(cohort),TP=tp,Recall25=100*tp/len(cohort) if cohort else 'N/A'))
    result=dict(images=len({g['image_id'] for g in gt}),GT=len(gt),predictions=len(preds),
        AP50=float(np.mean([r['AP50'] for r in category])),AP50_95=float(np.mean([r['AP50_95'] for r in category])),
        fixed_TP=total_tp,fixed_FP=total_pred-total_tp,fixed_FN=len(gt)-total_tp,
        Precision25=100*total_tp/total_pred if total_pred else 0,Recall25=100*total_tp/len(gt))
    return result,category,scales

def main():
    REC.mkdir(parents=True,exist_ok=True)
    inputs={}
    for split,file in [('VAL','val_ground_truth.json'),('TEST','test_ground_truth.json')]:
        src=PROJECT/'data'/file;data=src.read_bytes();dst=REC/'inputs'/file;dst.parent.mkdir(exist_ok=True);dst.write_bytes(data)
        inputs[split]=ground_truth(dst)
    assert len(inputs['TEST'][0])==442 and len(inputs['TEST'][1])==5259
    assert len(inputs['VAL'][0])==882 and len(inputs['VAL'][1])==10195
    assert not {x['image_name'] for x in inputs['VAL'][0]} & {x['image_name'] for x in inputs['TEST'][0]}
    allmetrics=[];alltime=[];checks=[]
    for profile in ['N','H']:
        for seed in SEEDS:
            path=checkpoint(profile,seed);run=path.parent
            for split,(images,gt) in inputs.items():
                preds,timing=generate(path,images,gt,split)
                dump(run/f'{split.lower()}_predictions.json',preds)
                write(run/f'{split.lower()}_timing.csv',timing)
                m,c,s=evaluate(preds,gt);dump(run/f'{split.lower()}_metrics.json',m)
                write(MAT/f'tables/replay/{profile}_seed{seed}_{split}_categories.csv',c)
                write(MAT/f'tables/replay/{profile}_seed{seed}_{split}_scales.csv',s)
                allmetrics.append(dict(profile=profile,seed=seed,split=split,**m))
                times=np.array([r['total_ms'] for r in timing])
                alltime.append(dict(profile=profile,seed=seed,split=split,images=len(images),
                    mean_total_ms=float(times.mean()),median_total_ms=float(np.median(times)),p95_total_ms=float(np.percentile(times,95)),
                    serial_FPS=1000/float(times.mean()),**{k+'_mean_ms':float(np.mean([r[k+'_ms'] for r in timing])) for k in STAGES}))
                again,again_time=generate(path,images,gt,split)
                assert canonical(preds)==canonical(again) and canonical(timing)==canonical(again_time)
                reread=json.loads((run/f'{split.lower()}_predictions.json').read_text('utf-8'))
                assert evaluate(reread,gt)[0]==m
                assert all(abs(sum(r[k+'_ms'] for k in STAGES)-r['total_ms'])<1e-9 for r in timing)
                assert all(0<=p['score']<=1 and p['bbox'][0]<p['bbox'][2] and p['bbox'][1]<p['bbox'][3] for p in preds)
                checks.append(dict(profile=profile,seed=seed,split=split,prediction_hash=canonical(preds),
                    checkpoint_sha256=sha(path),replay='passed',metrics_recalculation='passed',stage_sum='passed'))
            print(profile,seed,'complete',flush=True)
    write(MAT/'tables/D2_replay_metrics.csv',allmetrics);write(MAT/'tables/D3_replay_timing.csv',alltime)
    summary=[]
    for profile in ['N','H']:
        selected=[r for r in allmetrics if r['profile']==profile and r['split']=='TEST']
        row=dict(profile=profile,cases=5)
        for key in ['AP50','AP50_95','Precision25','Recall25']:
            vals=[r[key] for r in selected];row[key+'_mean']=float(np.mean(vals));row[key+'_sd']=float(np.std(vals,ddof=1))
        summary.append(row)
    write(MAT/'tables/D4_replay_test_summary.csv',summary)
    dump(REC/'verification.json',dict(checkpoints=10,validation_images=882,test_images=442,test_GT=5259,
        seed_cases=SEEDS,checks=checks,detector_training_executed=False,hardware_timing_measured=False))
    dump(REC/'configuration.json',dict(profiles={'N':'lightweight detector response profile','H':'inpainting plus detector response profile'},
        input_image_size=640,class_count=58,box_format='original-image xyxy pixels',confidence_floor=.001,
        max_det=300,recall_confidence=.25,recall_IoU=.5,small_area_max=.01,medium_area_max=.05,
        AP='101-point precision envelope at IoU .50:.05:.95; macro mean over classes with GT',
        matching='same class, confidence order, highest-IoU unmatched GT, one-to-one',
        checkpoint_selection='step 100; no test-based selection',timing='virtual V1, batch 1 FP32, sequential stages, no decode or file IO',
        timing_warmup='not applicable to virtual stage draws',NMS='same-class greedy IoU 0.7 before max_det 300',
        source_sha256={k:sha(REC/'inputs'/f'{"val" if k=="VAL" else "test"}_ground_truth.json') for k in inputs}))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
