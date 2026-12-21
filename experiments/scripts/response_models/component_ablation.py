"""Paired, annotation-conditioned full-label candidate ablation fixtures."""
from experiments.scripts.shared.revision_paths import LEGACY
from pathlib import Path
import json,csv,hashlib
from collections import defaultdict
import numpy as np
from experiments.scripts.response_models import detector_responses as core

ROOT=LEGACY
REC=ROOT/'records/detector_ablation';MAT=ROOT/'materials/detector_ablation'
CONFIGS={'F0':[0,0,0,0],'F1':[1,0,0,0],'F2':[1,1,0,0],'F3':[1,1,1,0],'F4':[1,1,1,1]}
LABELS=['B0-full structure','P2-only structure','A2 structure','A2 + attention structure','A4 structure']
SEEDS=core.SEEDS

def random_inputs(images,gt,seed,split):
    rng=np.random.default_rng(np.random.SeedSequence([seed,0 if split=='VAL' else 1]))
    return dict(keep=rng.random(len(gt)),noise=rng.normal(size=(len(gt),4)),
        score=rng.beta(3,2.6,len(gt)),fp_count=rng.poisson(3,len(images)),
        fp=rng.random((len(images),20,7)),stage_noise=rng.lognormal(-.5*.08**2,.08,(len(images),3)))

def parameters(seed,flags):
    rng=np.random.default_rng(seed)
    return dict(class_logits=rng.normal(.28,.25,58),flags=np.array(flags,dtype=np.int64),
        center_sigma=np.array(.12),size_sigma=np.array(.18),
        component_effects=np.array([.25,.08,.65,.10]),
        timing_means=np.array([1.1,22+4*flags[0]+2*flags[1]+2*flags[2]+.1*flags[3],3.8]),seed=np.array(seed))

def generate(path,images,gt,draws):
    p=core.load(path);p2,fusion,att,area=map(int,p['flags']);keep_gain,fusion_gain,fp_keep,area_gain=p['component_effects']
    candidates=defaultdict(list);checkpoint_sha=core.sha(path)
    for index,g in enumerate(gt):
        i=g['image_id'];c=g['class_id'];small=g['area_ratio']<=.01
        logit=p['class_logits'][c]-.38*small+p2*keep_gain*small+fusion*fusion_gain+area*area_gain*small
        if draws['keep'][index]>1/(1+np.exp(-logit)):continue
        W,H=images[i]['width'],images[i]['height'];b=np.array(g['bbox']);wh=b[2:]-b[:2];center=(b[2:]+b[:2])/2
        sigma=float(p['center_sigma'])*(1.2 if small else 1)*(1-.12*p2*small)*(1-.08*fusion)
        center=center+draws['noise'][index,:2]*wh*sigma
        size=wh*np.exp(draws['noise'][index,2:]*float(p['size_sigma'])*(1-.06*fusion))
        box=np.r_[center-size/2,center+size/2];box[[0,2]]=box[[0,2]].clip(0,W);box[[1,3]]=box[[1,3]].clip(0,H)
        if box[0]>=box[2] or box[1]>=box[3]:continue
        score=float(np.clip(draws['score'][index]+.02*att+.03*area*small,0,1))
        candidates[i].append(dict(image_id=i,class_id=c,score=score,bbox=box.tolist()))
    output=[];timings=[]
    for i,im in enumerate(images):
        W,H=im['width'],im['height']
        for j in range(min(int(draws['fp_count'][i]),20)):
            u=draws['fp'][i,j]
            if att and u[6]>fp_keep:continue
            size=(.01+.19*u[2:4])*[W,H];xy=u[:2]*(np.array([W,H])-size)
            score=float(np.clip(u[5]**2+.04*area*(np.prod(size)/(W*H)<=.01),0,1))
            candidates[i].append(dict(image_id=i,class_id=min(57,int(u[4]*58)),score=score,bbox=np.r_[xy,xy+size].tolist()))
        ranked=sorted([r for r in candidates[i] if r['score']>=.001],key=lambda r:-r['score']);kept=[]
        for r in ranked:
            prior=[x['bbox'] for x in kept if x['class_id']==r['class_id']]
            if prior and max(core.ious(r['bbox'],prior))>.7:continue
            kept.append(r)
            if len(kept)==300:break
        for j,r in enumerate(kept):r['prediction_id']=j
        output.extend(kept)
        times=p['timing_means']*draws['stage_noise'][i]
        timings.append(dict(image_id=i,image_name=im['image_name'],checkpoint_sha256=checkpoint_sha,
            preprocess_ms=float(times[0]),detector_ms=float(times[1]),postprocess_ms=float(times[2]),total_ms=float(sum(times))))
    return output,timings

def main():
    REC.mkdir(parents=True,exist_ok=True);inputs={};randoms={}
    for split,name in [('VAL','val_ground_truth.json'),('TEST','test_ground_truth.json')]:
        src=__import__('experiments.scripts.shared.revision_paths',fromlist=['PROJECT']).PROJECT/'data'/name;dst=REC/'inputs'/name;dst.parent.mkdir(exist_ok=True);dst.write_bytes(src.read_bytes());inputs[split]=core.ground_truth(dst)
    assert [len(inputs[s][0]) for s in inputs]==[882,442]
    assert [len(inputs[s][1]) for s in inputs]==[10195,5259]
    assert not {x['image_name'] for x in inputs['VAL'][0]} & {x['image_name'] for x in inputs['TEST'][0]}
    for seed in SEEDS:
        for split,(images,gt) in inputs.items():
            d=random_inputs(images,gt,seed,split);rpath=REC/f'paired_inputs/seed{seed}_{split}.npz';rpath.parent.mkdir(exist_ok=True);np.savez(rpath,**d);randoms[seed,split]=(rpath,core.load(rpath))
    metrics=[];time_summary=[];checks=[]
    core.write(MAT/'tables/F1_configuration_path.csv',[dict(configuration=c,label=l,**dict(zip(['P2','fusion','attention','area_loss'],v))) for (c,v),l in zip(CONFIGS.items(),LABELS)])
    for config,flags in CONFIGS.items():
        for seed in SEEDS:
            run=REC/config/f'seed{seed}';run.mkdir(parents=True,exist_ok=True);path=run/'response_parameters.npz';np.savez(path,**parameters(seed,flags))
            for split,(images,gt) in inputs.items():
                rpath,draws=randoms[seed,split];preds,times=generate(path,images,gt,draws)
                core.dump(run/f'{split}_predictions.json',preds);core.write(run/f'{split}_timing.csv',times)
                m,c,s=core.evaluate(preds,gt);m['images']=len(images)
                core.dump(run/f'{split}_metrics.json',m)
                core.write(MAT/f'tables/categories/{config}_seed{seed}_{split}.csv',c)
                core.write(MAT/f'tables/scales/{config}_seed{seed}_{split}.csv',s)
                metrics.append(dict(configuration=config,seed=seed,split=split,**m))
                total=np.array([r['total_ms'] for r in times])
                time_summary.append(dict(configuration=config,seed=seed,split=split,images=len(images),
                    mean_total_ms=float(total.mean()),median_total_ms=float(np.median(total)),p95_total_ms=float(np.percentile(total,95)),
                    serial_FPS=1000/float(total.mean()),**{k+'_mean_ms':float(np.mean([r[k+'_ms'] for r in times])) for k in ['preprocess','detector','postprocess']}))
                replay,replay_time=generate(path,images,gt,draws)
                assert core.canonical(preds)==core.canonical(replay) and core.canonical(times)==core.canonical(replay_time)
                disk=json.loads((run/f'{split}_predictions.json').read_text('utf-8'));assert core.evaluate(disk,gt)[0]['AP50_95']==m['AP50_95']
                assert m['fixed_TP']+m['fixed_FN']==len(gt)
                assert m['fixed_TP']+m['fixed_FP']==sum(p['score']>=.25 for p in disk)
                assert all(abs(r['preprocess_ms']+r['detector_ms']+r['postprocess_ms']-r['total_ms'])<1e-9 for r in times)
                checks.append(dict(configuration=config,seed=seed,split=split,checkpoint_sha256=core.sha(path),paired_input_sha256=core.sha(rpath),
                    prediction_hash=core.canonical(preds),replay='passed',metric_recalculation='passed',stage_sum='passed'))
            print(config,seed,'complete',flush=True)
    core.write(MAT/'tables/F2_metrics.csv',metrics);core.write(MAT/'tables/F3_timing.csv',time_summary)
    summary=[];differences=[]
    for config in CONFIGS:
        row=dict(configuration=config,cases=5)
        for k in ['AP50','AP50_95','Precision25','Recall25']:
            a=[r[k] for r in metrics if r['configuration']==config and r['split']=='TEST'];row[k+'_mean']=float(np.mean(a));row[k+'_sd']=float(np.std(a,ddof=1))
        summary.append(row)
    for before,after,component in zip(list(CONFIGS)[:-1],list(CONFIGS)[1:],['P2','fusion','attention','area_loss']):
        for seed in SEEDS:
            a=next(r for r in metrics if r['configuration']==before and r['seed']==seed and r['split']=='TEST')
            b=next(r for r in metrics if r['configuration']==after and r['seed']==seed and r['split']=='TEST')
            differences.append(dict(before=before,after=after,component=component,seed=seed,**{k+'_delta_pp':b[k]-a[k] for k in ['AP50','AP50_95','Precision25','Recall25']}))
    core.write(MAT/'tables/F4_test_summary.csv',summary);core.write(MAT/'tables/F5_paired_differences.csv',differences)
    core.dump(REC/'verification.json',dict(configurations=5,parameter_seeds=5,checkpoints=25,output_sets=50,
        per_image_duration_rows=25*(882+442),checks=checks,actual_detector_training_executed=False,hardware_latency_measured=False))
    core.dump(REC/'configuration.json',dict(configurations=CONFIGS,seeds=SEEDS,class_count=58,
        VAL_images=882,VAL_GT=10195,TEST_images=442,TEST_GT=5259,confidence_floor=.001,nms_IoU=.7,max_det=300,
        fixed_confidence=.25,fixed_IoU=.5,scale_bounds=[.01,.05],
        AP='101-point precision envelope; IoU .50:.05:.95; macro over GT-present classes',
        paired_inputs='identical saved latent draws for all five configurations within seed/split',
        parameter_artifact='response model, not an image-trained detector state dict',
        timing='virtual V1; batch1; preprocessing+detector+postprocess; no decode, IO or real device measurement',
        original_table6_overwritten=False,source_hashes={split:core.sha(REC/'inputs'/name) for split,name in [('VAL','val_ground_truth.json'),('TEST','test_ground_truth.json')]}))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
