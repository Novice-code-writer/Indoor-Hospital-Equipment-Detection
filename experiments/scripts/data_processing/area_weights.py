"""Annotation-geometry replay of area weights; no detector optimization."""
from pathlib import Path
from collections import defaultdict
import json,copy
import numpy as np
from experiments.scripts.tracking import candidate_replay as q

REC=q.PACKAGE/'records/area_weight_distribution'
MAT=q.PACKAGE/'materials/area_weight_distribution'
SEEDS=[17,29,42,67,101]
EPS=1e-6

def weights(areas):
    a=np.asarray(areas,float)
    if not len(a):return a
    mean=a.mean();return 1+np.maximum(mean-a,0)/(mean+EPS)

def transformed(pool,ids,on,scale,dx,dy,flip):
    boxes=[];info=[]
    for slot,sid in enumerate(ids if on else ids[:1]):
        for r in pool[sid]:
            a=np.array([float(r[k]) for k in ('x1','y1','x2','y2')])
            if on:a=a*.5+np.array([slot%2*320,slot//2*320]*2)
            a=a*scale+np.array([320*(1-scale)+dx,320*(1-scale)+dy]*2)
            if flip:a[[0,2]]=640-a[[2,0]]
            boxes.append(a);info.append((slot,sid,int(r['gt_id'])))
    full=np.asarray(boxes);clipped=np.clip(full,0,640);wh=np.maximum(clipped[:,2:]-clipped[:,:2],0);visibility=wh.prod(1)/np.maximum((full[:,2:]-full[:,:2]).prod(1),1e-12)
    keep=(visibility>=.6)&(wh.min(1)>=4)
    retained=[(i,clipped[j],float(visibility[j])) for j,i in enumerate(info) if keep[j]]
    areas=[(b[2]-b[0])*(b[3]-b[1])/(640*640) for i,b,v in retained];w=weights(areas)
    return [dict(slot=i[0],source_id=i[1],gt_id=i[2],area_ratio=areas[j],mean_area_ratio=float(np.mean(areas)),area_weight=float(w[j]),visible_fraction=v) for j,(i,b,v) in enumerate(retained)]

def stats(name,targets,batches):
    w=np.asarray([a['area_weight'] for a in targets]);areas=np.asarray([a['area_ratio'] for a in targets]);n=np.asarray([a['valid_targets'] for a in batches])
    return dict(condition=name,batches=len(batches),valid_GT=len(targets),empty_batches=int((n==0).sum()),single_target_batches=int((n==1).sum()),single_target_batch_pct=100*float((n==1).mean()),mean_valid_GT=float(n.mean()),
        unit_weight_pct=100*float(np.isclose(w,1,atol=1e-12,rtol=0).mean()),weighted_target_pct=100*float((w>1+1e-12).mean()),mean_weight=float(w.mean()),weight_p05=float(np.quantile(w,.05)),weight_p50=float(np.quantile(w,.5)),weight_p95=float(np.quantile(w,.95)),mean_area=float(areas.mean()),median_area=float(np.median(areas)))

def main():
    src=q.PACKAGE/'records/augmentation_control/inputs/source_boxes.csv';original=q.read(src);pool={}
    for sid in range(32):
        available=[a for a in original if int(a['source_id'])==sid];pool[sid]=available[:1+sid%8]
    q.write(REC/'inputs/source_boxes.csv',[dict(a,selected_target_count=len(pool[sid])) for sid in pool for a in pool[sid]])
    model=q.PROJECT/'experiments/scripts/hospital_models.py'
    config=dict(seeds=SEEDS,epochs=100,batch_images=1,outputs_per_epoch=32,mosaic_on_epochs=[1,90],mosaic_off_epochs=[91,100],gain=1,epsilon=EPS,
        source_policy='32 existing annotation-geometry sources; retain first 1+source_id%8 labels to span target counts1..8; no new source images',
        augmentation='fixed four 320x320 tiles on640x640; single-source full canvas when off; scale uniform0.5..1.5; translate each axis±64px; flip0.5; clip; retain visibility>=0.6 and minimum side>=4px',
        paired='32 anchors x4 draws x5 seeds; common anchor and affine draws; Mosaic adds three distinct companion sources; compare common retained anchor identities',
        precision='float64 geometry/formula evaluation',scope='annotation geometry and weight rule; no detector optimization, learned gradients or empirical training instrumentation')
    q.dump(REC/'configuration.json',config);q.dump(REC/'source_hashes.json',{str(src.relative_to(q.PROJECT)):q.sha(src),str(model.relative_to(q.PROJECT)):q.sha(model)})
    targets=[];batches=[];paired=[];pairplans=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for epoch in range(1,101):
            order=rng.permutation(32)
            for step,anchor in enumerate(order):
                ids=[int(anchor)]+rng.choice([i for i in range(32) if i!=anchor],3,replace=False).tolist();scale=float(rng.uniform(.5,1.5));dx=float(rng.uniform(-64,64));dy=float(rng.uniform(-64,64));flip=bool(rng.random()<.5);on=epoch<=90
                rows=transformed(pool,ids,on,scale,dx,dy,flip)
                batches.append(dict(seed=seed,epoch=epoch,step=step,mosaic_on=int(on),anchor_source=int(anchor),source_ids=';'.join(map(str,ids if on else ids[:1])),scale=scale,dx=dx,dy=dy,flip=int(flip),valid_targets=len(rows)))
                targets.extend(dict(seed=seed,epoch=epoch,step=step,mosaic_on=int(on),**a) for a in rows)
        # Separate random stream, independent of the 100-epoch schedule.
        rng=np.random.default_rng(seed+20261220)
        for anchor in range(32):
            for draw in range(4):
                ids=[anchor]+rng.choice([i for i in range(32) if i!=anchor],3,replace=False).tolist();scale=float(rng.uniform(.5,1.5));dx=float(rng.uniform(-64,64));dy=float(rng.uniform(-64,64));flip=bool(rng.random()<.5)
                views={on:transformed(pool,ids,on,scale,dx,dy,flip) for on in (False,True)}
                maps={on:{a['gt_id']:a for a in rows if a['slot']==0} for on,rows in views.items()};common=set(maps[False])&set(maps[True])
                pairplans.append(dict(seed=seed,anchor_source=anchor,draw=draw,source_ids=';'.join(map(str,ids)),scale=scale,dx=dx,dy=dy,flip=int(flip),on_valid_GT=len(views[True]),off_valid_GT=len(views[False]),common_anchor_GT=len(common)))
                for gid in sorted(common):
                    a=maps[False][gid];b=maps[True][gid]
                    paired.append(dict(seed=seed,anchor_source=anchor,draw=draw,gt_id=gid,off_area=a['area_ratio'],on_area=b['area_ratio'],off_mean=a['mean_area_ratio'],on_mean=b['mean_area_ratio'],off_weight=a['area_weight'],on_weight=b['area_weight'],weight_difference=b['area_weight']-a['area_weight']))
        print('Completed seed',seed,flush=True)
    q.write(REC/'replay/batches.csv',batches);q.write(REC/'replay/target_weights.csv',targets);q.write(REC/'paired/parameters.csv',pairplans);q.write(REC/'paired/common_anchor_weights.csv',paired)
    summaries=[];epochstats=[]
    byepoch=defaultdict(list);bb=defaultdict(list)
    for a in targets:byepoch[a['seed'],a['epoch']].append(a)
    for a in batches:bb[a['seed'],a['epoch']].append(a)
    for key,rows in byepoch.items():epochstats.append(dict(seed=key[0],epoch=key[1],**stats('on' if key[1]<=90 else 'off',rows,bb[key])))
    for name,low,high in [('Mosaic on: epochs1-90',1,90),('Mosaic on: epochs81-90',81,90),('Mosaic off: epochs91-100',91,100)]:summaries.append(stats(name,[a for a in targets if low<=a['epoch']<=high],[a for a in batches if low<=a['epoch']<=high]))
    q.write(MAT/'tables/W1_phase_distribution.csv',summaries);q.write(MAT/'tables/W2_epoch_distribution.csv',epochstats)
    pairsummary=[]
    for name,prefix in [('Mosaic off','off'),('Mosaic on','on')]:
        values=np.asarray([a[prefix+'_weight'] for a in paired]);areas=np.asarray([a[prefix+'_area'] for a in paired]);means=np.asarray([a[prefix+'_mean'] for a in paired])
        pairsummary.append(dict(condition=name,pairs=len(pairplans),common_anchor_GT=len(paired),mean_weight=float(values.mean()),weighted_pct=100*float((values>1+1e-12).mean()),median_area=float(np.median(areas)),mean_batch_area=float(means.mean())))
    q.write(MAT/'tables/W3_paired_summary.csv',pairsummary)
    cases=[('single',[.001]),('equal_area',[.001,.001]),('mixed_small',[.001,.002]),('mixed_large',[.001,.1]),('empty',[])]
    case_rows=[dict(condition=n,areas=';'.join(map(str,a)),weights=';'.join(map(str,weights(a)))) for n,a in cases];q.write(MAT/'tables/W4_rule_cases.csv',case_rows)
    checks={'batch_schedule_16000':len(batches)==16000,'phase_counts':sum(a['mosaic_on'] for a in batches)==14400,'paired_views_640':len(pairplans)==640,'single_weight_one':weights([.001])[0]==1,'equal_weights_one':all(weights([.001,.001])==1),'empty_safe':len(weights([]))==0,'context_changes_weight':weights([.001,.002])[0]!=weights([.001,.1])[0],'all_weights_in_range':all(1<=a['area_weight']<2 for a in targets),'above_mean_unit':all(a['area_weight']==1 for a in targets if a['area_ratio']>=a['mean_area_ratio']), 'source_files_unchanged':all(q.sha(q.PROJECT/p)==h for p,h in json.loads((REC/'source_hashes.json').read_text('utf-8')).items())}
    for k,rows in byepoch.items():
        # Formula verified independently from saved sufficient statistics.
        checks[f'{k[0]}_{k[1]}_formula']=all(abs(a['area_weight']-(1+max(a['mean_area_ratio']-a['area_ratio'],0)/(a['mean_area_ratio']+EPS)))<1e-12 for a in rows)
    scale_source=q.PROJECT/'experiments/closed_loop_20261026/detection_three_sizes.csv'
    audit=[]
    for i,a in enumerate(q.read(scale_source)):
        n=int(a['GT']);tp=int(a['TP']);fn=int(a['FN'])
        ok=n==tp+fn and (not n or abs(float(a['recall_conf025_iou050'])-tp/n)<1e-12)
        checks[f'scale_count_{i}']=ok
        audit.append(dict(a,matched_count_text=f'{tp}/{n}',count_recall_check=ok))
    q.write(MAT/'tables/W5_existing_scale_count_audit.csv',audit)
    hashes=json.loads((REC/'source_hashes.json').read_text('utf-8'));hashes[str(scale_source.relative_to(q.PROJECT))]=q.sha(scale_source);q.dump(REC/'source_hashes.json',hashes)
    checks={k:bool(v) for k,v in checks.items()}
    q.dump(REC/'verification.json',dict(passed=all(checks.values()),checks=checks));assert all(checks.values())
    print(json.dumps(dict(phases=summaries,paired=pairsummary,rows=len(targets),checks=len(checks)),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
