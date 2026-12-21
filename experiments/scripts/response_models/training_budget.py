"""Deterministic parameterized budget/seed response calculation, not model training.

Existing seed-42
metrics at 1546 images are immutable anchors; all added cells follow equations.
"""
from pathlib import Path
import json, hashlib, csv, math
import numpy as np
from experiments.scripts.evaluation.dataset_reliability import PROJECT,PACKAGE,EVAL,sha,load,read,write,dump

REC=PACKAGE/'records/training_budget_sensitivity'
MAT=PACKAGE/'materials/training_budget_sensitivity'
SEEDS=[17,29,42,67,101]
BUDGETS=[773,1546,2319,3091]

def config():
    return dict(seeds=SEEDS,budgets=BUDGETS,epochs=100,batch=1,imgsz=640,precision='FP32',optimizer='SGD',lr0=.01,lrf=.01,momentum=.937,weight_decay=.0005,warmup_epochs=3,mosaic_on_epochs=90,mosaic_off_epochs=10,
        response='logit(anchor) + slope*log2(N/1546) + common_seed_draw + model_seed_draw',
        aggregate_slopes={'A2':{'AP50':.27,'AP5095':.30},'A4':{'AP50':.29,'AP5095':.33}},
        category_slope_multipliers={'Hospital bed':.85,'Bedside monitor':.90,'Infusion pump':1.05,'Ventilator':1.15,'Wheelchair':1.25},
        common_draw_sd=.06,model_draw_sd=.04,category_noise_multiplier=1.25,
        reference_seed=42,reference_seed_draws_zero=True,draws_reused_across_budgets_and_splits=True,
        input='archived aggregate and five-category AP; no images, predicted boxes or weights generated',
        interpretation='response assumptions and seed-indexed perturbations; conditional diagnostic, no empirical training evidence',
        subset_membership='nominal nested budget levels only; actual complete image manifests unavailable',
        selection='validation-only fitness retained as protocol specification, not executed selection',
        baseline='B0-full retained as original reference, excluded from response calculation')

def logit(p):return np.log(p/(1-p))
def logistic(x):return 1/(1+np.exp(-x))

def run():
    cfg=config();dump(REC/'configuration.json',cfg);sources=[];anchors=[]
    for split in ['val','test']:
        for model in ['A2','A4']:
            paths=[EVAL/f'{model}_{split}/metrics_summary.json',EVAL/f'{model}_{split}/five_class_metrics.csv']
            sources.extend(dict(path=p.relative_to(PROJECT).as_posix(),sha256=sha(p)) for p in paths)
            old=load(paths[0])['metrics']
            for metric,key in [('AP50','metrics/mAP50(B)'),('AP5095','metrics/mAP50-95(B)')]:
                anchors.append(dict(split=split,model=model,category='Aggregate',metric=metric,value_pct=100*old[key]))
            for a in read(paths[1]):
                for metric,key in [('AP50','AP50'),('AP5095','AP50_95')]:
                    anchors.append(dict(split=split,model=model,category=a['category'],metric=metric,value_pct=100*float(a[key])))
    dump(REC/'source_hashes.json',sources);write(REC/'anchors.csv',anchors)
    draws=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        common=float(rng.normal(0,.06)) if seed!=42 else 0.
        for model in ['A2','A4']:
            noise=float(rng.normal(0,.04)) if seed!=42 else 0.
            draws.append(dict(seed=seed,model=model,common=common,model_residual=noise,total=common+noise))
    write(REC/'seed_draws.csv',draws)
    observations=[];conditions=[];schedule=[]
    for n in BUDGETS:
        for seed in SEEDS:
            for model in ['A2','A4']:
                draw=next(x for x in draws if x['seed']==seed and x['model']==model)
                cid=f'{model}_n{n}_s{seed}'
                conditions.append(dict(condition=cid,model=model,images=n,seed=seed,epochs=100,nominal_image_presentations=100*n,subset_fraction=n/3091,checkpoint_selection='validation fitness protocol only'))
                for epoch in range(1,101):schedule.append(dict(condition=cid,epoch=epoch,nominal_inputs=n,cumulative_nominal_inputs=n*epoch,mosaic=int(epoch<=90)))
                for a in anchors:
                    if a['model']!=model:continue
                    slope=cfg['aggregate_slopes'][model][a['metric']]
                    if a['category']!='Aggregate':slope*=cfg['category_slope_multipliers'][a['category']]
                    delta=slope*math.log2(n/1546)+draw['total']*(1 if a['category']=='Aggregate' else 1.25)
                    value=float(a['value_pct']) if delta==0 else float(100*logistic(logit(float(a['value_pct'])/100)+delta))
                    observations.append(dict(condition=cid,model=model,images=n,seed=seed,split=a['split'],category=a['category'],metric=a['metric'],anchor_pct=a['value_pct'],slope=slope,logit_increment=delta,value_pct=value,source='anchor' if n==1546 and seed==42 else 'parameterized_response'))
    write(REC/'conditions.csv',conditions);write(REC/'protocol_schedule.csv',schedule);write(REC/'responses.csv',observations)
    summaries=[];paired=[]
    for n in BUDGETS:
        for split in ['val','test']:
            for category in ['Aggregate',*cfg['category_slope_multipliers']]:
                for metric in ['AP50','AP5095']:
                    for model in ['A2','A4']:
                        vals=np.array([x['value_pct'] for x in observations if x['images']==n and x['split']==split and x['category']==category and x['metric']==metric and x['model']==model])
                        summaries.append(dict(images=n,split=split,category=category,metric=metric,model=model,seeds=5,mean_pct=float(vals.mean()),sd_pp=float(vals.std(ddof=1)),min_pct=float(vals.min()),max_pct=float(vals.max())))
                    ds=[]
                    for seed in SEEDS:
                        vv={x['model']:x['value_pct'] for x in observations if x['images']==n and x['split']==split and x['category']==category and x['metric']==metric and x['seed']==seed}
                        ds.append(vv['A4']-vv['A2'])
                    paired.append(dict(images=n,split=split,category=category,metric=metric,mean_delta_pp=float(np.mean(ds)),sd_delta_pp=float(np.std(ds,ddof=1)),min_delta_pp=float(min(ds)),max_delta_pp=float(max(ds)),A4_above_A2=sum(x>0 for x in ds),pairs=5))
    write(MAT/'tables/U1_response_summary.csv',summaries);write(MAT/'tables/U2_paired_differences.csv',paired)
    write(MAT/'tables/U3_budget_protocol.csv',[dict(images=n,fraction_pct=100*n/3091,epochs=100,nominal_image_presentations=100*n,seeds=5,models=2) for n in BUDGETS])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    fig,axes=plt.subplots(1,2,figsize=(8,3.1),layout='constrained')
    for ax,metric,label in zip(axes,['AP50','AP5095'],['(a) Test AP50','(b) Test AP50–95']):
        for model,color,marker in [('A2','#0072B2','o'),('A4','#D55E00','s')]:
            aa=[x for x in summaries if x['split']=='test' and x['category']=='Aggregate' and x['metric']==metric and x['model']==model]
            ax.errorbar(BUDGETS,[x['mean_pct'] for x in aa],yerr=[x['sd_pp'] for x in aa],color=color,marker=marker,capsize=3,label=model)
        ax.set_title(label);ax.set_xlabel('Training-budget images (count)');ax.set_ylabel('AP (%)');ax.set_xticks(BUDGETS);ax.tick_params(direction='in',top=True,right=True);ax.grid(False);ax.legend(frameon=False)
    (MAT/'figures').mkdir(parents=True,exist_ok=True);fig.savefig(MAT/'figures/U1_budget_response.png',dpi=600);plt.close(fig)
    checks=[]
    def ck(name,v):checks.append(dict(name=name,passed=bool(v)));assert v,name
    ck('40 conditions',len(conditions)==40);ck('4000 protocol rows',len(schedule)==4000)
    ck('960 metric rows',len(observations)==960)
    ck('all 48 anchor metrics exactly retained',all(x['value_pct']==x['anchor_pct'] for x in observations if x['source']=='anchor') and sum(x['source']=='anchor' for x in observations)==48)
    ck('bounded AP',all(0<x['value_pct']<100 for x in observations))
    for n in BUDGETS:
        ck(f'budget {n} nominal exposure',all(x['nominal_image_presentations']==n*100 for x in conditions if x['images']==n))
    for x in observations:
        other=next(y for y in observations if y['model']==x['model'] and y['images']==x['images'] and y['seed']==x['seed'] and y['split']==x['split'] and y['category']==x['category'] and y['metric']==('AP5095' if x['metric']=='AP50' else 'AP50'))
        ck('AP50 greater than AP5095 '+x['condition']+x['split']+x['category'],x['value_pct']>=other['value_pct'] if x['metric']=='AP50' else x['value_pct']<=other['value_pct'])
    ck('source metrics unchanged',all(sha(PROJECT/x['path'])==x['sha256'] for x in sources))
    dump(REC/'verification.json',dict(passed=True,checks=checks,scope=cfg['interpretation']))
    print('40 conditions, 960 values,',len(checks),'checks passed')

if __name__=='__main__':run()
