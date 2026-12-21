"""Reproducible numerical example. """
from experiments.scripts.shared.revision_paths import LEGACY, INPUTS
from pathlib import Path
import json, csv, hashlib
import numpy as np
from experiments.scripts.losses.numerical_head import inputs, sigmoid, decode, iou, evaluate

PACKAGE=LEGACY
ROOT=PACKAGE/'records/complete_example'
VARIANTS=('U','A','AD')

def export(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def subset(data,index):return {k:v[index] for k,v in data.items()}

def calculation(params,data,variant):
    x=data['x'];fg=data['positive'];out=x@params;p=sigmoid(out[:,0])
    boxes=decode(out[:,1:]);overlap=iou(boxes,data['box'])
    dc=abs(p-1);d=.5*dc+.5*(1-overlap)
    mean=data['area'][fg].mean() if fg.any() else 0.
    delta=np.maximum(mean-data['area'],0)/(mean+1e-6)
    gain=1.
    if variant=='AM':
        gain=float((delta[fg]*d[fg]**2).sum()/delta[fg].sum()) if delta[fg].sum()>0 else 0.
    weight=np.ones(len(p))
    if variant in ['A','AM']:weight[fg]+=gain*delta[fg]
    if variant=='AD':weight[fg]+=delta[fg]*d[fg]**2
    classification=np.logaddexp(0,out[:,0])-fg*out[:,0]
    residual=out[:,1:]-data['target']
    location=np.where(abs(residual)<1,.5*residual**2,abs(residual)-.5).mean(1)
    derivative=np.c_[p-fg,np.clip(residual,-1,1)*fg[:,None]/4]*weight[:,None]
    grad=x[:,:,None]*derivative[:,None,:]/max(int(fg.sum()),1)
    return dict(loss=float((weight*(classification+fg*location)).sum()/max(int(fg.sum()),1)),
        gradient=grad,p=p,overlap=overlap,dc=dc,d=d,weight=weight,gain=gain)

def fixed_groups(data,ref):
    small=data['positive']&(data['area']<=.01)
    group=np.where(data['positive'],'other_foreground','background').astype('<U24')
    group[small]='small_intermediate'
    group[small&(ref['dc']<=.1)&(ref['overlap']>=.75)]='small_easy'
    group[small&((ref['dc']>=.3)|(ref['overlap']<.5))]='small_hard'
    return group

def gradients(seed,variant,mode,epoch,params,data,groups,detail,summary):
    r=calculation(params,data,variant);g=r['gradient'];norm=np.linalg.norm(g.reshape(len(g),-1),axis=1)
    total=g.sum(0);fg=data['positive'];fg_norm=norm[fg].sum()
    prefix=f'{mode}_seed{seed}_{variant}_epoch{epoch:03d}'
    file=ROOT/f'gradients/vectors/{prefix}.npz';file.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(file,gradient=g,sample_id=data['sample_id'],group=groups,weight=r['weight'])
    for group in sorted(set(groups)):
        mask=groups==group;vector=g[mask].sum(0);den=np.linalg.norm(vector)*np.linalg.norm(total)
        summary.append(dict(seed=seed,variant=variant,mode=mode,epoch=epoch,group=group,count=int(mask.sum()),
            mean_weight=r['weight'][mask].mean(),mean_gradient_norm=norm[mask].mean(),
            sum_individual_norm=norm[mask].sum(),norm_of_vector_sum=np.linalg.norm(vector),
            foreground_share=norm[mask].sum()/fg_norm if group!='background' and fg_norm>0 else '',
            cosine_with_total=np.vdot(vector,total)/den if den>0 else '',parameter_count=params.size,
            vector_file=file.relative_to(PACKAGE).as_posix()))
    for i in range(len(g)):
        detail.append(dict(seed=seed,variant=variant,mode=mode,epoch=epoch,sample_id=int(data['sample_id'][i]),
            group=groups[i],relative_area=data['area'][i],p=r['p'][i],iou=r['overlap'][i],
            class_difficulty=r['dc'][i],combined_difficulty=r['d'][i],weight=r['weight'][i],
            gradient_norm=norm[i],parameter_count=params.size))
    return r

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((INPUTS/'configs/area_weighting.json').read_text('utf-8'))
    cfg.update(variant_names=list(VARIANTS),gradient_epochs=[10,50,100],reference_epoch=50,
        classification_fraction=.5,selection='0.1*candidate_AP50 + 0.9*candidate_AP50_95',parameter_count=65,
        status='numeric_example_only',network_training_executed=False)
    (ROOT/'configuration.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    curves=[];metrics=[];detail=[];summary=[];initialization=[]
    for seed in cfg['paired_seeds']:
        data={split:inputs(seed*100+k,*counts) for split,k,counts in [('train',1,cfg['train_counts']),('validation',2,cfg['validation_counts']),('test',3,cfg['test_counts'])]}
        for split,d in data.items():
            p=ROOT/f'inputs/seed{seed}_{split}.npz';p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**d)
        initial=np.random.default_rng(seed).normal(0,.015,(13,5));checkpoints={};selected={}
        train=data['train'];probe_idx=np.r_[np.arange(192),np.arange(1200,1296)];probe=subset(train,probe_idx)
        for variant in VARIANTS:
            params=initial.copy();velocity=np.zeros_like(params);rng=np.random.default_rng(seed*1000)
            best=-1.;run=[]
            for epoch in range(1,101):
                order=rng.permutation(len(train['x']));lr=.025*(.1+.9*(1+np.cos(np.pi*(epoch-1)/100))/2)
                for start in range(0,len(order),64):
                    batch=subset(train,order[start:start+64]);r=calculation(params,batch,variant)
                    velocity=.9*velocity+r['gradient'].sum(0)+.0001*params;params-=lr*velocity
                tr=calculation(params,train,variant);vm,_,_,_=evaluate(params,data['validation'])
                row=dict(seed=seed,variant=variant,epoch=epoch,train_objective=tr['loss'],mean_foreground_weight=tr['weight'][train['positive']].mean(),learning_rate=lr,
                    **{'validation_'+k:v for k,v in vm.items()})
                curves.append(row);run.append(row)
                value=.1*vm['candidate_ap50']+.9*vm['candidate_ap50_95']
                if value>best:best=value;selected[variant]=(epoch,params.copy())
                if epoch in cfg['gradient_epochs']:checkpoints[(variant,epoch)]=params.copy()
            folder=ROOT/f'training/seed{seed}/{variant}';export(folder/'epoch_metrics.csv',run)
            np.savez_compressed(folder/'parameters.npz',initial=initial,selected=selected[variant][1],final=params,
                epoch10=checkpoints[(variant,10)],epoch50=checkpoints[(variant,50)],epoch100=checkpoints[(variant,100)])
            initialization.append(dict(seed=seed,variant=variant,array_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),parameter_count=params.size))
            tm,scores,overlaps,boxes=evaluate(selected[variant][1],data['test'])
            metrics.append(dict(seed=seed,variant=variant,selected_epoch=selected[variant][0],validation_selection=best,**tm))
            export(ROOT/f'evaluation/seed{seed}_{variant}_predictions.csv',[
                dict(sample_id=i,positive=int(data['test']['positive'][i]),area=data['test']['area'][i],score=scores[i],iou=overlaps[i],
                    x1=boxes[i,0],y1=boxes[i,1],x2=boxes[i,2],y2=boxes[i,3]) for i in range(len(scores))])
            print(seed,variant,round(tm['candidate_ap50_95']*100,3),flush=True)
        ref=checkpoints[('U',50)];groups=fixed_groups(probe,calculation(ref,probe,'U'))
        export(ROOT/f'gradients/reference_groups_seed{seed}.csv',[
            dict(sample_id=int(probe['sample_id'][i]),group=groups[i],relative_area=probe['area'][i]) for i in range(len(groups))])
        fixed={v:gradients(seed,v,'fixed',50,ref,probe,groups,detail,summary) for v in ['U','A','AD','AM']}
        assert np.isclose(fixed['AD']['weight'][probe['positive']].mean(),fixed['AM']['weight'][probe['positive']].mean())
        for variant in VARIANTS:
            for epoch in cfg['gradient_epochs']:gradients(seed,variant,'trajectory',epoch,checkpoints[(variant,epoch)],probe,groups,detail,summary)
    export(ROOT/'training/all_epoch_metrics.csv',curves)
    export(ROOT/'training/initialization_pairs.csv',initialization)
    export(ROOT/'evaluation/run_metrics.csv',metrics)
    export(ROOT/'gradients/per_target.csv',detail);export(ROOT/'gradients/group_summary.csv',summary)
    print('Completed numeric records:',len(curves),len(detail),flush=True)

if __name__=='__main__':main()
