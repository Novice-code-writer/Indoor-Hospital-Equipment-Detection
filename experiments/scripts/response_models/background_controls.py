"""Local background weighting: numerical diagnostic. """
from experiments.scripts.shared.revision_paths import LEGACY
from pathlib import Path
import csv,json,hashlib
import numpy as np
from experiments.scripts.losses.numerical_head import inputs,sigmoid,decode,iou,evaluate

PACKAGE=LEGACY
ROOT=PACKAGE/'records/background_control'
SEEDS=[17,29,42,67,101]
VARIANTS=['U','A','AH']

def export(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def subset(data,idx):return {k:v[idx] for k,v in data.items()}

def dataset(seed,pos,neg):
    data=inputs(seed,pos,neg);rng=np.random.default_rng(seed+8041)
    n=pos+neg;fg=data['positive'];small=np.where(fg&(data['area']<=.01))[0]
    assert len(small)>0
    image_id=np.arange(n);point=np.zeros((n,2));point[:pos]=(data['box'][:pos,:2]+data['box'][:pos,2:])/2
    near=np.zeros(n,dtype=bool)
    for j in range(neg):
        k=pos+j;target=int(rng.choice(small));image_id[k]=target
        box=data['box'][target];center=(box[:2]+box[2:])/2;half=(box[2:]-box[:2])/2
        if j<neg//2:
            side=int(rng.integers(4));xy=rng.uniform(-1,1,2)*half
            axis=side//2;xy[axis]=half[axis]*rng.uniform(1.02,1.48)*(1 if side%2 else -1)
            point[k]=center+xy;near[k]=True
            data['x'][k,0]=rng.normal(-.2,.7)
        else:
            for _ in range(10000):
                q=rng.uniform(0,1,2)
                if not (abs(q-center)<=1.5*half).all():break
            else:raise RuntimeError('No outside location found')
            point[k]=q
    data.update(image_id=image_id,point=point,near=near)
    return data

def calculation(params,data,variant):
    out=data['x']@params;fg=data['positive'];p=sigmoid(out[:,0]);weights=np.ones(len(p))
    mean=data['area'][fg].mean() if fg.any() else 0
    if variant in ['A','AH']:weights[fg]+=np.maximum(mean-data['area'][fg],0)/(mean+1e-6)
    if variant=='AH':
        mask=(~fg)&data['near'];weights[mask]+=np.maximum(p[mask]-.5,0)/.5
    cls=np.logaddexp(0,out[:,0])-fg*out[:,0]
    delta=out[:,1:]-data['target'];loc=np.where(abs(delta)<1,.5*delta**2,abs(delta)-.5).mean(1)
    derivative=np.c_[p-fg,np.clip(delta,-1,1)*fg[:,None]/4]*weights[:,None]
    gradient=data['x'][:,:,None]*derivative[:,None,:]/max(int(fg.sum()),1)
    return dict(p=p,weight=weights,gradient=gradient,loss=float((weights*(cls+fg*loc)).sum()/max(int(fg.sum()),1)),cls=cls)

def metrics(params,data):
    result,p,overlap,boxes=evaluate(params,data);fg=data['positive'];small=fg&(data['area']<=.01)
    near=(~fg)&data['near'];far=(~fg)&~data['near'];hit=(p>=.25)&(overlap>=.5)
    result.update(background_near_n=int(near.sum()),background_far_n=int(far.sum()),
        background_fp_near=int((near&(p>=.25)).sum()),background_fp_far=int((far&(p>=.25)).sum()),
        background_high_fp_near=int((near&(p>=.5)).sum()),
        candidate_fp=int(((~fg)&(p>=.25)).sum()+ (fg&(p>=.25)&(overlap<.5)).sum()),
        foreground_fn=int((fg&~hit).sum()),small_fn=int((small&~hit).sum()),
        near_fp_rate=float((p[near]>=.25).mean()),far_fp_rate=float((p[far]>=.25).mean()))
    return result,p,overlap,boxes

def trace(seed,variant,mode,epoch,params,data,groups,details,summaries):
    r=calculation(params,data,variant);g=r['gradient'];norm=np.linalg.norm(g.reshape(len(g),-1),axis=1)
    all_sum=norm.sum();bg_sum=norm[~data['positive']].sum()
    path=ROOT/f'gradients/vectors/{mode}_seed{seed}_{variant}_epoch{epoch:03d}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,gradient=g,weight=r['weight'],group=groups,sample_id=data['sample_id'])
    for group in sorted(set(groups)):
        mask=groups==group;total=g[mask].sum(0)
        summaries.append(dict(seed=seed,variant=variant,mode=mode,epoch=epoch,group=group,n=int(mask.sum()),
            mean_weight=r['weight'][mask].mean(),mean_gradient_norm=norm[mask].mean(),sum_individual_norm=norm[mask].sum(),
            total_norm_share=norm[mask].sum()/all_sum,norm_of_vector_sum=np.linalg.norm(total),
            background_norm_share=norm[mask].sum()/bg_sum if group.startswith('bg_') else '',parameter_count=65))
    for k in range(len(g)):
        details.append(dict(seed=seed,variant=variant,mode=mode,epoch=epoch,sample_id=int(data['sample_id'][k]),group=groups[k],
            near=int(data['near'][k]),probability=r['p'][k],weight=r['weight'][k],gradient_norm=norm[k],
            classification_bce=r['cls'][k],image_id=int(data['image_id'][k]),anchor_x=data['point'][k,0],anchor_y=data['point'][k,1]))

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    config=dict(status='numeric_diagnostic',parameter_count=65,full_A4_training_executed=False,
        seeds=SEEDS,variants=VARIANTS,epochs=100,batch=64,learning_rate=.025,momentum=.9,weight_decay=.0001,
        neighborhood_expansion=1.5,training_hard_threshold=.5,evaluation_score=.25,evaluation_iou=.5,
        background_gain=1.,area_gain=1.,weight_stop_gradient=True,gradient_epochs=[10,50,100],reference='A epoch 50',
        normalization='unweighted foreground count',single_GT_per_logical_image=True,
        counts={'train':[1200,600],'validation':[450,225],'test':[600,300]})
    (ROOT/'configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    curves=[];scores=[];details=[];summaries=[];init_rows=[]
    for seed in SEEDS:
        data={s:dataset(seed*100+k,*counts) for s,k,counts in [('train',1,[1200,600]),('validation',2,[450,225]),('test',3,[600,300])]}
        for split,d in data.items():
            p=ROOT/f'inputs/seed{seed}_{split}.npz';p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**d)
        initial=np.random.default_rng(seed).normal(0,.015,(13,5));snapshots={};train=data['train']
        probe=subset(train,np.r_[np.arange(192),np.arange(1200,1296),np.arange(1500,1596)])
        for variant in VARIANTS:
            params=initial.copy();velocity=np.zeros_like(params);rng=np.random.default_rng(seed*1000);best=-1.;best_params=None;best_epoch=0;run=[]
            for epoch in range(1,101):
                order=rng.permutation(len(train['x']));lr=.025*(.1+.9*(1+np.cos(np.pi*(epoch-1)/100))/2)
                for start in range(0,len(order),64):
                    r=calculation(params,subset(train,order[start:start+64]),variant)
                    velocity=.9*velocity+r['gradient'].sum(0)+.0001*params;params-=lr*velocity
                tr=calculation(params,train,variant);vm,_,_,_=metrics(params,data['validation'])
                row=dict(seed=seed,variant=variant,epoch=epoch,train_objective=tr['loss'],learning_rate=lr,
                    mean_foreground_weight=tr['weight'][train['positive']].mean(),mean_background_weight=tr['weight'][~train['positive']].mean(),
                    **{'validation_'+k:v for k,v in vm.items()})
                curves.append(row);run.append(row)
                fitness=.1*vm['candidate_ap50']+.9*vm['candidate_ap50_95']
                if fitness>best:best=fitness;best_params=params.copy();best_epoch=epoch
                if epoch in [10,50,100]:snapshots[(variant,epoch)]=params.copy()
            folder=ROOT/f'training/seed{seed}/{variant}';export(folder/'epoch_metrics.csv',run)
            np.savez_compressed(folder/'parameters.npz',initial=initial,selected=best_params,final=params,epoch10=snapshots[(variant,10)],epoch50=snapshots[(variant,50)],epoch100=snapshots[(variant,100)])
            init_rows.append(dict(seed=seed,variant=variant,initial_sha256=hashlib.sha256(initial.tobytes()).hexdigest()))
            tm,p,overlap,boxes=metrics(best_params,data['test']);scores.append(dict(seed=seed,variant=variant,selected_epoch=best_epoch,validation_fitness=best,**tm))
            export(ROOT/f'evaluation/seed{seed}_{variant}_predictions.csv',[dict(sample_id=k,positive=int(data['test']['positive'][k]),near=int(data['test']['near'][k]),score=p[k],iou=overlap[k],x1=boxes[k,0],y1=boxes[k,1],x2=boxes[k,2],y2=boxes[k,3]) for k in range(len(p))])
            print(seed,variant,'AP',round(tm['candidate_ap50_95']*100,3),'near FP',tm['background_fp_near'],'small recall',round(tm['small_recall50']*100,2),flush=True)
        ref=snapshots[('A',50)];r=calculation(ref,probe,'A');fg=probe['positive']
        groups=np.full(len(fg),'fg_other',dtype='<U24');groups[fg&(probe['area']<=.01)]='fg_small'
        groups[(~fg)&~probe['near']]='bg_far'
        groups[(~fg)&probe['near']]='bg_near_other'
        groups[(~fg)&probe['near']&(r['p']>=.5)]='bg_near_high'
        export(ROOT/f'gradients/reference_groups_seed{seed}.csv',[dict(sample_id=int(probe['sample_id'][k]),group=groups[k]) for k in range(len(fg))])
        for variant in VARIANTS:
            trace(seed,variant,'fixed',50,ref,probe,groups,details,summaries)
            for epoch in [10,50,100]:trace(seed,variant,'trajectory',epoch,snapshots[(variant,epoch)],probe,groups,details,summaries)
    export(ROOT/'training/all_epoch_metrics.csv',curves);export(ROOT/'training/initialization.csv',init_rows)
    export(ROOT/'evaluation/run_metrics.csv',scores);export(ROOT/'gradients/per_sample.csv',details);export(ROOT/'gradients/group_summary.csv',summaries)
    print('Rows',len(curves),len(details),flush=True)

if __name__=='__main__':main()
