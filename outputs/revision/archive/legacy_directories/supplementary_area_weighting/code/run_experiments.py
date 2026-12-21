"""Rebuild records from the fixed configuration; """
from pathlib import Path
import csv, json, hashlib, platform, sys
import numpy as np
from core import inputs, contributions, evaluate, VARIANTS

ROOT = Path(__file__).resolve().parents[1]

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def slice_data(data, idx):
    return {k: v[idx] for k, v in data.items()}

def main():
    cfg = json.loads((ROOT/'code/parameters.json').read_text('utf-8'))
    seeds = cfg['paired_seeds']; epochs = cfg['epochs']
    all_scores, group_rows, detailed, input_index, curves = [], [], [], [], []
    for seed in seeds:
        train = inputs(seed * 100 + 1, *cfg['train_counts'])
        val = inputs(seed * 100 + 2, *cfg['validation_counts'])
        test = inputs(seed * 100 + 3, *cfg['test_counts'])
        for split, data in [('train',train), ('validation',val), ('test',test)]:
            file = ROOT/f'records/inputs/seed_{seed}_{split}.npz'
            file.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(file, **data)
            input_index.append(dict(seed=seed, split=split, path=file.relative_to(ROOT).as_posix(),
                positive_count=int(data['positive'].sum()), background_count=int((~data['positive']).sum()),
                small_positive_count=int((data['positive'] & (data['area']<=.01)).sum())))
        initial = np.random.default_rng(seed).normal(0, .015, (train['x'].shape[1], 5))
        probe_idx = np.r_[np.arange(cfg['probe_positive']),
                          np.arange(cfg['train_counts'][0],cfg['train_counts'][0]+cfg['probe_background'])]
        probe = slice_data(train, probe_idx)
        for variant in VARIANTS:
            params = initial.copy(); velocity = np.zeros_like(params)
            rng = np.random.default_rng(seed * 1000)
            checkpoints, best_params, best_value, best_epoch = [], None, -1., None
            run_curves=[]
            for epoch in range(1, epochs + 1):
                order = rng.permutation(len(train['x']))
                lr = cfg['learning_rate'] * (.1 + .9 * (1 + np.cos(np.pi * (epoch-1)/epochs))/2)
                for start in range(0,len(order),cfg['batch_size']):
                    batch = slice_data(train,order[start:start+cfg['batch_size']])
                    result = contributions(params,batch,variant,cfg['area_gain'],cfg['difficulty_gamma'])
                    grad = result['gradient'].sum(0) + cfg['weight_decay'] * params
                    velocity = cfg['momentum'] * velocity + grad
                    params -= lr * velocity
                tr = contributions(params,train,variant,cfg['area_gain'],cfg['difficulty_gamma'])
                vm,_,_,_ = evaluate(params,val)
                row=dict(seed=seed,variant=variant,epoch=epoch,learning_rate=lr,
                    train_objective=tr['loss'],**{'validation_'+k:v for k,v in vm.items()})
                run_curves.append(row)
                if vm['candidate_ap50_95'] > best_value:
                    best_value=vm['candidate_ap50_95']; best_epoch=epoch; best_params=params.copy()
                if epoch in cfg['gradient_epochs']:
                    pr=contributions(params,probe,variant,cfg['area_gain'],cfg['difficulty_gamma'])
                    g=pr['gradient']; norm=np.linalg.norm(g.reshape(len(g),-1),axis=1)
                    fg=probe['positive']; denominator=norm[fg].sum()
                    groups={
                        'small_easy':fg & (probe['area']<=.01) & ~probe['hard'],
                        'small_hard':fg & (probe['area']<=.01) & probe['hard'],
                        'other_foreground':fg & (probe['area']>.01),
                        'background':~fg}
                    for group,mask in groups.items():
                        group_rows.append(dict(seed=seed,variant=variant,epoch=epoch,group=group,
                            count=int(mask.sum()),mean_weight=float(pr['weight'][mask].mean()),
                            sum_individual_gradient_norm=float(norm[mask].sum()),
                            norm_of_summed_gradient=float(np.linalg.norm(g[mask].sum(0))),
                            foreground_norm_share=float(norm[mask].sum()/denominator) if group!='background' else '',
                            mean_individual_gradient_norm=float(norm[mask].mean())))
                    for j in range(len(g)):
                        group=next(k for k,m in groups.items() if m[j])
                        detailed.append(dict(seed=seed,variant=variant,epoch=epoch,
                            sample_id=int(probe['sample_id'][j]),group=group,
                            gt_relative_area=float(probe['area'][j]),batch_mean_area=float(pr['mean_area']),
                            probability=float(pr['probability'][j]),difficulty_factor=float(pr['difficulty'][j]),
                            weight=float(pr['weight'][j]),gradient_norm=float(norm[j]),
                            classification_gradient_norm=float(np.linalg.norm(g[j,:,0])),
                            localization_gradient_norm=float(np.linalg.norm(g[j,:,1:]))))
                    gf=ROOT/f'records/gradients/vectors/seed_{seed}_{variant}_epoch_{epoch:03d}.npz'
                    gf.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(gf,gradient=g,sample_id=probe['sample_id'])
            curves.extend(run_curves)
            write_csv(ROOT/f'records/training/seed_{seed}/{variant}/epoch_metrics.csv',run_curves)
            cf=ROOT/f'records/training/seed_{seed}/{variant}/parameters.npz'
            np.savez_compressed(cf,initial=initial,selected=best_params,final=params)
            tm, scores, overlaps, boxes=evaluate(best_params,test)
            all_scores.append(dict(seed=seed,variant=variant,selected_epoch=best_epoch,
                validation_selection_score=best_value,**tm))
            rows=[dict(sample_id=i,positive=int(test['positive'][i]),difficulty_group='hard' if test['hard'][i] else 'easy',
                gt_area=test['area'][i],score=scores[i],iou=overlaps[i],
                x1=boxes[i,0],y1=boxes[i,1],x2=boxes[i,2],y2=boxes[i,3]) for i in range(len(scores))]
            write_csv(ROOT/f'records/evaluation/seed_{seed}_{variant}_predictions.csv',rows)
            print(seed,variant,'selected',best_epoch,'candidate_AP50-95',round(tm['candidate_ap50_95'],4),flush=True)
    write_csv(ROOT/'records/inputs/index.csv',input_index)
    write_csv(ROOT/'records/training/all_epoch_metrics.csv',curves)
    write_csv(ROOT/'records/evaluation/run_metrics.csv',all_scores)
    write_csv(ROOT/'records/gradients/group_contributions.csv',group_rows)
    write_csv(ROOT/'records/gradients/per_sample_contributions.csv',detailed)
    env=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),
        config_sha256=hashlib.sha256((ROOT/'code/parameters.json').read_bytes()).hexdigest())
    (ROOT/'records/environment.json').write_text(json.dumps(env,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
