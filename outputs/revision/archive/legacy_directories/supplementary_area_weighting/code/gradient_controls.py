"""Compare weighting rules at exactly the same parameter checkpoint and inputs."""
import json
import numpy as np
from core import contributions, VARIANTS
from run_experiments import ROOT, write_csv

def main():
    cfg=json.loads((ROOT/'code/parameters.json').read_text('utf-8')); groups=[]; details=[]
    for seed in cfg['paired_seeds']:
        with np.load(ROOT/f'records/inputs/seed_{seed}_train.npz') as z:data={k:z[k] for k in z.files}
        idx=np.r_[np.arange(cfg['probe_positive']),np.arange(cfg['train_counts'][0],cfg['train_counts'][0]+cfg['probe_background'])]
        data={k:v[idx] for k,v in data.items()}
        with np.load(ROOT/f'records/training/seed_{seed}/uniform/parameters.npz') as z:params=z['selected']
        fg=data['positive']
        masks={'small_easy':fg & (data['area']<=.01) & ~data['hard'],
               'small_hard':fg & (data['area']<=.01) & data['hard'],
               'other_foreground':fg & (data['area']>.01),'background':~fg}
        for variant in VARIANTS:
            r=contributions(params,data,variant,cfg['area_gain'],cfg['difficulty_gamma'])
            g=r['gradient']; norms=np.linalg.norm(g.reshape(len(g),-1),axis=1)
            for group,mask in masks.items():
                groups.append(dict(seed=seed,variant=variant,group=group,count=int(mask.sum()),
                    mean_weight=float(r['weight'][mask].mean()),
                    mean_individual_gradient_norm=float(norms[mask].mean()),
                    sum_individual_gradient_norm=float(norms[mask].sum()),
                    norm_of_summed_gradient=float(np.linalg.norm(g[mask].sum(0))),
                    foreground_norm_share=float(norms[mask].sum()/norms[fg].sum()) if group!='background' else ''))
            for j in range(len(g)):
                details.append(dict(seed=seed,variant=variant,sample_id=int(data['sample_id'][j]),
                    group=next(k for k,m in masks.items() if m[j]),probability=float(r['probability'][j]),
                    gt_relative_area=float(data['area'][j]),weight=float(r['weight'][j]),gradient_norm=float(norms[j])))
            np.savez_compressed(ROOT/f'records/gradients/vectors/fixed_seed_{seed}_{variant}.npz',gradient=g,sample_id=data['sample_id'])
    write_csv(ROOT/'records/gradients/fixed_checkpoint_group_contributions.csv',groups)
    write_csv(ROOT/'records/gradients/fixed_checkpoint_per_sample.csv',details)

if __name__=='__main__':main()
