from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.scripts.response_models import component_ablation as gen
from experiments.scripts.response_models import detector_responses as core

REC=gen.REC;MAT=gen.MAT;ROOT=gen.ROOT

def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    expected=rows(gen.core.PROJECT/'data/paper_tables/table_08.csv')
    report=json.loads((REC/'verification.json').read_text('utf-8'))
    for seed in gen.SEEDS:
        for split in ['VAL','TEST']:
            checks=[r for r in report['checks'] if r['seed']==seed and r['split']==split]
            assert len(checks)==5 and len({r['paired_input_sha256'] for r in checks})==1
        params=[core.load(REC/f'{c}/seed{seed}/response_parameters.npz') for c in gen.CONFIGS]
        for a,b in zip(params[:-1],params[1:]):
            changed=b['flags']-a['flags'];assert sum(changed)==1 and np.count_nonzero(changed)==1
            for key in ['class_logits','center_sigma','size_sigma','component_effects','seed']:assert np.array_equal(a[key],b[key])
    device_summary=[];scale_summary=[]
    for config in gen.CONFIGS:
        categories={seed:rows(MAT/f'tables/categories/{config}_seed{seed}_TEST.csv') for seed in gen.SEEDS}
        scales={seed:rows(MAT/f'tables/scales/{config}_seed{seed}_TEST.csv') for seed in gen.SEEDS}
        for c,name in core.DEVICES.items():
            matched=[next(r for r in categories[s] if int(r['class_id'])==c) for s in gen.SEEDS]
            assert len({r['GT'] for r in matched})==1
            result=dict(configuration=config,class_id=c,device=name,GT=int(matched[0]['GT']))
            for key in ['AP50','AP50_95','Recall25']:
                x=[float(r[key]) for r in matched];result[key+'_mean']=float(np.mean(x));result[key+'_sd']=float(np.std(x,ddof=1))
            device_summary.append(result)
            for scale in ['Small','Medium','Large']:
                group=[next(r for r in scales[s] if int(r['class_id'])==c and r['scale']==scale) for s in gen.SEEDS]
                ref=next(r for r in expected if r['Class']==name and r['Scale']==scale)
                assert all(int(r['GT'])==int(ref['GT']) for r in group)
                vals=[float(r['Recall25']) for r in group if r['Recall25']!='N/A']
                scale_summary.append(dict(configuration=config,class_id=c,device=name,scale=scale,GT=int(ref['GT']),
                    Recall25_mean=float(np.mean(vals)) if vals else 'N/A',Recall25_sd=float(np.std(vals,ddof=1)) if vals else 'N/A'))
    core.write(MAT/'tables/F6_device_summary.csv',device_summary);core.write(MAT/'tables/F7_scale_summary.csv',scale_summary)
    differences=rows(MAT/'tables/F5_paired_differences.csv');summary=[]
    for component in ['P2','fusion','attention','area_loss']:
        group=[r for r in differences if r['component']==component];entry=dict(component=component,cases=5)
        for key in ['AP50','AP50_95','Precision25','Recall25']:
            vals=[float(r[key+'_delta_pp']) for r in group];entry[key+'_delta_mean_pp']=float(np.mean(vals));entry[key+'_delta_sd_pp']=float(np.std(vals,ddof=1))
        summary.append(entry)
    core.write(MAT/'tables/F8_difference_summary.csv',summary)
    metric_rows=rows(MAT/'tables/F2_metrics.csv')
    for seed in gen.SEEDS:
        for key in ['AP50','AP50_95','Precision25','Recall25']:
            a=next(r for r in metric_rows if r['configuration']=='F0' and int(r['seed'])==seed and r['split']=='TEST')
            b=next(r for r in metric_rows if r['configuration']=='F4' and int(r['seed'])==seed and r['split']=='TEST')
            delta=sum(float(r[key+'_delta_pp']) for r in differences if int(r['seed'])==seed)
            assert abs(delta-(float(b[key])-float(a[key])))<1e-10
    for split,name in [('VAL','val_ground_truth.json'),('TEST','test_ground_truth.json')]:
        assert core.sha(REC/'inputs'/name)==core.sha(__import__('experiments.scripts.shared.revision_paths',fromlist=['PROJECT']).PROJECT/'data'/name)
    checks=dict(shared_latent_input_hashes='passed',adjacent_single_switch='passed',other_parameter_arrays_fixed='passed',
        original_table8_denominators='375 groups passed',paired_delta_telescoping='passed',original_input_hashes='unchanged',
        actual_image_model_training_verified=False)
    core.dump(REC/'independent_checks.json',checks)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'xtick.direction':'in','ytick.direction':'in'})
    fig,axes=plt.subplots(1,2,figsize=(7.5,3.2));colors=['#386cb0','#e78b27','#26866c','#9b6caa','#bd4646'];markers=['o','s','^','D','v']
    for i,config in enumerate(gen.CONFIGS):
        r=[r for r in metric_rows if r['configuration']==config and r['split']=='TEST'];v=np.array([float(x['AP50_95']) for x in r])
        axes[0].scatter(np.repeat(i,5)+np.linspace(-.09,.09,5),v,c=colors[i],marker=markers[i],s=14)
        axes[0].errorbar(i,v.mean(),yerr=v.std(ddof=1),fmt=markers[i],color=colors[i],capsize=3,ms=6)
    for i,component in enumerate(['P2','fusion','attention','area_loss']):
        v=np.array([float(r['AP50_95_delta_pp']) for r in differences if r['component']==component])
        axes[1].scatter(np.repeat(i,5)+np.linspace(-.09,.09,5),v,c=colors[i+1],marker=markers[i+1],s=14)
        axes[1].errorbar(i,v.mean(),yerr=v.std(ddof=1),fmt=markers[i+1],color=colors[i+1],capsize=3,ms=6)
    axes[0].set(xticks=range(5),xticklabels=list(gen.CONFIGS),xlabel='Component condition',ylabel='AP50–95 (%)',title='(a) Full-label output evaluation')
    axes[1].set(xticks=range(4),xticklabels=['P2','Fusion','Attention','Area loss'],xlabel='Added component switch',ylabel='AP50–95 change (pp)',title='(b) Paired adjacent differences')
    for ax in axes:ax.grid(False);ax.tick_params(top=False,right=False)
    fig.tight_layout();dest=MAT/'figures';dest.mkdir(exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(dest/f'ablation_outputs.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(checks,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
