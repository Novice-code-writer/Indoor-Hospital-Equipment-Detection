from pathlib import Path
import csv,json,importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
REC=ROOT/'records/horizontal_comparison/replay';MAT=ROOT/'materials/horizontal_comparison'

def rows(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    spec=importlib.util.spec_from_file_location('comparison_records',Path(__file__).with_name('comparison_records.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    gt=[dict(image_id=0,gt_id=0,class_id=21,bbox=[10,10,30,30],area_ratio=.04),
        dict(image_id=0,gt_id=1,class_id=2,bbox=[40,40,50,50],area_ratio=.005)]
    exact=[dict(image_id=0,prediction_id=i,class_id=g['class_id'],score=.9,bbox=g['bbox']) for i,g in enumerate(gt)]
    m,_,_=module.evaluate(exact,gt);assert m['AP50']==100 and m['AP50_95']==100 and m['fixed_TP']==2
    m,_,_=module.evaluate([],gt);assert m['AP50']==0 and m['Recall25']==0 and m['fixed_FN']==2
    duplicate=exact+[dict(exact[0],prediction_id=2,score=.8)]
    m,_,_=module.evaluate(duplicate,gt);assert m['fixed_TP']==2 and m['fixed_FP']==1
    expected=rows(ROOT.parent/'data/paper_tables/table_08.csv')
    denominator_checks=[]
    for profile in ['N','H']:
        for seed in module.SEEDS:
            scales=rows(MAT/f'tables/replay/{profile}_seed{seed}_TEST_scales.csv')
            for r in scales:
                old=next(x for x in expected if x['Class']==r['device'] and x['Scale']==r['scale'])
                assert int(old['GT'])==int(r['GT'])
            denominator_checks.append(f'{profile}/seed{seed}')
    module.dump(REC/'independent_checks.json',dict(perfect_predictions='AP100, TP2',empty_predictions='AP0, FN2',
        duplicate_matching='TP2, FP1',original_table8_denominators='all matched',checked_cases=denominator_checks))
    metrics=rows(MAT/'tables/D2_replay_metrics.csv');times=rows(MAT/'tables/D3_replay_timing.csv')
    plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'xtick.direction':'in','ytick.direction':'in'})
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.1))
    colors=['#2166ac','#d98b20'];markers=['o','s']
    for i,profile in enumerate(['N','H']):
        cases=[r for r in metrics if r['profile']==profile and r['split']=='TEST']
        vals=np.array([float(r['AP50_95']) for r in cases])
        axes[0].scatter(np.repeat(i,5)+np.linspace(-.08,.08,5),vals,c=colors[i],marker=markers[i],s=20)
        axes[0].errorbar(i,vals.mean(),yerr=vals.std(ddof=1),fmt=markers[i],c=colors[i],capsize=4,ms=7)
    axes[0].set(xticks=[0,1],xticklabels=['N','H'],xlim=(-.4,1.4),ylabel='AP50–95 (%)',xlabel='Response profile',title='(a) Test output metrics')
    bottom=np.zeros(2)
    for k,color in zip(module.STAGES,['#b7c9e2','#e9c7a4','#d9946e','#7aa18c','#a69bbd']):
        values=[np.mean([float(r[k+'_mean_ms']) for r in times if r['profile']==p and r['split']=='TEST']) for p in ['N','H']]
        axes[1].bar([0,1],values,bottom=bottom,color=color,label=k.capitalize(),width=.5);bottom+=values
    axes[1].set(xticks=[0,1],xticklabels=['N','H'],ylabel='Stage duration (ms)',xlabel='Response profile',title='(b) Sequential stage costs')
    axes[1].legend(fontsize=7,frameon=False,loc='upper left')
    for ax in axes:ax.grid(False);ax.tick_params(top=False,right=False)
    fig.tight_layout();dest=MAT/'figures';dest.mkdir(exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(dest/f'comparison_profiles.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)
    print('Metric edge cases and original Table 8 denominators verified; figures saved.')

if __name__=='__main__':main()
