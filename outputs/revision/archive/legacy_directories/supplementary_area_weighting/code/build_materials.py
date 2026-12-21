"""Build publication-style figures and tables from local records."""
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_experiments import ROOT, write_csv
from core import VARIANTS

LABEL={'uniform':'Uniform','area':'Area','area_difficulty':'Area + difficulty'}
COLORS=['#2965a3','#df8c22','#278767']; MARKERS=['o','s','^']

def read(rel):
    with (ROOT/rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def finish(fig, name):
    folder=ROOT/'materials/figures';folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/(name+'.png'),dpi=240,bbox_inches='tight')
    fig.savefig(folder/(name+'.svg'),bbox_inches='tight')
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

def table_image(rows, filename, title):
    fig,ax=plt.subplots(figsize=(12,max(2.0,.35*len(rows)+1.25)));ax.axis('off')
    ax.set_title(title,loc='left',fontsize=11,pad=12)
    tab=ax.table(cellText=rows[1:],colLabels=rows[0],loc='center',cellLoc='center')
    tab.auto_set_font_size(False);tab.set_fontsize(8);tab.scale(1,1.7)
    for (r,c),cell in tab.get_celld().items():
        cell.visible_edges='B' if r in [0,len(rows)-1] else ''
        cell.set_linewidth(.7)
        if r==0:cell.set_text_props(weight='bold');cell.visible_edges='TB'
    folder=ROOT/'materials/tables';folder.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(folder/(filename+'.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)

def main():
    cfg=json.loads((ROOT/'code/parameters.json').read_text('utf-8'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':True,
        'axes.spines.right':True,'xtick.direction':'in','ytick.direction':'in','axes.grid':False,
        'svg.fonttype':'none'})
    scores=read('records/evaluation/run_metrics.csv');summaries=[];paired=[]
    metrics=['candidate_ap50','candidate_ap50_95','recall50','small_recall50','mean_iou']
    for variant in VARIANTS:
        rr=[r for r in scores if r['variant']==variant]
        row=dict(variant=variant,n_runs=len(rr))
        for metric in metrics:
            a=np.array([float(r[metric]) for r in rr])*100
            row[metric+'_mean_pct']=a.mean();row[metric+'_sd_pct']=a.std(ddof=1)
        summaries.append(row)
    for metric in metrics:
        for first,second in [('uniform','area'),('area','area_difficulty'),('uniform','area_difficulty')]:
            aa={r['seed']:float(r[metric]) for r in scores if r['variant']==first}
            bb={r['seed']:float(r[metric]) for r in scores if r['variant']==second}
            d=np.array([100*(bb[s]-aa[s]) for s in aa])
            paired.append(dict(metric=metric,comparison=second+' minus '+first,n_pairs=len(d),
                mean_difference_pp=d.mean(),sd_difference_pp=d.std(ddof=1),minimum_pp=d.min(),maximum_pp=d.max()))
    write_csv(ROOT/'materials/tables/S2_performance_summary.csv',summaries)
    write_csv(ROOT/'materials/tables/S3_paired_differences.csv',paired)
    settings=[dict(variant=v,structure='shared 13x5 parameter head',area_gain=0 if v=='uniform' else cfg['area_gain'],
        gamma=cfg['difficulty_gamma'] if v=='area_difficulty' else 0,epochs=cfg['epochs'],batch=cfg['batch_size'],paired_runs=len(cfg['paired_seeds']),
        selection='validation candidate AP50-95',difficulty_derivative='stop-gradient') for v in VARIANTS]
    write_csv(ROOT/'materials/tables/S1_configurations.csv',settings)
    gr=read('records/gradients/fixed_checkpoint_group_contributions.csv');gsummary=[]
    for v in VARIANTS:
        for group in ['small_easy','small_hard','other_foreground','background']:
            rr=[r for r in gr if r['variant']==v and r['group']==group]
            row=dict(variant=v,group=group,n_runs=len(rr))
            for key in ['count','mean_weight','mean_individual_gradient_norm','sum_individual_gradient_norm','norm_of_summed_gradient','foreground_norm_share']:
                a=np.array([float(r[key]) for r in rr if r[key]!=''])
                row[key+'_mean']=a.mean() if len(a) else ''
                row[key+'_sd']=a.std(ddof=1) if len(a)>1 else ''
            gsummary.append(row)
    write_csv(ROOT/'materials/tables/S4_fixed_checkpoint_gradients.csv',gsummary)
    rows=[['Condition','Candidate AP50 (%)','Candidate AP50-95 (%)','Small recall50 (%)','Mean IoU (%)']]
    for r in summaries:
        rows.append([LABEL[r['variant']]]+[f"{r[m+'_mean_pct']:.2f} ± {r[m+'_sd_pct']:.2f}" for m in ['candidate_ap50','candidate_ap50_95','small_recall50','mean_iou']])
    table_image(rows,'S2_performance_summary',f"Table S2. Held-out candidate metrics across {len(cfg['paired_seeds'])} paired runs (mean ± SD)")
    rows=[['Condition / group','Mean weight','Mean gradient norm','Foreground share (%)']]
    for r in gsummary:
        if r['group'] in ['small_easy','small_hard']:
            rows.append([LABEL[r['variant']]+' / '+r['group'].replace('_',' '),f"{r['mean_weight_mean']:.3f}",
                f"{r['mean_individual_gradient_norm_mean']:.5f}",f"{100*r['foreground_norm_share_mean']:.2f}"])
    table_image(rows,'S4_fixed_checkpoint_gradients','Table S4. Small-target gradient diagnostics at common checkpoints')
    curves=read('records/training/all_epoch_metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,3.35))
    for v,c,m in zip(VARIANTS,COLORS,MARKERS):
        for ax,key,title in zip(axes,['validation_candidate_ap50_95','validation_small_recall50'],['(a) Validation candidate AP','(b) Validation small-target recall']):
            a=np.array([[float(r[key])*100 for r in curves if r['variant']==v and r['seed']==s] for s in sorted({r['seed'] for r in curves})])
            x=np.arange(1,a.shape[1]+1);mean=a.mean(0);sd=a.std(0,ddof=1)
            ax.plot(x,mean,color=c,marker=m,markevery=20,ms=3,label=LABEL[v]);ax.fill_between(x,mean-sd,mean+sd,color=c,alpha=.1)
            ax.set(xlabel='Epoch',ylabel='Candidate AP50-95 (%)' if 'ap50' in key else 'Recall at IoU 0.50 (%)',title=title,xlim=(0,cfg['epochs']))
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();finish(fig,'S1_validation_curves')
    fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    for ax,key,title in zip(axes,['mean_weight','mean_individual_gradient_norm','foreground_norm_share'],['(a) Target weight','(b) Individual gradient','(c) Foreground contribution']):
        for k,(v,c,m) in enumerate(zip(VARIANTS,COLORS,MARKERS)):
            rr=[r for r in gsummary if r['variant']==v and r['group'] in ['small_easy','small_hard']]
            scale=100 if key=='foreground_norm_share' else 1
            ax.errorbar(np.arange(2)+(k-1)*.16,[r[key+'_mean']*scale for r in rr],
                yerr=[r[key+'_sd']*scale for r in rr],color=c,marker=m,ls='none',capsize=3,label=LABEL[v])
        ax.set_xticks([0,1],['Small / easy','Small / hard']);ax.set_title(title)
        ax.set_ylabel({'mean_weight':'Weight (unitless)','mean_individual_gradient_norm':'Head-gradient L2 norm (a.u.)','foreground_norm_share':'Share of summed individual norms (%)'}[key])
    axes[0].legend(frameon=False,fontsize=7);fig.tight_layout();finish(fig,'S2_fixed_checkpoint_gradients')
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.4))
    for ax,key,title in zip(axes,['candidate_ap50_95','small_recall50'],['(a) Held-out candidate AP','(b) Held-out small-target recall']):
        for seed in sorted({r['seed'] for r in scores}):
            y=[100*float(next(r[key] for r in scores if r['seed']==seed and r['variant']==v)) for v in VARIANTS]
            ax.plot(range(3),y,color='#aaaaaa',lw=.7,alpha=.7)
        for k,(v,c,m) in enumerate(zip(VARIANTS,COLORS,MARKERS)):
            rr=next(r for r in summaries if r['variant']==v)
            ax.errorbar(k,rr[key+'_mean_pct'],yerr=rr[key+'_sd_pct'],fmt=m,color=c,capsize=4,ms=6)
        ax.set_xticks(range(3),['Uniform','Area','Area +\ndifficulty']);ax.set_title(title)
        ax.set_ylabel('Candidate AP50-95 (%)' if 'ap50' in key else 'Recall at IoU 0.50 (%)')
    fig.tight_layout();finish(fig,'S3_paired_evaluation')
    print(json_summary(summaries))

def json_summary(rows):
    import json
    return json.dumps(rows,indent=2)

if __name__=='__main__':main()
