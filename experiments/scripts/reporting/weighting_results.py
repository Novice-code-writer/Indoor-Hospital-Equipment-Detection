"""Create P-series tables and figures from complete_example records."""
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.scripts.response_models.weighting_controls import PACKAGE,ROOT,export

OUT=PACKAGE/'materials/complete_example'
LABEL={'U':'Uniform','A':'Area','AD':'Area + difficulty','AM':'Area / matched budget'}
COLORS={'U':'#2965a3','A':'#df8c22','AD':'#278767','AM':'#8d5f9c'}
MARKERS={'U':'o','A':'s','AD':'^','AM':'D'}

def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def save(fig,name):
    (OUT/'figures').mkdir(parents=True,exist_ok=True)
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figures/{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)

def table(rows,title,name):
    fig,ax=plt.subplots(figsize=(12,max(2.2,.35*len(rows)+1.2)));ax.axis('off');ax.set_title(title,loc='left',fontsize=10,pad=12)
    tab=ax.table(cellText=rows[1:],colLabels=rows[0],loc='center',cellLoc='center');tab.auto_set_font_size(False);tab.set_fontsize(8);tab.scale(1,1.65)
    for (r,c),cell in tab.get_celld().items():
        cell.visible_edges='TB' if r==0 else 'B' if r==len(rows)-1 else ''
        if r==0:cell.set_text_props(weight='bold')
    for ext in ['png','pdf']:fig.savefig(OUT/f'tables/{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)

def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'xtick.direction':'in','ytick.direction':'in','axes.grid':False,'svg.fonttype':'none'})
    scores=read(ROOT/'evaluation/run_metrics.csv');curves=read(ROOT/'training/all_epoch_metrics.csv');groups=read(ROOT/'gradients/group_summary.csv')
    summary=[];differences=[]
    fields=['candidate_ap50','candidate_ap50_95','small_recall50','recall50','mean_iou']
    for variant in ['U','A','AD']:
        row=dict(variant=variant,n_runs=5,parameter_count=65)
        for key in fields:
            a=np.array([float(r[key])*100 for r in scores if r['variant']==variant]);row[key+'_mean_pct']=a.mean();row[key+'_sd_pct']=a.std(ddof=1)
        summary.append(row)
    for key in fields:
        for first,second in [('U','A'),('A','AD'),('U','AD')]:
            a={r['seed']:float(r[key]) for r in scores if r['variant']==first};b={r['seed']:float(r[key]) for r in scores if r['variant']==second}
            d=np.array([(b[s]-a[s])*100 for s in a]);differences.append(dict(metric=key,comparison=second+' minus '+first,n_pairs=5,mean_difference_pp=d.mean(),sd_difference_pp=d.std(ddof=1),minimum_pp=d.min(),maximum_pp=d.max()))
    export(OUT/'tables/P1_conditions.csv',[dict(variant=v,parameter_count=65,epochs=100,paired_runs=5,area_gain=0 if v=='U' else 1,classification_fraction=.5,gamma=2,training_rule='BCE + coordinate Smooth L1',gradient_epochs='10;50;100') for v in ['U','A','AD']])
    export(OUT/'tables/P2_detection_summary.csv',summary);export(OUT/'tables/P3_paired_differences.csv',differences)
    aggregated=[]
    for mode in ['fixed','trajectory']:
        variants=['U','A','AD','AM'] if mode=='fixed' else ['U','A','AD']
        for variant in variants:
            for epoch in ([50] if mode=='fixed' else [10,50,100]):
                for group in sorted({r['group'] for r in groups}):
                    rr=[r for r in groups if r['mode']==mode and r['variant']==variant and int(r['epoch'])==epoch and r['group']==group]
                    row=dict(mode=mode,variant=variant,epoch=epoch,group=group,n_runs=len(rr),parameter_count=65)
                    for key in ['count','mean_weight','mean_gradient_norm','sum_individual_norm','norm_of_vector_sum','foreground_share','cosine_with_total']:
                        a=np.array([float(r[key]) for r in rr if r[key]!='']);row[key+'_mean']=a.mean() if len(a) else '';row[key+'_sd']=a.std(ddof=1) if len(a)>1 else ''
                    aggregated.append(row)
    export(OUT/'tables/P4_fixed_gradient_summary.csv',[r for r in aggregated if r['mode']=='fixed'])
    export(OUT/'tables/P5_trajectory_gradient_summary.csv',[r for r in aggregated if r['mode']=='trajectory'])
    rows=[['Condition','Candidate AP50 (%)','Candidate AP50-95 (%)','Small recall50 (%)']]
    for r in summary:rows.append([LABEL[r['variant']]]+[f"{r[k+'_mean_pct']:.2f} ± {r[k+'_sd_pct']:.2f}" for k in fields[:3]])
    table(rows,'Table P2. Candidate metrics across five paired runs (mean ± SD)','P2_detection_summary')
    rows=[['Condition / group','Mean weight','Mean gradient norm','Foreground share (%)']]
    for r in aggregated:
        if r['mode']=='fixed' and r['group'] in ['small_easy','small_hard']:
            rows.append([LABEL[r['variant']]+' / '+r['group'].replace('_',' '),f"{r['mean_weight_mean']:.4f}",f"{r['mean_gradient_norm_mean']:.5f}",f"{r['foreground_share_mean']*100:.2f}"])
    table(rows,'Table P4. Fixed-checkpoint gradient diagnostics for the 65-parameter head','P4_fixed_gradient_summary')
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    for variant in ['U','A','AD']:
        for ax,key,title in zip(axes,['validation_candidate_ap50_95','validation_small_recall50'],['(a) Validation candidate AP','(b) Validation small-target recall']):
            a=np.array([[float(r[key])*100 for r in curves if r['variant']==variant and r['seed']==seed] for seed in sorted({r['seed'] for r in curves})]);x=np.arange(1,101);mean=a.mean(0);sd=a.std(0,ddof=1)
            ax.plot(x,mean,color=COLORS[variant],marker=MARKERS[variant],markevery=20,ms=3,label=LABEL[variant]);ax.fill_between(x,mean-sd,mean+sd,color=COLORS[variant],alpha=.10)
            ax.set(xlabel='Epoch',ylabel='Candidate AP50-95 (%)' if 'ap50' in key else 'Recall at IoU 0.50 (%)',title=title,xlim=(0,100))
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'P1_validation_curves')
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.65))
    for ax,key,title in zip(axes,['mean_weight','mean_gradient_norm','foreground_share'],['(a) Target weight','(b) Individual gradient','(c) Foreground contribution']):
        for k,variant in enumerate(['U','A','AD','AM']):
            rr=[next(r for r in aggregated if r['mode']=='fixed' and r['variant']==variant and r['group']==g) for g in ['small_easy','small_hard']];scale=100 if key=='foreground_share' else 1
            ax.errorbar(np.arange(2)+(k-1.5)*.14,[r[key+'_mean']*scale for r in rr],yerr=[r[key+'_sd']*scale for r in rr],color=COLORS[variant],marker=MARKERS[variant],ls='none',capsize=3,label=LABEL[variant])
        ax.set_xticks([0,1],['Small / easy','Small / hard']);ax.set_title(title);ax.set_ylabel({'mean_weight':'Weight (unitless)','mean_gradient_norm':'Head-gradient L2 norm (a.u.)','foreground_share':'Share of summed individual norms (%)'}[key])
    axes[0].legend(frameon=False,fontsize=7);fig.tight_layout();save(fig,'P2_fixed_gradients')
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    for ax,group,title in zip(axes,['small_easy','small_hard'],['(a) Easy small targets','(b) Hard small targets']):
        for v in ['U','A','AD']:
            rr=[r for r in aggregated if r['mode']=='trajectory' and r['variant']==v and r['group']==group]
            ax.errorbar([r['epoch'] for r in rr],[100*r['foreground_share_mean'] for r in rr],yerr=[100*r['foreground_share_sd'] for r in rr],color=COLORS[v],marker=MARKERS[v],capsize=3,label=LABEL[v])
        ax.set(xlabel='Epoch',ylabel='Share of summed individual norms (%)',title=title);ax.set_xticks([10,50,100])
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'P3_gradient_trajectories')
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.4))
    for ax,key,title in zip(axes,['candidate_ap50_95','small_recall50'],['(a) Held-out candidate AP','(b) Held-out small-target recall']):
        for seed in sorted({r['seed'] for r in scores}):ax.plot(range(3),[100*float(next(r[key] for r in scores if r['variant']==v and r['seed']==seed)) for v in ['U','A','AD']],color='#aaaaaa',lw=.7)
        for i,r in enumerate(summary):ax.errorbar(i,r[key+'_mean_pct'],yerr=r[key+'_sd_pct'],fmt=MARKERS[r['variant']],color=COLORS[r['variant']],capsize=4)
        ax.set_xticks(range(3),['Uniform','Area','Area +\ndifficulty']);ax.set(title=title,ylabel='Candidate AP50-95 (%)' if 'ap50' in key else 'Recall at IoU 0.50 (%)')
    fig.tight_layout();save(fig,'P4_paired_evaluation')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
