"""Aggregate, validate and plot background-control records."""
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.scripts.response_models.background_controls import ROOT,PACKAGE,export,metrics,SEEDS,VARIANTS

OUT=PACKAGE/'materials/background_control'
LABEL={'U':'Uniform','A':'Area','AH':'Area + local background'}

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
    raw=read(ROOT/'evaluation/run_metrics.csv');gr=read(ROOT/'gradients/group_summary.csv');detail=read(ROOT/'gradients/per_sample.csv');curves=read(ROOT/'training/all_epoch_metrics.csv')
    assert len(raw)==15 and len(curves)==1500 and len(detail)==23040
    fields=['candidate_ap50','candidate_ap50_95','small_recall50','recall50','background_fp_near','background_fp_far','background_high_fp_near','candidate_fp','foreground_fn','small_fn','near_fp_rate','far_fp_rate']
    percentages=['candidate_ap50','candidate_ap50_95','small_recall50','recall50','near_fp_rate','far_fp_rate']
    summary=[]
    for v in VARIANTS:
        row=dict(variant=v,n_runs=5)
        for key in fields:
            a=np.array([float(r[key]) for r in raw if r['variant']==v])*(100 if key in percentages else 1)
            row[key+'_mean']=a.mean();row[key+'_sd']=a.std(ddof=1)
        summary.append(row)
    export(OUT/'tables/B1_candidate_metrics.csv',summary)
    pairs=[]
    for key in fields:
        for first,second in [('U','A'),('A','AH')]:
            a={r['seed']:float(r[key]) for r in raw if r['variant']==first};b={r['seed']:float(r[key]) for r in raw if r['variant']==second}
            d=np.array([b[s]-a[s] for s in a])*(100 if key in percentages else 1)
            pairs.append(dict(metric=key,comparison=second+' minus '+first,unit='percentage points' if key in percentages else 'count',mean_difference=d.mean(),sample_sd=d.std(ddof=1),minimum=d.min(),maximum=d.max()))
    export(OUT/'tables/B2_paired_differences.csv',pairs)
    gradient=[]
    for mode in ['fixed','trajectory']:
        for v in VARIANTS:
            for epoch in ([50] if mode=='fixed' else [10,50,100]):
                for group in sorted({r['group'] for r in gr}):
                    rows=[r for r in gr if r['variant']==v and r['mode']==mode and int(r['epoch'])==epoch and r['group']==group]
                    row=dict(mode=mode,variant=v,epoch=epoch,group=group,n_runs=len(rows))
                    for key in ['n','mean_weight','mean_gradient_norm','total_norm_share','background_norm_share','norm_of_vector_sum']:
                        a=np.array([float(r[key]) for r in rows if r[key]!='']);row[key+'_mean']=a.mean() if len(a) else '';row[key+'_sd']=a.std(ddof=1) if len(a)>1 else ''
                    gradient.append(row)
    export(OUT/'tables/B3_gradient_diagnostics.csv',gradient)
    for seed in SEEDS:
        with np.load(ROOT/f'inputs/seed{seed}_test.npz') as z:test={k:z[k] for k in z.files}
        for split in ['train','validation','test']:
            with np.load(ROOT/f'inputs/seed{seed}_{split}.npz') as z:d={k:z[k] for k in z.files}
            bg=~d['positive'];boxes=d['box'][d['image_id'][bg]];point=d['point'][bg]
            center=(boxes[:,:2]+boxes[:,2:])/2;half=(boxes[:,2:]-boxes[:,:2])/2
            inside=(abs(point-center)<=half).all(1);inside_expanded=(abs(point-center)<=1.5*half).all(1)
            assert not inside.any() and np.array_equal(inside_expanded,d['near'][bg])
        initial=[]
        for v in VARIANTS:
            with np.load(ROOT/f'training/seed{seed}/{v}/parameters.npz') as z:
                initial.append(z['initial']);tm,_,_,_=metrics(z['selected'],test)
            saved=next(r for r in raw if int(r['seed'])==seed and r['variant']==v)
            for key in fields:assert np.isclose(float(saved[key]),tm[key],atol=1e-12)
            rows=[r for r in curves if int(r['seed'])==seed and r['variant']==v]
            best=max(rows,key=lambda r:.1*float(r['validation_candidate_ap50'])+.9*float(r['validation_candidate_ap50_95']))
            assert int(best['epoch'])==int(saved['selected_epoch'])
        assert all(np.array_equal(initial[0],x) for x in initial[1:])
        arrays={}
        for v in VARIANTS:
            with np.load(ROOT/f'gradients/vectors/fixed_seed{seed}_{v}_epoch050.npz') as z:arrays[v]={k:z[k] for k in z.files}
        mask=np.char.startswith(arrays['A']['group'],'fg_')
        assert np.array_equal(arrays['A']['gradient'][mask],arrays['AH']['gradient'][mask])
        far=arrays['A']['group']=='bg_far'
        assert np.array_equal(arrays['A']['gradient'][far],arrays['AH']['gradient'][far])
    for f in (ROOT/'gradients/vectors').glob('*.npz'):
        mode,st,v,et=f.stem.split('_');seed=int(st[4:]);epoch=int(et[5:])
        with np.load(f) as z:g=z['gradient'];groups=z['group'];weight=z['weight'];ids=z['sample_id']
        rr=[r for r in detail if int(r['seed'])==seed and r['variant']==v and r['mode']==mode and int(r['epoch'])==epoch]
        norms=np.linalg.norm(g.reshape(len(g),-1),axis=1)
        assert len(rr)==384 and g.shape[1:]==(13,5)
        assert ((weight>=1)&(weight<2)).all()
        for row,n,sid in zip(rr,norms,ids):assert int(row['sample_id'])==sid and np.isclose(float(row['gradient_norm']),n)
        gg=[r for r in gr if int(r['seed'])==seed and r['variant']==v and r['mode']==mode and int(r['epoch'])==epoch]
        assert np.isclose(sum(float(r['total_norm_share']) for r in gg),1)
        for r in gg:
            assert np.isclose(float(r['norm_of_vector_sum']),np.linalg.norm(g[groups==r['group']].sum(0)),atol=1e-12)
    checks=dict(status='complete_numeric_diagnostic',runs=15,epoch_rows=1500,gradient_sample_rows=len(detail),
        paired_initialization='passed',neighborhood_geometry='passed',held_out_recalculation='passed',validation_only_selection='passed',
        unchanged_fixed_foreground_and_far_background_gradients='passed',gradient_vector_reconciliation='passed',
        parameter_count=65,full_A4_training_executed=False)
    (ROOT/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'xtick.direction':'in','ytick.direction':'in','axes.grid':False,'svg.fonttype':'none'})
    (OUT/'figures').mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2))
    for ax,key,title,ylabel in zip(axes,['background_fp_near','small_recall50'],['(a) Near-background false positives','(b) Small-target recall'],['Candidate count','Recall at IoU 0.50 (%)']):
        for seed in SEEDS:
            ax.plot(range(3),[float(next(r for r in raw if int(r['seed'])==seed and r['variant']==v)[key])*(100 if key=='small_recall50' else 1) for v in VARIANTS],color='#aaaaaa',lw=.7)
        for j,(r,color,m) in enumerate(zip(summary,['#2965a3','#df8c22','#278767'],['o','s','^'])):ax.errorbar(j,r[key+'_mean'],yerr=r[key+'_sd'],fmt=m,color=color,capsize=3)
        ax.set_xticks(range(3),VARIANTS);ax.set(title=title,ylabel=ylabel)
    fig.tight_layout()
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figures/background_FP_recall.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2));names=['fg_small','bg_near_high','bg_far'];labels=['Small FG','Near / high','Far BG']
    for j,v in enumerate(VARIANTS):
        rr=[next(r for r in gradient if r['mode']=='fixed' and r['variant']==v and r['group']==g) for g in names]
        for ax,key,scale in zip(axes,['mean_weight','total_norm_share'],[1,100]):ax.errorbar(np.arange(3)+(j-1)*.12,[float(r[key+'_mean'])*scale for r in rr],yerr=[float(r[key+'_sd'])*scale for r in rr],marker=['o','s','^'][j],color=['#2965a3','#df8c22','#278767'][j],ls='none',capsize=3,label=v)
    for ax in axes:ax.set_xticks(range(3),labels)
    axes[0].set(title='(a) Fixed-checkpoint weight',ylabel='Weight (unitless)');axes[1].set(title='(b) Gradient allocation',ylabel='Sum of individual norms (%)');axes[0].legend(frameon=False,fontsize=9)
    fig.tight_layout()
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figures/background_gradient.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    print(json.dumps({'summary':summary,'checks':checks},indent=2))

if __name__=='__main__':main()
