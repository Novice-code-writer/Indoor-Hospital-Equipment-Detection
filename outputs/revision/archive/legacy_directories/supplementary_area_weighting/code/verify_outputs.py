"""Independent checks of saved numeric records and gradient vectors."""
import csv, json, hashlib
import numpy as np
from run_experiments import ROOT, write_csv
from core import VARIANTS, evaluate, contributions

def read(rel):
    with (ROOT/rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    cfg=json.loads((ROOT/'code/parameters.json').read_text('utf-8'))
    checks={};scores=read('records/evaluation/run_metrics.csv')
    assert len(scores)==len(cfg['paired_seeds'])*3
    epochs=read('records/training/all_epoch_metrics.csv')
    assert len(epochs)==len(cfg['paired_seeds'])*3*cfg['epochs']
    for seed in cfg['paired_seeds']:
        with np.load(ROOT/f'records/inputs/seed_{seed}_test.npz') as z:test={k:z[k] for k in z.files}
        initials=[]
        for variant in VARIANTS:
            with np.load(ROOT/f'records/training/seed_{seed}/{variant}/parameters.npz') as z:
                initials.append(z['initial']);metrics,_,_,_=evaluate(z['selected'],test)
            saved=next(r for r in scores if int(r['seed'])==seed and r['variant']==variant)
            for key,value in metrics.items():assert np.isclose(value,float(saved[key]),atol=1e-12)
            rr=[r for r in epochs if int(r['seed'])==seed and r['variant']==variant]
            best=max(rr,key=lambda r:float(r['validation_candidate_ap50_95']))
            assert int(best['epoch'])==int(saved['selected_epoch'])
        assert all(np.array_equal(initials[0],x) for x in initials[1:])
    checks['paired_initialization_and_test_recalculation']='passed'
    groups=read('records/gradients/fixed_checkpoint_group_contributions.csv')
    details=read('records/gradients/fixed_checkpoint_per_sample.csv')
    for seed in cfg['paired_seeds']:
        reference={int(r['sample_id']):r for r in details if int(r['seed'])==seed and r['variant']=='uniform'}
        for variant in VARIANTS:
            rr=[r for r in details if int(r['seed'])==seed and r['variant']==variant]
            with np.load(ROOT/f'records/gradients/vectors/fixed_seed_{seed}_{variant}.npz') as z:
                gradients=z['gradient'];sample_ids=z['sample_id']
            for r,g,sid in zip(rr,gradients,sample_ids):
                assert int(r['sample_id'])==sid
                assert np.isclose(float(r['gradient_norm']),np.linalg.norm(g),atol=1e-12)
                assert 1<=float(r['weight'])<2
                ref=reference[int(sid)]
                assert np.isclose(float(r['probability']),float(ref['probability']))
                assert np.isclose(float(r['gradient_norm']),float(ref['gradient_norm'])*float(r['weight']),atol=1e-12)
            gg=[r for r in groups if int(r['seed'])==seed and r['variant']==variant]
            assert np.isclose(sum(float(r['foreground_norm_share']) for r in gg if r['group']!='background'),1)
            for row in gg:
                mask=np.array([r['group']==row['group'] for r in rr]);g=gradients[mask]
                assert int(row['count'])==len(g)
                assert np.isclose(float(row['norm_of_summed_gradient']),np.linalg.norm(g.sum(0)),atol=1e-12)
                assert float(row['norm_of_summed_gradient'])<=float(row['sum_individual_gradient_norm'])+1e-12
    checks['fixed_checkpoint_gradient_vectors_weights_and_shares']='passed'
    # Central differences with held-fixed weighting check the stop-gradient definition.
    seed=cfg['paired_seeds'][0]
    with np.load(ROOT/f'records/inputs/seed_{seed}_train.npz') as z:data={k:z[k][:64] for k in z.files}
    with np.load(ROOT/f'records/training/seed_{seed}/uniform/parameters.npz') as z:params=z['selected']
    max_error=0.
    for variant in VARIANTS:
        result=contributions(params,data,variant,cfg['area_gain'],cfg['difficulty_gamma'])
        fixed_weight=result['weight'];fg=data['positive'];x=data['x']
        def objective(p):
            out=x@p;delta=out[:,1:]-data['target']
            classification=np.logaddexp(0,out[:,0])-fg*out[:,0]
            location=np.where(abs(delta)<1,.5*delta**2,abs(delta)-.5).mean(1)
            return (fixed_weight*(classification+fg*location)).sum()/max(int(fg.sum()),1)
        analytical=result['gradient'].sum(0)
        for a,b in [(0,0),(3,2),(12,4)]:
            plus=params.copy();minus=params.copy();plus[a,b]+=1e-6;minus[a,b]-=1e-6
            numeric=(objective(plus)-objective(minus))/2e-6
            error=abs(numeric-analytical[a,b]);max_error=max(max_error,error)
            assert error<1e-7
    checks['stop_gradient_central_difference_max_error']=max_error
    summary=read('materials/tables/S2_performance_summary.csv')
    for row in summary:
        rr=[r for r in scores if r['variant']==row['variant']]
        for key in ['candidate_ap50','candidate_ap50_95','recall50','small_recall50','mean_iou']:
            a=np.array([float(r[key])*100 for r in rr])
            assert np.isclose(a.mean(),float(row[key+'_mean_pct']))
            assert np.isclose(a.std(ddof=1),float(row[key+'_sd_pct']))
    checks['summary_means_and_sample_standard_deviations']='passed'
    snapshot=read('records/gradients/per_sample_contributions.csv')
    assert len(snapshot)==len(cfg['paired_seeds'])*3*len(cfg['gradient_epochs'])*(cfg['probe_positive']+cfg['probe_background'])
    for seed in cfg['paired_seeds']:
        for variant in VARIANTS:
            for epoch in cfg['gradient_epochs']:
                rr=[r for r in snapshot if int(r['seed'])==seed and r['variant']==variant and int(r['epoch'])==epoch]
                with np.load(ROOT/f'records/gradients/vectors/seed_{seed}_{variant}_epoch_{epoch:03d}.npz') as z:
                    vectors=z['gradient'];ids=z['sample_id']
                for row,vector,sid in zip(rr,vectors,ids):
                    assert int(row['sample_id'])==sid
                    assert np.isclose(float(row['gradient_norm']),np.linalg.norm(vector),atol=1e-12)
                    assert np.isclose(float(row['classification_gradient_norm']),np.linalg.norm(vector[:,0]),atol=1e-12)
                    assert np.isclose(float(row['localization_gradient_norm']),np.linalg.norm(vector[:,1:]),atol=1e-12)
    checks['all_epoch_gradient_vectors_reconciled']='passed'
    checks['record_counts']=dict(runs=len(scores),epoch_rows=len(epochs),checkpoint_sample_rows=len(snapshot),fixed_sample_rows=len(details))
    (ROOT/'records/verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest=[]
    for f in sorted(ROOT.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and f.name!='file_manifest.csv':
            manifest.append(dict(path=f.relative_to(ROOT).as_posix(),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    write_csv(ROOT/'records/file_manifest.csv',manifest)
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
