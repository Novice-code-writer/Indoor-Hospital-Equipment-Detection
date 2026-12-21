"""Verify saved example records, vectors, metrics and pairing."""
import json,csv
import numpy as np
from experiments.scripts.response_models.weighting_controls import ROOT,PACKAGE,calculation,subset
from experiments.scripts.losses.numerical_head import evaluate

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    cfg=json.loads((ROOT/'configuration.json').read_text('utf-8'))
    scores=read(ROOT/'evaluation/run_metrics.csv');curves=read(ROOT/'training/all_epoch_metrics.csv')
    detail=read(ROOT/'gradients/per_target.csv');summary=read(ROOT/'gradients/group_summary.csv')
    assert len(scores)==15 and len(curves)==1500 and len(detail)==18720
    for seed in cfg['paired_seeds']:
        with np.load(ROOT/f'inputs/seed{seed}_test.npz') as z:test={k:z[k] for k in z.files}
        initial=[]
        for variant in ['U','A','AD']:
            with np.load(ROOT/f'training/seed{seed}/{variant}/parameters.npz') as z:
                initial.append(z['initial']);metrics,_,_,_=evaluate(z['selected'],test)
            saved=next(r for r in scores if int(r['seed'])==seed and r['variant']==variant)
            for k,v in metrics.items():assert np.isclose(v,float(saved[k]),atol=1e-12)
            rows=[r for r in curves if int(r['seed'])==seed and r['variant']==variant]
            best=max(rows,key=lambda r:.1*float(r['validation_candidate_ap50'])+.9*float(r['validation_candidate_ap50_95']))
            assert int(best['epoch'])==int(saved['selected_epoch'])
        assert all(np.array_equal(initial[0],a) for a in initial[1:])
    for file in (ROOT/'gradients/vectors').glob('*.npz'):
        name=file.stem;mode,seed_token,variant,epoch_token=name.split('_')
        seed=int(seed_token[4:]);epoch=int(epoch_token[5:])
        with np.load(file) as z:g=z['gradient'];groups=z['group'];weight=z['weight'];ids=z['sample_id']
        rows=[r for r in detail if int(r['seed'])==seed and r['variant']==variant and r['mode']==mode and int(r['epoch'])==epoch]
        norms=np.linalg.norm(g.reshape(len(g),-1),axis=1)
        assert len(rows)==len(g)==288 and g.shape[1:]==(13,5)
        for row,n,w,sid in zip(rows,norms,weight,ids):
            assert int(row['sample_id'])==sid and 1<=w<2
            assert np.isclose(float(row['gradient_norm']),n,atol=1e-12)
            assert np.isclose(float(row['weight']),w,atol=1e-12)
        gg=[r for r in summary if int(r['seed'])==seed and r['variant']==variant and r['mode']==mode and int(r['epoch'])==epoch]
        assert np.isclose(sum(float(r['foreground_share']) for r in gg if r['foreground_share']!=''),1)
        for row in gg:
            mask=groups==row['group'];vector=g[mask].sum(0)
            assert int(row['count'])==mask.sum()
            assert np.isclose(np.linalg.norm(vector),float(row['norm_of_vector_sum']),atol=1e-12)
            assert np.linalg.norm(vector)<=norms[mask].sum()+1e-12
        assert np.allclose(sum((g[groups==r['group']].sum(0) for r in gg)),g.sum(0),atol=1e-12)
    for seed in cfg['paired_seeds']:
        weights={}
        for variant in ['AD','AM']:
            with np.load(ROOT/f'gradients/vectors/fixed_seed{seed}_{variant}_epoch050.npz') as z:weights[variant]=z['weight'][:192]
        assert np.isclose(weights['AD'].mean(),weights['AM'].mean(),atol=1e-12)
        reference=read(ROOT/f'gradients/reference_groups_seed{seed}.csv');mapping={r['sample_id']:r['group'] for r in reference}
        assert all(r['group']==mapping[r['sample_id']] for r in detail if int(r['seed'])==seed)
    report=dict(status='complete_numeric_example',paired_initialization='passed',validation_only_selection='passed',
        held_out_metric_recalculation='passed',all_gradient_vectors_and_group_decomposition='passed',
        fixed_reference_groups='passed',matched_additional_weight_budget='passed',
        runs=len(scores),epoch_rows=len(curves),gradient_target_rows=len(detail),
        gradient_vector_files=len(list((ROOT/'gradients/vectors').glob('*.npz'))),
        actual_parameter_count=65,full_A4_network_training_executed=False,
        supports_real_A4_empirical_claim=False)
    (ROOT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
