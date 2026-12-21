"""Check the design and NumPy weighting rules; no network training is performed."""
from pathlib import Path
import csv, json, importlib.util, hashlib
import numpy as np
from a4_weighting_reference import weights, reference_groups

ROOT=Path(__file__).resolve().parents[1]

def write_csv(path,header,rows=()):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=header);w.writeheader();w.writerows(rows)

def main():
    cfg=json.loads((ROOT/'code/a4_protocol.json').read_text('utf-8'))
    kwargs=dict(gt_area=np.array([.001,.04]),valid_gt=np.array([True,True]),
        assigned_gt=np.array([0,1,0]),foreground=np.array([True,True,False]),
        probabilities=np.array([[.9,.02],[.7,.2],[.4,.2]]),
        soft_targets=np.array([[.9,0],[0,.5],[0,0]]),gt_classes=np.array([0,1]),
        matched_iou=np.array([.8,.2,np.nan]))
    r={mode:weights(**kwargs,mode=mode) for mode in ['uniform','area','area_difficulty','area_matched']}
    expected=1+np.maximum(.0205-kwargs['gt_area'],0)/(.0205+1e-6)
    assert np.allclose(r['area']['gt_weight'],expected)
    assert np.all(r['uniform']['location_weight']==1)
    assert np.allclose(weights(**kwargs,mode='area',gain=0)['location_weight'],1)
    assert np.all(r['area_difficulty']['gt_weight']<=r['area']['gt_weight'])
    assert np.all(r['area_difficulty']['location_weight']>=1)
    assert all(v['location_weight'][-1]==1 for v in r.values())
    assert np.isclose(r['area']['mean_classification_difficulty'][1],.7)
    assert np.isclose(r['area_matched']['location_weight'][:2].sum(),r['area_difficulty']['location_weight'][:2].sum())
    equal={**kwargs,'gt_area':np.array([.01,.01])}
    assert np.all(weights(**equal,mode='area')['gt_weight']==1)
    one={**kwargs,'valid_gt':np.array([True,False]),'foreground':np.array([True,False,False])}
    assert np.all(weights(**one,mode='area')['location_weight']==1)
    none={**kwargs,'foreground':np.zeros(3,dtype=bool)}
    assert np.all(weights(**none,mode='area_difficulty')['location_weight']==1)
    empty={**none,'gt_area':np.array([]),'valid_gt':np.array([],dtype=bool),'gt_classes':np.array([],dtype=int)}
    assert np.all(weights(**empty,mode='area_difficulty')['location_weight']==1)
    group=reference_groups([.001,.001,.001,.001],[True]*4,[2,2,2,0],[.05,.5,.2,0],[.8,.4,.6,0])
    assert group.tolist()==['small_easy','small_hard','small_intermediate','reference_unassigned']
    rows=[dict(run_id=f'{v}_seed{s}',seed=s,variant=v,architecture='A4',epochs=cfg['training']['epochs'],
        rule=cfg['variant_rules'][v],status='planned',initialization_pair=f'seed{s}_shared_A4_state')
        for s in cfg['paired_seeds'] for v in cfg['primary_variants']]
    write_csv(ROOT/'materials/tables/A4_run_plan.csv',list(rows[0]),rows)
    schemas={
        'training_epochs':['run_id','seed','variant','epoch','train_box_loss','train_cls_loss','train_dfl_loss','validation_mAP50','validation_mAP50_95','validation_fitness','mean_fg_weight','lr'],
        'detection_results':['run_id','seed','variant','selected_epoch','split','category','size_group','gt_count','mAP50','mAP50_95','recall_conf025_iou050','fp','fn','weights_sha256'],
        'gradient_targets':['seed','variant','diagnostic_mode','epoch','image_id','gt_id','reference_group','current_assignment_count','gt_relative_area','mean_class_difficulty','mean_iou','target_weight','gradient_l2_norm','parameter_scope'],
        'gradient_groups':['seed','variant','diagnostic_mode','epoch','reference_group','gt_count','assigned_gt_count','foreground_locations','sum_individual_norms','foreground_norm_share','norm_of_vector_sum','cosine_with_total_gradient','parameter_scope'],
        'initialization_and_data':['run_id','seed','variant','initial_state_sha256','buffers_sha256','train_list_sha256','validation_list_sha256','test_list_sha256','augmentation_settings_sha256','runtime_versions'],
        'probe_manifest':['image_id','relative_image_path','image_sha256','labels_sha256','gt_id','gt_relative_area','reference_seed','reference_epoch','reference_group']}
    for key,header in schemas.items():write_csv(ROOT/f'records/a4_design/schemas/{key}.csv',header)
    report=dict(status='design_only',numerical_reference_checks='passed',planned_runs=len(rows),result_rows_created=0,
        numpy_version=np.__version__,torch_available=bool(importlib.util.find_spec('torch')),
        ultralytics_available=bool(importlib.util.find_spec('ultralytics')),
        training_executed=False,network_loss_equivalence_checked=False,
        network_gradient_decomposition_checked=False,
        source_model_sha256=hashlib.sha256((ROOT.parent/cfg['source_model']).read_bytes()).hexdigest(),
        preflight='Full dataset image accessibility and compatible Torch/Ultralytics environment must be checked before execution.')
    target=ROOT/'records/a4_design/design_checks.json';target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
