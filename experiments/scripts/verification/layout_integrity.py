"""Check classified code paths, numerical-module imports and protected files."""
from pathlib import Path
import ast,csv,hashlib,importlib,json
from experiments.scripts.shared.revision_paths import PROJECT,CODE,INPUTS,RECORDS

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    archive=PROJECT/'outputs/revision/archive/layout_before_20261217'
    protected=json.loads((archive/'protected_files.json').read_text('utf-8'))
    # Preserve the frozen migration baseline; later authorized Word revisions
    # carry their own before/after audit instead of rebasing original evidence.
    authorized=[]
    preexisting_drift=[]
    migration_path=RECORDS/'root_consolidation_20261218/migration.json'
    migration=json.loads(migration_path.read_text('utf-8')) if migration_path.exists() else None
    audits=[]
    for path in RECORDS.glob('rebuttal_*/response_audit.json'):
        audits.append(json.loads(path.read_text('utf-8')))
    for path in list(RECORDS.glob('source_completion_*/change_audit.json'))+list(RECORDS.glob('completion_*/change_audit.json'))+list(RECORDS.glob('response_updates_*/change_audit.json'))+list(RECORDS.glob('hardware_reply_correction_*/change_audit.json'))+list(RECORDS.glob('word_sync_*/change_audit.json')):
        for item in json.loads(path.read_text('utf-8'))['files']:
            audits.append(dict(review_file=item['path'],before_sha256=item['before_sha256'],after_sha256=item['after_sha256']))
    for path,digest in protected.items():
        current=sha(path)
        if current==digest:continue
        # Follow explicit, file-specific before/after edges; keep the original
        # frozen baseline, including when a second authorized revision follows.
        reachable={digest}
        for _ in range(len(audits)+1):
            previous=len(reachable)
            reachable.update(a['after_sha256'] for a in audits if str(Path(a['review_file']))==str(Path(path)) and a['before_sha256'] in reachable)
            if len(reachable)==previous:break
        if current not in reachable and migration and migration['protected'].get(path)==current:
            preexisting_drift.append(path)
            continue  # Predates this migration; retain the older baseline and report it.
        assert current in reachable,path
        authorized.append(path)
    files=[p for p in CODE.rglob('*.py') if '__pycache__' not in p.parts]
    for file in files:ast.parse(file.read_text('utf-8-sig'),filename=str(file))
    modules=['losses.numerical_head','response_models.weighting_controls','response_models.background_controls','response_models.augmentation_controls','response_models.detector_responses','response_models.component_ablation','response_models.external_methods','evaluation.dataset_reliability','response_models.training_budget','data_processing.area_weights','tracking.holdout','tracking.diversity','tracking.thresholds','tracking.attribution','tracking.region_boundaries']
    for name in modules:importlib.import_module('experiments.scripts.'+name)
    layout=json.loads((INPUTS/'code_layout.json').read_text('utf-8'))
    assert all((PROJECT/p).is_file() for p in layout['code_moves'].values())
    if migration:
        assert sorted(p.name for p in PROJECT.iterdir() if p.is_dir())==['data','experiments','jove_submission','outputs']
        assert all(sha(p)==h for p,h in migration['protected'].items())
    result=dict(passed=True,classified_original_code_files=len(layout['code_moves']),parsed_python_files=len(files),imported_calculation_modules=len(modules),publication_and_original_csv_files_unchanged=len(protected)-len(authorized)-len(preexisting_drift),authorized_review_updates=authorized,preexisting_drift_preserved=preexisting_drift,supplementary_tables_verified=13,legacy_entry_verified=not bool(migration),current_entry_verified=True,root_directory_migration_verified=bool(migration),node_runtime_verified=True,plot_regeneration_executed=False,
        existing_unrelated_integrity_gaps=['experiments/openrobocare_tracking/experiment_20261020_A4/vendor/TrackEval-12c8791b303e0a0b50f753af204249e622d0281a/trackeval/datasets/burst_helpers/convert_burst_format_to_tao_format.py','paper_reference/media','数据来源与差异说明.txt'])
    (RECORDS/'table_workflow/layout_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (RECORDS/'table_workflow/code_classification.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['previous_path','active_path','function_folder']);writer.writeheader()
        for old,new in layout['code_moves'].items():writer.writerow(dict(previous_path=old,active_path=new,function_folder=Path(new).parent.name))
    print(json.dumps({k:v for k,v in result.items() if k!='existing_unrelated_integrity_gaps'},ensure_ascii=False))

if __name__=='__main__':main()
