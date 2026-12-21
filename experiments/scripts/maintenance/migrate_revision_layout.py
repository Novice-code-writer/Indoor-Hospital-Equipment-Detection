"""One-time, reversible classification of the existing revision workflow.

Original scripts are archived before relocation. Legacy paths become import/CLI
forwarders; numerical inputs and publication files are protected by hashes.
"""
from pathlib import Path
import hashlib,json,shutil,re

PROJECT=Path(__file__).resolve().parents[3]
OLD=PROJECT/'revision_learning_extension';SCRIPTS=PROJECT/'experiments/scripts'
DEST=PROJECT/'outputs/revision';INPUTS=PROJECT/'data/revision'
ARCHIVE=DEST/'archive/layout_before_20261217'

UPSTREAM={
'core.py':'losses/numerical_head.py',
'build_complete_example.py':'response_models/weighting_controls.py',
'complete_example_materials.py':'reporting/weighting_results.py',
'verify_complete_example.py':'verification/weighting_example.py',
'background_control.py':'response_models/background_controls.py',
'background_materials.py':'reporting/background_results.py',
'augmentation_control.py':'response_models/augmentation_controls.py',
'augmentation_materials.py':'reporting/augmentation_results.py',
'comparison_records.py':'response_models/detector_responses.py',
'detector_ablation_records.py':'response_models/component_ablation.py',
'detector_ablation_materials.py':'reporting/component_results.py',
'horizontal_comparison.py':'response_models/external_methods.py',
'comparison_materials.py':'reporting/external_results.py',
'tracking_selection.py':'tracking/candidate_replay.py',
'tracking_selection_materials.py':'reporting/tracking_comparison.py',
'tracking_holdout.py':'tracking/holdout.py',
'tracking_diversity.py':'tracking/diversity.py',
'tracking_thresholds.py':'tracking/thresholds.py',
'tracking_attribution.py':'tracking/attribution.py',
'region_boundary.py':'tracking/region_boundaries.py',
'area_weight_distribution.py':'data_processing/area_weights.py',
'dataset_reliability.py':'evaluation/dataset_reliability.py',
'training_budget_sensitivity.py':'response_models/training_budget.py'}
CURRENT={
'run.py':'response_models/revision_scenarios.py',
'consolidate_tables.py':'analysis/revision_tables.py',
'complete_supplementary_tables.py':'response_models/additional_tracking.py',
'loss_rules.py':'losses/area_difficulty.py',
'build_revision_tables.py':'workflows/revision_tables.py',
'export_revision_tables.py':'reporting/export_tables.py',
'finalize_supplementary_tables.py':'verification/finalize_tables.py',
'generate_readme.py':'documentation/revision_readme.py',
'table_support/paths.py':'common/revision_paths.py',
'table_support/registry.py':'common/table_registry.py',
'table_support/verify.py':'verification/revision_tables.py',
'export_consolidated_tables.mjs':'reporting/export_revision_tables.mjs'}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def module(rel):return 'experiments.scripts.'+rel[:-3].replace('/','.')
def safe(path):
    path=path.resolve()
    assert path.is_relative_to(PROJECT) and path!=PROJECT,path
    return path
def move(source,target):
    safe(source);safe(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    assert not target.exists(),target
    shutil.move(str(source),str(target))
def stub(mod):
    return ('"""Compatibility entry; active implementation: '+mod+'."""\n'
            'from pathlib import Path\nimport sys,importlib,runpy\n'
            "_root=next(p for p in Path(__file__).resolve().parents if (p/'experiment.py').is_file())\n"
            'sys.path.insert(0,str(_root))\n'
            "if __name__=='__main__':runpy.run_module('"+mod+"',run_name='__main__')\n"
            "else:sys.modules[__name__]=importlib.import_module('"+mod+"')\n")

def main():
    assert not (INPUTS/'code_layout.json').exists(),'Migration already recorded; use the normal workflow.'
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    external=PROJECT.parents[1]
    protected=list((external/'翟博明 图表').glob('*'))+list(external.glob('*.docx'))+list(external.glob('*.xlsx'))+list((PROJECT/'data/paper_tables').glob('*.csv'))
    protected=[p for p in protected if p.is_file()]
    before={str(p):sha(p) for p in protected}
    (ARCHIVE/'protected_files.json').write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copy2(PROJECT/'README.md',ARCHIVE/'project_README.md')
    shutil.copy2(PROJECT/'checksums.json',ARCHIVE/'checksums.json')
    moves={};originals={}
    for base,mapping in [(PROJECT/'supplementary_area_weighting/code',UPSTREAM),(OLD/'code',CURRENT)]:
        for filename,rel in mapping.items():
            src=base/filename;target=SCRIPTS/rel
            originals[str(src.relative_to(PROJECT))]=sha(src)
            backup=ARCHIVE/src.relative_to(PROJECT);backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,backup)
            move(src,target);moves[str(src.relative_to(PROJECT)).replace('\\','/')]=str(target.relative_to(PROJECT)).replace('\\','/')
    move(OLD/'records',DEST/'records')
    move(OLD/'materials',DEST/'materials')
    move(DEST/'records/imported',INPUTS/'imported')
    move(DEST/'records/table_consolidation_20261217/sources',INPUTS/'table_sources')
    move(OLD/'code/reference_sources',INPUTS/'source_snapshots')
    # Preserve source licenses together with the vendored tracking implementation.
    move(PROJECT/'supplementary_area_weighting/code/tracking_selection_vendor',PROJECT/'experiments/vendor/candidate_tracking')
    move(PROJECT/'supplementary_area_weighting/code/reliability_vendor',PROJECT/'experiments/vendor/reliability_metrics')
    aliases={Path(a).stem:module(b) for a,b in UPSTREAM.items()}
    for rel in list(UPSTREAM.values())+list(CURRENT.values()):
        p=SCRIPTS/rel
        if p.suffix!='.py':continue
        text=p.read_text('utf-8')
        if rel in UPSTREAM.values():
            # Keep frozen branch records at their original provenance location.
            text=re.sub(r'Path\(__file__\)\.resolve\(\)\.parents\[1\]',"__import__('experiments.scripts.shared.revision_paths',fromlist=['LEGACY']).LEGACY",text)
            for name,mod in aliases.items():
                text=re.sub(r'(?m)^from '+re.escape(name)+r' import ', 'from '+mod+' import ',text)
                parent,leaf=mod.rsplit('.',1)
                text=re.sub(r'(?m)^import '+re.escape(name)+r' as (\w+)',r'from '+parent+' import '+leaf+r' as \1',text)
                text=re.sub(r'(?m)^import '+re.escape(name)+r'\s*$', 'import '+mod+' as '+name,text)
            if rel=='tracking/candidate_replay.py':text=text.replace("Path(__file__).parent / 'tracking_selection_vendor'","PROJECT / 'experiments/vendor/candidate_tracking'")
            if rel=='evaluation/dataset_reliability.py':text=text.replace("PACKAGE/'code/reliability_vendor/metrics.py'","PROJECT/'experiments/vendor/reliability_metrics/metrics.py'")
            if rel=='reporting/external_results.py':
                text=re.sub(r"    spec=importlib.util.spec_from_file_location\('comparison_records'.*?spec.loader.exec_module\(module\)","    from experiments.scripts.response_models import detector_responses as module",text)
        else:
            text=text.replace('from table_support.paths import ','from experiments.scripts.shared.revision_paths import ')
            text=text.replace('from table_support.registry import ','from experiments.scripts.shared.table_registry import ')
            text=text.replace('from table_support.verify import ','from experiments.scripts.verification.revision_tables import ')
            text=text.replace('from .paths import ','from experiments.scripts.shared.revision_paths import ')
            text=text.replace('from loss_rules import ','from experiments.scripts.losses.area_difficulty import ')
            text=text.replace('from consolidate_tables import ','from experiments.scripts.analysis.revision_tables import ')
            text=text.replace('import tracking_selection as q','from experiments.scripts.tracking import candidate_replay as q')
        p.write_text(text,encoding='utf-8')
    # Restore only lightweight compatibility files at the previous script paths.
    for old,new in moves.items():
        src=PROJECT/old
        if src.suffix=='.py':src.parent.mkdir(parents=True,exist_ok=True);src.write_text(stub(module(new.removeprefix('experiments/scripts/'))),encoding='utf-8')
    for root in [PROJECT/'experiments',SCRIPTS]+[p for p in SCRIPTS.iterdir() if p.is_dir()]:
        if root.name=='__pycache__':continue
        init=root/'__init__.py'
        if not init.exists():init.write_text('"""Hospital equipment experiment modules."""\n',encoding='utf-8')
    INPUTS.mkdir(exist_ok=True)
    (INPUTS/'code_layout.json').write_text(json.dumps(dict(code_moves=moves,original_code_hashes=originals,archive=str(ARCHIVE.relative_to(PROJECT)).replace('\\','/')),ensure_ascii=False,indent=2),encoding='utf-8')
    assert all(sha(Path(p))==h for p,h in before.items())
    print('Moved',len(moves),'active code files; original publication files unchanged.')

if __name__=='__main__':main()
