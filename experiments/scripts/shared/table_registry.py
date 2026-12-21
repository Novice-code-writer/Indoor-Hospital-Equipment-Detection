"""Table-to-code and table-to-record links; paths are project-relative."""
import json
from experiments.scripts.shared.revision_paths import PACKAGE,PROJECT,RECORDS,WORKFLOW_RECORDS,INPUTS

# Branch, numeric generator modules, authoritative table-input files.
SOURCES={
14: [('tracking_attribution',['tracking_attribution.py'],['T1_stage_coverage.csv','T4_HOTA_components.csv'])],
15: [('region_boundary',['region_boundary.py'],['B2_pooled_sensitivity.csv'])],
16: [('dataset_reliability',['dataset_reliability.py'],['R4_paired_bootstrap.csv'])],
17: [('complete_example',['build_complete_example.py','complete_example_materials.py','core.py'],['P2_detection_summary.csv','P4_fixed_gradient_summary.csv']),('background_control',['background_control.py','background_materials.py'],['B1_candidate_metrics.csv'])],
18: [('augmentation_control',['augmentation_control.py','augmentation_materials.py'],['C2_geometry_summary.csv']),('area_weight_distribution',['area_weight_distribution.py'],['W1_phase_distribution.csv'])],
19: [('detector_ablation',['detector_ablation_records.py','detector_ablation_materials.py','comparison_records.py'],['F4_test_summary.csv','F1_configuration_path.csv']),('horizontal_comparison',['horizontal_comparison.py','comparison_materials.py'],['D4_replay_test_summary.csv'])],
20: [('tracking_selection',['tracking_selection.py','tracking_selection_materials.py'],['Q8_compact_comparison.csv']),('tracking_diversity',['tracking_diversity.py'],['D1_pooled_metrics.csv'])],
21: [('tracking_thresholds',['tracking_thresholds.py'],['T1_pooled_metrics.csv'])],
22: [('training_budget_sensitivity',['training_budget_sensitivity.py'],['U1_response_summary.csv'])],
23: [],24: [],25: [],26: []}

def build_registry():
    payloads=[PACKAGE/'materials/table_payload.json',PACKAGE/'materials/completion_payload.json']
    rows=[]
    for file in payloads:
        for table in json.loads(file.read_text('utf-8'))['tables']:
            n=table['n'];branches=[];codes=[];sources=[];records=[]
            for branch,modules,names in SOURCES[n]:
                branches.append(branch)
                codes.extend('supplementary_area_weighting/code/'+m for m in modules)
                sources.extend('outputs/revision/materials/'+branch+'/tables/'+name for name in names)
                records.append('outputs/revision/records/'+branch)
            if n<=23:
                codes+=['experiments/scripts/response_models/revision_scenarios.py','experiments/scripts/analysis/revision_tables.py']
            else:codes.append('experiments/scripts/workflows/additional_tables.py')
            if n==23:
                records+=['outputs/revision/records/generated/runtime','outputs/revision/records/generated/fp16_output_rounding']
                codes+=['supplementary_area_weighting/code/tracking_selection.py']
            if n>=24:
                records.append('outputs/revision/records/supplementary_completion_20261217/'+{24:'resource_budget',25:'video_evaluation',26:'precision_response'}[n])
                if n>=25:codes.append('supplementary_area_weighting/code/tracking_selection.py')
            rows.append(dict(table=n,title=table['title'],source_branches=branches,
                generator_files=list(dict.fromkeys(codes)),source_csv=sources,record_directories=records,
                payload=file.relative_to(PROJECT).as_posix(),
                result_csv=[f"outputs/revision/materials/tables/Table_{n}_{chr(65+i)}.csv" for i in range(len(table['panels']))],
                excel=f'../../翟博明 图表/Table {n}.xlsx',
                exporter='experiments/scripts/reporting/export_revision_tables.mjs',
                export_arguments=['--completion'] if n>=24 else []))
    layout=json.loads((INPUTS/'code_layout.json').read_text('utf-8'))
    moves=layout['code_moves']
    for row in rows:
        row['generator_files']=[moves.get(p,p) for p in row['generator_files']]
        if row['table']>=24:row['generator_files'].append(layout['additional_calculations'][str(row['table'])])
        row['exporter']='experiments/scripts/reporting/export_revision_tables.mjs'
        for path in row['generator_files']+row['source_csv']+row['record_directories']+row['result_csv']:
            if not (PROJECT/path).exists():raise FileNotFoundError(path)
    WORKFLOW_RECORDS.mkdir(parents=True,exist_ok=True)
    (WORKFLOW_RECORDS/'table_registry.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    return rows
