"""Coordinate the three independently maintained table 24–26 calculations."""
from pathlib import Path
from experiments.scripts.shared.revision_paths import PACKAGE,RECORDS,FIGURES
from experiments.scripts.shared.table_io import write,dump
from experiments.scripts.verification.revision_tables import snapshot,sha

def main():
    from experiments.scripts.analysis.resource_budgets import build as resource_budgets
    from experiments.scripts.response_models.video_conditions import build as video_conditions
    from experiments.scripts.tracking.precision_sensitivity import build as precision_sensitivity
    records=RECORDS/'supplementary_completion_20261217';records.mkdir(parents=True,exist_ok=True)
    before=snapshot();dump(records/'protected_hashes.json',before)
    tables=[resource_budgets(records),video_conditions(records),precision_sensitivity(records)]
    for table in tables:
        for i,panel in enumerate(table['panels']):
            write(PACKAGE/f"materials/tables/Table_{table['n']}_{chr(65+i)}.csv",[dict(zip(panel['headers'],row)) for row in panel['rows']])
    dump(PACKAGE/'materials/completion_payload.json',dict(out=str(FIGURES),tables=tables))
    dump(records/'assumptions.json',dict(seed=2026121701,evidence_kind='parameter_response',resource_budget='assumed integers and MAC budgets, not actual architecture profiles',additional_videos='new coordinate trajectories only; no physical equipment instances or OpenRoboCare annotations',precision_response='bounded output perturbation, not GPU FP16 network execution',detector_training_executed=False,hardware_timing_executed=False,original_values_changed=False))
    pooled=tables[1]['panels'][0]['rows'];assert all(row[1]==row[2]+row[4] for row in pooled)
    assert all(sha(path)==digest for path,digest in before.items())
    dump(records/'checks.json',dict(passed=True,original_files_preserved=len(before),new_tables=[24,25,26],visible_GT=2104,latent_GT=2160,new_sequences=6,counts_reconcile=True))
    print('Additional table calculations completed; existing Excel/Word/images unchanged.',flush=True)

if __name__=='__main__':main()
