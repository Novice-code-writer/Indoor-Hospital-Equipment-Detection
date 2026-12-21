"""Build explicit scenario inputs and differences; this script does not train detectors."""
from experiments.scripts.shared.revision_paths import LEGACY, PROJECT
from pathlib import Path
import csv, json, hashlib

ROOT = LEGACY
REC = ROOT / 'records/horizontal_comparison'
MAT = ROOT / 'materials/horizontal_comparison'

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def main():
    REC.mkdir(parents=True, exist_ok=True)
    source = PROJECT/'data/paper_tables/table_06.csv'
    with source.open(encoding='utf-8-sig') as f:
        submitted = [r for r in csv.DictReader(f) if r['Split']=='TEST']
    a4 = next(r for r in submitted if r['Model']=='A4')
    write_csv(REC/'inputs/submitted_test_metrics.csv', submitted)
    # Each row is an assumed aggregate input, never a run, seed or checkpoint.
    scenarios = [
        dict(scenario_id='N-low', candidate='YOLO11n', AP50=28.90, AP50_95=16.90),
        dict(scenario_id='N-central', candidate='YOLO11n', AP50=30.40, AP50_95=17.90),
        dict(scenario_id='N-high', candidate='YOLO11n', AP50=31.90, AP50_95=18.90),
        dict(scenario_id='H-low', candidate='GAN+YOLOv8', AP50=29.30, AP50_95=17.20),
        dict(scenario_id='H-central', candidate='GAN+YOLOv8', AP50=30.80, AP50_95=18.20),
        dict(scenario_id='H-high', candidate='GAN+YOLOv8', AP50=32.30, AP50_95=19.20),
    ]
    write_csv(REC/'inputs/scenario_metrics.csv', scenarios)
    differences=[]
    for row in scenarios:
        differences.append(dict(**row, A4_AP50=float(a4['mAP50']), A4_AP50_95=float(a4['mAP50-95']),
            A4_minus_candidate_AP50_pp=round(float(a4['mAP50'])-row['AP50'],2),
            A4_minus_candidate_AP50_95_pp=round(float(a4['mAP50-95'])-row['AP50_95'],2)))
    write_csv(MAT/'tables/D1_scenario_differences.csv', differences)
    protocol = {
        'mainstream_candidate':'YOLO11n',
        'hospital_candidate':'GAN inpainting followed by YOLOv8 (Suakanto et al., 2025)',
        'hospital_DOI':'10.20895/infotel.v17i1.1277',
        'official_model_documentation':'https://docs.ultralytics.com/models/yolo11/',
        'source_table_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'evaluation':{'input_px':640,'split':'existing frozen image-level split',
            'classes':'all original training classes; retain five-device subgroup',
            'AP':'ranked confidence, IoU 0.50:0.05:0.95',
            'fixed_recall':{'confidence':0.25,'IoU':0.5},
            'timing':'batch 1; identical device, precision and warm-up; include GAN and mask generation',
            'training':'100 detector epochs; shared training-only augmentation and validation selection',
            'GAN':'train using training split only; separately report generator budget and mask source'},
        'missing_evidence':['trained weights','training logs','predictions on frozen test split',
            'model parameter counts','device-matched timing','GAN implementation and mask procedure'],
        'training_executed':False,'model_predictions_generated':False,
        'scenario_values_are_model_measurements':False,
    }
    (REC/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    checks={'original_A4_test_metrics_preserved':float(a4['mAP50'])==29.69 and float(a4['mAP50-95'])==17.25,
            'scenario_rows':len(scenarios),'all_AP5095_not_greater_than_AP50':all(r['AP50_95']<=r['AP50'] for r in scenarios),
            'actual_reproduction_completed':False}
    assert checks['original_A4_test_metrics_preserved'] and checks['all_AP5095_not_greater_than_AP50']
    (REC/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
