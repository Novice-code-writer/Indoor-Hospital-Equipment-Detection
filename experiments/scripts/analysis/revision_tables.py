"""Consolidate reviewer-facing tables without changing original paper values."""
from pathlib import Path
from copy import deepcopy
import csv,json,hashlib,shutil

from experiments.scripts.shared.revision_paths import PACKAGE as PACK,PROJECT,BASE,FIGURES as OUT,INPUTS
REC=PACK/'records/table_consolidation_20261217'

def load(p):return json.loads(Path(p).read_text('utf-8'))
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def number(v):
    try:return int(v)
    except ValueError:
        try:return float(v)
        except ValueError:return v
def build():
    REC.mkdir(parents=True,exist_ok=True)
    legacy=PACK/'records/legacy_table_payload.json'
    if not legacy.exists():shutil.copyfile(PACK/'materials/table_payload.json',legacy)
    old={t['n']:t for t in load(legacy)['tables']}
    tables=[];mapping=[];source_index=[]
    def source(rel):
        p=PROJECT/rel;target=INPUTS/'table_sources'/p.name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target);source_index.append(dict(path=str(p),snapshot=str(target.relative_to(PROJECT)),sha256=sha(p)))
        return read(p)
    def panel(label,headers,rows,notes,formats=None):
        return dict(label=label,headers=headers,rows=rows,notes=notes if isinstance(notes,list) else [notes],formats=formats or ['@' if any(isinstance(r[i],str) for r in rows) else '0.000' for i in range(len(headers))])
    def prior(n,label):
        t=deepcopy(old[n]);return panel(label,t['headers'],t['rows'],t['notes'],t['formats'])
    def add(n,title,panels,oldids,review):
        tables.append(dict(n=n,title=f'Table {n}. '+title,panels=panels,filename=f'Table {n}.xlsx',review=review))
        mapping.append(dict(current=n,previous=';'.join(map(str,oldids)),review=review,title=title))

    r=source('outputs/revision/materials/tracking_attribution/tables/T1_stage_coverage.csv')
    names={'saved_candidates':'Saved candidates','tracker_score_eligible':'Score-eligible candidates','updated_or_initialized_states':'Updated or initialized states','returned_confirmed_tracks':'Confirmed returned tracks'}
    a=panel('A. Stage-wise observation coverage',
      ['Stage','Observations','Matched GT','FP','FN','Coverage (%)'],
      [[names[x['stage']]]+[number(x[k]) for k in ['observations','TP','FP','FN','coverage_pct']] for x in r if x['sequence']=='ALL'],
      'Six controlled sequences contain 2,115 visible GT boxes. Coverage = matched GT / 2,115. Fixed A4-candidate snapshots describe observation losses, not isolated causal effects.', ['@','0','0','0','0','0.00'])
    r=source('outputs/revision/materials/tracking_attribution/tables/T4_HOTA_components.csv')
    b=panel('B. Detection and association components', ['Input','Tracker','DetA (%)','AssA (%)'],
      [['Oracle' if x['layer']=='oracle' else 'E2E',x['association'],float(x['DetA']),float(x['AssA'])] for x in r if x['sequence']=='ALL'],
      'DetA, detection accuracy; AssA, association accuracy. Corresponding HOTA, IDF1, FP and FN are already reported in original Table 10 and are not repeated in Panel B. Oracle uses GT boxes at 0.99 confidence; E2E uses archived A4 outputs.', ['@','@','0.00','0.00'])
    add(14,'Observation Loss and Detection–Association Decomposition',[a,b],[14,15],'R3-03')
    r=source('outputs/revision/materials/region_boundary/tables/B2_pooled_sensitivity.csv')
    a=panel('', ['Boundary set','Axis','Offset (px)','Relabeled observations','Valid-return changes','Consecutive changes','Gap-spanning changes'],
      [[{'baseline':'Original','internal':'Internal','all_edges':'All edges'}[x['family']],'None' if x['axis']=='none' else x['axis']]+[number(x[k]) for k in ['offset_pixels','label_changes_from_original','successive_valid_changes','consecutive_changes','gap_spanning_changes']] for x in r],
      'Fixed nine-clip outputs comprise 2,977 observations. Valid-return changes = consecutive changes + gap-spanning changes. Internal offsets preserve image-perimeter edges; all-edge offsets also move perimeter edges. These are predicted-label sensitivities, not ground-truth movement events.', ['@','@','0','0','0','0','0'])
    add(15,'Boundary Sensitivity and Region-Event Definitions',[a],[16],'R3-08')
    r=source('outputs/revision/materials/dataset_reliability/tables/R4_paired_bootstrap.csv')
    a=panel('', ['Split','Metric','Images','Draws','A4 − A2 (pp)','95% CI lower (pp)','95% CI upper (pp)'],
      [['Validation' if x['split']=='val' else 'Test','AP50' if x['metric']=='AP50' else 'AP50–95',int(x['images']),int(x['replicates'])]+[float(x[k]) for k in ['delta_A4_minus_A2_pp','CI_low_pp','CI_high_pp']] for x in r],
      'Paired image-bootstrap differences use existing coordinate replay. Absolute A2/A4 AP values are not repeated; original detector values remain unchanged. Replay offsets are at most 0.0180 pp. Intervals concern fixed-checkpoint image sampling, not repeated-training variability.', ['@','@','0','0','0.000','0.000','0.000'])
    add(16,'Paired Fixed-Checkpoint AP Uncertainty',[a],[17],'R3-10')

    a=prior(18,'A. Joint area–difficulty weighting (P series)')
    b=prior(19,'B. Fixed-parameter gradient diagnostic (P series)')
    c=prior(20,'C. Local hard-background weighting (B series)')
    for pp in [a,b]:
        for row in pp['rows']:row[0]='P-'+row[0]
    for row in c['rows']:row[0]='B-'+row[0]
    c['notes']=['B-series results use separate inputs from the P series. B-U/B-A/B-AH are unit, foreground-area and foreground-area plus local hard-background rules. FP values are five-run means. They are not a shared factorial experiment with Panels A/B.']
    a['notes']=['P-series 65-parameter numerical head, five paired seeds and batch 64. P-U/P-A/P-AD mean unit, area and joint area/difficulty weights. This mechanism example is separate from manuscript batch-1 complete-detector results.']
    b['notes']=['P-series epoch-50 fixed parameters and fixed easy/difficult groups; mean target counts are averaged over five seeds. Foreground shares use sums of individual gradient norms. P-AM is an equal-extra-weight-budget probe, not a separately trained detector.']
    add(17,'Weighting Controls and Gradient Diagnostics',[a,b,c],[18,19,20],'R1-01;R1-02;R3-09')
    add(18,'Augmentation Geometry and Area-Weight Distribution',[prior(21,'A. Annotation retention under augmentation'),prior(27,'B. Area-weight distributions across Mosaic phases')],[21,27],'R1-03;R3-09')
    add(19,'Component and External-Method Candidate Profiles',[prior(22,'A. Component-profile response'),prior(23,'B. External-method response profiles')],[22,23],'R1-04;R1-05;R3-02')
    ref=next(x for x in old[24]['rows'] if x[0]=='A4')
    delta=[[x[0]]+[x[i]-ref[i] for i in [1,2,4,5,6]] for x in old[24]['rows'] if x[0]!='A4']
    a=panel('A. Difference from the archived A4 reference',
      ['Input profile','Δ IDF1 (pp)','Δ HOTA (pp)','Δ Strict region (pp)','Δ Event recall (pp)','Δ Full-GT MAE (s)'],delta,
      'Differences are profile minus original A4. Original A4 absolute values are retained in the tracking and region-result tables.',['@']+['0.000']*5)
    add(20,'Tracking-Input Response and Geometric Diversity',[a,prior(25,'B. Additional geometry and observation-quality conditions')],[24,25],'R3-01;R3-06')
    add(21,'Threshold Sensitivity under Fixed Candidate Conditions',[prior(26,'')],[26],'R3-07')
    add(22,'Training-Budget and Seed Response Scenario',[prior(28,'')],[28],'R3-10')
    baseline,rounded=old[30]['rows']
    delta=[[rounded[i]-baseline[i] for i in range(1,len(baseline))]]
    b=panel('B. Effect of binary16 rounding of archived outputs',
      ['Δ IDF1 (pp)','Δ HOTA (pp)','Δ FP','Δ FN','Δ Strict region (pp)','Δ Event recall (pp)','Δ Full-GT MAE (s)'],delta,
      'Differences are rounded outputs minus archived outputs. Coordinates and confidence are rounded to binary16 before the tracker.',['0.000','0.000','0','0','0.000','0.000','0.000'])
    add(23,'Latency Scenarios and Output-Rounding Sensitivity',[prior(29,'A. Repeated-latency scenarios'),b],[29,30],'R3-11')

    # Proxy complexity does not describe the article model; keep it in code records only.
    (REC/'proxy_complexity_excluded.json').write_text(json.dumps(old[31],ensure_ascii=False,indent=2),'utf-8')
    mapping.append(dict(current='archive only',previous='31',review='R3-11',title='Proxy convolution graph; not actual model complexity'))
    payload=dict(out=str(OUT),tables=tables)
    (PACK/'materials/table_payload.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),'utf-8')
    (REC/'source_index.json').write_text(json.dumps(source_index,ensure_ascii=False,indent=2),'utf-8')
    with (REC/'number_mapping.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(mapping[0]));w.writeheader();w.writerows(mapping)
    numeric=PACK/'materials/tables'
    archive=REC/'prior_numeric_tables';archive.mkdir(exist_ok=True)
    # Preserve the separate 24–26 completion outputs during a 14–23 rebuild.
    for p in numeric.glob('Table_*.csv'):
        if int(p.stem.split('_')[1]) not in range(14,24):continue
        shutil.move(str(p),str(archive/p.name))
    for t in tables:
        for pi,pp in enumerate(t['panels']):
            path=numeric/f'Table_{t["n"]}_{chr(65+pi)}.csv'
            with path.open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f);w.writerow(pp['headers']);w.writerows(pp['rows'])
    print('Consolidated into 10 supplemental table files, numbered 14–23; proxy complexity archived.')
    return payload

if __name__=='__main__':build()
