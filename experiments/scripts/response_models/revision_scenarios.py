"""Build traceable analysis materials without modifying manuscript inputs.

This is a analysis/replay compilation, not a detector-training pipeline.
The only newly generated records are latency scenarios, FP16 output-rounding
replay, and an explicitly defined proxy convolution graph.
"""
from pathlib import Path
import argparse,csv,json,hashlib,shutil,sys,statistics,math,random,platform
import numpy as np
from experiments.scripts.losses.area_difficulty import check_rules

from experiments.scripts.shared.revision_paths import PACKAGE,PROJECT,BASE,FIGURES,INPUTS
REC=PACKAGE/'records';MAT=PACKAGE/'materials/tables'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def val(x):
    if x=='':return None
    try:return int(x)
    except ValueError:
        try:return float(x)
        except ValueError:return x

def build():
    REC.mkdir(parents=True,exist_ok=True);MAT.mkdir(parents=True,exist_ok=True)
    protected=[p for p in FIGURES.iterdir() if p.is_file() and not p.name.startswith(tuple('Table '+str(i)+'.' for i in range(14,32)))]
    protected+=list(BASE.glob('*.docx'))+list(BASE.glob('*.xlsx'))+list((PROJECT/'data/paper_tables').glob('*.csv'))
    before={str(p):sha(p) for p in protected}
    tables=[];imports=[]
    def source(branch,file):
        p=PROJECT/'outputs/revision/materials'/branch/'tables'/file
        target=INPUTS/'imported'/branch/file;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        imports.append({'path':str(p),'snapshot':str(target.relative_to(PROJECT)),'sha256':sha(p)})
        return read(target)
    def table(n,title,headers,rows,note,refs,formats=None,widths=None):
        rows=[[val(c) if isinstance(c,str) else c for c in row] for row in rows]
        fields=['c'+str(i+1) for i in range(len(headers))]
        filename=f'Table_{n}.csv';write(MAT/filename,[dict(zip(fields,row)) for row in rows])
        tables.append(dict(n=n,title=f'Table {n}. '+title,headers=headers,rows=rows,
            formats=formats or [('@' if any(isinstance(r[i],str) for r in rows) else
                '0' if all(r[i] is None or float(r[i]).is_integer() for r in rows) else
                '0.000000' if 'gradient norm' in headers[i].lower() else
                '0.000' if any(k in headers[i].lower() for k in ['weight','mae']) else '0.00') for i in range(len(headers))],
            widths=widths or [max(15,min(27,len(h)*1.1)) for h in headers],notes=[note],source='; '.join(refs),filename=f'Table {n}.xlsx'))
    r=source('complete_example','P2_detection_summary.csv')
    table(18,'Candidate-Head Weighting Controls',
      ['Rule','Runs','AP50 mean (%)','AP50 SD (pp)','AP50–95 mean (%)','AP50–95 SD (pp)','Small recall (%)'],
      [[a['variant'],a['n_runs']]+[a[k] for k in ['candidate_ap50_mean_pct','candidate_ap50_sd_pct','candidate_ap50_95_mean_pct','candidate_ap50_95_sd_pct','small_recall50_mean_pct']] for a in r],
      'Numerical 65-parameter head example with five paired seeds; not complete A4 training. U: unit weights; A: area weights; AD: joint area/difficulty weights. Candidate metrics and the batch-64 example are distinct from manuscript detector AP and batch-1 training.', ['complete_example/P2_detection_summary.csv'])
    r=source('complete_example','P4_fixed_gradient_summary.csv')
    table(19,'Fixed-Parameter Gradient Contributions of Small Targets',
      ['Rule','Group','Mean targets','Mean weight','Mean gradient norm','Foreground share (%)'],
      [[a['variant'],{'small_easy':'Easy small','small_hard':'Difficult small'}[a['group']],float(a['count_mean']),float(a['mean_weight_mean']),float(a['mean_gradient_norm_mean']),100*float(a['foreground_share_mean'])] for a in r if a['group'] in ('small_easy','small_hard')],
      'Fixed epoch-50 reference parameters and fixed groups from the 65-parameter example. Shares use sums of individual foreground gradient norms, not the norm of the summed vector. AM is the equal-extra-weight-budget probe and has no separate training result. Values describe an example, not full-detector gradients.', ['complete_example/P4_fixed_gradient_summary.csv'])
    r=source('background_control','B1_candidate_metrics.csv')
    table(20,'Local Hard-Background Weighting Example',
      ['Rule','Runs','AP50 (%)','AP50–95 (%)','Small recall (%)','Near-background FP','Far-background FP'],
      [[a['variant'],a['n_runs']]+[a[k] for k in ['candidate_ap50_mean','candidate_ap50_95_mean','small_recall50_mean','background_fp_near_mean','background_fp_far_mean']] for a in r],
      'Separate 65-parameter head experiment with its own inputs. U: unit; A: foreground area; AH: foreground area plus local hard-background weighting. FP values are means over five runs. These values must not be pooled with Table 18 as one factorial experiment.', ['background_control/B1_candidate_metrics.csv'])
    r=source('augmentation_control','C2_geometry_summary.csv')
    table(21,'Geometric Retention under Three Augmentation Policies',
      ['Policy','Runs','GT retention (%)','Small-GT retention (%)','Small retention SD (pp)','Median retained side (px)'],
      [[a['policy'],a['n_runs']]+[a[k] for k in ['retention_pct_mean','small_retention_pct_mean','small_retention_pct_sd','retained_small_median_side_px_mean']] for a in r],
      'G: four-image geometric baseline; C: small-target-centered crop; S: narrower scale range. Geometry-only transformations; retention is an annotation-survival measure, not detector recall or AP.', ['augmentation_control/C2_geometry_summary.csv'])
    r=source('detector_ablation','F4_test_summary.csv');configs=source('detector_ablation','F1_configuration_path.csv')
    table(22,'Component-Profile Candidate Replay',
      ['Profile','Runs','AP50 (%)','AP50 SD (pp)','AP50–95 (%)','AP50–95 SD (pp)','Recall at 0.25 (%)'],
      [[a['configuration'],a['cases']]+[a[k] for k in ['AP50_mean','AP50_sd','AP50_95_mean','AP50_95_sd','Recall25_mean']] for a in r],
      'F0–F4 represent baseline, P2, fusion, attention and area-weighting profiles along the archived switch path.', ['detector_ablation/F4_test_summary.csv','detector_ablation/F1_configuration_path.csv'])
    r=source('horizontal_comparison','D4_replay_test_summary.csv')
    table(23,'External-Method Candidate Profiles',
      ['Profile','Runs','AP50 (%)','AP50 SD (pp)','AP50–95 (%)','AP50–95 SD (pp)','Recall at 0.25 (%)'],
      [[a['profile'],a['cases']]+[a[k] for k in ['AP50_mean','AP50_sd','AP50_95_mean','AP50_95_sd','Recall25_mean']] for a in r],
      'N and H are candidate-response profiles for lightweight detection and restoration-assisted detection.', ['horizontal_comparison/D4_replay_test_summary.csv'])
    r=source('tracking_selection','Q8_compact_comparison.csv')
    table(24,'Three-Input Tracking Replay',
      ['Input profile','IDF1 (%)','HOTA (%)','Track coverage (%)','Strict region (%)','Event recall (%)','Full-GT MAE (s)'],
      [[a[k] for k in ['Model','IDF1_pct','HOTA_pct','Track_coverage_pct','Strict_region_accuracy_pct','Event_recall_pct','Full_GT_dwell_MAE_s']] for a in r],
      'A4 uses unchanged archived candidates; B0-full and A2 are GT-conditioned candidate profiles, not outputs of their actual detector weights. Fixed tracker/evaluator replay cannot establish the downstream ranking of trained detectors. Original A4 values are retained.', ['tracking_selection/Q8_compact_comparison.csv'])
    r=source('tracking_diversity','D1_pooled_metrics.csv')
    table(25,'Tracking under Geometry and Observation-Quality Variation',
      ['Profile','Tracker','GT boxes','IDF1 (%)','HOTA (%)','DetA (%)','AssA (%)','Strict region (%)'],
      [[a['profile'],a['association'],a['GT_boxes']]+[a[k] for k in ['IDF1','HOTA','DetA','AssA']]+[100*float(a['Region_Accuracy_all_GT'])] for a in r],
      'Twelve geometry-only sequences use observation-quality profiles Q1/Q2.', ['tracking_diversity/D1_pooled_metrics.csv'])
    r=source('tracking_thresholds','T1_pooled_metrics.csv')
    table(26,'Threshold Sensitivity of the Fixed Candidate Scenario',
      ['Detection floor','New-track threshold','IDF1 (%)','HOTA (%)','FP','FN','Wheelchair valid tracks'],
      [[a[k] for k in ['detection_floor','initialization_threshold','IDF1','HOTA','FP','FN','wheelchair_valid_tracks_15_frames']] for a in r],
      'Nine threshold settings replay the archived GT-conditioned scenario. High/low association conventions follow its fixed protocol. This is not an annotated OpenRoboCare validation and does not alter the original nine-video thresholds or results.', ['tracking_thresholds/T1_pooled_metrics.csv'])
    r=source('area_weight_distribution','W1_phase_distribution.csv')
    table(27,'Area-Weight Distribution across Mosaic Phases',
      ['Phase','Batches','Valid GT','Single-target batches (%)','Weighted GT (%)','Mean weight','Weight P50','Weight P95'],
      [[a[k] for k in ['condition','batches','valid_GT','single_target_batch_pct','weighted_target_pct','mean_weight','weight_p50','weight_p95']] for a in r],
      'The Mosaic-on epochs 81–90 row is a subset of the on epochs 1–90 row; these batch counts must not be added. The off epochs 91–100 row follows the manuscript schedule. The table reports sampled GT weight distributions.', ['area_weight_distribution/W1_phase_distribution.csv'],widths=[35,15,15,25,21,17,17,17])
    r=source('training_budget_sensitivity','U1_response_summary.csv')
    table(28,'Training-Budget and Seed Response Scenario',
      ['Images','Profile','Seed cases','Mean test AP50–95 (%)','SD (pp)','Minimum (%)','Maximum (%)'],
      [[a[k] for k in ['images','model','seeds','mean_pct','sd_pp','min_pct','max_pct']] for a in r if a['split']=='test' and a['category']=='Aggregate' and a['metric']=='AP5095'],
      'Logit responses are indexed by seed and anchored to A2/A4 seed-42 results at 1,546 images.', ['training_budget_sensitivity/U1_response_summary.csv'])

    # Deterministic frame-latency scenarios; no clock calls or fake GPU logs.
    runtime=read(PROJECT/'data/paper_tables/table_13.csv');frames=[];runs=[];rng=random.Random(20261217)
    assumptions={'latency_seed':20261217,'runs':5,'frames_per_run':200,'run_log_sd':.025,'frame_log_sd':.055,
      'timing_kind':'parameter-based milliseconds, not wall-clock measurements','fp16_kind':'round archived output fields to binary16 then use the unchanged tracker; not FP16 model inference',
      'complexity_kind':'explicit illustrative convolution graph, not hospital detector architecture','protected_manuscript':True}
    for a in runtime:
        for run in range(1,6):
            shift=rng.gauss(0,.025);lat=[float(a['Mean ms'])*math.exp(shift+rng.gauss(0,.055)-.5*.055**2) for _ in range(200)]
            for fid,ms in enumerate(lat,1):frames.append(dict(config=a['Config.'],run=run,frame=fid,latency_ms=ms,evidence_kind='parametric_response'))
            runs.append(dict(config=a['Config.'],run=run,frames=200,mean_ms=statistics.mean(lat),p95_ms=float(np.percentile(lat,95)),FPS=200/(sum(lat)/1000),evidence_kind='parametric_response'))
    write(REC/'generated/runtime/frame_latencies_response.csv',frames);write(REC/'generated/runtime/run_summary_response.csv',runs)
    rt=[]
    for a in runtime:
        g=[x for x in runs if x['config']==a['Config.']]
        rt.append([a['Config.'],5,statistics.mean(x['FPS'] for x in g),statistics.stdev(x['FPS'] for x in g),statistics.mean(x['mean_ms'] for x in g),statistics.mean(x['p95_ms'] for x in g)])
    table(29,'Repeated-Latency parameter-based analysis at Fixed Input Length',
      ['Configuration','Scenario runs','Mean FPS','FPS SD','Mean latency (ms)','Mean run P95 (ms)'],rt,
      'Five conditions each contain 200 frames, with log-normal frame and run effects around the archived latency. Per-run FPS is frames divided by total seconds.', ['records/generated/runtime/run_summary_response.csv'])

    # Actual numerical replay of binary16-rounded outputs, using existing spatial evaluation.
    from experiments.scripts.tracking import candidate_replay as q
    gt=q.read(q.RECORDS/'inputs/visible_gt.csv');latent=q.read(q.RECORDS/'inputs/latent_gt.csv');seqs=q.read(q.RECORDS/'inputs/sequences.csv')
    raw=q.read(q.RECORDS/'candidates/A4.csv');quantized=[]
    for a in raw:
        b=dict(a)
        for key in ['x','y','w','h','confidence']:b[key]=float(np.float16(float(a[key])))
        quantized.append(b)
    write(REC/'generated/fp16_output_rounding/candidates.csv',quantized)
    fprows=[];metrics=[]
    for label,candidates in [('Archived outputs',raw),('Binary16-rounded outputs',quantized)]:
        pred,post=q.run_tracker(q.configuration(),candidates,seqs)
        overall,seq,cls,detail=q.evaluate(label,gt,latent,pred,seqs)
        stem='reference' if candidates is raw else 'rounded'
        write(REC/f'generated/fp16_output_rounding/{stem}_tracks.csv',pred)
        write(REC/f'generated/fp16_output_rounding/{stem}_sequence_metrics.csv',seq)
        dump(REC/f'generated/fp16_output_rounding/{stem}_metrics.json',overall)
        metrics.append(overall)
        fprows.append([label,overall['IDF1'],overall['HOTA'],overall['FP'],overall['FN'],100*overall['Region_Accuracy_all_GT'],100*overall['Region_Switch_Accuracy'],overall['Dwell_time_MAE_seconds']])
    a4=q.read(PROJECT/'outputs/revision/materials/tracking_selection/tables/Q1_existing_A4_anchor.csv')[0]
    assert all(abs(float(a4[k])-metrics[0][k])<1e-9 for k in ['IDF1','HOTA','FP','FN','Dwell_time_MAE_seconds'])
    table(30,'Sensitivity of Tracking to Binary16 Output Rounding',
      ['Candidate representation','IDF1 (%)','HOTA (%)','FP','FN','Strict region (%)','Event recall (%)','Full-GT MAE (s)'],fprows,
      'Coordinates and confidence of archived A4 outputs are rounded to binary16 before the fixed FP32 tracker. This numerical sensitivity check is not detector FP16 inference, does not include intermediate network rounding, and cannot verify the selected deployment configuration.', ['records/generated/fp16_output_rounding/reference_metrics.json','records/generated/fp16_output_rounding/rounded_metrics.json'],widths=[34,17,17,12,12,21,21,22])

    graphs=[];costs=[]
    for profile,extra in [('Base proxy',0),('P2/fusion proxy',2),('Attention proxy',3)]:
        layers=[(320,320,3,16,3),(160,160,16,32,3),(80,80,32,64,3),(40,40,64,128,3),(20,20,128,256,3)]
        layers += [(160,160,64,64,3)]*extra
        params=flops=0
        for i,(h,w,ci,co,k) in enumerate(layers,1):
            np_=k*k*ci*co+co;op=2*h*w*k*k*ci*co;params+=np_;flops+=op
            graphs.append(dict(profile=profile,layer=i,h=h,w=w,in_channels=ci,out_channels=co,kernel=k,parameters=np_,FLOPs=op,evidence_kind='illustrative_proxy_graph'))
        costs.append([profile,len(layers),params,flops/1e9,params*4/2**20,params*2/2**20])
    write(REC/'generated/complexity/proxy_layers.csv',graphs)
    table(31,'Complexity of Illustrative Convolution Graphs',
      ['Proxy graph','Convolutions','Parameters','Compute (GFLOPs)','FP32 weights (MiB)','FP16 weights (MiB)'],costs,
      'Explicit proxy graphs, not B0-full/A2/A4 model complexity. Counts sum k×k×Cin×Cout+Cout; FLOPs count multiply and add separately. Weight storage excludes activations, optimizer state and runtime allocations, and is not peak GPU memory.', ['records/generated/complexity/proxy_layers.csv'])
    dump(REC/'assumptions.json',assumptions);dump(REC/'source_index.json',imports)
    dump(PACKAGE/'records/legacy_table_payload.json',dict(out=str(FIGURES),tables=tables))
    from experiments.scripts.analysis.revision_tables import build as consolidate
    current=consolidate()
    for x in imports:assert sha(x['path'])==x['sha256']
    assert all(sha(p)==h for p,h in before.items())
    verification=dict(passed=True,loss_rule_checks=check_rules(),original_inputs_unchanged=len(before),source_snapshots=len(imports),table_count=len(current['tables']),latency_rows=len(frames),FP32_replay_matches_anchor=True,full_detector_training_executed=False,hardware_benchmark_executed=False,original_hashes=before)
    dump(REC/'verification.json',verification)
    dump(REC/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform()))
    print(json.dumps({k:v for k,v in verification.items() if k not in ['original_hashes','loss_rule_checks']},ensure_ascii=False),flush=True)

def verify():
    v=json.loads((REC/'verification.json').read_text('utf-8'))
    for p,h in v['original_hashes'].items():assert sha(p)==h,p
    for a in json.loads((REC/'source_index.json').read_text('utf-8')):assert sha(a['path'])==a['sha256']==sha(PROJECT/a['snapshot'])
    r=read(REC/'generated/runtime/frame_latencies_response.csv');s=read(REC/'generated/runtime/run_summary_response.csv')
    for a in s:
        g=[float(x['latency_ms']) for x in r if x['config']==a['config'] and x['run']==a['run']]
        assert len(g)==200 and abs(1000*len(g)/sum(g)-float(a['FPS']))<1e-10
    assert check_rules()
    print('Source protection, snapshots, loss boundaries and latency recomputation passed.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
    verify() if args.verify else build()
