"""Reproducible Q-series candidate-input replay. """
from experiments.scripts.shared.revision_paths import LEGACY, PROJECT
from pathlib import Path
import ast
import csv
import hashlib
import json
import logging
import sys
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

PACKAGE = LEGACY
SOURCE = PROJECT / 'experiments/closed_loop_20261026'
RECORDS = PACKAGE / 'records/tracking_selection'
MATERIALS = PACKAGE / 'materials/tracking_selection'
VENDOR = PROJECT / 'experiments/vendor/candidate_tracking'
SEED = 20261216
MODELS = ('B0-full', 'A2', 'A4')
sys.path.insert(0, str(SOURCE))
import run_controlled as spatial
spatial.np = np
from trackeval_bridge import load_metrics, prepare_sequence, combine, metrics_row, fragmentation


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execute_source(path, namespace, omit_imports=False):
    tree = ast.parse(path.read_text('utf-8'))
    if omit_imports:
        tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace


def assignment(cost, thresh, **unused):
    """Threshold-limited assignment with explicit unassignment, LAP objective."""
    n, m = cost.shape
    if not n or not m:
        return np.empty((0, 2), int), tuple(range(n)), tuple(range(m))
    padded = np.full((n+m, n+m), 1e6)
    padded[:n, :m] = np.where(cost <= thresh, cost, 1e6)
    padded[np.arange(n), m+np.arange(n)] = thresh/2 + 1e-10
    padded[n+np.arange(m), np.arange(m)] = thresh/2 + 1e-10
    padded[n:, m:] = 0
    ii, jj = linear_sum_assignment(padded)
    matched = np.asarray([(i, j) for i, j in zip(ii, jj) if i < n and j < m and cost[i, j] <= thresh], int).reshape(-1, 2)
    return matched, tuple(set(range(n))-set(matched[:, 0])), tuple(set(range(m))-set(matched[:, 1]))


def tracker_class():
    base = execute_source(VENDOR/'basetrack.py', {})
    kalman = execute_source(VENDOR/'kalman_filter.py', {})
    def distance(a, b):
        return 1-spatial.iou_matrix([t.tlwh for t in a], [t.tlwh for t in b])
    def fuse(cost, detections):
        return 1-(1-cost)*np.asarray([d.score for d in detections])[None, :]
    def xywh2ltwh(x):
        out = np.array(x, copy=True); out[:2] -= out[2:]/2
        return out
    namespace = dict(np=np, LOGGER=logging.getLogger('Q'), xywh2ltwh=xywh2ltwh,
                     BaseTrack=base['BaseTrack'], TrackState=base['TrackState'],
                     KalmanFilterXYAH=kalman['KalmanFilterXYAH'],
                     matching=SimpleNamespace(linear_assignment=assignment, iou_distance=distance, fuse_score=fuse))
    return execute_source(VENDOR/'byte_tracker.py', namespace, True)['BYTETracker']


def configuration():
    original = json.loads((SOURCE/'controlled/pre_inference_freeze.json').read_text())
    return {'series': 'Q', 'seed': SEED, 'models': list(MODELS),
            'fps': 15, 'frames_per_sequence': 180, 'image_size': [640, 480],
            'candidate_score_floor': .1, 'nms_iou': .7, 'max_det': 100,
            'classes': {'21': 'hospital_bed', '55': 'wheelchair'},
            'tracker': original['tracker'], 'tracker_version': 'ultralytics v8.3.0',
            'assignment_backend': 'scipy padded threshold-limited Hungarian',
            'iou_matching': .5, 'region_thresholds_normalized_x': [.4, .6],
            'event_tolerance_frames': 5, 'block_frames': 20,
            'response_parameters': {
                'B0-full': {'bed_block_retention': .50, 'wheelchair_block_retention': .24, 'frame_retention': .94, 'jitter_fraction': .025},
                'A2': {'bed_block_retention': .38, 'wheelchair_block_retention': .16, 'frame_retention': .92, 'jitter_fraction': .035}},
            'A4_input': 'unchanged controlled/e2e_detections.csv',
            'precision': 'float32 tracker input; candidate construction/evaluation float64',
            'region_point': 'box bottom center',
            'dwell_mapping': 'one-to-one global identity mapping within each sequence',
            'dwell_denominators': '36 identity-region cells; full latent or visible GT',
            'parameter_selection': 'fixed in configuration; no metric-directed search'}


def make_inputs(config):
    gt = read(SOURCE/'controlled_tracking_gt.csv')
    latent = read(SOURCE/'controlled/latent_presence_gt.csv')
    seqs = read(SOURCE/'controlled/sequence_manifest.csv')
    write(RECORDS/'inputs/visible_gt.csv', gt)
    write(RECORDS/'inputs/latent_gt.csv', latent)
    write(RECORDS/'inputs/sequences.csv', [{k:r[k] for k in ('sequence','condition','frames','fps','GT_detections','GT_tracks')} for r in seqs])
    rng = np.random.default_rng(SEED)
    blocks = {}
    block_rows = []
    for seq in seqs:
        name = seq['sequence']
        ids = sorted({int(g['gt_track_id']) for g in gt if g['sequence']==name})
        for gid in ids:
            for block in range(9):
                values = rng.random(2)
                blocks[name,gid,block] = values
                block_rows.append(dict(sequence=name, gt_track_id=gid, block=block,
                                       retention_draw=values[0], confidence_draw=values[1]))
    draws=[]
    for g in gt:
        z=rng.normal(size=4); u=rng.random()
        draws.append(dict(sequence=g['sequence'], frame_id=int(g['frame_id']), gt_track_id=int(g['gt_track_id']),
                          frame_draw=u, dx=z[0], dy=z[1], dw=z[2], dh=z[3]))
    write(RECORDS/'inputs/shared_block_draws.csv', block_rows)
    write(RECORDS/'inputs/shared_frame_draws.csv', draws)
    for model, params in config['response_parameters'].items():
        output=[]
        for g, d in zip(gt, draws):
            seq=g['sequence']; fid=int(g['frame_id']); gid=int(g['gt_track_id']); cls=int(g['model_class_id'])
            keep, conf=blocks[seq,gid,(fid-1)//20]
            threshold=params['bed_block_retention' if cls==21 else 'wheelchair_block_retention']
            if keep >= threshold or d['frame_draw'] >= params['frame_retention']:
                continue
            x,y,w,h=(float(g[k]) for k in ('x','y','w','h')); j=params['jitter_fraction']
            x=max(0.,x+d['dx']*w*j); y=max(0.,y+d['dy']*h*j)
            w=max(4.,min(640-x,w*(1+d['dw']*j))); h=max(4.,min(480-y,h*(1+d['dh']*j)))
            output.append(dict(sequence=seq,frame_id=fid,model_class_id=cls,x=x,y=y,w=w,h=h,confidence=.45+.4*conf))
        # Same distractor boxes/scores in the paired B0-full/A2 candidate streams.
        for si, seq in enumerate(seqs):
            for fid in range(41,61):
                output.append(dict(sequence=seq['sequence'],frame_id=fid,model_class_id=55,
                                   x=18.+si*4,y=18.,w=44.,h=36.,confidence=.68))
        output.sort(key=lambda r:(r['sequence'],r['frame_id'],r['model_class_id'],r['x']))
        write(RECORDS/f'candidates/{model}.csv', output)
    # Preserve A4 candidates byte for byte, without reformatting or threshold fitting.
    dest=RECORDS/'candidates/A4.csv'; dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes((SOURCE/'controlled/e2e_detections.csv').read_bytes())
    return gt,latent,seqs


def nms(rows, floor=.1):
    kept=[]
    for cls in (21,55):
        group=sorted([r for r in rows if int(r['model_class_id'])==cls and float(r['confidence'])>=floor],key=lambda r:-float(r['confidence']))
        while group:
            first=group.pop(0); kept.append(first)
            if group:
                overlaps=spatial.iou_matrix([[float(first[k]) for k in ('x','y','w','h')]],[[float(r[k]) for k in ('x','y','w','h')] for r in group])[0]
                group=[r for r,ov in zip(group,overlaps) if ov<=.7]
    return sorted(kept,key=lambda r:-float(r['confidence']))[:100]


def run_tracker(config, candidates, seqs):
    Tracker=tracker_class(); output=[]; post=[]
    by=defaultdict(list)
    for r in candidates: by[r['sequence'],int(r['frame_id'])].append(r)
    H=np.asarray(json.loads((SOURCE/'controlled/geometry.json').read_text())['H_image_to_plane'])
    for seq in seqs:
        name=seq['sequence']
        trackers={c:Tracker(SimpleNamespace(**config['tracker']),frame_rate=15) for c in (21,55)}
        for fid in range(1,181):
            active=nms(by[name,fid]); post.extend(active)
            for cls,tr in trackers.items():
                group=[r for r in active if int(r['model_class_id'])==cls]
                xywh=np.asarray([[float(r['x'])+float(r['w'])/2,float(r['y'])+float(r['h'])/2,float(r['w']),float(r['h'])] for r in group],np.float32).reshape(-1,4)
                boxes=SimpleNamespace(xywh=xywh,conf=np.asarray([float(r['confidence']) for r in group],np.float32),cls=np.full(len(group),cls,np.float32))
                for v in tr.update(boxes):
                    x1,y1,x2,y2,tid,score,c=map(float,v[:7]); point=np.array([(x1+x2)/2,y2,1.]); mapped=H@point; u=mapped[0]/mapped[2]
                    output.append(dict(sequence=name,frame_id=fid,track_id=cls*1000000+int(tid),class_id=cls,
                                       x=x1,y=y1,w=x2-x1,h=y2-y1,score=score,
                                       point_x=point[0],point_y=point[1],plane_x=u,plane_y=mapped[1]/mapped[2],
                                       region='Zone A' if u<.4 else 'Transfer Zone' if u<.6 else 'Zone B'))
    return output,post


def evaluate(model, gt, latent, pred, seqs):
    metrics=load_metrics(); all_results={}; perclass=defaultdict(dict)
    all_sp=[]; output=[]; classes=[]; details={}
    for seq in seqs:
        name=seq['sequence']; a=[g for g in gt if g['sequence']==name]; b=[p for p in pred if p['sequence']==name]
        frames={fid:{'frame_ignore':False,'boxes':[]} for fid in range(1,181)}
        for g in a:
            frames[int(g['frame_id'])]['boxes'].append(dict(class_id=int(g['model_class_id']),track_id=int(g['gt_track_id']),ignore=0,**{k:float(g[k]) for k in ('x','y','w','h')}))
        seq_results={}
        for cls in (21,55):
            data,_=prepare_sequence(frames,b,cls)
            if not data['num_gt_dets'] and not data['num_tracker_dets']: continue
            result={key:metric.eval_sequence(data) for key,metric in metrics.items()}
            result['Fragmentation_canonical']=fragmentation(data)
            key=f'{name}_{cls}'; seq_results[key]=result; all_results[key]=result; perclass[cls][key]=result
            ag=[g for g in a if int(g['model_class_id'])==cls]
            al=[g for g in latent if g['sequence']==name and int(g['model_class_id'])==cls]
            bp=[p for p in b if int(p['class_id'])==cls]
            # S06 has no wheelchair GT, but wheelchair distractors count as FP in the pooled metrics.
            sp=spatial.spatial_metrics(ag,al,bp) if al else None
            classes.append(dict(model=model,sequence=name,class_id=cls,**metrics_row(result),
                                **(spatial.scalar_spatial([sp]) if sp else {k:None for k in spatial.scalar_spatial([spatial.spatial_metrics(a,[g for g in latent if g['sequence']==name],b)])})))
        result=combine(metrics,seq_results)
        sp=spatial.spatial_metrics(a,[g for g in latent if g['sequence']==name],b)
        details[name]=sp;all_sp.append(sp)
        output.append(dict(model=model,sequence=name,condition=seq['condition'],**metrics_row(result),**spatial.scalar_spatial([sp])))
    overall=dict(model=model,sequence='ALL',condition='pooled',**metrics_row(combine(metrics,all_results)),**spatial.scalar_spatial(all_sp))
    for cls,items in perclass.items():
        sp=[]
        for seq in seqs:
            name=seq['sequence']; al=[g for g in latent if g['sequence']==name and int(g['model_class_id'])==cls]
            if al:
                sp.append(spatial.spatial_metrics([g for g in gt if g['sequence']==name and int(g['model_class_id'])==cls],al,[p for p in pred if p['sequence']==name and int(p['class_id'])==cls]))
        classes.append(dict(model=model,sequence='ALL',class_id=cls,**metrics_row(combine(metrics,items)),**spatial.scalar_spatial(sp)))
    return overall,output,classes,details


def stage_diagnostics(model,gt,candidates,tracks,seqs):
    rows=[]; audit=[]
    for seq in seqs:
        name=seq['sequence']; a=[g for g in gt if g['sequence']==name]
        candidate_as_pred=[dict(r,class_id=int(r['model_class_id'])) for r in candidates if r['sequence']==name]
        p=[r for r in tracks if r['sequence']==name]
        det_pairs=spatial.frame_matches(a,candidate_as_pred); tr_pairs=spatial.frame_matches(a,p)
        detkeys={(int(g['frame_id']),int(g['gt_track_id'])) for g,r in det_pairs}
        trmap={(int(g['frame_id']),int(g['gt_track_id'])):r for g,r in tr_pairs}
        for g in a:
            key=int(g['frame_id']),int(g['gt_track_id']); tr=trmap.get(key)
            audit.append(dict(model=model,sequence=name,frame_id=key[0],gt_track_id=key[1],class_id=int(g['model_class_id']),
                              candidate_matched=int(key in detkeys),track_matched=int(tr is not None),
                              region_correct=int(tr is not None and tr['region']==g['gt_region'])))
        rows.append(dict(model=model,sequence=name,GT_boxes=len(a),candidate_TP=len(det_pairs),candidate_FP=len(candidate_as_pred)-len(det_pairs),
                         tracker_TP=len(tr_pairs),tracker_FP=len(p)-len(tr_pairs),region_correct=sum(g['gt_region']==r['region'] for g,r in tr_pairs),
                         candidate_only_GT=len(detkeys-set(trmap)),tracker_only_GT=len(set(trmap)-detkeys)))
    rows.append(dict(model=model,sequence='ALL',**{k:sum(r[k] for r in rows) for k in rows[0] if k not in ('model','sequence')}))
    return rows,audit


def build():
    config=configuration(); dump(RECORDS/'configuration.json',config)
    protected=[SOURCE/'controlled_tracking_gt.csv',SOURCE/'controlled/latent_presence_gt.csv',SOURCE/'controlled/e2e_detections.csv',SOURCE/'controlled_tracking_e2e_results.csv',SOURCE/'controlled/geometry.json',SOURCE/'controlled/pre_inference_freeze.json']
    base=PROJECT.parents[1]
    protected += [base/'翟博明JoVE manuscript.docx',base/'翟博明 JoVE一修 请于12.19修回.docx']
    before={str(p):sha(p) for p in protected}
    gt,latent,seqs=make_inputs(config)
    anchors=read(SOURCE/'controlled_tracking_e2e_results.csv')
    anchor=[r for r in anchors if r['association']=='ByteTrack' and r['sequence']=='ALL'][0]
    write(MATERIALS/'tables/Q1_existing_A4_anchor.csv',[anchor])
    all_overall=[]; all_seq=[]; all_cls=[]; stages=[]; audits=[]
    for model in MODELS:
        raw=read(RECORDS/f'candidates/{model}.csv')
        pred,post=run_tracker(config,raw,seqs)
        write(RECORDS/f'tracks/{model}.csv',pred); write(RECORDS/f'postprocess/{model}.csv',post)
        overall,seq,cls,detail=evaluate(model,gt,latent,pred,seqs)
        dump(RECORDS/f'evaluation/{model}_events_dwell.json',detail)
        stage,audit=stage_diagnostics(model,gt,post,pred,seqs)
        all_overall.append(overall);all_seq.extend(seq);all_cls.extend(cls);stages.extend(stage);audits.extend(audit)
        print(model,'IDF1',round(overall['IDF1'],3),'HOTA',round(overall['HOTA'],3),'region',round(overall['Region_Accuracy_all_GT']*100,3),flush=True)
    write(MATERIALS/'tables/Q2_pooled_metrics.csv',all_overall)
    write(MATERIALS/'tables/Q3_sequence_metrics.csv',all_seq)
    write(MATERIALS/'tables/Q4_class_metrics.csv',all_cls)
    write(MATERIALS/'tables/Q5_stage_counts.csv',stages)
    write(RECORDS/'evaluation/per_GT_stage_matches.csv',audits)
    paired=[]
    for left,right in [('A4','A2'),('A4','B0-full'),('A2','B0-full')]:
        for seq in seqs:
            a=next(r for r in all_seq if r['model']==left and r['sequence']==seq['sequence'])
            b=next(r for r in all_seq if r['model']==right and r['sequence']==seq['sequence'])
            for key in ('IDF1','HOTA','MOTA','Track_Recall','Region_Accuracy_all_GT','Region_Switch_Accuracy','Dwell_time_MAE_seconds','Visible_dwell_time_MAE_seconds'):
                scale=100 if key in ('Track_Recall','Region_Accuracy_all_GT','Region_Switch_Accuracy') else 1
                paired.append(dict(left=left,right=right,sequence=seq['sequence'],metric=key,difference=(a[key]-b[key])*scale,unit='s' if 'MAE' in key else 'percentage_points'))
    write(MATERIALS/'tables/Q6_paired_sequence_differences.csv',paired)
    comparison=[]; a4=all_overall[-1]
    for key in ('IDF1','HOTA','MOTA','FP','FN','IDSW','matched_GT_boxes','region_correct','correct_switches','Dwell_time_MAE_seconds'):
        comparison.append(dict(metric=key,existing=float(anchor[key]),Q_replay=a4[key],difference=a4[key]-float(anchor[key])))
    write(MATERIALS/'tables/Q7_A4_anchor_replay_check.csv',comparison)
    assert all(sha(p)==before[str(p)] for p in protected)
    dump(RECORDS/'protected_source_hashes.json',before)
    dump(RECORDS/'vendor_sources.json',{'release':'v8.3.0','files':[{ 'path':str(p.relative_to(PACKAGE)), 'sha256':sha(p),'url':'https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.0/ultralytics/trackers/'+('utils/' if p.name in ('matching.py','kalman_filter.py') else '')+p.name} for p in sorted(VENDOR.glob('*.py'))],
                                          'adapter':'NumPy boxes; unchanged BYTETracker/STrack/BaseTrack/Kalman classes; import injection; axis-aligned IoU and score fusion; SciPy threshold-limited assignment; no torch or detector weights loaded'})
    verify()


def verify():
    config=json.loads((RECORDS/'configuration.json').read_text())
    gt=read(RECORDS/'inputs/visible_gt.csv');latent=read(RECORDS/'inputs/latent_gt.csv');seqs=read(RECORDS/'inputs/sequences.csv')
    checks={'visible_GT_2115':len(gt)==2115,'latent_GT_2160':len(latent)==2160,'sequences_6':len(seqs)==6,'A4_candidates_byte_identical':sha(RECORDS/'candidates/A4.csv')==sha(SOURCE/'controlled/e2e_detections.csv')}
    checks['A4_all_anchor_differences_zero']=all(abs(float(r['difference']))<1e-10 for r in read(MATERIALS/'tables/Q7_A4_anchor_replay_check.csv'))
    summary=read(MATERIALS/'tables/Q2_pooled_metrics.csv')
    for model in MODELS:
        pred=read(RECORDS/f'tracks/{model}.csv')
        overall,_,_,_=evaluate(model,gt,latent,pred,seqs)
        stored=next(r for r in summary if r['model']==model)
        for key,value in overall.items():
            if isinstance(value,(int,float,np.number)):
                checks[f'{model}_recomputed_{key}']=bool(np.isclose(value,float(stored[key]),atol=1e-9))
        checks[f'{model}_frames']=all(1<=int(r['frame_id'])<=180 for r in pred)
        checks[f'{model}_unique_observations']=len(pred)==len({(r['sequence'],r['frame_id'],r['class_id'],r['track_id']) for r in pred})
        checks[f'{model}_MOTA_identity']=bool(np.isclose(overall['MOTA'],100*(1-(overall['FP']+overall['FN']+overall['IDSW'])/2115)))
        checks[f'{model}_denominators']=overall['GT_boxes']==2115 and overall['GT_tracks']==12 and overall['GT_switches']==24 and overall['dwell_cells']==36
        classrows=[r for r in read(MATERIALS/'tables/Q4_class_metrics.csv') if r['model']==model and r['sequence']=='ALL']
        for key in ('FP','FN','IDSW','GT_boxes','matched_GT_boxes','GT_tracks','matched_GT_tracks','region_correct','GT_switches','correct_switches','dwell_cells'):
            checks[f'{model}_class_sum_{key}']=sum(int(r[key]) for r in classrows)==overall[key]
        replay,_=run_tracker(config,read(RECORDS/f'candidates/{model}.csv'),seqs)
        checks[f'{model}_deterministic_tracker']=len(replay)==len(pred) and all(str(a['track_id'])==b['track_id'] and all(np.isclose(a[k],float(b[k])) for k in ('x','y','w','h','score')) for a,b in zip(replay,pred))
    stage=read(MATERIALS/'tables/Q5_stage_counts.csv')
    audit=read(RECORDS/'evaluation/per_GT_stage_matches.csv')
    for model in MODELS:
        row=next(r for r in stage if r['model']==model and r['sequence']=='ALL'); a=[r for r in audit if r['model']==model]
        checks[f'{model}_stage_rows']=len(a)==2115
        for output,key in [('candidate_TP','candidate_matched'),('tracker_TP','track_matched'),('region_correct','region_correct')]:
            checks[f'{model}_stage_{key}']=sum(int(r[key]) for r in a)==int(row[output])
    hashes=json.loads((RECORDS/'protected_source_hashes.json').read_text())
    revision_path=RECORDS/'word_revision.json'
    revision=json.loads(revision_path.read_text('utf-8')) if revision_path.exists() else None
    protected=[]
    for p,h in hashes.items():
        expected=h
        if revision and Path(p).suffix.lower()=='.docx':
            key='review' if '一修' in Path(p).name else 'manuscript'
            expected=revision['revised_hashes'][key]
            for later_path in [PACKAGE/'records/component_review/revision.json',PACKAGE/'records/tracking_attribution/word_revision.json',PACKAGE/'records/tracking_holdout/word_revision.json',PACKAGE/'records/tracking_diversity/word_revision.json',PACKAGE/'records/tracking_thresholds/word_revision.json',PACKAGE/'records/region_boundary/word_revision.json',PACKAGE/'records/area_weight_distribution/word_revision.json',PACKAGE/'records/dataset_reliability/word_revision.json',PACKAGE/'records/training_budget_sensitivity/word_revision.json',PACKAGE/'records/jove_consolidation/word_revision.json']:
                if later_path.exists():
                    later=json.loads(later_path.read_text('utf-8'))
                    if later['original_hashes'][key]==expected:
                        expected=later['revised_hashes'][key]
        protected.append(sha(p)==expected)
    checks['protected_inputs_unchanged_or_documented_Word_revision']=all(protected)
    dump(RECORDS/'verification.json',{'passed':all(checks.values()),'checks':checks,'scope':'candidate replay and numerical consistency; not detector training or real comparative inference'})
    assert all(checks.values()),[k for k,v in checks.items() if not v]
    print('Verification:',len(checks),'checks passed',flush=True)


if __name__=='__main__':
    if '--verify' in sys.argv: verify()
    else: build()
