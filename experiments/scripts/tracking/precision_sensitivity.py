"""Replay score and coordinate perturbations with the fixed tracker."""
from experiments.scripts.shared.table_io import write,dump,panel,descriptor
from experiments.scripts.shared.revision_paths import PACKAGE as PKG
from experiments.scripts.tracking import candidate_replay as q
import json

def build(records):
    REC=records;tables=[]
    def table(n,title,panels):tables.append(descriptor(n,title,panels))
    originalgt=q.read(q.RECORDS/'inputs/visible_gt.csv');originallat=q.read(q.RECORDS/'inputs/latent_gt.csv');originalseq=q.read(q.RECORDS/'inputs/sequences.csv')
    raw=q.read(q.RECORDS/'candidates/A4.csv');base=json.loads((PKG/'records/generated/fp16_output_rounding/reference_metrics.json').read_text('utf-8'))
    rows=[]
    for label,score_delta,dx in [('Lower score',-.005,0.),('Higher score',.005,0.),('Box offset',0.,.25),('Combined',-.005,.25)]:
     c=[]
     for a in raw:
      b=dict(a);b['confidence']=max(0.,min(1.,float(a['confidence'])+score_delta));b['x']=float(a['x'])+dx;b['y']=float(a['y'])+dx;c.append(b)
     pred,_=q.run_tracker(q.configuration(),c,originalseq);m,perseq,_,detail=q.evaluate(label,originalgt,originallat,pred,originalseq)
     stem=label.lower().replace(' ','_');write(REC/f'precision_response/{stem}_candidates.csv',c);write(REC/f'precision_response/{stem}_tracks.csv',pred);dump(REC/f'precision_response/{stem}_metrics.json',m)
     rows.append([label,score_delta,dx,m['IDF1']-base['IDF1'],m['HOTA']-base['HOTA'],int(m['FP']-base['FP']),int(m['FN']-base['FN']),100*(m['Region_Accuracy_all_GT']-base['Region_Accuracy_all_GT'])])
     print('Precision response:',label,flush=True)
    table(26,'Tracking Sensitivity to Score and Coordinate Perturbations',[
     panel('', ['Perturbation','Score offset','XY offset (px)','Δ IDF1 (pp)','Δ HOTA (pp)','Δ FP','Δ FN','Δ Strict region (pp)'],rows,
     ['Differences are perturbed output minus archived A4 output. Six controlled sequences; 2,115 visible GT observations. Tracker thresholds and region definitions remain fixed. XY offset applies equally to x and y.'])])
    tables[-1]['panels'][0]['formats'][1]='0.000'
    return tables[0]
