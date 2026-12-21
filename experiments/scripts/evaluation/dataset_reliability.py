"""Archived split audit and paired image bootstrap of fixed A2/A4 predictions.

NumPy adaptation of Ultralytics v8.3.0 matching/AP. No training or inference.
Vendor source and AGPL license are retained in reliability_vendor/.
"""
from experiments.scripts.shared.revision_paths import LEGACY, PROJECT
from pathlib import Path, PureWindowsPath
import ast, csv, hashlib, json, argparse
from collections import defaultdict, Counter
import numpy as np
if not hasattr(np,'trapz'):
    np.trapz=np.trapezoid  # NumPy 2.4 rename; identical trapezoidal integration.

PACKAGE=LEGACY
REC=PACKAGE/'records/dataset_reliability'
MAT=PACKAGE/'materials/dataset_reliability/tables'
EVAL=PROJECT/'experiments/runs/matched_detection/20261020_115646/evaluation'
SEED=20261217

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text('utf-8-sig'))
def dump(p,a):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf-8')
def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

# Execute just the original, self-contained integration function.
tree=ast.parse((PROJECT/'experiments/vendor/reliability_metrics/metrics.py').read_text('utf-8'))
ns={'np':np}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_ap'],type_ignores=[]),'vendor.compute_ap','exec'),ns)
compute_ap=ns['compute_ap']

def audit():
    inventory=PROJECT/'experiments/closed_loop_20261026/data_inventory.csv'
    rows=read(inventory); manifests=[];groups=[];summary=[]
    for r in rows:
        name=PureWindowsPath(r['image']).name
        manifests.append(dict(split=r['split'],image_name=name,source_name=name.split('.rf.')[0],image_sha256=r['image_sha256'],label_sha256=r['label_sha256']))
    write(REC/'snapshot_images.csv',manifests)
    for key in ['image_sha256','source_name']:
        g=defaultdict(list)
        for r in manifests:g[r[key]].append(r)
        for v,rr in g.items():
            if len(rr)>1:groups.append(dict(key=key,value=v,images=len(rr),splits=';'.join(sorted({x['split'] for x in rr})),names=';'.join(x['image_name'] for x in rr)))
        summary.append(dict(check=key,images=len(rows),duplicate_groups=sum(len(v)>1 for v in g.values()),cross_split_groups=sum(len({x['split'] for x in v})>1 for v in g.values()),scope='archived inventory; no fresh pixel rehash'))
    write(MAT/'R3_duplicate_audit.csv',summary)
    dump(REC/'duplicate_groups.json',groups)
    names=[s[2:] for s in (PROJECT/'experiments/data/hospital58_half_seed42/data.yaml').read_text('utf-8').splitlines() if s.startswith('- ')]
    assert len(names)==58
    classrows=[];splitrows=[]
    for split,expected in [('val',882),('test',442)]:
        gt=load(PROJECT/f'data/{split}_ground_truth.json');assert len(gt)==expected
        counts=np.zeros(58,int)
        for x in gt:
            for b in x['boxes']:counts[int(b[0])]+=1
        inv={r['image_name']:r for r in manifests if r['split']==('valid' if split=='val' else split)}
        assert {x['image_name'] for x in gt}==set(inv)
        assert all(x['label_sha256']==inv[x['image_name']]['label_sha256'] for x in gt)
        for k,n in enumerate(names):classrows.append(dict(split=split,class_id=k,class_name=n,GT=int(counts[k]),in_macro_mAP=bool(counts[k])))
        splitrows.append(dict(split=split,images=len(gt),GT=int(counts.sum()),mapping_classes=58,GT_classes=int((counts>0).sum()),absent_ids=';'.join(map(str,np.flatnonzero(counts==0))),absent_names=';'.join(names[k] for k in np.flatnonzero(counts==0))))
    write(REC/'class_mapping.csv',[dict(class_id=k,class_name=n) for k,n in enumerate(names)])
    write(REC/'class_presence.csv',classrows);write(MAT/'R1_evaluation_splits.csv',splitrows)
    selected=[PureWindowsPath(x).name for x in (PROJECT/'experiments/data/hospital58_half_seed42/train.txt').read_text('utf-8-sig').splitlines() if x.strip()]
    assert len(selected)==1546 and set(selected)=={r['image_name'] for r in manifests if r['split']=='train'}
    paths=[inventory,PROJECT/'experiments/data/hospital58_half_seed42/train.txt',PROJECT/'experiments/data/hospital58_half_seed42/data.yaml',PROJECT/'experiments/data/hospital58_half_seed42/manifest.json']+[PROJECT/f'data/{s}_ground_truth.json' for s in ['val','test']]
    paths += [p for s in ['val','test'] for m in ['A2','A4'] for p in [EVAL/f'{m}_{s}/predictions.json',EVAL/f'{m}_{s}/metrics_summary.json']]
    dump(REC/'source_hashes.json',[dict(path=str(p.relative_to(PROJECT)),bytes=p.stat().st_size,sha256=sha(p)) for p in paths])
    dump(REC/'protocol.json',dict(seed=SEED,unit='image; paired draws shared by A2/A4 within split',iou_thresholds=np.linspace(.5,.95,10).tolist(),macro='GT-present classes; GT absent omitted; GT present with no predictions contributes zero',tie_order='original global NumPy descending confidence order; copies adjacent in that order',matching='v8.3.0 class-aware descending-IoU uniqueness; independent copies reuse within-image TP flags',provenance='archived predictions and annotations, no new training or inference',upstream_numbered_release='not recorded',near_duplicate_audit='pixel/perceptual audit pending; source-name identity is a limited check',uncertainty='conditional image sampling only; excludes training-seed, training-size and source-cluster variability'))

def match(gt,pred):
    correct=np.zeros((len(pred),10),bool)
    if not len(gt) or not len(pred):return correct
    a=gt[:,1:5];b=pred[:,1:5]
    wh=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0)
    intersection=wh.prod(2)
    iou=intersection/((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-intersection+1e-7)
    iou*=gt[:,0,None]==pred[None,:,0]
    for j,t in enumerate(np.linspace(.5,.95,10,dtype=np.float32)):
        mm=np.array(np.nonzero(iou>=t)).T
        if len(mm):
            if len(mm)>1:
                mm=mm[np.argsort(iou[mm[:,0],mm[:,1]])[::-1]]
                mm=mm[np.unique(mm[:,1],return_index=True)[1]]
                mm=mm[np.unique(mm[:,0],return_index=True)[1]]
            correct[mm[:,1],j]=True
    return correct

def cache(split,model):
    path=REC/f'{model}_{split}_tp.npz'
    meta=REC/f'{model}_{split}_tp_sources.json'
    signature=dict(algorithm='v2_original_export_order',GT_sha256=sha(PROJECT/f'data/{split}_ground_truth.json'),predictions_sha256=sha(EVAL/f'{model}_{split}/predictions.json'))
    if path.exists():
        assert meta.exists() and load(meta)==signature,'Cached TP sources changed; archive stale cache before rebuilding'
        return np.load(path)
    gt=load(PROJECT/f'data/{split}_ground_truth.json')
    ps=defaultdict(list)
    for serial,p in enumerate(load(EVAL/f'{model}_{split}/predictions.json')):
        p['_serial']=serial;ps[p['image_name']].append(p)
    ii=[];cc=[];scores=[];tps=[];serials=[];counts=np.zeros((len(gt),58),int)
    for i,x in enumerate(gt):
        g=np.asarray(x['boxes'],dtype=np.float32).reshape(-1,5)
        xy=g[:,1:3].copy();half=g[:,3:5]/2
        g[:,1:3]=(xy-half)*[x['width'],x['height']];g[:,3:5]=(xy+half)*[x['width'],x['height']]
        counts[i]=np.bincount(g[:,0].astype(int),minlength=58)
        pp=ps.pop(x['image_name'],[])
        p=np.asarray([[v['category_id'],*v['bbox']] for v in pp],np.float32).reshape(-1,5)
        p[:,3:5]+=p[:,1:3]
        tps.append(match(g,p));ii.extend([i]*len(p));cc.extend(p[:,0].astype(int));scores.extend(v['score'] for v in pp);serials.extend(v['_serial'] for v in pp)
    assert not ps
    original=np.argsort(serials)
    order=original[np.argsort(-np.asarray(scores,dtype=np.float32)[original])]
    np.savez_compressed(path,tp=np.concatenate(tps)[order],image=np.asarray(ii)[order],cls=np.asarray(cc)[order],conf=np.asarray(scores,dtype=np.float32)[order],gt_counts=counts)
    dump(meta,signature)
    return np.load(path)

def prepare(z):return [(z['tp'][z['cls']==c],z['image'][z['cls']==c]) for c in range(58)]

def evaluate(parts,gt,mult):
    n=mult@gt;active=np.flatnonzero(n);aps=np.zeros((len(active),10))
    for k,c in enumerate(active):
        tp,im=parts[c];tp=np.repeat(tp,mult[im],axis=0)
        if len(tp)==0:continue
        tpc=tp.cumsum(0);fpc=(1-tp).cumsum(0)
        recall=tpc/(n[c]+1e-16);precision=tpc/(tpc+fpc)
        for j in range(10):aps[k,j]=compute_ap(recall[:,j],precision[:,j])[0]
    return np.array([aps[:,0].mean(),aps.mean()]),len(active)

def run(reps):
    audit();anchors=[];summaries=[]
    for si,split in enumerate(['val','test']):
        zz={m:cache(split,m) for m in ['A2','A4']};parts={m:prepare(zz[m]) for m in zz}
        gt=zz['A2']['gt_counts'];assert np.array_equal(gt,zz['A4']['gt_counts'])
        n=len(gt);points={}
        for m in zz:
            points[m],_=evaluate(parts[m],gt,np.ones(n,int))
            old=load(EVAL/f'{m}_{split}/metrics_summary.json')['metrics']
            for j,key in enumerate(['metrics/mAP50(B)','metrics/mAP50-95(B)']):
                anchors.append(dict(split=split,model=m,metric=key,archived=old[key]*100,recomputed=points[m][j]*100,difference_pp=(points[m][j]-old[key])*100))
        write(MAT/'R2_AP_replay.csv',anchors)
        print(split,'anchors',anchors[-4:],flush=True)
        # Publish replay offsets explicitly; exported coordinates/GT reconstruction
        # do not retain every native letterbox/float32 intermediate.
        assert all(abs(a['difference_pp'])<.05 for a in anchors), 'AP replay discrepancy requires investigation'
        rng=np.random.default_rng(SEED+si)
        draws=rng.integers(n,size=(reps,n),dtype=np.int32);np.save(REC/f'{split}_draws.npy',draws)
        rows=[]
        for b,draw in enumerate(draws):
            mult=np.bincount(draw,minlength=n);out={m:evaluate(parts[m],gt,mult) for m in parts}
            assert out['A2'][1]==out['A4'][1]
            rows.append(dict(replicate=b+1,classes=out['A2'][1],A2_AP50=100*out['A2'][0][0],A4_AP50=100*out['A4'][0][0],delta_AP50=100*(out['A4'][0][0]-out['A2'][0][0]),A2_AP5095=100*out['A2'][0][1],A4_AP5095=100*out['A4'][0][1],delta_AP5095=100*(out['A4'][0][1]-out['A2'][0][1])))
            if (b+1)%100==0:print(split,b+1,'/',reps,flush=True)
        write(REC/f'{split}_bootstrap.csv',rows)
        for j,metric in enumerate(['AP50','AP5095']):
            ds=np.array([x['delta_'+metric] for x in rows]);lo,hi=np.percentile(ds,[2.5,97.5])
            summaries.append(dict(split=split,metric=metric,images=n,replicates=reps,A2=100*points['A2'][j],A4=100*points['A4'][j],delta_A4_minus_A2_pp=100*(points['A4'][j]-points['A2'][j]),CI_low_pp=lo,CI_high_pp=hi,bootstrap_fraction_above_zero=float((ds>0).mean()),classes_min=min(x['classes'] for x in rows),classes_max=max(x['classes'] for x in rows)))
        write(MAT/'R4_paired_bootstrap.csv',summaries)
    dump(REC/'verification.json',dict(passed=True,point_replays=anchors,reps_per_split=reps,draws_shared=True,max_replay_offset_pp=max(abs(a['difference_pp']) for a in anchors),checks=['split membership and label hashes match archived inventory','58 class mapping retained','selected train filenames match 1546 inventory rows','replay offsets retained explicitly; archived paper points unchanged','same active GT classes for paired models in every replicate']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replicates',type=int,default=1000);run(p.parse_args().replicates)
