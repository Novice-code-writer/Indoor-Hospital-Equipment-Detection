"""Hospital equipment experiments: archive evaluation, training and video tracking."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'experiments'
CONTROL = EXP / 'closed_loop_20261026'
REPORT = EXP / 'reports/matched_detection/20261020_115646'
EVAL = EXP / 'runs/matched_detection/20261020_115646/evaluation'
OLD = EXP / 'openrobocare_tracking/experiment_20261020_A4'
OUTPUT = ROOT / 'outputs'
MODELS = ['B0_half', 'A2', 'A4']
TARGETS = {21:'Hospital bed', 2:'Bedside monitor', 24:'Infusion pump', 52:'Ventilator', 55:'Wheelchair'}

def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))

def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        if records:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def functions(path, names, scope=None):
    scope = {} if scope is None else scope
    tree = ast.parse(Path(path).read_text('utf-8-sig'))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError('Required source functions were not found')
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), scope)
    return scope

def verify():
    manifest = read(ROOT / 'checksums.json')
    failed = []
    for name, digest in manifest.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            failed.append(name)
    dump(OUTPUT / 'integrity.json', {'files':len(manifest), 'passed':not failed, 'failed':failed})
    if failed:
        raise RuntimeError('Integrity check failed: ' + ', '.join(failed))
    print('Integrity verified:', len(manifest), 'files')

def tables():
    for p in (ROOT / 'data/paper_tables').glob('*.csv'):
        target = OUTPUT / 'paper_tables' / p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    records = []
    for model in MODELS:
        for split in ['val','test']:
            entry = read(EVAL / f'{model}_{split}/metrics_summary.json')
            records.append({'model':model, 'split':split, 'images':entry['images'],
                            'GT_boxes':entry['GT_boxes'], **entry['metrics']})
    write_csv(OUTPUT / 'archived_detection_overall.csv', records)
    paper = rows(ROOT / 'data/paper_tables/table_06.csv')
    checks = []
    for row in paper:
        key = 'B0_half' if row['Model'] == 'B0-full' else row['Model']
        archive = next(r for r in records if r['model'] == key and r['split'] == row['Split'].lower())
        for label, field in [('Precision','metrics/precision(B)'), ('Recall','metrics/recall(B)'),
                             ('mAP50','metrics/mAP50(B)'), ('mAP50-95','metrics/mAP50-95(B)')]:
            actual = float(archive[field]) * 100
            checks.append({'paper_model':row['Model'], 'archive_model':key, 'split':row['Split'],
                           'metric':label, 'paper_value':row[label], 'archive_value':actual,
                           'agrees_at_2dp':f'{actual:.2f}' == row[label]})
    write_csv(OUTPUT / 'paper_archive_comparison.csv', checks)
    print('13 paper tables exported; archived detection summaries and comparison exported')

def recall():
    helpers = functions(EXP/'scripts/matched_detection_worker.py', ['area_bin','iou','match'])
    results = []
    for split in ['val','test']:
        ground_truth = read(ROOT / f'data/{split}_ground_truth.json')
        for model in MODELS:
            predictions = read(EVAL / f'{model}_{split}/predictions.json')
            grouped = defaultdict(list)
            for p in predictions:
                c = int(p['category_id'])
                if c in TARGETS:
                    x,y,w,h = p['bbox']
                    grouped[p['image_name'],c].append([x,y,x+w,y+h,p['score']])
            count = {(c,s):Counter() for c in TARGETS for s in range(3)}
            for image in ground_truth:
                gt = defaultdict(list)
                width,height = image['width'],image['height']
                for c,x,y,w,h in image['boxes']:
                    if int(c) in TARGETS:
                        gt[int(c)].append([(x-w/2)*width,(y-h/2)*height,
                                           (x+w/2)*width,(y+h/2)*height,w*h])
                for c in TARGETS:
                    matched,_ = helpers['match'](gt[c],grouped[image['image_name'],c],.25)
                    for j,box in enumerate(gt[c]):
                        stat = count[c,helpers['area_bin'](box[4])]
                        stat['GT'] += 1
                        stat['TP'] += int(j in matched)
            for c,name in TARGETS.items():
                for s,label in enumerate(['Small','Medium','Large']):
                    stat = count[c,s]
                    results.append({'model':model,'split':split,'class_id':c,'class_name':name,
                                    'scale':label,'GT':stat['GT'],'TP':stat['TP'],
                                    'Recall':stat['TP']/stat['GT'] if stat['GT'] else '',
                                    'confidence':.25,'matching_iou':.5})
            print('Recall recomputed:',model,split,flush=True)
    archive = rows(CONTROL/'detection_three_sizes.csv')
    for r in results:
        ref = next(a for a in archive if a['model']==r['model'] and a['split']==r['split']
                   and int(a['class_id'])==r['class_id'] and a['scale_label']==r['scale'])
        if (int(ref['GT']),int(ref['TP'])) != (r['GT'],r['TP']):
            raise AssertionError('Recall differs from archive: '+str(r))
    write_csv(OUTPUT/'recomputed_size_recall.csv',results)
    print('All 90 class/scale rows agree with archived TP/GT counts')

def controlled():
    import numpy as np
    sys.path[:0] = [str(OLD),str(CONTROL)]
    spec = importlib.util.spec_from_file_location('control_eval',CONTROL/'run_controlled.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.np = np
    module.dump = lambda path, value: dump(OUTPUT/'tracking_details'/Path(path).name,value)
    all_results=[]
    for layer in ['oracle','e2e']:
        archived = rows(CONTROL/f'controlled_tracking_{layer}_results.csv')
        for algorithm in ['FrameIoU','ByteTrack']:
            predictions = rows(CONTROL/f'controlled/{layer}_{algorithm}_tracks.csv')
            actual = module.evaluate(layer,algorithm,predictions)
            for result in actual:
                ref = next(r for r in archived if r['association']==algorithm and r['sequence']==result['sequence'])
                for field in ['IDF1','HOTA','MOTA','IDSW','FP','FN','Fragmentation',
                              'Dwell_time_MAE_seconds','Visible_dwell_time_MAE_seconds',
                              'Track_Recall','Region_Accuracy_all_GT','Region_Switch_Accuracy']:
                    if result[field] is None and ref[field]=='': continue
                    if abs(float(result[field])-float(ref[field])) > 1e-8:
                        raise AssertionError(f'{layer}/{algorithm}/{result["sequence"]}/{field} differs')
            all_results.extend(actual)
            print('Tracking recomputed:',layer,algorithm,flush=True)
    write_csv(OUTPUT/'recomputed_tracking.csv',all_results)

def runtime():
    import numpy as np
    camera = EXP/'openrobocare_tracking/camera2_supplement_20261020'
    configs = {'CPU_640_FP32_reference':camera/'benchmark_cpu/frame_timings.csv',
               'GPU_640_FP32':camera/'benchmark_gpu/frame_timings.csv'}
    for size in [640,512,416]:
        configs[f'GPU_{size}_FP16'] = CONTROL/f'deployment/GPU_{size}_FP16/frame_timings.csv'
    reference = rows(CONTROL/'deployment_speed_accuracy_tradeoff.csv')
    records=[]
    for name,path in configs.items():
        data = rows(path)
        if len(data)!=200: raise AssertionError('Each benchmark must contain 200 frames')
        timing=np.array([[float(r[k]) for k in ['detection_seconds','tracking_seconds','end_to_end_seconds']] for r in data])
        result={'configuration':name,'frames':200,'detection_fps':200/timing[:,0].sum(),
                'tracking_fps':200/timing[:,1].sum(),'end_to_end_fps':200/timing[:,2].sum(),
                'mean_latency_ms':timing[:,2].mean()*1000,
                'p50_latency_ms':float(np.percentile(timing[:,2],50))*1000,
                'p95_latency_ms':float(np.percentile(timing[:,2],95))*1000}
        ref=next(r for r in reference if r['configuration']==name)
        for k in ['detection_fps','tracking_fps','end_to_end_fps','mean_latency_ms','p50_latency_ms','p95_latency_ms']:
            if abs(result[k]-float(ref[k]))>1e-7: raise AssertionError(name+'/'+k)
        result['mAP50']=float(ref['mAP50']);result['mAP50_95']=float(ref['mAP50_95'])
        records.append(result)
    write_csv(OUTPUT/'recomputed_runtime.csv',records)
    print('Five 200-frame benchmark summaries agree with archives')

def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    dest=OUTPUT/'figures';dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    classes=rows(CONTROL/'detection_five_devices.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,split in zip(axes,['val','test']):
        for j,model in enumerate(MODELS):
            vals=[100*float(next(r['AP50'] for r in classes if r['model']==model and r['split']==split and int(r['class_id'])==c)) for c in TARGETS]
            ax.bar(np.arange(5)+(j-1)*.25,vals,.25,label=model)
        ax.set_xticks(np.arange(5),[v.replace(' ','\n') for v in TARGETS.values()]);ax.set_ylabel('AP50 (%)');ax.set_title(split.upper());ax.legend(frameon=False)
    fig.savefig(dest/'class_ap.png',dpi=300);plt.close(fig)
    size=rows(OUTPUT/'recomputed_size_recall.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,scale in zip(axes,['Small','Medium','Large']):
        mat=np.array([[100*float(next(r['Recall'] or 'nan' for r in size if r['split']=='test' and r['model']==m and r['scale']==scale and int(r['class_id'])==c)) for c in TARGETS] for m in MODELS])
        ax.imshow(mat,vmin=0,vmax=100,cmap='YlGnBu');ax.set_yticks(range(3),MODELS);ax.set_xticks(range(5),[v.replace(' ','\n') for v in TARGETS.values()],fontsize=8);ax.set_title(scale)
        for i in range(3):
            for j in range(5):ax.text(j,i,'N/A' if np.isnan(mat[i,j]) else f'{mat[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if mat[i,j]>65 else 'black')
    fig.savefig(dest/'size_recall.png',dpi=300);plt.close(fig)
    tracking=rows(OUTPUT/'recomputed_tracking.csv')
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    configs=[('oracle','IDF1'),('e2e','IDF1'),('e2e','Region_Switch_Accuracy'),('e2e','Dwell_time_MAE_seconds')]
    for ax,(layer,metric) in zip(axes.flat,configs):
        for j,alg in enumerate(['FrameIoU','ByteTrack']):
            vals=[float(next(r[metric] for r in tracking if r['layer']==layer and r['association']==alg and r['sequence']==f'S{i:02d}')) for i in range(1,7)]
            if metric=='Region_Switch_Accuracy': vals=[v*100 for v in vals]
            ax.bar(np.arange(6)+(j-.5)*.35,vals,.35,label=alg)
        ax.set_xticks(range(6),[f'S{i:02d}' for i in range(1,7)]);ax.set_title(layer.upper()+' '+metric);ax.legend(frameon=False)
    fig.savefig(dest/'controlled_tracking.png',dpi=300);plt.close(fig)
    deploy=rows(OUTPUT/'recomputed_runtime.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    gpu=[r for r in deploy if r['configuration'].startswith('GPU')]
    for r in gpu:
        x=float(r['end_to_end_fps']);y=100*float(r['mAP50_95'])
        axes[0].scatter(x,y);axes[0].annotate(r['configuration'].replace('GPU_',''),(x,y),xytext=(3,5),textcoords='offset points',fontsize=8)
    axes[0].axvline(15,ls='--',color='gray');axes[0].set_xlabel('End-to-end FPS');axes[0].set_ylabel('Validation mAP50-95 (%)')
    axes[1].bar(range(len(gpu)),[float(r['mean_latency_ms']) for r in gpu],label='Mean')
    axes[1].scatter(range(len(gpu)),[float(r['p95_latency_ms']) for r in gpu],color='orange',label='P95')
    axes[1].set_xticks(range(len(gpu)),[r['configuration'].replace('GPU_','').replace('_','\n') for r in gpu]);axes[1].set_ylabel('Latency (ms)');axes[1].legend(frameon=False)
    fig.savefig(dest/'deployment.png',dpi=300);plt.close(fig)
    print('Four figure files exported')

def setup_ml():
    sys.path.insert(0,str(EXP/'scripts'))
    os.environ.setdefault('YOLO_CONFIG_DIR',str(OUTPUT/'runtime/ultralytics'))
    os.environ['YOLO_AUTOINSTALL']='false'
    from torch_path_compat import install_torch_path_compat
    install_torch_path_compat()
    import hospital_models
    from ultralytics import YOLO
    return YOLO,hospital_models

def model_path(model):
    return REPORT/f'frozen_weights/{model}_best.pt'

def train(args):
    YOLO,custom=setup_ml()
    model=YOLO(str(EXP/'weights/yolov8n.pt'))
    config=dict(data=str(args.data.resolve()),epochs=args.epochs,imgsz=640,batch=1,device=args.device,
                workers=0,seed=42,deterministic=True,optimizer='SGD',lr0=.01,lrf=.01,momentum=.937,
                weight_decay=.0005,warmup_epochs=3.,cos_lr=True,patience=0,nbs=64,amp=False,
                close_mosaic=10,project=str(OUTPUT/'training'),name=args.model,exist_ok=False)
    if args.model in ['A2','A4']:
        custom.HospitalTrainer.stage=args.model
        config['trainer']=custom.HospitalTrainer
    model.train(**config)

def evaluate(args):
    YOLO,_=setup_ml()
    model=YOLO(str(model_path(args.model)))
    model.val(data=str(args.data.resolve()),split=args.split,device=args.device,imgsz=640,batch=1,
              workers=0,half=False,conf=.001,iou=.7,max_det=300,augment=False,plots=True,
              save_json=True,project=str(OUTPUT/'evaluation'),name=args.model+'_'+args.split,exist_ok=False)

def associate():
    setup_ml()
    import numpy as np
    sys.path[:0]=[str(OLD),str(CONTROL)]
    spec=importlib.util.spec_from_file_location('control_association',CONTROL/'run_controlled.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.np=np
    gt=rows(CONTROL/'controlled_tracking_gt.csv')
    oracle=[dict(sequence=g['sequence'],frame_id=g['frame_id'],model_class_id=g['model_class_id'],
                 x=g['x'],y=g['y'],w=g['w'],h=g['h'],confidence=.99) for g in gt]
    for layer,source in [('oracle',oracle),('e2e',rows(CONTROL/'controlled/e2e_detections.csv'))]:
        for algorithm in ['FrameIoU','ByteTrack']:
            result=module.run_tracker(source,algorithm)
            write_csv(OUTPUT/'association'/f'{layer}_{algorithm}_tracks.csv',result)
    print('Four association runs completed; results in outputs/association')


def video(args):
    import time
    from types import SimpleNamespace
    import cv2
    import numpy as np
    YOLO,_=setup_ml()
    import torch
    from ultralytics.trackers.byte_tracker import BYTETracker
    model=YOLO(str(model_path(args.model)))
    regions=read(args.regions)
    if not isinstance(regions,dict) or not regions:
        raise ValueError('Regions JSON must map region names to polygons in video pixel coordinates')
    for polygon in regions.values():
        if np.asarray(polygon).shape[0]<3 or np.asarray(polygon).ndim!=2:
            raise ValueError('Each region requires at least three [x,y] vertices')
    dest=OUTPUT/'video'/args.name
    dest.mkdir(parents=True,exist_ok=False)
    capture=cv2.VideoCapture(str(args.input))
    if not capture.isOpened():raise FileNotFoundError(args.input)
    fps=float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps<=0:raise ValueError('Video FPS is unavailable')
    cfg=read(OLD/'config.json')['tracker']
    trackers={c:BYTETracker(SimpleNamespace(**cfg),frame_rate=fps) for c in [21,55]}
    use_cuda=args.device!='cpu'
    if use_cuda and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    if args.half and not use_cuda:raise ValueError('FP16 requires a CUDA device')
    def sync():
        if use_cuda:torch.cuda.synchronize()
    width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer=cv2.VideoWriter(str(dest/'tracking.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
    if not writer.isOpened():raise RuntimeError('Video writer could not be opened')
    for _ in range(5):model.predict(np.zeros((height,width,3),np.uint8),imgsz=args.imgsz,device=args.device,half=args.half,verbose=False)
    tracks=[];timings=[];fid=0
    try:
        while args.frames<=0 or fid<args.frames:
            sync();start=time.perf_counter();ok,image=capture.read()
            if not ok:break
            fid+=1;sync();t=time.perf_counter()
            boxes=model.predict(image,imgsz=args.imgsz,device=args.device,half=args.half,
                                conf=.1,iou=.7,max_det=100,classes=[21,55],verbose=False)[0].boxes.cpu().numpy()
            sync();det=time.perf_counter()-t;t=time.perf_counter();active=[]
            for c,tracker in trackers.items():
                active.extend(tracker.update(boxes[boxes.cls.astype(int)==c],image))
            sync();association=time.perf_counter()-t
            for name,polygon in regions.items():cv2.polylines(image,[np.asarray(polygon,np.int32)],True,(150,150,50),1)
            for item in active:
                x1,y1,x2,y2,tid,score,c=map(float,item[:7]);point=((x1+x2)/2,y2)
                region=next((name for name,poly in regions.items() if cv2.pointPolygonTest(np.asarray(poly,np.float32),point,False)>=0),'Outside')
                tracks.append(dict(frame_id=fid,timestamp=(fid-1)/fps,class_id=int(c),track_id=int(c)*1000000+int(tid),
                                   x1=x1,y1=y1,x2=x2,y2=y2,score=score,point_x=point[0],point_y=point[1],region=region))
                cv2.rectangle(image,(int(x1),int(y1)),(int(x2),int(y2)),(50,200,80),2)
                cv2.putText(image,f'{int(c)}:{int(tid)} {region}',(max(0,int(x1)),max(20,int(y1))),0,.5,(50,200,80),1)
            writer.write(image);sync()
            timings.append(dict(frame_id=fid,detection_seconds=det,tracking_seconds=association,end_to_end_seconds=time.perf_counter()-start))
    finally:
        capture.release();writer.release()
    if not timings:raise RuntimeError('No video frames were processed')
    write_csv(dest/'tracks.csv',tracks);write_csv(dest/'frame_timings.csv',timings)
    summaries=[];groups=defaultdict(list)
    for row in tracks:groups[row['class_id'],row['track_id']].append(row)
    for (c,tid),group in groups.items():
        switches=sum(a['region']!=b['region'] for a,b in zip(group,group[1:]))
        for region in sorted({r['region'] for r in group}):
            summaries.append(dict(class_id=c,track_id=tid,region=region,observed_seconds=sum(r['region']==region for r in group)/fps,region_switches=switches))
    write_csv(dest/'regions.csv',summaries)
    latency=np.array([r['end_to_end_seconds'] for r in timings])
    dump(dest/'summary.json',dict(frames=fid,source_fps=fps,end_to_end_fps=fid/latency.sum(),
         mean_ms=latency.mean()*1000,p95_ms=float(np.percentile(latency,95))*1000,
         imgsz=args.imgsz,half=args.half,device=args.device,warmup_frames=5,
         timing_scope='input decode through detection, association, regions and per-frame video write; excludes load and final close'))
    print('Video results:',dest)


def cases():
    from PIL import Image,ImageDraw
    helper=functions(EXP/'scripts/matched_detection_worker.py',['iou'])
    source=rows(EXP/'paper_chapter4/data/fig5_fixed_image_cases.csv')
    predictions={m:read(EVAL/f'{m}_test/predictions.json') for m in MODELS}
    records=[];panels=[]
    for model in MODELS:
        for case in [r for r in source if r['model']==model]:
            gt=[float(case[k]) for k in ['gt_x1','gt_y1','gt_x2','gt_y2']]
            matching=[]
            for p in predictions[model]:
                if p['image_name']==case['image_name'] and int(p['category_id'])==int(case['class_id']) and p['score']>=.25:
                    x,y,w,h=p['bbox'];matching.append([x,y,x+w,y+h])
            best=max((helper['iou'](gt,p) for p in matching),default=0.)
            if abs(best-float(case['max_same_class_iou']))>1e-9:raise AssertionError(case['case_id'])
            records.append(dict(case_id=case['case_id'],model=model,class_name=case['class_name'],IoU=best,area_share=float(case['relative_area'])*100))
            image=Image.open(ROOT/'data/case_images'/case['image_name']).convert('RGB')
            draw=ImageDraw.Draw(image);draw.rectangle(gt,outline='magenta',width=4)
            for box in matching:draw.rectangle(box,outline='lime',width=3)
            margin=max(gt[2]-gt[0],gt[3]-gt[1])*.65
            crop=image.crop((max(0,int(gt[0]-margin)),max(0,int(gt[1]-margin)),min(image.width,int(gt[2]+margin)),min(image.height,int(gt[3]+margin))))
            crop.thumbnail((240,200));panel=Image.new('RGB',(260,240),'white');panel.paste(crop,((260-crop.width)//2,30))
            d=ImageDraw.Draw(panel);d.text((5,5),model+' '+case['case_id']+' IoU='+f'{best:.3f}',fill='black');panels.append(panel)
    dest=OUTPUT/'figures';dest.mkdir(exist_ok=True)
    montage=Image.new('RGB',(1300,720),'white')
    for i,panel in enumerate(panels):montage.paste(panel,((i%5)*260,(i//5)*240))
    montage.save(dest/'fixed_cases.png');write_csv(OUTPUT/'recomputed_fixed_cases.csv',records)
    print('15 fixed-case IoUs agree with archives; montage exported')


def prepare_data(args):
    base=args.source.resolve()
    subset=EXP/'data/hospital58_half_seed42/train.txt'
    train_names=[line.strip().replace(chr(92),'/').rsplit('/',1)[-1] for line in subset.read_text('utf-8-sig').splitlines() if line.strip()]
    if len(train_names)!=1546 or len(set(train_names))!=1546:raise AssertionError('Fixed training subset is invalid')
    groups={'train':[base/'train/images'/n for n in train_names]}
    for split,folder in [('val','valid'),('test','test')]:
        groups[split]=[base/folder/'images'/r['image_name'] for r in read(ROOT/f'data/{split}_ground_truth.json')]
    dest=OUTPUT/'dataset';dest.mkdir(exist_ok=True)
    for split,images in groups.items():
        for image in images:
            label=image.parent.parent/'labels'/f'{image.stem}.txt'
            if not image.is_file() or not label.is_file():raise FileNotFoundError(image if not image.is_file() else label)
        (dest/f'{split}.txt').write_text('\n'.join(str(p) for p in images)+'\n',encoding='utf-8')
    classes=read(CONTROL/'model_architecture_audit.json')['A4']['classes']
    names=[classes[str(i)] for i in range(58)]
    config=dict(nc=len(names),names=names)
    config.update(path=str(base),train=str(dest/'train.txt'),val=str(dest/'val.txt'),test=str(dest/'test.txt'))
    (dest/'data.yaml').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Prepared fixed 1546/882/442 image lists:',dest/'data.yaml')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ['all','verify','tables','recall','controlled','runtime','plots','associate','cases']:sub.add_parser(name)
    p=sub.add_parser('revision',help='Rebuild or verify the classified supplementary tables 14–26.')
    p.add_argument('--build',action='store_true');p.add_argument('--verify',action='store_true')
    for name in ['train','evaluate']:
        p=sub.add_parser(name);p.add_argument('--model',choices=MODELS,default='A4')
        p.add_argument('--data',type=Path,required=True);p.add_argument('--device',default='cpu')
        if name=='train':p.add_argument('--epochs',type=int,default=100)
        else:p.add_argument('--split',choices=['val','test'],default='test')
    p=sub.add_parser('prepare-data');p.add_argument('--source',type=Path,required=True)
    p=sub.add_parser('video')
    p.add_argument('--input',type=Path,required=True);p.add_argument('--regions',type=Path,required=True)
    p.add_argument('--model',choices=MODELS,default='A4');p.add_argument('--device',default='cpu')
    p.add_argument('--imgsz',type=int,default=640);p.add_argument('--half',action='store_true')
    p.add_argument('--frames',type=int,default=200);p.add_argument('--name',default='run')
    args=parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.command=='revision':
        from experiments.scripts.workflows.revision_tables import main as revision_main
        revision_main(['--build'] if args.build else ['--verify'])
    elif args.command=='all':
        for fn in [tables,recall,controlled,runtime,plots,cases]:fn()
    elif args.command=='prepare-data':prepare_data(args)
    elif args.command in ['train','evaluate','video']:globals()[args.command](args)
    else:globals()[args.command]()

if __name__=='__main__':
    main()
