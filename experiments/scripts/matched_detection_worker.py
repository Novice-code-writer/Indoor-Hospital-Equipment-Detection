"""Matched-data baseline training and fixed held-out detection evaluation."""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, sys
from datetime import datetime, timezone, timedelta
ROOT=Path(__file__).resolve().parents[1]
TARGETS={21:'Hospital bed',2:'Bedside monitor',24:'Infusion pump',52:'Ventilator',55:'Wheelchair'}
for key,sub in [('TEMP','temp'),('TMP','temp'),('YOLO_CONFIG_DIR','ultralytics_config'),
                ('MPLCONFIGDIR','matplotlib_config'),('TORCH_HOME','torch_cache')]:
    os.environ[key]=str(ROOT/'environment'/sub)
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['PYTHONUTF8']='1'

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return [{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]
def export(p,records,columns=None):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns or list(records[0]));w.writeheader();w.writerows(records)

def train_baseline(plan,smoke):
    from torch_path_compat import install_torch_path_compat
    install_torch_path_compat()
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    key='B0_half_smoke' if smoke else 'B0_half'
    report=Path(plan['report_dir'])/key;report.mkdir(exist_ok=False)
    cfg=dict(plan['training_config'])
    cfg.update(name=key,project=plan['run_dir'],exist_ok=False)
    if smoke:cfg.update(data=str(ROOT/'data/hospital58_half_seed42/smoke.yaml'),epochs=2,close_mosaic=0)
    init=ROOT/'weights/yolov8n.pt'
    assert sha(init)==plan['pretrained_sha256']
    write(report/'manifest.json',{'started_at':now(),'stage':key,'config':cfg,
        'pretrained':str(init),'pretrained_sha256':sha(init),'data_list_sha256':plan['train_list_sha256']})
    def status(state,**extra):write(report/'status.json',{'state':state,'updated_at':now(),'pid':os.getpid(),'stage':key,**extra})
    def started(trainer):
        assert trainer.model.__class__.__name__=='DetectionModel'
        assert not getattr(trainer.model,'hospital_stage',None)
        assert trainer.model.stride.tolist()==[8.,16.,32.]
        expected_list=ROOT/'data/hospital58_half_seed42'/('smoke_train.txt' if smoke else 'train.txt')
        expected={Path(x).resolve() for x in expected_list.read_text('utf-8').splitlines() if x.strip()}
        actual={Path(x).resolve() for x in trainer.train_loader.dataset.im_files}
        assert actual==expected and len(actual)==(32 if smoke else 1546)
        assert len(trainer.test_loader.dataset.im_files)==(24 if smoke else 882)
        status('training',completed_epochs=trainer.start_epoch,run_dir=str(trainer.save_dir),
            training_images=len(actual),validation_images=len(trainer.test_loader.dataset.im_files))
    def finished(trainer):status('training',completed_epochs=trainer.epoch+1,run_dir=str(trainer.save_dir),
        metrics={k:float(v) for k,v in trainer.metrics.items()})
    try:
        status('starting')
        model=YOLO(str(init));model.add_callback('on_train_start',started);model.add_callback('on_fit_epoch_end',finished)
        model.train(**cfg)
        run=Path(model.trainer.save_dir);r=rows(run/'results.csv')
        assert len(r)==cfg['epochs'] and [int(x['epoch']) for x in r]==list(range(1,cfg['epochs']+1))
        assert all(math.isfinite(float(v)) for row in r for k,v in row.items() if k.endswith('loss'))
        best=max(r,key=lambda x:.1*float(x['metrics/mAP50(B)'])+.9*float(x['metrics/mAP50-95(B)']))
        if smoke:
            reloaded=YOLO(str(run/'weights/best.pt'))
            sample=(ROOT/'data/hospital58_half_seed42/smoke_train.txt').read_text('utf-8').splitlines()[0]
            result=reloaded.predict(source=sample,imgsz=640,device=0,half=False,verbose=False,save=False)
            assert len(result)==1
            write(report/'smoke_gate.json',{'passed':True,'epochs':2,'training_images':32,'validation_images':24,
                'checkpoint_reload':True,'real_image_inference':True,'research_result':False})
        status('completed',completed_epochs=len(r),run_dir=str(run),best_epoch=int(best['epoch']),
            best_weights=str(run/'weights/best.pt'),best_sha256=sha(run/'weights/best.pt'))
    except BaseException:
        import traceback
        status('failed',error=traceback.format_exc());raise

def validator_class():
    from ultralytics.models.yolo.detect.val import DetectionValidator
    class PreciseDetectionValidator(DetectionValidator):
        def pred_to_json(self,predn,filename):
            # Keep native metric calculation unchanged; export original-image coordinates without rounding.
            assert not self.is_coco and not self.is_lvis
            for p in predn.tolist():
                self.jdict.append({'image_id':Path(filename).stem,'image_name':Path(filename).name,
                    'category_id':int(p[5]),'bbox':[float(p[0]),float(p[1]),float(p[2]-p[0]),float(p[3]-p[1])],
                    'score':float(p[4])})
    return PreciseDetectionValidator

def evaluate(plan,model_key,split):
    from torch_path_compat import install_torch_path_compat
    install_torch_path_compat()
    import torch
    import hospital_models  # custom checkpoint class registration, no model construction
    from ultralytics import YOLO
    torch.set_num_threads(4)
    registry=read(Path(plan['report_dir'])/'frozen_models.json')
    selected=registry[model_key];weights=Path(selected['frozen_weights'])
    assert sha(weights)==selected['sha256']
    model=YOLO(str(weights))
    cls=validator_class();captured=[]
    class CapturedValidator(cls):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);captured.append(self)
    name=model_key+'_'+split
    output=Path(plan['run_dir'])/'evaluation'/name
    assert not output.exists(), 'Never overwrite a held-out evaluation'
    metrics=model.val(validator=CapturedValidator,data=str(ROOT/'data/hospital58_clean/data.yaml'),
        split=split,device=0,imgsz=640,batch=1,workers=0,half=False,conf=.001,iou=.7,max_det=300,
        plots=True,save_json=True,augment=False,project=str(output.parent),name=output.name,exist_ok=False)
    validator=captured[0]
    assert Path(metrics.save_dir).resolve()==output.resolve()
    assert validator.seen==(882 if split=='val' else 442)
    gt=int(validator.nt_per_class.sum())
    assert gt==(10195 if split=='val' else 5259)
    if not (output/'predictions.json').exists():write(output/'predictions.json',[])
    classes=[]
    for i,cid in enumerate(metrics.box.ap_class_index):
        precision,recall,ap50,ap=map(float,metrics.box.class_result(i))
        classes.append({'class_id':int(cid),'name':model.names[int(cid)],'precision_max_mean_f1':precision,
            'recall_max_mean_f1':recall,'AP50':ap50,'AP50_95':ap,'GT':int(validator.nt_per_class[int(cid)])})
    export(output/'per_class_metrics.csv',classes)
    write(output/'metrics_summary.json',{'model':model_key,'split':split,'weights':str(weights),'sha256':sha(weights),
        'images':validator.seen,'GT_boxes':gt,'metrics':{k:float(v) for k,v in metrics.results_dict.items()},
        'protocol':plan['evaluation_config'],'speed_ms_per_image':{k:float(v) for k,v in metrics.speed.items()},
        'test_used_for_tuning':False,'predictions_export':'Full-precision post-NMS original-image xywh, zero-based class IDs'})

def area_bin(area):
    # Tolerance only removes floating-point round-off at the mathematical boundaries.
    return 0 if area<=.01+1e-12 else 1 if area<=.05+1e-12 else 2
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
    return inter/union if union else 0.
def match(gt,pred,threshold=.25):
    # gt entries: xyxy + relative area; predictions: xyxy + confidence.
    pred=sorted([p for p in pred if p[4]>=threshold],key=lambda p:-p[4])
    used=set()
    for p in pred:
        order=sorted(range(len(gt)),key=lambda j:-iou(p,gt[j]))
        for j in order:
            if j not in used and iou(p,gt[j])>=.5:
                used.add(j);break
    return used,len(pred)-len(used)

def derive_one(plan,key,split):
    from PIL import Image
    output=Path(plan['run_dir'])/'evaluation'/(key+'_'+split)
    predictions=read(output/'predictions.json');grouped={}
    for p in predictions:
        if int(p['category_id']) in TARGETS:
            x,y,w,h=p['bbox']
            grouped.setdefault((p['image_name'],int(p['category_id'])),[]).append([x,y,x+w,y+h,p['score']])
    source=ROOT/'data/hospital58_clean'/('valid' if split=='val' else 'test')
    images=sorted(p for p in (source/'images').iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
    assert len(images)==(882 if split=='val' else 442)
    assert all(name in {p.name for p in images} for name,_ in grouped)
    stats={cid:{'GT':0,'TP':0,'FP':0,'bins':[{'GT':0,'TP':0} for _ in range(3)]} for cid in TARGETS}
    for path in images:
        with Image.open(path) as im:width,height=im.size
        g={cid:[] for cid in TARGETS}
        for line in (source/'labels'/(path.stem+'.txt')).read_text('utf-8').splitlines():
            cid,x,y,w,h=map(float,line.split());cid=int(cid)
            if cid in g:g[cid].append([(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height,w*h])
        for cid,gt in g.items():
            found,fp=match(gt,grouped.get((path.name,cid),[]))
            st=stats[cid];st['GT']+=len(gt);st['TP']+=len(found);st['FP']+=fp
            for j,box in enumerate(gt):
                b=st['bins'][area_bin(box[4])];b['GT']+=1;b['TP']+=j in found
    native={int(r['class_id']):r for r in rows(output/'per_class_metrics.csv')}
    five=[];sizes=[]
    for cid,name in TARGETS.items():
        st=stats[cid];n=native.get(cid)
        assert not n or int(n['GT'])==st['GT']
        five.append({'model':key,'split':split,'class_id':cid,'category':name,'GT':st['GT'],
            'AP50':float(n['AP50']) if n else None,'AP50_95':float(n['AP50_95']) if n else None,
            'precision_max_mean_f1':float(n['precision_max_mean_f1']) if n else None,
            'recall_max_mean_f1':float(n['recall_max_mean_f1']) if n else None,
            'TP_conf025_iou050':st['TP'],'FP_conf025_iou050':st['FP'],'FN_conf025_iou050':st['GT']-st['TP'],
            'precision_conf025_iou050':st['TP']/(st['TP']+st['FP']) if st['TP']+st['FP'] else None,
            'recall_conf025_iou050':st['TP']/st['GT'] if st['GT'] else None})
        for label,b in zip(['<=1%','(1%,5%]','>5%'],st['bins']):
            sizes.append({'model':key,'split':split,'class_id':cid,'category':name,'size_group':label,
                'GT':b['GT'],'TP':b['TP'],'FN':b['GT']-b['TP'],'recall_conf025_iou050':b['TP']/b['GT'] if b['GT'] else None})
    for i,label in enumerate(['<=1%','(1%,5%]','>5%']):
        count=sum(st['bins'][i]['GT'] for st in stats.values());tp=sum(st['bins'][i]['TP'] for st in stats.values())
        sizes.append({'model':key,'split':split,'class_id':'pooled','category':'Five devices pooled','size_group':label,
            'GT':count,'TP':tp,'FN':count-tp,'recall_conf025_iou050':tp/count if count else None})
    assert sum(r['GT'] for r in five)==(927 if split=='val' else 504)
    assert sum(r['GT'] for r in sizes if r['class_id']=='pooled')==sum(r['GT'] for r in five)
    export(output/'five_class_metrics.csv',five);export(output/'size_recall.csv',sizes)
    write(output/'group_evaluation.json',{'model':key,'split':split,'images':len(images),'classes':five,'sizes':sizes,
        'protocol':plan['size_config'],'derived_from':str(output/'predictions.json'),
        'prediction_sha256':sha(output/'predictions.json'),'no_additional_inference':True})
    return five,sizes

def derive_all(plan):
    five=[];size=[];overall=[]
    for split in ['val','test']:
        for key in ['B0_half','A2','A4']:
            f,s=derive_one(plan,key,split);five+=f;size+=s
            p=Path(plan['run_dir'])/'evaluation'/(key+'_'+split)
            summary=read(p/'metrics_summary.json')
            overall.append({'model':key,'split':split,'images':summary['images'],'GT_boxes':summary['GT_boxes'],
                **summary['metrics'],'five_class_mean_AP50':sum(r['AP50'] for r in f)/5,
                'five_class_mean_AP50_95':sum(r['AP50_95'] for r in f)/5})
    out=Path(plan['report_dir'])
    export(out/'comparison_overall.csv',overall);export(out/'comparison_five_devices.csv',five);export(out/'comparison_size_recall.csv',size)
    text=['# Matched detection experiment results','','All models used the same 1546-image training list, seed 42 and 100 epochs.',
          'Validation: 882 images. Test: 442 images. Test was not used to select weights or thresholds.',
          'AP, precision and recall values below are fractions. Native recall uses the maximum mean-F1 operating point.',
          'Size recall uses confidence >= 0.25 and class-aware greedy one-to-one matching at IoU >= 0.5.',
          'There is no tracking or homography claim in this detection report.','',
          '| Model | Split | mAP50 | mAP50-95 | Precision | Recall |','| --- | --- | --- | --- | --- | --- |']
    for r in overall:text.append('| '+ ' | '.join([r['model'],r['split'],*[f"{r[k]:.6f}" for k in ['metrics/mAP50(B)','metrics/mAP50-95(B)','metrics/precision(B)','metrics/recall(B)']]])+' |')
    text+=['','Detailed five-device and relative-size results are in the companion CSV files.','The original full-data B0 remains a separate historical reference.']
    (out/'实验结果汇总.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    write(out/'completion_checks.json',{'passed':True,'evaluations':6,'five_class_rows':len(five),
        'size_rows':len(size),'validation_images':882,'test_images':442,'zero_GT_recall':'null / empty CSV cell, never zero'})

def self_test():
    assert [area_bin(x) for x in [.001,.01,.010000000000000002,.010001,.05,.05000000000000001,.050001]]==[0,0,0,1,1,1,2]
    gt=[[0,0,10,10,.01],[20,20,30,30,.05]]
    found,fp=match(gt,[[0,0,10,10,.9],[0,0,10,10,.8],[20,20,30,30,.25],[20,20,30,30,.249]])
    assert found=={0,1} and fp==1
    assert match([],[[0,0,10,10,.8]])==(set(),1)
    assert match(gt,[])==(set(),0)
    assert iou([0,0,10,10],[0,0,10,10])==1 and iou([0,0,1,1],[2,2,3,3])==0
    cls=validator_class();validator=object.__new__(cls);validator.is_coco=False;validator.is_lvis=False;validator.jdict=[]
    import torch
    validator.pred_to_json(torch.tensor([[.123456,2.,10.987654,12.,.543219,21.]]),'frame_a.jpg')
    out=validator.jdict[0]
    assert out['image_name']=='frame_a.jpg' and out['category_id']==21
    assert abs(out['bbox'][0]-.123456)<1e-7 and abs(out['score']-.543219)<1e-7
    return {'passed':True,'area_boundaries':True,'duplicate_prediction_matching':True,'missing_prediction_handling':True,
        'empty_GT_handling':True,'confidence_boundary':True,'unrounded_validator_export':True,'research_result':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','smoke','evaluate','derive','self-test'])
    p.add_argument('--plan',type=Path);p.add_argument('--model',choices=['B0_half','A2','A4']);p.add_argument('--split',choices=['val','test'])
    args=p.parse_args()
    if args.mode=='self-test':print(json.dumps(self_test()));return
    plan=read(args.plan)
    if args.mode in ['train','smoke']:train_baseline(plan,args.mode=='smoke')
    elif args.mode=='evaluate':evaluate(plan,args.model,args.split)
    else:derive_all(plan)

if __name__=='__main__':main()
