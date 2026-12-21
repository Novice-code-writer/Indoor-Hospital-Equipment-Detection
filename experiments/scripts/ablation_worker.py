"""Train one ablation stage, with real checkpoint/validation artifacts on D:."""
import os,sys,json,csv,hashlib,argparse,traceback
from pathlib import Path
from datetime import datetime,timezone,timedelta
ROOT=Path(__file__).resolve().parents[1]
for key,sub in [('TEMP','temp'),('TMP','temp'),('YOLO_CONFIG_DIR','ultralytics_config'),
                ('MPLCONFIGDIR','matplotlib_config'),('TORCH_HOME','torch_cache')]:
    os.environ[key]=str(ROOT/'environment'/sub)
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from torch_path_compat import install_torch_path_compat
install_torch_path_compat()
import torch
from ultralytics import YOLO
from hospital_models import HospitalTrainer

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',required=True,choices=['A1','A2','A3','A4','C1'])
    parser.add_argument('--mode',choices=['smoke','formal'],default='smoke')
    parser.add_argument('--name',required=True)
    parser.add_argument('--data',type=Path,help='Explicit fixed-subset YAML; validation must remain separate')
    args=parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('GPU unavailable; no CPU fallback')
    smoke=args.mode=='smoke'
    output=ROOT/'reports'/'ablations'/args.name
    output.mkdir(parents=True,exist_ok=False)
    status_path=output/'status.json'
    def status(state,**data):
        payload={'state':state,'stage':args.stage,'mode':args.mode,'pid':os.getpid(),'updated_at':now(),**data}
        temp=status_path.with_suffix('.tmp');temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(status_path)
    cfg=dict(data=str(ROOT/'data'/('ablation_smoke' if smoke else 'hospital58_clean')/'data.yaml'),
        epochs=2 if smoke else 100,imgsz=640,batch=1,device=0,workers=0,seed=42,deterministic=True,
        optimizer='SGD',lr0=.01,lrf=.01,momentum=.937,weight_decay=.0005,warmup_epochs=3.,cos_lr=True,
        patience=0,nbs=64,amp=False,cache=False,save=True,save_period=10,
        close_mosaic=0 if smoke else 10,project=str(ROOT/'runs'/'ablations'/args.mode),name=args.name,
        exist_ok=False,plots=True,pretrained=True,val=True,box=7.5,cls=.5,dfl=1.5)
    if args.data:
        if not args.data.is_file():raise FileNotFoundError(args.data)
        cfg['data']=str(args.data.resolve())
    weights=ROOT/'weights'/('yolov8s.pt' if args.stage=='C1' else 'yolov8n.pt')
    if not weights.is_file():raise FileNotFoundError(weights)
    manifest={'stage':args.stage,'started_at':now(),'config':cfg,'pretrained':str(weights),
        'pretrained_sha256':sha(weights),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),
        'dataset_audit_sha256':sha(ROOT/'reports'/'clean'/'dataset_audit.json'),
        'code_sha256':{p.name:sha(p) for p in [Path(__file__),ROOT/'scripts'/'hospital_models.py']},
        'source_dataset_modified':False}
    subset_manifest=Path(cfg['data']).parent/'manifest.json'
    if subset_manifest.is_file():
        manifest['training_subset']=json.loads(subset_manifest.read_text('utf-8'))
        manifest['subset_manifest_sha256']=sha(subset_manifest)
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    def started(trainer):
        initialization=getattr(trainer.model,'initialization_manifest',None)
        (output/'initialization.json').write_text(json.dumps(initialization,indent=2),encoding='utf-8')
        (output/'architecture.json').write_text(json.dumps({'stage':args.stage,
            'parameters':sum(p.numel() for p in trainer.model.parameters()),
            'strides':trainer.model.stride.tolist(),'method':getattr(trainer.model,'hospital_method',None),
            'selection':'Ultralytics fitness = 0.1*mAP50 + 0.9*mAP50-95'},indent=2),encoding='utf-8')
        status('training',completed_epochs=trainer.start_epoch,run_dir=str(trainer.save_dir))
    def finished(trainer):
        status('training',completed_epochs=trainer.epoch+1,run_dir=str(trainer.save_dir),
            metrics={k:float(v) for k,v in trainer.metrics.items()},gpu_peak_bytes=torch.cuda.max_memory_allocated())
    try:
        status('starting')
        model=YOLO(str(weights))
        model.add_callback('on_train_start',started);model.add_callback('on_fit_epoch_end',finished)
        HospitalTrainer.stage=args.stage
        model.train(trainer=HospitalTrainer if args.stage.startswith('A') else None,**cfg)
        run=Path(model.trainer.save_dir)
        with (run/'results.csv').open(encoding='utf-8-sig') as f:
            rows=[{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]
        if len(rows)!=cfg['epochs']:raise RuntimeError('Fixed epoch budget was not completed')
        for row in rows:
            values=[float(v) for k,v in row.items() if k.endswith('loss')]
            if not values or not all(__import__('math').isfinite(v) for v in values):raise RuntimeError('Nonfinite losses')
        # Smoke proves saved Unicode-path checkpoint can be reloaded and performs real inference.
        if smoke:
            loaded=YOLO(str(run/'weights'/'best.pt'))
            sample=Path((ROOT/'data'/'ablation_smoke'/'valid.txt').read_text('utf-8').splitlines()[0])
            prediction=loaded.predict(source=str(sample),imgsz=640,device=0,half=False,save=False,verbose=False)
            if len(prediction)!=1:raise RuntimeError('Checkpoint inference check failed')
            (output/'smoke_gate.json').write_text(json.dumps({'passed':True,'completed_epochs':len(rows),
                'checkpoint_reload':True,'real_image_inference':True,'run_dir':str(run),
                'best_sha256':sha(run/'weights'/'best.pt'),'not_research_metrics':True},indent=2),encoding='utf-8')
        status('completed',completed_epochs=len(rows),run_dir=str(run),best_weights=str(run/'weights'/'best.pt'))
    except BaseException:
        status('failed',error=traceback.format_exc());raise

if __name__=='__main__':main()
