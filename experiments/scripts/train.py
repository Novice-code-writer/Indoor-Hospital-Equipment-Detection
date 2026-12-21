"""YOLOv8 baseline training with fixed settings, manifests and explicit status."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
from torch_path_compat import install_torch_path_compat

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'environment' / 'ultralytics_config'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'environment' / 'matplotlib_config'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=['smoke', 'baseline'], default='smoke')
    parser.add_argument('--device', default='0')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--name')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    import torch
    install_torch_path_compat()
    import ultralytics
    from ultralytics import YOLO, settings
    settings.update({'sync': False, 'datasets_dir': str(ROOT / 'data'), 'weights_dir': str(ROOT / 'weights'),
                     'runs_dir': str(ROOT / 'runs')})
    torch.set_num_threads(4)
    device = 'cpu' if args.device == 'cpu' else int(args.device)
    if device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu explicitly; no silent fallback.')
    dataset = ROOT / 'data' / 'hospital58_clean' / ('smoke.yaml' if args.profile == 'smoke' else 'data.yaml')
    audit = ROOT / 'reports' / 'clean' / 'dataset_audit.json'
    report = json.loads(audit.read_text(encoding='utf-8'))
    if report['issues'] or report['cross_split_identical_images'] or report['cross_split_source_ids'] or not report['image_verification']:
        raise RuntimeError('Clean dataset must pass image and label auditing before training.')
    name = args.name or f'yolov8n_{args.profile}_seed{args.seed}_{datetime.now(timezone(timedelta(hours=8))):%Y%m%d_%H%M%S}'
    record_dir = ROOT / 'reports' / 'experiments' / name
    record_dir.mkdir(parents=True, exist_ok=False)
    status_file = record_dir / 'status.json'
    config = dict(data=str(dataset), epochs=args.epochs or (1 if args.profile == 'smoke' else 100),
                  imgsz=args.imgsz, batch=args.batch, device=device, workers=0,
                  seed=args.seed, deterministic=True, optimizer='SGD', lr0=0.01, lrf=0.01,
                  momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, cos_lr=True,
                  patience=30, nbs=64, amp=False, cache=False, save=True,
                  save_period=10, close_mosaic=0 if args.profile == 'smoke' else 10,
                  project=str(ROOT / 'runs'), name=name, exist_ok=False, plots=True,
                  pretrained=True, val=True)
    weights = args.resume.resolve() if args.resume else ROOT / 'weights' / 'yolov8n.pt'
    if not weights.is_file():
        raise FileNotFoundError(f'Download the official pretrained weight first: {weights}')
    metadata = {'started_at': now(), 'pid': os.getpid(), 'profile': args.profile, 'config': config,
                'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
                'ultralytics': ultralytics.__version__, 'cuda_runtime': torch.version.cuda,
                'gpu': torch.cuda.get_device_name(device) if device != 'cpu' else None,
                'initial_weights': str(weights), 'weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
                'dataset_audit_sha256': hashlib.sha256(audit.read_bytes()).hexdigest(),
                'original_manifest_sha256': hashlib.sha256((ROOT/'reports'/'original'/'dataset_manifest.json').read_bytes()).hexdigest(),
                'resuming': bool(args.resume),
                'script_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted((ROOT/'scripts').glob('*.py'))}}
    (record_dir/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    packages = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True)
    (record_dir/'environment.lock.txt').write_text(packages.stdout, encoding='utf-8')

    def status(state, **extra):
        temporary = status_file.with_suffix('.json.tmp')
        temporary.write_text(json.dumps({'state': state, 'updated_at': now(), 'pid': os.getpid(),
                                         'profile': args.profile, **extra}, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(status_file)

    try:
        model = YOLO(str(weights))
        def epoch_finished(trainer):
            status('training', completed_epochs=trainer.epoch+1, requested_epochs=trainer.epochs,
                   run_dir=str(trainer.save_dir), metrics={k: float(v) for k, v in trainer.metrics.items()})
        def training_started(trainer):
            status('training', completed_epochs=trainer.start_epoch, requested_epochs=trainer.epochs,
                   run_dir=str(trainer.save_dir))
        model.add_callback('on_train_start', training_started)
        model.add_callback('on_fit_epoch_end', epoch_finished)
        status('starting', requested_epochs=config['epochs'])
        if args.resume:
            model.train(resume=True, device=device, workers=0)
        else:
            model.train(**config)
        status('completed', run_dir=str(model.trainer.save_dir),
               best_weights=str(model.trainer.save_dir/'weights'/'best.pt'),
               note='Smoke metrics only verify the pipeline; they are not final research results.' if args.profile=='smoke' else 'Use validation for tuning; evaluate test only after model selection.')
    except BaseException:
        status('interrupted' if sys.exc_info()[0] is KeyboardInterrupt else 'failed', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
