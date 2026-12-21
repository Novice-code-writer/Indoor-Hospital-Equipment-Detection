"""Explicit held-out evaluation, saving aggregate and observed-class metrics."""
import argparse
import csv
import json
import os
from pathlib import Path
from torch_path_compat import install_torch_path_compat

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'environment'/'ultralytics_config'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'environment'/'matplotlib_config'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--device', default='0')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    install_torch_path_compat()
    from ultralytics import YOLO
    model = YOLO(str(args.weights.resolve()))
    metrics = model.val(data=str(ROOT/'data'/'hospital58_clean'/'data.yaml'), split=args.split,
                        imgsz=args.imgsz, batch=1, workers=0, device=args.device, half=False,
                        conf=0.001, iou=0.7, max_det=300, plots=True,
                        project=str(ROOT/'runs'/'evaluation'), name=args.name, exist_ok=False)
    output = Path(metrics.save_dir)
    summary = {'split': args.split, 'weights': str(args.weights.resolve()), 'imgsz': args.imgsz,
               'device': args.device, 'metrics': {k: float(v) for k,v in metrics.results_dict.items()},
               'speed_ms_per_image': metrics.speed,
               'observed_class_ids': [int(i) for i in metrics.box.ap_class_index],
               'note': 'Timing is Ultralytics validation throughput; it is not an end-to-end video FPS benchmark.'}
    (output/'metrics_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    with (output/'per_class_metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['class_id','name','precision','recall','mAP50','mAP50_95'])
        for i, class_id in enumerate(metrics.box.ap_class_index):
            writer.writerow([int(class_id),model.names[int(class_id)],*metrics.box.class_result(i)])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
