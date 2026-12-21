"""Read-only A4 inference and two independent ByteTrack instances. No training API."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import argparse
import time
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    args = parser.parse_args()
    cfg = config()
    if args.phase == 'full':
        from gt_protocol import load_confirmed_gt
        load_confirmed_gt()  # User requires completed human GT before any full inference.
        gate = json.loads((HERE / 'smoke' / 'smoke_summary.json').read_text(encoding='utf-8'))
        assert gate['execution_gate'] == 'passed' and gate['weights_sha256'] == sha(cfg['weights'])
        assert gate['config_sha256'] == sha(HERE / 'config.json')
    out = HERE / args.phase
    out.mkdir(exist_ok=False)
    import cv2
    import numpy as np
    import torch
    torch.set_num_threads(cfg['torch_threads'])
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    # Import custom classes before loading the completed A4 checkpoint.
    import hospital_models
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker
    import lap
    model = YOLO(cfg['weights'])
    names = model.names
    assert names[21] == 'hospital_bed' and names[55] == 'wheel_chair', names
    checkpoint = model.ckpt or {}
    dump(out / 'model_identity.json', {'weights': cfg['weights'], 'source_weights': cfg['source_weights'],
        'weights_sha256': sha(cfg['weights']), 'model_names': names,
        'checkpoint_epoch': checkpoint.get('epoch'),
        'best_epoch_1based_from_logged_fitness': cfg['best_epoch_1based_from_logged_fitness'],
        'best_epoch_basis': cfg['best_epoch_basis'], 'lap_version': lap.__version__,
        'torch': torch.__version__, 'ultralytics': __import__('ultralytics').__version__,
        'numpy': np.__version__, 'device': cfg['device'], 'created_at': now()})
    # Warmup excluded from per-frame timing; initialization remains recorded separately.
    model.predict(np.zeros((1080, 1920, 3), dtype=np.uint8), device=cfg['device'],
                  imgsz=cfg['imgsz'], classes=[21, 55], conf=cfg['conf'], verbose=False, save=False)
    summaries = []
    detection_path = out / 'detections.csv'
    prediction_path = out / 'openrobocare_tracking_predictions.csv'
    frame_index = []
    with detection_path.open('x', encoding='utf-8-sig', newline='') as df, prediction_path.open('x', encoding='utf-8-sig', newline='') as pf:
        dw = csv.DictWriter(df, fieldnames=['clip_id', 'frame_id', 'class_id', 'model_class_id', 'x', 'y', 'w', 'h', 'score'])
        pw = csv.DictWriter(pf, fieldnames=PRED_FIELDS)
        dw.writeheader()
        pw.writeheader()
        for clip in clips():
            cid = clip['ClipID']
            trackers = {c: BYTETracker(SimpleNamespace(**cfg['tracker']), frame_rate=float(clip['FPS'])) for c in CLASSES}
            limit = cfg['smoke_frames'] if args.phase == 'smoke' else int(clip['Frames'])
            last_ids = {}
            identity_classes = {}
            switches = {c: 0 for c in CLASSES}
            count = {c: 0 for c in CLASSES}
            detections_count = {c: 0 for c in CLASSES}
            elapsed = 0.0
            snapshots = []
            start_clip = time.perf_counter()
            for fid in range(1, limit + 1):
                start = time.perf_counter()
                path = Path(clip['FramesAbsolutePath']) / f'{fid:06d}.jpg'
                image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                assert image is not None and image.shape[:2] == (1080, 1920)
                boxes = model.predict(image, device=cfg['device'], imgsz=cfg['imgsz'],
                    conf=cfg['conf'], iou=cfg['iou'], max_det=cfg['max_det'], classes=[21, 55],
                    augment=False, half=False, verbose=False, save=False)[0].boxes.cpu().numpy()
                assert set(boxes.cls.astype(int)).issubset({21, 55})
                overlay = image.copy() if fid in (1, limit // 2, limit) else None
                for original, cls in MODEL_CLASSES.items():
                    filtered = boxes[boxes.cls.astype(int) == original]
                    detections_count[cls] += len(filtered)
                    for box, score in zip(filtered.xyxy, filtered.conf):
                        x1, y1, x2, y2 = map(float, box)
                        dw.writerow(dict(clip_id=cid, frame_id=fid, class_id=cls, model_class_id=original,
                            x=x1, y=y1, w=x2-x1, h=y2-y1, score=float(score)))
                    # Update even if no detections, preserving frame aging.
                    tracks = trackers[cls].update(filtered, image)
                    active = []
                    for track in tracks:
                        x1, y1, x2, y2, tid, score, model_cls = map(float, track[:7])
                        assert int(model_cls) == original and np.isfinite(track).all()
                        # Numeric namespacing prevents IDs from ever crossing classes.
                        tid = (cls + 1) * 1000000 + int(tid)
                        assert tid not in identity_classes or identity_classes[tid] == cls
                        identity_classes[tid] = cls
                        active.append(tid)
                        count[cls] += 1
                        pw.writerow(dict(clip_id=cid, frame_id=fid, class_id=cls, class_name=CLASSES[cls],
                            track_id=tid, x=x1, y=y1, w=x2-x1, h=y2-y1, score=score))
                        if overlay is not None:
                            color = (143, 109, 26) if cls == 0 else (30, 150, 230)
                            cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
                            cv2.putText(overlay, f'{CLASSES[cls]} ID {tid} {score:.2f}',
                                (max(0, int(x1)), max(25, int(y1)-8)), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2)
                    # Diagnostic only: predicted dominant-ID changes are NOT GT IDSW.
                    if len(active) == 1:
                        if cls in last_ids and active[0] != last_ids[cls]:
                            switches[cls] += 1
                        last_ids[cls] = active[0]
                df.flush()
                pf.flush()
                seconds = time.perf_counter() - start
                elapsed += seconds
                frame_index.append({'clip_id': cid, 'frame_id': fid, 'processed': True, 'seconds': seconds})
                if overlay is not None:
                    viz = out / 'overlays'
                    viz.mkdir(exist_ok=True)
                    ok, encoded = cv2.imencode('.jpg', overlay)
                    assert ok
                    encoded.tofile(viz / f'{cid}_{fid:06d}.jpg')
                if fid % 50 == 0 or fid == limit:
                    dump(out / 'progress.json', {'clip_id': cid, 'frames': fid, 'total': limit, 'fps': fid/elapsed, 'updated_at': now()})
                    print(f'{args.phase} {cid} {fid}/{limit} {fid/elapsed:.2f} FPS', flush=True)
            summaries.append({'clip_id': cid, 'frames': limit, 'fps_decode_detect_track_write': limit/elapsed,
                'seconds_decode_detect_track_write': elapsed, 'wall_seconds': time.perf_counter()-start_clip,
                'prediction_rows_per_class': count, 'detection_rows_per_class': detections_count,
                'unique_predicted_ids_per_class': {c: sum(v == c for v in identity_classes.values()) for c in CLASSES},
                'dominant_predicted_id_changes_NOT_IDSW': switches, 'cross_class_id_errors': 0,
                'identity_stability_status': 'descriptive_only_pending_manual_GT',
                'detection_coverage_warning': any(detections_count[c] == 0 for c in CLASSES)})
    write_csv(out / 'processed_frames.csv', ['clip_id', 'frame_id', 'processed', 'seconds'], frame_index)
    # Execution gate certifies inference/data/types and class isolation, not identity accuracy.
    summary = {'execution_gate': 'passed', 'identity_accuracy_gate': 'pending_manual_GT',
        'config_sha256': sha(HERE / 'config.json'), 'weights_sha256': sha(cfg['weights']),
        'prediction_sha256': sha(prediction_path), 'clips': summaries, 'finished_at': now()}
    dump(out / ('smoke_summary.json' if args.phase == 'smoke' else 'tracking_summary.json'), summary)
    if args.phase == 'full':
        destination = HERE / 'openrobocare_tracking_predictions.csv'
        if destination.exists() and read_csv(destination):
            raise RuntimeError('Refusing to replace existing full predictions.')
        temporary = HERE / 'openrobocare_tracking_predictions.csv.tmp'
        with temporary.open('xb') as target, prediction_path.open('rb') as source:
            import shutil
            shutil.copyfileobj(source, target)
        temporary.replace(destination)
        dump(HERE / 'metadata' / 'prediction_status.json', {'status': 'full_inference_completed',
            'processed_frames': len(frame_index), 'prediction_sha256': sha(destination), 'finished_at': now()})
    print('COMPLETED', args.phase, flush=True)


if __name__ == '__main__':
    main()
