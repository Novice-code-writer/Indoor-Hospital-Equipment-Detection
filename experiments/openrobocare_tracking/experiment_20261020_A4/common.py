"""Isolated OpenRoboCare experiment; no training or MOT17 imports."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[1]
PROJECT = EXPERIMENT.parent
SOURCE = HERE.parent / 'review_20261020'
sys.path.insert(0, str(HERE / 'vendor'))
sys.path.insert(0, str(EXPERIMENT / 'scripts'))
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['YOLO_CONFIG_DIR'] = str(HERE / 'runtime' / 'ultralytics')
os.environ['MPLCONFIGDIR'] = str(HERE / 'runtime' / 'matplotlib')
os.environ['OPENCV_FFMPEG_THREADS'] = '1'
CLASSES = {0: 'hospital_bed', 1: 'wheelchair'}
MODEL_CLASSES = {21: 0, 55: 1}
GT_FIELDS = ['frame_id', 'track_id', 'class_id', 'x', 'y', 'w', 'h', 'visibility', 'ignore']
PRED_FIELDS = ['clip_id', 'frame_id', 'class_id', 'class_name', 'track_id', 'x', 'y', 'w', 'h', 'score']


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def clips():
    rows = read_csv(SOURCE / 'selected_tracking_clips.csv')
    assert [r['ClipID'] for r in rows] == ['C01_OT10_Task9', 'C02_OT11_Task15', 'C03_OT13_Task15']
    assert all(int(r['Frames']) == 899 and float(r['FPS']) == 29.97 for r in rows)
    return rows


def config():
    return json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
