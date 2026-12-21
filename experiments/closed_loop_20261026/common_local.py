"""Isolated, additive evidence work. Archived experiments are read-only inputs."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
PROJECT = EXP.parent
OLD = EXP / 'openrobocare_tracking/experiment_20261020_A4'
CAM = EXP / 'openrobocare_tracking/camera2_supplement_20261020'
MATCH = EXP / 'reports/matched_detection/20261020_115646'
sys.path[:0] = [str(EXP / 'scripts'), str(OLD / 'vendor'), str(OLD)]
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['YOLO_CONFIG_DIR'] = str(ROOT / 'runtime/ultralytics')
os.environ['MPLCONFIGDIR'] = str(ROOT / 'runtime/matplotlib')
os.environ['TEMP'] = os.environ['TMP'] = str(ROOT / 'runtime/tmp')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for sub in ('runtime/ultralytics', 'runtime/matplotlib', 'runtime/tmp', 'logs'):
    (ROOT / sub).mkdir(parents=True, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text('utf-8-sig'))


def dump(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    t.replace(p)


def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def export(p, data, fields=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(data[0]))
        w.writeheader()
        w.writerows(data)


def note(p, text):
    (ROOT / p).write_text(text, encoding='utf-8')


def now():
    return datetime.now().astimezone().isoformat()


def setup_ml():
    from torch_path_compat import install_torch_path_compat
    install_torch_path_compat()
    import torch
    import cv2
    import numpy as np
    import hospital_models
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    return torch, cv2, np
