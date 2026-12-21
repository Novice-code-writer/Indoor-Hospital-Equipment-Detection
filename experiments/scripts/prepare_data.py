"""Create a reproducible dataset copy, removing only zero-area annotations."""
import argparse
import json
import random
import shutil
from pathlib import Path
from audit_dataset import IMAGE_SUFFIXES, read_names


def prepare(source, destination, reports):
    source, destination, reports = source.resolve(), destination.resolve(), reports.resolve()
    if source == destination or source in destination.parents:
        raise ValueError('Destination must be outside the original dataset')
    destination.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    removed = []
    names = read_names(source / 'data.yaml')
    for split in ('train', 'valid', 'test'):
        for kind in ('images', 'labels'):
            (destination / split / kind).mkdir(parents=True, exist_ok=True)
        for image in sorted((source / split / 'images').iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            target = destination / split / 'images' / image.name
            if not target.exists():
                shutil.copy2(image, target)
            label = source / split / 'labels' / (image.stem + '.txt')
            kept = []
            for lineno, row in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
                if not row.strip():
                    continue
                values = [float(v) for v in row.split()]
                if len(values) != 5:
                    raise ValueError(f'Invalid label format: {label}:{lineno}')
                if values[3] == 0 or values[4] == 0:
                    removed.append({'split': split, 'label': str(label), 'line': lineno, 'original_row': row,
                                    'reason': 'zero_area_box'})
                else:
                    kept.append(row)
            (destination / split / 'labels' / label.name).write_text('\n'.join(kept)+'\n', encoding='utf-8')
    content = '\n'.join([f'path: {json.dumps(destination.as_posix(), ensure_ascii=False)}',
                         'train: train/images', 'val: valid/images', 'test: test/images', f'nc: {len(names)}',
                         'names: ' + json.dumps(names, ensure_ascii=False)]) + '\n'
    (destination / 'data.yaml').write_text(content, encoding='utf-8')
    (reports / 'cleaning_log.json').write_text(json.dumps(removed, ensure_ascii=False, indent=2), encoding='utf-8')
    # Preserve the full split. Only separate smoke lists use a tiny deterministic subset.
    rng = random.Random(42)
    for split, count in (('train', 32), ('valid', 16)):
        images = sorted((destination / split / 'images').glob('*.jpg'))
        chosen = sorted(rng.sample(images, min(count, len(images))))
        (destination / f'smoke_{split}.txt').write_text('\n'.join(p.as_posix() for p in chosen)+'\n', encoding='utf-8')
    smoke = content.replace('train: train/images', 'train: smoke_train.txt').replace('val: valid/images', 'val: smoke_valid.txt')
    (destination / 'smoke.yaml').write_text(smoke, encoding='utf-8')
    print(f'Prepared dataset: {destination}; removed zero-area rows: {len(removed)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--reports', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.reports)
