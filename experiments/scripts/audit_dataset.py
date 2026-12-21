"""Read-only YOLO detection audit; writes reports and absolute-path config separately."""
import argparse
import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def read_names(path):
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    names = ast.literal_eval(next(s.split(':', 1)[1].strip() for s in lines if s.startswith('names:')))
    nc = int(next(s.split(':', 1)[1] for s in lines if s.startswith('nc:')))
    if nc != len(names):
        raise ValueError('nc does not match names')
    return names


def audit(root, out, verify_images=False):
    root, out = root.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = read_names(root / 'data.yaml')
    counts = {split: Counter() for split in ('train', 'valid', 'test')}
    image_counts = {split: Counter() for split in counts}
    issues, hashes, source_ids, summary, manifest = [], defaultdict(list), defaultdict(list), {}, []
    sizes = Counter()
    for split in counts:
        images = sorted(p for p in (root / split / 'images').iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        labels = {p.stem: p for p in (root / split / 'labels').glob('*.txt')}
        empty, missing, boxes, duplicates = 0, 0, 0, 0
        for image in images:
            record = {'split': split, 'image': str(image), 'image_sha256': hashlib.sha256(image.read_bytes()).hexdigest()}
            hashes[record['image_sha256']].append(str(image.relative_to(root)))
            source_ids[image.stem.split('.rf.')[0]].append(str(image.relative_to(root)))
            label = labels.get(image.stem)
            if label is None:
                missing += 1
                issues.append({'kind': 'missing_label', 'image': str(image)})
                continue
            record['label_sha256'] = hashlib.sha256(label.read_bytes()).hexdigest()
            manifest.append(record)
            rows = label.read_text(encoding='utf-8-sig').splitlines()
            rows = [row.strip() for row in rows if row.strip()]
            if not rows:
                empty += 1
            seen_rows, present = set(), set()
            for lineno, row in enumerate(rows, 1):
                try:
                    values = [float(v) for v in row.split()]
                    if len(values) != 5 or not all(math.isfinite(v) for v in values):
                        raise ValueError('expected five finite values')
                    cls, x, y, width, height = values
                    if cls != int(cls) or not 0 <= cls < len(names):
                        raise ValueError('invalid class id')
                    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                        raise ValueError('invalid normalized coordinates')
                    if min(x-width/2, y-height/2) < -1e-5 or max(x+width/2, y+height/2) > 1+1e-5:
                        raise ValueError('box extends outside image')
                    key = tuple(values)
                    if key in seen_rows:
                        duplicates += 1
                        issues.append({'kind': 'duplicate_box', 'label': str(label), 'line': lineno})
                    seen_rows.add(key)
                    counts[split][int(cls)] += 1
                    present.add(int(cls))
                    boxes += 1
                except ValueError as exc:
                    issues.append({'kind': 'invalid_box', 'label': str(label), 'line': lineno, 'reason': str(exc)})
            image_counts[split].update(present)
            if verify_images:
                try:
                    from PIL import Image
                    with Image.open(image) as im:
                        sizes[f'{im.width}x{im.height}'] += 1
                        im.verify()
                except Exception as exc:
                    issues.append({'kind': 'unreadable_image', 'image': str(image), 'reason': str(exc)})
        orphans = sorted(set(labels) - {p.stem for p in images})
        issues.extend({'kind': 'orphan_label', 'label': str(labels[s])} for s in orphans)
        summary[split] = {'images': len(images), 'labels': len(labels), 'boxes': boxes, 'empty_labels': empty,
                          'missing_labels': missing, 'orphan_labels': len(orphans), 'duplicate_boxes': duplicates}

    def cross_split(groups):
        return [files for files in groups.values() if len({s.split('/')[0] for s in files}) > 1]

    leakage = cross_split(hashes)
    source_overlap = cross_split(source_ids)
    collisions = defaultdict(list)
    for i, name in enumerate(names):
        collisions[name.casefold()].append(i)
    report = {'dataset': str(root), 'names': names, 'splits': summary,
              'issues': issues, 'cross_split_identical_images': leakage,
              'cross_split_source_ids': source_overlap,
              'case_insensitive_name_collisions': {k: v for k, v in collisions.items() if len(v) > 1},
              'image_verification': verify_images, 'image_sizes': dict(sizes),
              'classes_missing_in_train': [names[i] for i in range(len(names)) if not counts['train'][i]],
              'classes_missing_in_valid': [names[i] for i in range(len(names)) if not counts['valid'][i]],
              'classes_missing_in_test': [names[i] for i in range(len(names)) if not counts['test'][i]],
              'limitations': ['No confirmed sequence IDs, tracking IDs, floor plan calibration or asset register.',
                              'Exact hashes and source IDs cannot rule out adjacent-frame or scene leakage.']}
    (out / 'dataset_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'dataset_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    with (out / 'class_distribution.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['class_id', 'name', 'train_boxes', 'valid_boxes', 'test_boxes', 'train_images', 'valid_images', 'test_images'])
        for i, name in enumerate(names):
            writer.writerow([i, name, *(counts[s][i] for s in counts), *(image_counts[s][i] for s in counts)])
    yaml_lines = [f'path: {json.dumps(root.as_posix(), ensure_ascii=False)}',
                  'train: train/images', 'val: valid/images', 'test: test/images', f'nc: {len(names)}',
                  'names: ' + json.dumps(names, ensure_ascii=False)]
    (out / 'hospital58.yaml').write_text('\n'.join(yaml_lines) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ['issues', 'names', 'cross_split_identical_images', 'cross_split_source_ids']}, ensure_ascii=False, indent=2))
    print('ISSUES:', len(issues), 'CROSS_SPLIT_HASH_GROUPS:', len(leakage), 'CROSS_SPLIT_SOURCE_GROUPS:', len(source_overlap))
    blockers = any(issue['kind'] in {'missing_label', 'invalid_box', 'unreadable_image'} for issue in issues)
    return 2 if blockers or leakage or source_overlap else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--verify-images', action='store_true')
    args = parser.parse_args()
    raise SystemExit(audit(args.dataset, args.output, args.verify_images))
