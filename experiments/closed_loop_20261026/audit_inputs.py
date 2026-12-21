from common_local import *
import zipfile
import xml.etree.ElementTree as ET
import yaml


def main():
    paper = PROJECT / 'Hospital_YOLOv8_ClosedLoop_Final_v2_20261026.docx'
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with zipfile.ZipFile(paper) as z:
        xml = ET.fromstring(z.read('word/document.xml'))
    lines = [''.join(p.itertext()) for p in []]
    lines = [''.join(t.text or '' for t in p.findall('.//w:t', ns)) for p in xml.findall('.//w:p', ns)]
    note('source_paper_text.txt', '\n'.join(lines))
    registry = read(MATCH / 'frozen_models.json')
    checks = {}
    settings = {}
    sources = {str(paper): sha(paper)}
    keys = ['epochs','batch','imgsz','seed','optimizer','lr0','lrf','momentum','weight_decay',
            'warmup_epochs','cos_lr','close_mosaic','hsv_h','hsv_s','hsv_v','degrees','translate',
            'scale','shear','perspective','flipud','fliplr','mosaic','mixup','copy_paste','amp']
    for name, entry in registry.items():
        p = Path(entry['source_run'])
        a = yaml.safe_load((p / 'args.yaml').read_text('utf-8'))
        settings[name] = {k: a.get(k) for k in keys}
        r = rows(p / 'results.csv')
        checks[name] = {'completed_epochs': len(r), 'best_epoch': entry['best_epoch'],
                       'weights_hash_matches': sha(entry['frozen_weights']) == entry['sha256'],
                       'data': a['data'], 'args': str(p / 'args.yaml')}
        assert len(r) == 100 and checks[name]['weights_hash_matches']
        for f in (p/'results.csv', p/'args.yaml', Path(entry['frozen_weights'])):
            sources[str(f)] = sha(f)
    assert settings['B0_half'] == settings['A2'] == settings['A4'], settings
    train = EXP / 'data/hospital58_half_seed42/train.txt'
    files = train.read_text('utf-8-sig').splitlines()
    counts = {}
    image_inventory = []
    train_set = set(str(Path(f).resolve()) for f in files if f.strip())
    assert len(train_set) == 1546
    for split in ('train','valid','test'):
        paths = [Path(f) for f in files] if split == 'train' else sorted((EXP / f'data/hospital58_clean/{split}/images').glob('*'))
        count = 0
        label_count = 0
        for image in paths:
            if not image.is_file():
                continue
            label = image.parent.parent / 'labels' / (image.stem + '.txt')
            labels = label.read_text('utf-8').splitlines()
            count += len([v for v in labels if v.strip()])
            label_count += 1
            image_inventory.append({'split': split, 'image': str(image), 'label': str(label),
                                    'image_sha256': sha(image), 'label_sha256': sha(label)})
        counts[split] = {'images': label_count, 'labels': label_count, 'boxes': count}
    assert counts['valid']['images'] == 882 and counts['test']['images'] == 442
    assert counts['train']['boxes'] == 18203
    export(ROOT/'data_inventory.csv', image_inventory)
    sources[str(train)] = sha(train)
    for base in (MATCH, CAM, EXP/'openrobocare_tracking/functional_tracking_20261020'):
        for p in base.rglob('*'):
            if p.is_file() and p.suffix in ('.csv','.json','.md'):
                sources[str(p)] = sha(p)
    for p in [EXP/'scripts/hospital_models.py',EXP/'scripts/matched_detection_worker.py',
              EXP/'openrobocare_tracking/camera2_run.py', OLD/'config.json']:
        sources[str(p)] = sha(p)
    dump(ROOT/'archived_input_hashes.json', sources)
    dump(ROOT/'audit_details.json', {'time': now(), 'counts': counts, 'models': checks,
                                     'shared_training_configuration': settings['B0_half'],
                                     'configuration_equality': True, 'source_paper': str(paper)})
    print(json.dumps({'counts':counts,'models':checks},ensure_ascii=False),flush=True)
    print('PAPER CONTENT\n'+'\n'.join(lines),flush=True)


if __name__ == '__main__':
    main()
