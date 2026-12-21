"""Class-separated device data adapter to unchanged official TrackEval metrics."""
from common import *
import importlib
import types
import numpy as np
from scipy.optimize import linear_sum_assignment


def load_metrics():
    source = HERE / 'vendor/TrackEval-12c8791b303e0a0b50f753af204249e622d0281a/trackeval'
    for name, value in {'float': float, 'int': int, 'bool': bool}.items():
        if name not in np.__dict__:
            setattr(np, name, value)
    for name, path in [('trackeval', source), ('trackeval.metrics', source / 'metrics')]:
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            module.__package__ = name
            sys.modules[name] = module
    return {name: getattr(importlib.import_module(f'trackeval.metrics.{module}'), name)({'PRINT_CONFIG': False})
            for module, name in [('identity', 'Identity'), ('clear', 'CLEAR'), ('hota', 'HOTA')]}


def overlap(a, b, denominator='union'):
    a = np.asarray([[float(x[k]) for k in ('x', 'y', 'w', 'h')] for x in a], dtype=float).reshape(-1, 4)
    b = np.asarray([[float(x[k]) for k in ('x', 'y', 'w', 'h')] for x in b], dtype=float).reshape(-1, 4)
    top = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom = np.minimum(a[:, None, :2]+a[:, None, 2:], b[None, :, :2]+b[None, :, 2:])
    xy = np.maximum(0, bottom-top)
    inter = xy[..., 0]*xy[..., 1]
    area_a = a[:, 2]*a[:, 3]
    area_b = b[:, 2]*b[:, 3]
    div = area_a[:, None]+area_b[None, :]-inter if denominator == 'union' else np.broadcast_to(area_b[None, :], inter.shape)
    return np.divide(inter, np.maximum(div, 1e-12))


def prepare_sequence(frames, predictions, cls):
    by_frame = {}
    for row in predictions:
        if int(row['class_id']) == cls:
            by_frame.setdefault(int(row['frame_id']), []).append(row)
    gt_lists, pred_lists, similarities = [], [], []
    excluded, suppressed = 0, 0
    for fid in sorted(frames):
        review = frames[fid]
        if review['frame_ignore']:
            excluded += 1
            continue
        gt = [b for b in review['boxes'] if int(b['class_id']) == cls and not int(b['ignore'])]
        ignored = [b for b in review['boxes'] if int(b['class_id']) == cls and int(b['ignore'])]
        pred = by_frame.get(fid, [])
        sim = overlap(gt, pred)
        protected = set()
        if sim.size:
            eligible = sim >= 0.5
            rows, cols = linear_sum_assignment(-(eligible.astype(float)*10000+sim))
            protected = {j for i, j in zip(rows, cols) if eligible[i, j]}
        if ignored and pred:
            ioa = overlap(ignored, pred, denominator='pred_area')
            keep = [i for i in range(len(pred)) if i in protected or np.max(ioa[:, i]) < 0.5]
            suppressed += len(pred)-len(keep)
            pred = [pred[i] for i in keep]
            sim = overlap(gt, pred)
        gt_lists.append(gt)
        pred_lists.append(pred)
        similarities.append(sim)
    gids = sorted({int(b['track_id']) for rows in gt_lists for b in rows})
    pids = sorted({int(b['track_id']) for rows in pred_lists for b in rows})
    gm, pm = {v: i for i, v in enumerate(gids)}, {v: i for i, v in enumerate(pids)}
    data = {'num_timesteps': len(gt_lists), 'num_gt_ids': len(gids), 'num_tracker_ids': len(pids),
        'num_gt_dets': sum(map(len, gt_lists)), 'num_tracker_dets': sum(map(len, pred_lists)),
        'gt_ids': [np.asarray([gm[int(b['track_id'])] for b in rows], dtype=int) for rows in gt_lists],
        'tracker_ids': [np.asarray([pm[int(b['track_id'])] for b in rows], dtype=int) for rows in pred_lists],
        'similarity_scores': similarities}
    return data, {'evaluated_frames': len(gt_lists), 'ignored_frames': excluded, 'ignored_predictions': suppressed}


def metrics_row(results):
    clear, identity, hota = results['CLEAR'], results['Identity'], results['HOTA']
    return {'IDF1': 100*float(identity['IDF1']), 'IDSW': int(clear['IDSW']),
        'HOTA': 100*float(np.mean(hota['HOTA'])), 'MOTA': 100*float(clear['MOTA']),
        'FP': int(clear['CLR_FP']), 'FN': int(clear['CLR_FN']),
        'Fragmentation': int(results.get('Fragmentation_canonical', clear['Frag']))}


def combine(metrics, sequence_results):
    result = {name: metric.combine_sequences({key: value[name] for key, value in sequence_results.items()})
              for name, metric in metrics.items()}
    result['Fragmentation_canonical'] = sum(r.get('Fragmentation_canonical', r['CLEAR']['Frag']) for r in sequence_results.values())
    return result


def fragmentation(data):
    """Visible-GT matched -> missed -> matched runs; missing GT is not a miss.

    The pinned official CLEAR skips timestep-state reset on globally empty
    prediction frames. Keep that vendor untouched and report its raw Frag
    separately; this explicit counter handles that boundary consistently.
    """
    previous = {}
    ever, missed = set(), set()
    fragments = 0
    for gids, pids, sim in zip(data['gt_ids'], data['tracker_ids'], data['similarity_scores']):
        matches = {}
        if sim.size:
            preference = np.asarray([[previous.get(int(g)) == int(p) for p in pids] for g in gids])
            cost = 1000*preference + sim
            cost[sim < .5-np.finfo(float).eps] = 0
            a, b = linear_sum_assignment(-cost)
            matches = {int(gids[i]): int(pids[j]) for i, j in zip(a, b) if cost[i, j] > 0}
        for gid in map(int, gids):
            if gid in matches:
                if gid in missed:
                    fragments += 1
                    missed.remove(gid)
                ever.add(gid)
            elif gid in ever:
                missed.add(gid)
        previous = matches
    return fragments


def matched_ids(frames, predictions, cls):
    matches = {}
    by_frame = {}
    for row in predictions:
        if int(row['class_id']) == cls:
            by_frame.setdefault(int(row['frame_id']), []).append(row)
    for fid, frame in frames.items():
        if frame['frame_ignore']:
            continue
        gt = [b for b in frame['boxes'] if int(b['class_id']) == cls and not int(b['ignore'])]
        pred = by_frame.get(fid, [])
        sim = overlap(gt, pred)
        if not sim.size:
            continue
        eligible = sim >= .5
        a, b = linear_sum_assignment(-(eligible.astype(float)*10000+sim))
        for i, j in zip(a, b):
            if eligible[i, j]:
                matches[(fid, int(gt[i]['track_id']))] = int(pred[j]['track_id'])
    return matches


def occlusion_details(manifest, gt, predictions):
    cache = {}
    output = []
    for event in manifest['occlusion_events']:
        cid, cls, tid = event['clip_id'], int(event['class_id']), int(event['track_id'])
        key = (cid, cls)
        if key not in cache:
            cache[key] = matched_ids(gt[cid]['frames'], [p for p in predictions if p['clip_id'] == cid], cls)
        matches = cache[key]
        before, after = int(event['last_visible_frame']), int(event['first_visible_frame'])
        reference = next((matches[(fid, tid)] for fid in range(before, max(0, before-30), -1) if (fid, tid) in matches), None)
        recovered = next((matches[(fid, tid)] for fid in range(after, min(900, after+30)) if (fid, tid) in matches), None)
        status = ('no_reference' if reference is None else 'not_recovered' if recovered is None else
                  'same_id' if reference == recovered else 'new_id')
        output.append({**event, 'reference_prediction_id': reference, 'recovered_prediction_id': recovered,
                       'outcome': status, 'matching_iou': .5, 'reference_window_frames': 30, 'recovery_window_frames': 30})
    return output
