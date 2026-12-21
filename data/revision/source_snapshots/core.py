"""Numerical prediction-head definitions."""
import numpy as np

VARIANTS = ('uniform', 'area', 'area_difficulty')

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))

def decode(y):
    center = .1 + .8 * sigmoid(y[:, :2])
    size = np.clip(.15 * np.exp(np.clip(.6 * y[:, 2:], -6, 2)), .003, .85)
    return np.c_[center - size / 2, center + size / 2]

def iou(a, b):
    wh = np.maximum(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0)
    intersection = wh.prod(1)
    aa = (a[:, 2:] - a[:, :2]).prod(1)
    bb = (b[:, 2:] - b[:, :2]).prod(1)
    return intersection / np.maximum(aa + bb - intersection, 1e-12)

def inputs(seed, count_pos, count_neg, dim=12):
    rng = np.random.default_rng(seed)
    n = count_pos + count_neg
    positive = np.arange(n) < count_pos
    hard = rng.random(n) < .4
    x = rng.normal(size=(n, dim))
    x[:, 0] = np.where(positive, 1., -1.) * np.where(hard, .45, 1.8) + rng.normal(0, .7, n)
    area = rng.choice([.004, .025, .10], n, p=[.35, .35, .30])
    x[:, 2] = np.log(area) / 3
    x[:, 3] = rng.uniform(-.6, .6, n)
    x = np.c_[x, np.ones(n)]
    truth = np.zeros((dim + 1, 4))
    truth[4, 0] = .7; truth[5, 1] = .7
    truth[2, 2:] = 2.5
    truth[3, 2] = 1 / 1.2; truth[3, 3] = -1 / 1.2
    truth[-1, 2:] = -np.log(.15) / .6
    y = x @ truth + rng.normal(size=(n, 4)) * np.where(hard, .38, .08)[:, None]
    box = decode(y)
    actual_area = (box[:, 2:] - box[:, :2]).prod(1)
    return dict(x=x, positive=positive, hard=hard, target=y, box=box, area=actual_area,
                sample_id=np.arange(n))

def contributions(params, data, variant, gain=1., gamma=2.):
    x, positive = data['x'], data['positive']
    out = x @ params
    p = sigmoid(out[:, 0])
    valid_mean = data['area'][positive].mean() if positive.any() else 0.
    excess = np.maximum(valid_mean - data['area'], 0) / (valid_mean + 1e-6)
    difficulty = (1 - p) ** gamma
    weight = np.ones(len(p))
    if variant == 'area': weight[positive] += gain * excess[positive]
    if variant == 'area_difficulty': weight[positive] += gain * excess[positive] * difficulty[positive]
    cls = np.logaddexp(0, out[:, 0]) - positive * out[:, 0]
    delta = out[:, 1:] - data['target']
    loc = np.where(abs(delta) < 1, .5 * delta ** 2, abs(delta) - .5).mean(1)
    derivative = np.zeros_like(out)
    derivative[:, 0] = p - positive
    derivative[:, 1:] = np.clip(delta, -1, 1) * positive[:, None] / 4
    # Weight is held fixed in differentiation (stop-gradient control).
    derivative *= weight[:, None]
    denominator = max(int(positive.sum()), 1)
    per_sample_gradient = x[:, :, None] * derivative[:, None, :] / denominator
    losses = weight * (cls + positive * loc)
    return dict(probability=p, weight=weight, difficulty=difficulty,
                classification_loss=cls, localization_loss=loc,
                loss=losses.sum() / denominator, gradient=per_sample_gradient,
                prediction=decode(out[:, 1:]), mean_area=valid_mean)

def average_precision(scores, tp, gt_count):
    if gt_count == 0: return float('nan')
    order = np.argsort(-scores, kind='stable')
    hits = np.cumsum(tp[order]); precision = hits / np.arange(1, len(order) + 1)
    recall = hits / gt_count
    return np.mean([precision[recall >= r].max(initial=0.) for r in np.linspace(0, 1, 101)])

def evaluate(params, data):
    scores = sigmoid((data['x'] @ params)[:, 0])
    box = decode((data['x'] @ params)[:, 1:])
    overlaps = iou(box, data['box']); positive = data['positive']
    ap = [average_precision(scores, positive & (overlaps >= t), positive.sum())
          for t in np.arange(.5, .96, .05)]
    small = positive & (data['area'] <= .01)
    hits = (scores >= .25) & (overlaps >= .5)
    return dict(candidate_ap50=ap[0], candidate_ap50_95=np.mean(ap),
                recall50=np.mean(hits[positive]), small_recall50=np.mean(hits[small]),
                mean_iou=overlaps[positive].mean()), scores, overlaps, box
