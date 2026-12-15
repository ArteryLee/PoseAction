"""Evaluation of the single-person, single-keyframe NTU protocol."""

import csv
import json
import re
from pathlib import Path

import numpy as np

from . import CODES, LABELS


def label(movie):
    if not re.fullmatch(r"S\d{3}C\d{3}P\d{3}R\d{3}A\d{3}", movie):
        raise ValueError(f"Invalid NTU identifier: {movie}")
    return CODES.index(int(movie[-3:])) + 1


def rectangle(coords):
    left, t, r, b = map(float, coords)
    if not (0 <= left < r <= 1 and 0 <= t < b <= 1):
        raise ValueError(f"Invalid normalized rectangle: {coords}")
    return left, t, r, b


def annotations(path):
    records = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for name, time, x, y, r, b, action, _ in csv.reader(f):
            cls = label(name)
            legacy = 5 if cls == 3 else CODES[cls - 1] + 100
            if int(action) not in (cls, legacy):
                raise ValueError(f"Label {action} disagrees with {name}")
            key = name, int(time)
            if key in records:
                raise ValueError(f"Duplicate keyframe: {key}")
            records[key] = rectangle((x, y, r, b)), cls
    if not records:
        raise ValueError(f"No annotations in {path}")
    return records


def iou(a, b):
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / (area(a) + area(b) - overlap) if overlap else 0.0


def evaluate(truth, result):
    """All-point precision envelope, one-to-one matches by movie, second and class."""
    n = len(LABELS)
    per_class = [[] for _ in LABELS]
    top = {}
    with open(result, newline="", encoding="utf-8-sig") as f:
        for name, time, left, t, r, b, cls, prob in csv.reader(f):
            key = name, int(time)
            cls, prob = int(cls), float(prob)
            if key not in truth or not (1 <= cls <= n and 0 <= prob <= 1):
                raise ValueError(f"Invalid prediction: {key}, {cls}, {prob}")
            box, actual = truth[key]
            match = iou(box, rectangle((left, t, r, b))) >= 0.5
            per_class[cls - 1].append((prob, key, match and cls == actual))
            if match and (key not in top or prob > top[key][0]):
                top[key] = prob, cls
    cm = np.zeros((n, n + 1), int)  # last column: no localized prediction
    for key, (_, cls) in truth.items():
        cm[cls - 1, top.get(key, (0, n + 1))[1] - 1] += 1
    support = cm.sum(1)
    ap = {}
    for i, rows in enumerate(per_class):
        if not support[i]:
            continue
        used = set()
        hits = []
        for _, key, ok in sorted(rows, key=lambda row: -row[0]):
            hits.append(ok and key not in used)
            if ok:
                used.add(key)
        precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        ap[LABELS[i]] = float(envelope[np.asarray(hits, dtype=bool)].sum() / support[i])
    tp = cm.diagonal()
    p = tp / np.maximum(1, cm.sum(0)[:n])
    r = tp / np.maximum(1, support)
    mask = support > 0
    mp, mr = float(p[mask].mean()), float(r[mask].mean())
    return dict(
        samples=len(truth),
        matched=len(top),
        labels=LABELS,
        mAP=float(np.mean(list(ap.values()))),
        AP=ap,
        precision=mp,
        recall=mr,
        F1_eq8=2 * mp * mr / (mp + mr) if mp + mr else 0.0,
        mean_class_F1=float((2 * tp / np.maximum(1, support + cm.sum(0)[:n]))[mask].mean()),
        confusion=cm.tolist(),
    )


def report(metrics, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8")
    print({k: v for k, v in metrics.items() if isinstance(v, (float, int))})
