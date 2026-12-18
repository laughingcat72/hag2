"""Метрики для рамок без ignore/crowd. Форматы gt=[x1,y1,x2,y2,c], pred=[...,score,c]."""

from collections import Counter
import numpy as np
from detector import NAMES, iou, select, surface_review

IOU_GRID = np.arange(50, 96, 5) / 100
SCORE_GRID = np.arange(3, 81, 2) / 100


def match(pred, gt, min_iou=0.5, by_class=True):
    """Перебираем предсказания по убыванию score, каждую цель используем один раз."""
    indices = np.full(len(pred), -1, dtype=int)
    overlaps = np.zeros(len(pred))
    available = np.ones(len(gt), dtype=bool)
    for k in np.argsort(-pred[:, 4], kind="stable"):
        possible = available & (gt[:, 4] == pred[k, 5]) if by_class else available
        ids = np.flatnonzero(possible)
        if not len(ids):
            continue
        scores = iou(pred[k], gt[ids])
        j = scores.argmax()
        if scores[j] >= min_iou:
            indices[k], overlaps[k] = ids[j], scores[j]
            available[ids[j]] = False
    return indices, overlaps


def ap101(scores, is_tp, n_true):
    if not n_true or not len(scores):
        return 0.0
    idx = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.cumsum(np.asarray(is_tp, dtype=int)[idx])
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    recall = tp / n_true
    at = np.searchsorted(recall, np.arange(101) / 100, side="left")
    return float(np.append(envelope, 0.0)[at].mean())


def average_precision(records):
    output = {}
    for c, name in enumerate(NAMES):
        samples = [(gt[gt[:, 4] == c], p[p[:, 5] == c]) for _, gt, p in records]
        n_true = sum(len(gt) for gt, _ in samples)
        scores = np.concatenate([p[:, 4] for _, p in samples])
        aps = []
        for threshold in IOU_GRID:
            flags = np.concatenate([match(p, g, threshold)[0] >= 0 for g, p in samples])
            aps.append(ap101(scores, flags, n_true))
        output[name] = {"ap50": aps[0], "ap50_95": float(np.mean(aps)), "gt": n_true}
    return output


def rates(tp, fp, fn):
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
    }


def closest(box, candidates):
    if len(candidates) == 0:
        return None, 0.0
    scores = iou(box, candidates)
    j = int(scores.argmax())
    return candidates[j], float(scores[j])


def evaluate(records, thresholds, errors=None):
    if not records:
        raise ValueError("Нужна непустая выборка")
    classes = average_precision(records)
    pairs = np.zeros((len(NAMES), len(NAMES)), dtype=int)
    tp, fp, fn = Counter(), Counter(), Counter()
    overlaps = []
    for key, gt, predictions in records:
        pred = select(predictions, thresholds)
        links, quality = match(pred, gt)
        free, _ = match(pred, gt, by_class=False)
        for k, j in enumerate(free):
            if j >= 0:
                pairs[int(gt[j, 4]), int(pred[k, 5])] += 1
        for k, j in enumerate(links):
            c = int(pred[k, 5])
            if j >= 0:
                tp[c] += 1
                overlaps.append(quality[k])
            else:
                fp[c] += 1
                if errors is not None:
                    near, overlap = closest(pred[k], gt)
                    errors.append(make_error(key, "FP", pred[k], near, overlap))
        for j, target in enumerate(gt):
            if j not in links:
                fn[int(target[4])] += 1
                if errors is not None:
                    near, overlap = closest(target, predictions)
                    errors.append(make_error(key, "FN", near, target, overlap))
    for c, name in enumerate(NAMES):
        classes[name].update(rates(tp[c], fp[c], fn[c]))
        correct = pairs[c, c]
        cls = rates(correct, pairs[:, c].sum() - correct, pairs[c].sum() - correct)
        classes[name]["f1_classification"] = cls["f1"]

    def macro(field):
        return float(np.mean([info[field] for info in classes.values()]))

    return {
        "n_images": len(records),
        "n_gt": sum(d["gt"] for d in classes.values()),
        "map50": macro("ap50"),
        "map50_95": macro("ap50_95"),
        "macro_f1_detection": macro("f1"),
        "macro_f1_classification": macro("f1_classification"),
        "classification_pairs": int(pairs.sum()),
        "confusion_true_by_pred": pairs.tolist(),
        "mean_iou_tp": float(np.mean(overlaps)) if overlaps else None,
        "micro": rates(sum(tp.values()), sum(fp.values()), sum(fn.values())),
        "classes": classes,
    }


def make_error(key, kind, prediction, target, overlap):
    return {
        "id": key,
        "error": kind,
        "true": NAMES[int(target[-1])] if target is not None else "",
        "pred": NAMES[int(prediction[-1])] if prediction is not None else "",
        "score": round(float(prediction[4]), 5) if prediction is not None else "",
        "iou": round(overlap, 5),
        "gt_xyxy": " ".join(map(str, target[:4].round().astype(int)))
        if target is not None
        else "",
        "pred_xyxy": " ".join(map(str, prediction[:4].round().astype(int)))
        if prediction is not None
        else "",
    }


def extra_review(records, limits):
    results = []
    for key, gt, p in records:
        hint = surface_review(p, limits)
        if len(hint):
            ids, _ = match(hint, gt)
            results.append(
                {"id": key, "matched": bool(ids[0] >= 0), "candidate": hint[0].tolist()}
            )
    return {
        "photos": len(records),
        "suggestions": len(results),
        "matched": sum(r["matched"] for r in results),
        "cases": results,
    }
