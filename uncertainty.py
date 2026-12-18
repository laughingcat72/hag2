"""Доверительные интервалы по группам связанных кадров."""

import argparse
import json
from pathlib import Path

import numpy as np
from dataset import ROOT, NAMES, annotations
from detector import select
from evaluate import save, targets
from metrics import IOU_GRID, ap101, match


MACRO = ("map50", "map50_95", "macro_f1_detection")


def draws(groups, replicates, seed):
    """Строка 0 — исходная выборка. Остальные строки — кратности снимков."""
    if replicates < 1:
        raise ValueError("Нужна хотя бы одна реплика")
    group_ids, index = np.unique(groups, return_inverse=True)
    if len(group_ids) < 2 or "" in group_ids:
        raise ValueError("Нужны как минимум две именованные группы")
    n = len(group_ids)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=replicates)
    return np.vstack([np.ones(n, dtype=int), counts])[:, index]


def measure(records, thresholds, weights):
    """Матчинг внутри кадра не зависит от того, сколько раз выбран кадр."""
    true = np.zeros(len(weights))
    proposed = np.zeros_like(true)
    matched = np.zeros_like(true)
    overlaps = np.zeros(len(weights))
    f1 = np.zeros(len(weights))
    aps = np.zeros((len(weights), len(IOU_GRID)))
    images = [np.repeat(np.arange(len(records)), row) for row in weights]

    for c in range(len(NAMES)):
        stats, cached = [], []
        for _, gt, candidates in records:
            g = gt[gt[:, 4] == c]
            p = candidates[candidates[:, 5] == c]
            chosen = select(p, thresholds)
            ids, quality = match(chosen, g)
            stats.append((len(g), len(chosen), (ids >= 0).sum(), quality.sum()))
            flags = [match(p, g, t)[0] >= 0 for t in IOU_GRID]
            cached.append(np.vstack([p[:, 4], *flags]))

        n_gt, n_pred, tp, iou = (weights @ np.asarray(stats)).T
        true += n_gt
        proposed += n_pred
        matched += tp
        overlaps += iou
        f1 += 2 * tp / np.maximum(n_gt + n_pred, 1)
        for j, ids in enumerate(images):
            if not n_gt[j]:
                continue
            # Весь кадр повторяется подряд в порядке манифеста. При равных
            # score сохраняется порядок кандидатов внутри каждой копии.
            rows = np.concatenate([cached[i] for i in ids], axis=1)
            aps[j] += [ap101(rows[0], row, n_gt[j]) for row in rows[1:]]

    return {
        "map50": aps[:, 0] / len(NAMES),
        "map50_95": aps.mean(axis=1) / len(NAMES),
        "macro_f1_detection": f1 / len(NAMES),
        "mean_iou_tp": np.divide(
            overlaps, matched, out=np.full(len(weights), np.nan), where=matched > 0
        ),
        "micro_precision": matched / np.maximum(proposed, 1),
        "micro_recall": matched / np.maximum(true, 1),
    }


def read_scores(folder, labels, weights):
    """Не публикуем интервалы, если кандидаты не воспроизводят точечные оценки."""
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    thresholds = np.array([report["settings"]["thresholds"][c] for c in NAMES])
    if not np.all((0 <= thresholds) & (thresholds <= 1)):
        raise ValueError(f"{folder} — неверные пороги")
    records = []
    with np.load(folder / "candidates.npz", allow_pickle=False) as data:
        if sorted(data.files) != sorted(labels):
            raise ValueError(f"{folder} — ID не совпадают с test")
        for key, gt in labels.items():
            p = data[key]
            if (
                p.ndim != 2
                or p.shape[1] != 6
                or not np.isfinite(p).all()
                or not np.isin(p[:, 5], range(len(NAMES))).all()
            ):
                raise ValueError(f"{folder} — неверные кандидаты {key}")
            records.append((key, gt, p))
    scores = measure(records, thresholds, weights)
    expected = report["test"]["clean"]
    for key, values in scores.items():
        point = (
            expected["micro"][key.removeprefix("micro_")]
            if key.startswith("micro_")
            else expected[key]
        )
        if point is None and np.isnan(values[0]):
            continue
        if point is None or not np.isclose(values[0], point, atol=1e-7, rtol=0):
            raise ValueError(f"{folder} — {key} не совпадает с metrics.json")
    return scores


def interval(values, mask):
    valid = values[1:][mask & np.isfinite(values[1:])]
    return {
        "point": float(values[0]) if np.isfinite(values[0]) else None,
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
        "valid_replicates": len(valid),
    }


def bootstrap(folder, replicates=2000, seed=42):
    labels, groups = {}, []
    for row, boxes in annotations():
        if row["split"] == "test":
            labels[row["id"]] = targets(boxes, (640, 640))
            groups.append(row["group"])
    weights = draws(groups, replicates, seed)
    positive = np.array(
        [[np.any(g[:, 4] == c) for c in range(len(NAMES))] for g in labels.values()]
    )
    missing = (weights[1:] @ positive) == 0
    complete = ~missing.any(axis=1)
    all_rows = np.ones(replicates, dtype=bool)
    values = read_scores(folder, labels, weights)
    return {
        "method": "group_percentile",
        "split": "test.clean",
        "seed": seed,
        "replicates": replicates,
        "n_images": len(labels),
        "n_groups": len(set(groups)),
        "positive_groups": {
            name: len(set(np.asarray(groups)[positive[:, i]]))
            for i, name in enumerate(NAMES)
        },
        "missing_class_replicates": dict(zip(NAMES, missing.sum(axis=0).tolist())),
        "metrics": {
            k: interval(v, complete if k in MACRO else all_rows)
            for k, v in values.items()
        },
        "macro_all_replicates": {k: interval(values[k], all_rows) for k in MACRO},
    }


if __name__ == "__main__":
    reports = ROOT / "reports"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=reports)
    parser.add_argument("--out", type=Path, default=reports / "uncertainty.json")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = bootstrap(args.reports, args.replicates, args.seed)
    save(args.out, result)
    print(json.dumps(result["metrics"], indent=2))
