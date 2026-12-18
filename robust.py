"""Выбор ансамбля только на val, включая поворот и изменение экспозиции."""

import argparse
from pathlib import Path
from shutil import copyfile
import numpy as np
import hashlib
from dataset import ROOT, NAMES, annotations
from detector import Network, read_image, per_class
from evaluate import save, samples, targets, transform
from metrics import average_precision, evaluate, extra_review, match, SCORE_GRID
from multiview import VIEWS, adjust, combine_views, detect_view, required_views

# Доли разных условий для подбора. Виды одного фото всегда в одной группе.
CONDITIONS = {"clean": 3, "rotate": 1, "bright": 1}


def routes():
    basic, turns, gamma = VIEWS[:2], VIEWS[:4], VIEWS[:2] + VIEWS[4:]
    base, fine = ("base",), ("fine",)
    pair = base + fine
    options = {}

    def add(models, views, methods, threshold=0.45):
        code = {basic: "basic", turns: "turns", gamma: "gamma", VIEWS: "all"}[views]
        for method in methods:
            key = "+".join(models) + "/" + code + "/" + method
            if threshold != 0.45:
                key += str(threshold)
            options[key] = dict(
                models=list(models), views=list(views), method=method, iou=threshold
            )

    add(pair, basic, ("pair", "vote", "soft", "nms"))
    add(fine, basic, ("nms",))
    for both in (turns, gamma):
        add(pair, both, ("vote", "soft"))
        for model in (base, fine):
            add(model, both, ("soft", "nms"))
    add(pair, VIEWS, ("soft", "vote"))
    add(pair, VIEWS, ("soft",), 0.35)
    dense, nano = ("dense",), ("nano",)
    for extra in (dense, nano):
        add(extra, basic, ("soft", "nms"))
        add(pair + extra, basic, ("soft", "vote", "nms"))
        for views in (turns, gamma):
            add(pair + extra, views, ("soft", "vote"))
        add(pair + extra, VIEWS, ("soft",))
    for model in (pair, fine):
        for views in (basic, gamma, turns):
            add(model, views, ("peak",))
        add(model, basic, ("soft", "vote"), 0.35)
        add(model, gamma, ("soft", "vote"), 0.35)
    add(pair + dense + nano, basic, ("soft", "vote", "peak"))
    return options


def collect(models, rows):
    """Общий кэш в памяти для всех кандидатов. Вход — только проверенные снимки val."""
    collected, sizes = {}, {}
    for mode in CONDITIONS:
        records = []
        sizes[mode] = {}
        for i, (key, path, labels) in enumerate(rows):
            image = read_image(path)
            image, gt = transform(mode, image, targets(labels, image.size), i, [])
            sizes[mode][key] = image.size
            cache = {
                (n, v): detect_view(model, image, v)
                for n, model in models.items()
                for v in VIEWS
            }
            records.append((key, gt, cache))
        collected[mode] = records
        print("val", mode, len(records), flush=True)
    return collected, sizes


def threshold_stats(conditions, groups):
    """Суммы TP, числа предсказаний и целей по группе, классу и порогу."""
    ids = {g: i for i, g in enumerate(sorted(set(groups.values())))}
    stats = np.zeros((len(ids), len(NAMES), len(SCORE_GRID), 3), dtype=np.int64)
    for mode, records in conditions.items():
        w = CONDITIONS[mode]
        for key, gt, pred in records:
            hit = match(pred, gt)[0] >= 0
            for c in range(len(NAMES)):
                use = pred[:, 5] == c
                keep = pred[use, 4, None] >= SCORE_GRID.astype(np.float32)
                totals = stats[ids[groups[key]], c]
                totals[:, 0] += w * (keep & hit[use, None]).sum(axis=0)
                totals[:, 1] += w * keep.sum(axis=0)
                totals[:, 2] += w * (gt[:, 4] == c).sum()
    return stats


def pick_cut(totals, beta=1):
    tp, count, actual = totals.T
    if not actual[0]:
        raise ValueError("Недостаточно групп для калибровки")
    f = (1 + beta**2) * tp / (count + beta**2 * actual)
    # Берём нижнюю медиану порогов с потерей не более 0,01 от максимального F.
    close = np.flatnonzero(f >= f.max() - 0.01)
    return int(close[(len(close) - 1) // 2])


def scores(conditions, groups):
    stats = threshold_stats(conditions, groups)
    aps = {m: average_precision(rows) for m, rows in conditions.items()}
    items = {}
    for c, name in enumerate(NAMES):
        full = stats[:, c].sum(axis=0)
        chosen = pick_cut(full)
        held = np.zeros(3, dtype=int)
        for group in stats[:, c]:
            held += group[pick_cut(full - group)]
        oof = float(2 * held[0] / (held[1] + held[2]))

        def pool(field):
            return sum(CONDITIONS[m] * ap[name][field] for m, ap in aps.items()) / sum(
                CONDITIONS[m] for m in aps
            )

        ap50, ap95 = pool("ap50"), pool("ap50_95")
        items[name] = dict(
            threshold=float(SCORE_GRID[chosen]),
            recall_threshold=float(SCORE_GRID[min(chosen, pick_cut(full, 2))]),
            oof_f1=oof,
            ap50=ap50,
            ap50_95=ap95,
            score=0.35 * oof + 0.30 * ap50 + 0.35 * ap95,
            conditions={m: ap[name] for m, ap in aps.items()},
        )
    return items


def compare_routes(data, groups, options):
    results = {}
    predictions = {}
    for label, route in options.items():
        rows = {
            m: [(k, g, combine_views(cache, route)) for k, g, cache in samples]
            for m, samples in data.items()
        }
        results[label] = scores(rows, groups)
        predictions[label] = rows
        print(
            label, *(round(x["score"], 4) for x in results[label].values()), flush=True
        )
    return results, predictions


def choose(results, options):
    picked = {}
    for name in NAMES:
        best = max(item[name]["score"] for item in results.values())
        # При близких оценках отдаём предпочтение меньшему числу проходов.
        close = [k for k in results if results[k][name]["score"] >= best - 0.005]
        picked[name] = min(
            close,
            key=lambda k: (
                len(options[k]["models"]) * len(options[k]["views"]),
                -results[k][name]["score"],
            ),
        )
    return picked


def correct(records, sizes, settings):
    return {
        m: [(k, g, adjust(p, sizes[m][k], settings)) for k, g, p in rows]
        for m, rows in records.items()
    }


def refine(records, sizes, groups):
    # Только малые поправки. Если выигрыш меньше 0,005, выбираем более простой вариант.
    trials = {}
    for scale in (1.0, 0.95, 1.05):
        params = {name: {"scale": scale} for name in NAMES}
        trials[scale] = scores(correct(records, sizes, params), groups)
    picked = {}
    for name in NAMES:
        best = max(item[name]["score"] for item in trials.values())
        close = [k for k in trials if trials[k][name]["score"] >= best - 0.005]
        picked[name] = {
            "scale": min(close, key=lambda k: (abs(k - 1), -trials[k][name]["score"]))
        }
    return picked, [dict(scale=s, classes=v) for s, v in trials.items()]


def precision_profile(records, groups, config, dest):
    """Поиск по F0.5. Требуем подмножество рамок основного режима для любого кадра."""
    counts = threshold_stats(records, groups).sum(axis=0)
    limits = [
        max(config["thresholds"][n], float(SCORE_GRID[pick_cut(t, 0.5)]))
        for n, t in zip(NAMES, counts)
    ]
    config["precision_thresholds"] = dict(zip(NAMES, limits))
    save(
        dest / "precision_validation.json",
        {m: evaluate(r, limits) for m, r in records.items()},
    )


def finalize(picked, results, predictions, options, descriptions, dest, sizes, groups):
    selected = {name: options[picked[name]] for name in NAMES}
    records = {}
    for mode in CONDITIONS:
        rows = []
        for batch in zip(*(predictions[picked[n]][mode] for n in NAMES), strict=True):
            k, g, _ = batch[0]
            if any(other != k for other, _, _ in batch):
                raise ValueError("Нарушен порядок примеров")
            pred = per_class({n: r[2] for n, r in zip(NAMES, batch)}, NAMES)
            rows.append((k, g, pred))
        records[mode] = rows
    adjustments, trials = refine(records, sizes, groups)
    records = correct(records, sizes, adjustments)
    tuned = scores(records, groups)
    limits = [tuned[n]["threshold"] for n in NAMES]
    recall = [tuned[n]["recall_threshold"] for n in NAMES]
    metrics = {m: evaluate(r, limits) for m, r in records.items()}
    use = required_views(selected)
    partner = {
        **descriptions["fine"],
        "method": "multiview",
        "routes": selected,
        "adjustments": adjustments,
    }
    for model in ("dense", "nano"):
        if model in use:
            partner[model] = descriptions[model]
    clean = metrics["clean"]
    config = {
        **descriptions["base"],
        "thresholds": dict(zip(NAMES, limits)),
        "recall_thresholds": dict(zip(NAMES, recall)),
        "secondary": partner,
        "val_macro_f1": clean["macro_f1_detection"],
        "val_map50": clean["map50"],
        "val_map50_95": clean["map50_95"],
    }
    save(
        dest / "selection.json",
        {
            "condition_weights": CONDITIONS,
            "picked": picked,
            "views": use,
            "scores": results,
            "validation": metrics,
            "adjustments": adjustments,
            "trials": trials,
            "final": tuned,
            "models": descriptions,
        },
    )
    save(dest / "validation.json", clean)
    save(dest / "val_surface_review.json", extra_review(records["clean"], limits))
    precision_profile(records, groups, config, dest)
    save(dest / "inference.json", config)
    print(picked, adjustments, limits, use)
    return use


def describe(path, size):
    return {
        "candidate": path.name,
        "image_size": size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "flip": True,
        "fusion": True,
    }


def run(args):
    groups = {r["id"]: r["group"] for r, _ in annotations() if r["split"] == "val"}
    paths = {
        "base": args.base,
        "fine": args.fine,
        "dense": args.dense,
        "nano": args.nano,
    }
    models = {n: Network(p, args.threads) for n, p in paths.items()}
    info = {n: describe(p, models[n].size) for n, p in paths.items()}
    data, sizes = collect(models, samples(args.data, "val"))
    options = routes()
    results, predictions = compare_routes(data, groups, options)
    use = finalize(
        choose(results, options),
        results,
        predictions,
        options,
        info,
        args.out,
        sizes,
        groups,
    )
    for key, name in (
        ("base", "best"),
        ("fine", "secondary"),
        ("dense", "dense"),
        ("nano", "nano"),
    ):
        target = args.out / (name + ".onnx")
        if (key in ("base", "fine") or key in use) and paths[
            key
        ].resolve() != target.resolve():
            copyfile(paths[key], target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--base", type=Path, default=ROOT / "weights" / "best.onnx")
    parser.add_argument(
        "--fine", type=Path, default=ROOT / "weights" / "secondary.onnx"
    )
    parser.add_argument("--dense", type=Path, default=ROOT / "weights" / "dense.onnx")
    parser.add_argument("--nano", type=Path, default=ROOT / "weights" / "nano.onnx")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "v4")
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
