"""Пересчитать чистый test по сохранённым кандидатам без модели и исходных фотографий."""

import argparse
import json
from pathlib import Path
import numpy as np
from dataset import ROOT, NAMES, annotations
from detector import per_class, select, vote
from evaluate import load_candidates, targets
from metrics import evaluate, extra_review


def check(actual, expected, key="test"):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError(f"{key} — разные поля")
        for field in expected:
            check(actual[field], expected[field], f"{key}.{field}")
    elif isinstance(expected, float):
        if not np.isclose(actual, expected, rtol=0, atol=1e-7):
            raise ValueError(f"{key} — ожидалось {expected}, получено {actual}")
    elif actual != expected:
        raise ValueError(f"{key} — результаты различаются")


def verify_large_models(folder, labels, baseline):
    """Повторить сравнение с YOLO11m и YOLO11l при фиксированных порогах."""
    report = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    runs = {"v4": baseline}
    for name in ("yolo11m", "yolo11l", "yolo11m_448", "yolo11l_448"):
        runs[name] = load_candidates(folder / f"{name}.npz", labels)

    # Для каждого класса используем только сети, выбранные на валидации.
    routes = report["validation"]["selection"]
    combined = []
    for i, (key, gt, _) in enumerate(baseline):
        boxes = {}
        for label in NAMES:
            views = [runs[n][i][2] for n in routes[label].split("+")]
            boxes[label] = views[0] if len(views) == 1 else vote(views, soften=True)
        combined.append((key, gt, per_class(boxes, NAMES)))
    runs["mix"] = combined

    for name, rows in runs.items():
        expected = report["results"][name]
        limits = [expected["thresholds"][c] for c in NAMES]
        metrics = evaluate(rows, limits)
        check(metrics, expected["metrics"], name)
        print(
            f"{name:12} mAP50 {metrics['map50']:.2%}  "
            f"mAP50:95 {metrics['map50_95']:.2%}  "
            f"F1 {metrics['macro_f1_detection']:.2%}  "
            f"TP {metrics['micro']['tp']}  FP {metrics['micro']['fp']}"
        )


def verify(folder):
    expected = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    labels = {
        r["id"]: targets(b, (640, 640))
        for r, b in annotations()
        if r["split"] == "test"
    }
    records = load_candidates(folder / "candidates.npz", labels)
    for mode, cfg, file in (
        ("test", "thresholds", "test_predictions.json"),
        ("recall_test", "recall_thresholds", "recall_predictions.json"),
    ):
        if mode not in expected:
            continue
        limits = [expected["settings"][cfg][c] for c in NAMES]
        metrics = evaluate(records, limits)
        check(metrics, expected[mode]["clean"], mode)
        saved = json.loads((folder / file).read_text(encoding="utf-8"))
        entries = {
            k: {
                "gt_xyxy_class": g.tolist(),
                "pred_xyxy_score_class": select(p, limits).tolist(),
            }
            for k, g, p in records
        }
        check(entries, saved, file)
        if mode == "test":
            extra = extra_review(records, limits)
            if (folder / "surface_review.json").is_file():
                check(
                    extra,
                    json.loads(
                        (folder / "surface_review.json").read_text(encoding="utf-8")
                    ),
                )
            print(
                f"Дополнительно на проверку — {extra['suggestions']}, совпадений с разметкой — {extra['matched']}."
            )
        print(
            f"{mode} — {len(records)} кадров, mAP50 {metrics['map50']:.5f}, mAP50–95 {metrics['map50_95']:.5f}, F1 детекции {metrics['macro_f1_detection']:.5f}"
        )
    strict = [expected["settings"]["precision_thresholds"][c] for c in NAMES]
    check(evaluate(records, strict), expected["precision_test"]["clean"], "precision")
    print("Строгий профиль проверен.")
    if (folder / "large_models").is_dir():
        verify_large_models(folder / "large_models", labels, records)
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    verify(parser.parse_args().reports)
