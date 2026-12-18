"""Пересчитать чистый test по сохранённым кандидатам без модели и исходных фотографий."""

import argparse
import json
from pathlib import Path
import numpy as np
from dataset import ROOT, NAMES, annotations
from detector import select
from evaluate import targets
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


def verify(folder):
    expected = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    labels = [
        (r["id"], targets(b, (640, 640)))
        for r, b in annotations()
        if r["split"] == "test"
    ]
    with np.load(folder / "candidates.npz", allow_pickle=False) as data:
        if set(data.files) != {k for k, _ in labels}:
            raise ValueError("ID не совпадают с тестовой выборкой")
        records = [(key, gt, data[key]) for key, gt in labels]
    for key, _, p in records:
        if p.ndim != 2 or p.shape[1] != 6 or not np.isfinite(p).all():
            raise ValueError(f"{key} — неверные координаты или размерность")
        if not np.isin(p[:, 5], range(len(NAMES))).all():
            raise ValueError(f"{key} — неизвестный класс")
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
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    verify(parser.parse_args().reports)
