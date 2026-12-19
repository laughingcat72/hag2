"""Оценка TeleInspect v4 на test и проверка устойчивости."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from dataset import NAMES, annotations
from detector import (
    ROOT,
    MODEL,
    CONFIG,
    Detector,
    load_config,
    read_image,
)
from metrics import evaluate

MODES = ("clean", "dark", "bright", "rotate", "context")


def targets(boxes, size):
    w, h = size
    return np.array(
        [
            [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h, c]
            for c, x, y, bw, bh in boxes
        ],
        dtype=np.float32,
    ).reshape(-1, 5)


def rotate(image, gt, degrees):
    tilted = image.rotate(
        degrees,
        resample=Image.Resampling.BILINEAR,
        expand=True,
        fillcolor=(114, 114, 114),
    )
    theta = np.deg2rad(degrees)
    c, s = np.cos(theta), np.sin(theta)
    mat = np.array([[c, -s], [s, c]])
    out = gt.copy()
    for box in out:
        x, y, u, v = box[:4]
        points = np.array([[x, y], [x, v], [u, y], [u, v]])
        coords = (points - np.array(image.size) / 2) @ mat + np.array(tilted.size) / 2
        box[:2] = coords.min(axis=0)
        box[2:4] = coords.max(axis=0)
    return tilted, out


def transform(mode, image, gt, idx, backgrounds):
    if mode == "clean":
        return image, gt
    if mode in ("dark", "bright"):
        gain = 0.60 if mode == "dark" else 1.35
        return ImageEnhance.Brightness(image).enhance(gain), gt
    if mode == "rotate":
        return rotate(image, gt, 15 if idx % 2 == 0 else -15)
    if mode == "context":
        # Контролируемая замена окружения по эталонной разметке, не режим инференса.
        if len(gt) == 0:
            return image, gt
        bg = read_image(backgrounds[idx % len(backgrounds)]).resize(image.size)
        mask = Image.new("L", image.size)
        draw = ImageDraw.Draw(mask)
        margin = round(min(image.size) * 0.05)
        for x, y, u, v, _ in gt:
            draw.rectangle((x - margin, y - margin, u + margin, v + margin), fill=255)
        return Image.composite(
            image, bg, mask.filter(ImageFilter.GaussianBlur(margin / 3))
        ), gt
    raise ValueError(f"Неизвестный режим {mode}")


def samples(folder, split):
    rows = []
    for row, labels in annotations():
        if row["split"] != split:
            continue
        path = folder / "images" / split / (row["id"] + ".jpg")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Изменён снимок {path.name}")
        rows.append((row["id"], path, labels))
    return rows


def infer(detector, rows, mode="clean"):
    backgrounds = [path for key, path, boxes in rows if not boxes]
    result = []
    for i, (key, path, labels) in enumerate(rows):
        image = read_image(path)
        gt = targets(labels, image.size)
        image, gt = transform(mode, image, gt, i, backgrounds)
        result.append((key, gt, detector.predict(image)))
    return result


def load_candidates(path, labels):
    """Сохранённые рамки до применения порогов, в порядке манифеста."""
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != sorted(labels):
            raise ValueError(f"{path}: ID кадров не совпадают с тестовой выборкой")
        records = [(key, gt, data[key]) for key, gt in labels.items()]
    for key, _, boxes in records:
        if (
            boxes.ndim != 2
            or boxes.shape[1] != 6
            or not np.isfinite(boxes).all()
            or not np.isin(boxes[:, 5], range(len(NAMES))).all()
        ):
            raise ValueError(f"{path}: некорректные предсказания для {key}")
    return records


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def test(args):
    settings, profiles = load_config(args.config)
    detector = Detector(args.model, args.threads, settings)
    rows = samples(args.data, "test")
    cutoffs = profiles["thresholds"]
    recall_cuts = profiles["recall_thresholds"]
    output = {"settings": settings, "test": {}, "recall_test": {}, "precision_test": {}}
    errors = []
    for mode in MODES:
        records = infer(detector, rows, mode)
        metrics = evaluate(records, cutoffs, errors if mode == "clean" else None)
        output["test"][mode] = metrics
        output["recall_test"][mode] = evaluate(records, recall_cuts)
        if mode == "clean":
            output["precision_test"][mode] = evaluate(
                records, profiles["precision_thresholds"]
            )
        print(
            f"{mode:9} mAP50 {metrics['map50']:.4f}   mAP50-95 {metrics['map50_95']:.4f}   "
            f"F1 {metrics['macro_f1_detection']:.4f}",
            flush=True,
        )
        if mode == "clean":
            from detector import select
            from metrics import extra_review

            args.out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.out / "candidates.npz", **{key: p for key, _, p in records}
            )
            save(args.out / "surface_review.json", extra_review(records, cutoffs))
            for name, limits in (
                ("test_predictions.json", cutoffs),
                ("recall_predictions.json", recall_cuts),
            ):
                save(
                    args.out / name,
                    {
                        key: {
                            "gt_xyxy_class": gt.tolist(),
                            "pred_xyxy_score_class": select(p, limits).tolist(),
                        }
                        for key, gt, p in records
                    },
                )
    save(args.out / "metrics.json", output)
    with (args.out / "errors.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "id",
                "error",
                "true",
                "pred",
                "score",
                "iou",
                "gt_xyxy",
                "pred_xyxy",
            ],
        )
        writer.writeheader()
        writer.writerows(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["test"], default="test")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "test")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--threads", type=int, default=4)
    test(parser.parse_args())
