"""Дообучение в разрешении 640 с дополнительными примерами соседних дефектов."""

import argparse
import json
from train import training_model
from pathlib import Path
import random

from PIL import Image, ImageOps

from augment import build
from dataset import ROOT, NAMES


def reflect_grid(image, boxes):
    """Отражение без швов на границах. Рамки заданы в нормированных координатах."""
    tile = image.resize((320, 320), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (640, 640))
    result = []
    for row in (0, 1):
        for col in (0, 1):
            patch = ImageOps.mirror(tile) if col else tile
            canvas.paste(ImageOps.flip(patch) if row else patch, (320 * col, 320 * row))
            for c, x, y, w, h in boxes:
                x = 1 - x / 2 if col else x / 2
                y = 1 - y / 2 if row else y / 2
                result.append((c, x, y, w / 2, h / 2))
    return canvas, result


def dense_dataset(source, dest):
    config = build(source, dest, rare=True)
    listing = dest / "train.txt"
    entries = listing.read_text().splitlines()
    eligible = []
    for line in entries:
        name = Path(line).stem
        if "_" in name:
            continue
        path = dest / "labels" / "train" / (name + ".txt")
        boxes = [
            (int(c), *map(float, xywh))
            for c, *xywh in (row.split() for row in path.read_text().splitlines())
        ]
        # Оставляем между пятнами зазор и не уменьшаем мелкие объекты до нескольких пикселей.
        if boxes and all(
            c == 0
            and min(w, h) >= 0.055
            and min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) > 0.025
            for c, x, y, w, h in boxes
        ):
            eligible.append((name, boxes))
    random.Random(349).shuffle(eligible)
    extra = 0
    for name, boxes in eligible[:48]:
        with Image.open(dest / "images" / "train" / (name + ".jpg")) as im:
            grid, labels = reflect_grid(im.convert("RGB"), boxes)
        key = name + "_grid"
        grid.save(dest / "images" / "train" / (key + ".jpg"), quality=95, subsampling=0)
        (dest / "labels" / "train" / (key + ".txt")).write_text(
            "".join(
                f"{c} {x:.7f} {y:.7f} {w:.7f} {h:.7f}\n" for c, x, y, w, h in labels
            )
        )
        entries.append("./images/train/" + key + ".jpg")
        extra += len(labels)
    listing.write_text("\n".join(entries) + "\n")
    summary = dest / "summary.json"
    stats = json.loads(summary.read_text())
    stats.update(extra_grids=len(entries) - stats["total"], total=len(entries))
    stats["labels"][NAMES[0]] += extra
    summary.write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--init", type=Path)
    parser.add_argument(
        "--nano", action="store_true", help="Независимая YOLO11n от весов COCO"
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    runs = args.runs.resolve()
    initial = "yolo11n.pt" if args.nano else "best.pt"
    init = (args.init or ROOT / "weights" / initial).resolve()
    if not init.is_file():
        raise FileNotFoundError(init)
    if args.nano:
        import hashlib
        from train import INITIAL_HASH

        if hashlib.sha256(init.read_bytes()).hexdigest() != INITIAL_HASH:
            raise ValueError("Для --nano нужны исходные веса YOLO11n")
        yaml = build(args.data, runs / "nano_train", rare=True)
    else:
        yaml = dense_dataset(args.data, runs / "dense_train")
    model = training_model(init, args.device)
    if args.nano:
        model.train(
            data=str(yaml),
            project=str(runs),
            name="nano",
            device=args.device,
            epochs=args.epochs or 44,
            imgsz=640,
            batch=args.batch or 12,
            workers=args.workers,
            cache=False,
            seed=613,
            deterministic=True,
            amp=args.device != "cpu",
            freeze=3,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.055,
            cos_lr=True,
            weight_decay=0.0005,
            warmup_epochs=2,
            warmup_bias_lr=0.001,
            nbs=24,
            patience=14,
            mosaic=0.38,
            close_mosaic=8,
            degrees=12,
            scale=0.3,
            translate=0.08,
            fliplr=0.5,
            flipud=0.14,
            hsv_h=0.008,
            hsv_s=0.32,
            hsv_v=0.4,
            plots=False,
            verbose=False,
        )
        print("Контрольная точка", model.trainer.best)
        return
    model.train(
        data=str(yaml),
        project=str(runs),
        name="dense",
        device=args.device,
        epochs=args.epochs or 24,
        imgsz=640,
        batch=args.batch or 8,
        workers=args.workers,
        cache=False,
        seed=349,
        deterministic=True,
        amp=args.device != "cpu",
        freeze=9,
        optimizer="SGD",
        lr0=0.0022,
        lrf=0.08,
        cos_lr=True,
        momentum=0.91,
        weight_decay=0.0005,
        warmup_epochs=1,
        warmup_bias_lr=0.0022,
        nbs=16,
        patience=12,
        mosaic=0.16,
        close_mosaic=6,
        degrees=16,
        scale=0.23,
        translate=0.07,
        fliplr=0.5,
        flipud=0.22,
        hsv_h=0.007,
        hsv_s=0.32,
        hsv_v=0.42,
        plots=False,
        verbose=False,
    )
    print("Контрольная точка", model.trainer.best)


if __name__ == "__main__":
    main()
