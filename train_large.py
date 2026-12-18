"""Обучение YOLO11s с входом 512 px на исправленной и дополненной обучающей выборке."""

import argparse
import hashlib
from train import training_model
from pathlib import Path
from dataset import ROOT
from augment import build

START_SHA = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
SOURCE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--init", type=Path, default=ROOT / "weights" / "yolo11s.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=48)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--seed", type=int, default=137)
    args = parser.parse_args()
    args.init = args.init.resolve()
    args.runs = args.runs.resolve()
    if not args.init.is_file():
        raise FileNotFoundError(f"Скачайте файл {SOURCE} в {args.init}")
    if hashlib.sha256(args.init.read_bytes()).hexdigest() != START_SHA:
        raise ValueError(f"Несовпадение SHA-256 начальных весов {args.init.name}")
    yaml = build(args.data, args.runs / "augmented")
    model = training_model(args.init, args.device)
    model.train(
        data=str(yaml),
        project=str(args.runs),
        name="large",
        device=args.device,
        epochs=args.epochs,
        imgsz=args.size,
        batch=args.batch,
        workers=args.workers,
        cache=False,
        seed=args.seed,
        deterministic=True,
        amp=args.device != "cpu",
        freeze=5,
        optimizer="AdamW",
        lr0=0.0007,
        lrf=0.055,
        cos_lr=True,
        weight_decay=0.0005,
        warmup_epochs=2,
        warmup_bias_lr=0.0007,
        nbs=20,
        patience=14,
        mosaic=0.45,
        close_mosaic=8,
        degrees=8,
        scale=0.30,
        translate=0.07,
        fliplr=0.5,
        flipud=0.12,
        hsv_h=0.008,
        hsv_s=0.36,
        hsv_v=0.36,
        plots=False,
        verbose=False,
    )
    print("Лучшая контрольная точка", model.trainer.best)


if __name__ == "__main__":
    main()
