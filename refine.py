"""Дообучение YOLO11s с увеличенной долей редких классов."""

import argparse
from train import training_model
from pathlib import Path
from dataset import ROOT
from augment import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--init", type=Path, default=ROOT / "weights" / "best.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    runs, init = args.runs.resolve(), args.init.resolve()
    if not init.is_file():
        raise FileNotFoundError(f"Не найдены исходные веса {init}")
    yaml = build(args.data, runs / "balanced", rare=True)
    model = training_model(init, args.device)
    model.train(
        data=str(yaml),
        project=str(runs),
        name="refined",
        device=args.device,
        epochs=25,
        imgsz=448,
        batch=12,
        workers=args.workers,
        cache=False,
        seed=247,
        deterministic=True,
        amp=args.device != "cpu",
        freeze=10,
        optimizer="SGD",
        lr0=0.0014,
        lrf=0.075,
        cos_lr=True,
        momentum=0.925,
        weight_decay=0.0005,
        warmup_epochs=1,
        warmup_bias_lr=0.0014,
        nbs=24,
        patience=12,
        mosaic=0.15,
        close_mosaic=6,
        degrees=6,
        scale=0.24,
        translate=0.05,
        fliplr=0.5,
        flipud=0.2,
        hsv_h=0.007,
        hsv_s=0.35,
        hsv_v=0.4,
        plots=False,
        verbose=False,
    )
    print("Контрольная точка", model.trainer.best)


if __name__ == "__main__":
    main()
