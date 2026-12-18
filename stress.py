"""Проверка фиксированного детектора при расфокусировке, сжатии, потере контраста и повороте."""

import argparse
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter

from detector import CONFIG, MODEL, ROOT, Detector, load_config, read_image
from evaluate import samples, save, targets
from metrics import evaluate

CONDITIONS = {
    "defocus": {"kernel": "uniform_disk", "radius_px": 2},
    "jpeg": {"quality": 25, "subsampling": "4:2:0"},
    "low_contrast": {"factor": 0.5},
    "rotate90": {"degrees_ccw": 90},
}


def transform(mode, image, gt):
    """Каждое воздействие применяется отдельно к исходному RGB-снимку."""
    if mode == "defocus":
        radius = CONDITIONS[mode]["radius_px"]
        span = range(-radius, radius + 1)
        kernel = [int(x * x + y * y <= radius**2) for y in span for x in span]
        disk = ImageFilter.Kernel((len(span), len(span)), kernel, scale=sum(kernel))
        return image.filter(disk), gt
    if mode == "jpeg":
        with BytesIO() as data:
            image.save(data, format="JPEG", **CONDITIONS[mode])
            data.seek(0)
            with Image.open(data) as decoded:
                return decoded.convert("RGB"), gt
    if mode == "low_contrast":
        factor = CONDITIONS[mode]["factor"]
        return ImageEnhance.Contrast(image).enhance(factor), gt
    if mode == "rotate90":
        # xyxy — границы пикселей. Поворот (x, y) → (y, W − x) без интерполяции.
        rotated = gt.copy()
        rotated[:, [0, 2]] = gt[:, [1, 3]]
        rotated[:, [1, 3]] = image.width - gt[:, [2, 0]]
        return image.transpose(Image.Transpose.ROTATE_90), rotated
    raise ValueError(f"Неизвестный режим {mode}")


def run(args):
    settings, limits = load_config(args.config)
    detector = Detector(args.model, args.threads, settings)
    rows = samples(args.data, args.split)
    profiles = {
        args.split: limits["thresholds"],
        "recall_" + args.split: limits["recall_thresholds"],
    }
    output = {"settings": settings, "conditions": CONDITIONS}
    for mode in CONDITIONS:
        records = []
        for key, path, labels in rows:
            image = read_image(path)
            changed, gt = transform(mode, image, targets(labels, image.size))
            pred = detector.predict(changed)
            records.append((key, gt, pred))
        for name, thresholds in profiles.items():
            output.setdefault(name, {})[mode] = evaluate(records, thresholds)
        m = output[args.split][mode]
        print(
            f"{mode:12} mAP50 {m['map50']:.4f}   mAP50-95 {m['map50_95']:.4f}   "
            f"F1 {m['macro_f1_detection']:.4f}",
            flush=True,
        )
    save(args.out / f"stress_{args.split}.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, help="Каталог для stress_<split>.json")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")
    args.out = args.out or ROOT / "runs" / args.split
    run(args)
