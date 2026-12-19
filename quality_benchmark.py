"""Проверка предупреждений о качестве фото на валидационной выборке."""

import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

from dataset import ROOT
from detector import read_image
from evaluate import samples, save
from quality import WARNINGS, assess_quality


def variants(image):
    yield "original", image
    for factor in (0.25, 0.60, 1.35, 1.80):
        yield f"brightness_{factor:.2f}", ImageEnhance.Brightness(image).enhance(factor)
    yield "gaussian_1", image.filter(ImageFilter.GaussianBlur(1))
    blurred = image.filter(ImageFilter.GaussianBlur(3))
    yield "gaussian_3", blurred
    with BytesIO() as data:
        blurred.save(data, format="JPEG", quality=75)
        with Image.open(data) as jpeg:
            yield "gaussian_3_jpeg_75", jpeg.convert("RGB")
    yield "resize_96", image.resize((96, 96), Image.Resampling.BILINEAR)


def benchmark(data=ROOT / "data"):
    rows = samples(data, "val")
    if not rows:
        raise ValueError("Нет изображений val в манифесте")
    counts = {}
    for _, path, _ in rows:
        for name, image in variants(read_image(path)):
            stats = counts.setdefault(name, Counter())
            flags = assess_quality(image)["flags"]
            stats.update(flags)
            stats["any"] += bool(flags)
    return {
        "split": "val",
        "images_per_condition": len(rows),
        "note": (
            "Пороги выбраны с учётом val. Показаны числа предупреждений на тех же "
            "снимках при разных преобразованиях. Нет экспертных меток качества. "
            "Это проверка реакции эвристик, а не оценка точности или mAP."
        ),
        "counts": {
            name: {key: stats[key] for key in ["any", *WARNINGS]}
            for name, stats in counts.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "reports/quality_validation.json"
    )
    args = parser.parse_args()
    save(args.out, benchmark(args.data))
    print(args.out)
