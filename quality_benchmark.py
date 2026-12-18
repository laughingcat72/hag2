"""python quality_benchmark.py после подготовки data через dataset.py."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

from quality import WARNINGS, assess_quality

ROOT = Path(__file__).resolve().parent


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


def benchmark():
    with (ROOT / "annotations/manifest.csv").open(encoding="utf-8", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["split"] == "val"]
    if not rows:
        raise ValueError("Нет изображений val в манифесте")
    counts = {}
    for row in rows:
        path = ROOT / "data/images/val" / (row["id"] + ".jpg")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Контрольная сумма не совпала для {path}")
        with Image.open(BytesIO(raw)) as src:
            for name, image in variants(src.convert("RGB")):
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
    parser.add_argument(
        "--out", type=Path, default=ROOT / "reports/quality_validation.json"
    )
    report = parser.parse_args().out
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(benchmark(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(report)
