"""Сборка копии train с уточнёнными рамками и дополнительными масштабами объектов."""

from pathlib import Path
import random
import json
import argparse
from collections import Counter
import math
from PIL import Image
from dataset import ROOT, ANNOT, NAMES, annotations
from train import check_dataset


def reviewed(boxes, key, changes):
    if key not in changes:
        return boxes
    result = []
    for c, x, y, u, v in changes[key]:
        if not (0 <= x < u <= 200 and 0 <= y < v <= 200 and 0 <= c < len(NAMES)):
            raise ValueError(f"Некорректная поправка для {key}")
        result.append((c, (x + u) / 400, (y + v) / 400, (u - x) / 200, (v - y) / 200))
    return result


def crop_labels(boxes, rect):
    left, top, right, bottom = rect
    size = right - left
    labels = []
    for c, x, y, w, h in boxes:
        x1 = max(left, 640 * (x - w / 2))
        y1 = max(top, 640 * (y - h / 2))
        x2 = min(right, 640 * (x + w / 2))
        y2 = min(bottom, 640 * (y + h / 2))
        if min(x2 - x1, y2 - y1) < 4 or (x2 - x1) * (y2 - y1) < 0.25 * w * h * 640**2:
            continue
        labels.append(
            (
                c,
                ((x1 + x2) / 2 - left) / size,
                ((y1 + y2) / 2 - top) / size,
                (x2 - x1) / size,
                (y2 - y1) / size,
            )
        )
    return labels


def crop_rect(box, rng):
    _, x, y, w, h = box
    side = min(592, max(256, math.ceil(640 * max(w, h) * 1.5), rng.randint(300, 460)))

    def offset(center, length):
        lo = max(0, math.ceil(640 * (center + length / 2) - side - 1e-6))
        hi = min(640 - side, math.floor(640 * (center - length / 2) + 1e-6))
        return rng.randint(lo, hi)

    x0 = offset(x, w)
    y0 = offset(y, h)
    return x0, y0, x0 + side, y0 + side


def quarter_turn(boxes):
    """Поворот на 90 градусов против часовой стрелки."""
    return [(c, y, 1 - x, h, w) for c, x, y, w, h in boxes]


def build(source, dest, rare=False):
    source, dest = source.resolve(), dest.resolve()
    if source == dest or dest in source.parents:
        raise ValueError("Для новых данных нужен отдельный подкаталог")
    check_dataset(source)
    review = json.loads((ANNOT / "train_review.json").read_text())
    changes = review["replace_xyxy_200"]
    additions = json.loads((ANNOT / "train_additions.json").read_text()) if rare else {}
    exclude = set(review["exclude"])
    training = [(r["id"], b) for r, b in annotations() if r["split"] == "train"]
    if (exclude | {int(k) for k in (*changes, *additions)}) - {
        int(k[2:]) for k, _ in training
    }:
        raise ValueError("Допустимы только правки train")
    rng = random.Random(137)
    entries = []
    hist = Counter()
    extra_views = 0
    for part in ["labels", "images"]:
        (dest / part / "train").mkdir(parents=True, exist_ok=True)

    def write(key, raw, boxes):
        path = dest / "images" / "train" / (key + ".jpg")
        if isinstance(raw, bytes):
            path.write_bytes(raw)
        else:
            raw.save(path, quality=95, subsampling=0)
        text = "".join(
            f"{c} {x:.7f} {y:.7f} {w:.7f} {h:.7f}\n" for c, x, y, w, h in boxes
        )
        (dest / "labels" / "train" / (key + ".txt")).write_text(text, encoding="ascii")
        entries.append("./images/train/" + path.name)
        hist.update([NAMES[b[0]] for b in boxes])

    for key, boxes in training:
        num = int(key[2:])
        if num in exclude:
            continue
        boxes = reviewed(boxes, str(num), changes)
        boxes = boxes + reviewed([], str(num), additions)
        path = source / "images" / "train" / (key + ".jpg")
        write(key, path.read_bytes(), boxes)
        if rare and any(b[0] in (1, 2) for b in boxes):
            with Image.open(path) as im:
                # Изменяем яркость нелинейно, чтобы сохранить детали на светлом металле.
                gamma = 0.78 if num % 2 else 1.35
                lut = [round(255 * (i / 255) ** gamma) for i in range(256)]
                rotated = (
                    im.convert("RGB")
                    .transpose(Image.Transpose.ROTATE_90)
                    .point(lut * 3)
                )
                write(key + "_turn", rotated, quarter_turn(boxes))
                extra_views += 1
        eligible = [
            b
            for b in boxes
            if max(b[3:]) <= 0.72 and (b[0] != 0 or b[3] * b[4] < 0.025)
        ]
        if eligible:
            with Image.open(path) as im:
                rect = crop_rect(rng.choice(eligible), rng)
                visible = crop_labels(boxes, rect)
                if visible:
                    write(key + "_crop", im.crop(rect), visible)
    originals = len(training) - len(exclude)
    summary = {
        "originals": originals,
        "extra_crops": len(entries) - originals - extra_views,
        "total": len(entries),
        "labels": dict(hist),
    }
    if rare:
        summary["extra_turns"] = extra_views
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (dest / "train.txt").write_text("\n".join(entries) + "\n")
    (dest / "data.yaml").write_text(
        "path: "
        + json.dumps(dest.as_posix())
        + "\ntrain: train.txt\nval: "
        + json.dumps((source / "val.txt").as_posix())
        + "\nnames: "
        + json.dumps(NAMES)
        + "\n",
        encoding="utf-8",
    )
    print(summary)
    return dest / "data.yaml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--dest", type=Path, default=ROOT / "runs" / "augmented")
    parser.add_argument(
        "--rare", action="store_true", help="Расширить выборку редких классов"
    )
    args = parser.parse_args()
    build(args.data, args.dest, args.rare)
