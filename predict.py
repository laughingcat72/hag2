"""Поиск дефектов на фото или во всех изображениях каталога."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from PIL import Image, ImageDraw, ImageFont
from quality import assess_quality
from detector import (
    ROOT,
    MODEL,
    CONFIG,
    NAMES,
    MIN_SCORE,
    Detector,
    describe,
    load_config,
    read_image,
    select,
    surface_review,
)

FORMATS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
COLORS = {"low": "#146151", "medium": "#864900", "high": "#B3223A"}


def render(image, detections):
    view = image.copy()
    draw = ImageDraw.Draw(view)
    size = max(11, min(56, round(max(view.size) / 46)))
    path = ROOT / "assets" / "DejaVuSans.ttf"
    width = max(2, round(size / 6))
    used = []
    for item in detections:
        x, y, u, v = item["bbox_xyxy"]
        color = COLORS[item["severity"]]
        draw.rectangle(
            (x, y, min(u, image.width - 1), min(v, image.height - 1)),
            outline=color,
            width=width,
        )
        text = f"{item['label']}  {item['confidence']:.0%}  |  {item['severity_ru']}"
        font = ImageFont.truetype(str(path), size)
        if font.getlength(text) + 10 > image.width:
            font = ImageFont.truetype(
                str(path), max(7, int(size * (image.width - 10) / font.getlength(text)))
            )
        tw = min(image.width, int(font.getlength(text)) + 10)
        th = min(image.height, int(font.size * 1.55) + 3)
        left = max(0, min(image.width - tw, x))
        for top in (y - th, v, y, v - th, max(0, min(image.height - th, y))):
            if 0 <= top <= image.height - th and not any(
                left < c and left + tw > a and top < d and top + th > b
                for a, b, c, d in used
            ):
                break
        rect = (left, top, left + tw - 1, top + th - 1)
        used.append(rect)
        draw.rectangle(rect, fill=color)
        draw.text((left + 5, top + th // 2), text, font=font, anchor="lm", fill="white")
    return view


def sources(paths, recursive, dest):
    seen = set()
    for path in paths:
        path = path.resolve()
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = sorted(path.rglob("*") if recursive else path.iterdir())
        else:
            raise FileNotFoundError(f"Файл или папка не найдены — {path}")
        for p in files:
            if p.is_file() and p.suffix.lower() in FORMATS and p not in seen:
                if (
                    path.is_dir()
                    and dest != path
                    and dest.is_relative_to(path)
                    and p.is_relative_to(dest)
                ):
                    continue
                seen.add(p)
                yield p


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", nargs="*", type=Path, help="Один или несколько файлов или папок"
    )
    parser.add_argument(
        "--out",
        default=ROOT / "results",
        type=Path,
        help="Каталог для новых результатов",
    )
    parser.add_argument("--model", default=MODEL, type=Path)
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument(
        "--surface-review",
        action="store_true",
        help="Дополнительные подсказки на фото без обнаруженных дефектов",
    )
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--precision", action="store_true", help="Меньше ложных рамок, больше пропусков"
    )
    profile.add_argument(
        "--recall",
        action="store_true",
        help="Снизить число пропусков за счёт дополнительных кандидатов",
    )
    profile.add_argument(
        "--conf", type=float, help="Заменить настроенные пороги одним общим"
    )
    parser.add_argument("--recursive", action="store_true", help="Включить подпапки")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.conf is not None and not MIN_SCORE <= args.conf <= 1:
        parser.error("--conf должен быть от 0.001 до 1")
    if not 1 <= args.threads <= 64:
        parser.error("--threads должен быть от 1 до 64")
    return args


def source_label(path, roots):
    """Сохраняем относительный путь и различаем даже одноимённые корневые папки."""
    for i, root in enumerate(roots, 1):
        if path == root or path.is_relative_to(root):
            name = path.name if path == root else path.relative_to(root).as_posix()
            return f"{i}/{name}" if len(roots) > 1 else name
    raise ValueError(f"Файл за пределами входного каталога {path}")


def csv_text(value):
    return (
        "'" + value
        if value.startswith(("=", "+", "-", "@", "\t", "\r", "\n"))
        else value
    )


def save_queue(output, queue):
    """Одна строка на успешный снимок, приоритетные кадры идут первыми."""
    priority = {"high": 3, "medium": 2, "low": 1, "": 0}
    queue.sort(key=lambda r: (-priority[r[0]], -r[1], r[3]))
    with (output / "review.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp, delimiter=";")
        writer.writerow(
            [
                "severity",
                "confidence",
                "detections",
                "result_image",
                "source_path",
                "class",
                "quality_flags",
                "quality_warnings_ru",
            ]
        )
        for level, score, count, filename, source, kind, quality in queue:
            writer.writerow(
                [
                    level,
                    score if count else "",
                    count,
                    filename,
                    csv_text(source),
                    kind,
                    ", ".join(quality["flags"]),
                    ". ".join(quality["warnings_ru"]),
                ]
            )


def run(args):
    dest = args.out.resolve()
    roots = [p.resolve() for p in (args.source or [ROOT / "input"])]
    files = list(sources(roots, args.recursive, dest))
    if not files:
        raise ValueError(
            "Нет изображений. Положите JPG, PNG или WebP в папку input либо укажите путь."
        )
    settings, profiles = load_config(args.config)
    profile = "precision" if args.precision else "recall" if args.recall else "default"
    thresholds = profiles[
        "thresholds" if profile == "default" else profile + "_thresholds"
    ]
    if args.conf is not None:
        thresholds = [args.conf] * len(NAMES)
        profile = "custom"
    model = Detector(args.model, args.threads, settings)
    output = dest / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "model_sha256": settings["sha256"],
        "thresholds": dict(zip(NAMES, thresholds)),
        "profile": profile,
        "size": settings["image_size"],
        "secondary": settings["secondary"],
        "severity_method": "class_and_area",
    }
    errors = []
    queue = []
    review_rows = []
    count = 0
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        csvout = csv.writer(file, delimiter=";")
        csvout.writerow(
            [
                "file",
                "status",
                "class",
                "confidence",
                "severity",
                "x1",
                "y1",
                "x2",
                "y2",
                "result_id",
                "source_path",
            ]
        )
        for index, src in enumerate(files, 1):
            key = f"{index:04d}_" + src.stem[:65]
            safe_name = csv_text(src.name)
            relative = source_label(src, roots)
            identifiers = [key, csv_text(relative)]
            try:
                image = read_image(src)
                quality = assess_quality(image)
                start = time.perf_counter()
                raw = model.predict(image)
                boxes = select(raw, thresholds)
                elapsed = (time.perf_counter() - start) * 1000
                items = [describe(box, image.size) for box in boxes]
                result = {
                    "source": src.name,
                    "source_path": relative,
                    "result_id": key,
                    "width": image.width,
                    "height": image.height,
                    "inference_ms": round(elapsed, 2),
                    "quality": quality,
                    **metadata,
                    "detections": items,
                }
                if args.surface_review:
                    suggestions = surface_review(raw, thresholds)
                    result["surface_review"] = []
                    if len(suggestions):
                        hint = describe(suggestions[0], image.size)
                        hint["label"] = "Проверить поверхность"
                        result["surface_review"].append(hint)
                        folder = output / "surface_review"
                        folder.mkdir(exist_ok=True)
                        render(image, [hint]).save(
                            folder / (key + ".jpg"), quality=95, subsampling=0
                        )
                render(image, items).save(
                    output / (key + ".jpg"), quality=95, subsampling=0
                )
                (output / (key + ".json")).write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
                )
            except (
                OSError,
                ValueError,
                Image.DecompressionBombError,
                SyntaxError,
            ) as error:
                errors.append(
                    {
                        "file": src.name,
                        "source_path": relative,
                        "result_id": key,
                        "error": str(error),
                    }
                )
                print(f"Пропуск {src.name} — {error}", file=sys.stderr)
                csvout.writerow([safe_name, "error"] + [""] * 7 + identifiers)
                continue
            print(f"[{index}/{len(files)}] {src.name} — найдено {len(items)}")
            for warning in quality["warnings_ru"]:
                print(f"  Качество снимка — {warning}")
            for hint in result.get("surface_review", []):
                review_rows.append(
                    [key, csv_text(relative), hint["confidence"], *hint["bbox_xyxy"]]
                )
            if not items:
                csvout.writerow([safe_name, "no_detections"] + [""] * 7 + identifiers)
            top = max(
                items,
                key=lambda row: (
                    ("low", "medium", "high").index(row["severity"]),
                    row["confidence"],
                ),
                default={},
            )
            queue.append(
                (
                    top.get("severity", ""),
                    top.get("confidence", 0),
                    len(items),
                    key + ".jpg",
                    relative,
                    top.get("class", ""),
                    quality,
                )
            )
            for item in items:
                count += 1
                print(
                    f"  {item['label']}, {item['confidence']:.1%}, критичность {item['severity_ru']}"
                )
                csvout.writerow(
                    [
                        safe_name,
                        "detected",
                        item["class"],
                        item["confidence"],
                        item["severity"],
                        *item["bbox_xyxy"],
                        *identifiers,
                    ]
                )
    save_queue(output, queue)
    if args.surface_review:
        with (output / "surface_review.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.writer(stream, delimiter=";")
            writer.writerow(
                ["result_id", "source_path", "confidence", "x1", "y1", "x2", "y2"]
            )
            writer.writerows(sorted(review_rows, key=lambda row: -row[2]))
        print(f"Дополнительно на проверку поверхности — {len(review_rows)} фото.")
    if errors:
        (output / "errors.json").write_text(
            json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(
        f"Обработано {len(files) - len(errors)} из {len(files)}. Найдено областей — {count}."
    )
    print(f"Результаты в {output}")
    return 2 if errors else 0


if __name__ == "__main__":
    try:
        sys.exit(run(arguments()))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        sys.exit(f"Ошибка запуска — {exc}")
