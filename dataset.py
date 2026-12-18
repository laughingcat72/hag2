"""Проверка разметки и сборка выборок из исходного ZIP или каталога JPG."""

from pathlib import Path
import argparse
import csv
import hashlib
from io import BytesIO
from zipfile import ZipFile
from PIL import Image

ROOT = Path(__file__).resolve().parent
ANNOT = ROOT / "annotations"
NAMES = ("corrosion", "surface_damage", "foreign_object")
SPLITS = ("train", "val", "test")


def annotations():
    with (ANNOT / "manifest.csv").open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    groups, hashes, keys = {}, set(), set()
    for row in rows:
        key, split = row["id"], row["split"]
        if not (key.startswith("cv") and key[2:].isdigit()) or key in keys:
            raise ValueError(f"Недопустимый или повторный id {key}")
        keys.add(key)
        if split == "skip":
            continue
        if split not in SPLITS or groups.setdefault(row["group"], split) != split:
            raise ValueError(f"Проблема с разбиением группы {row['group']}")
        if row["sha256"] in hashes:
            raise ValueError(f"Повтор изображения {key}")
        hashes.add(row["sha256"])
        path = ANNOT / "labels" / (key + ".txt")
        boxes = []
        for line in path.read_text(encoding="ascii").splitlines():
            cls, *coords = line.split()
            x, y, w, h = map(float, coords)
            if not (
                0 <= int(cls) < len(NAMES)
                and -0.000001 <= x - w / 2 < x + w / 2 <= 1.000001
                and -0.000001 <= y - h / 2 < y + h / 2 <= 1.000001
            ):
                raise ValueError(f"Некорректная рамка {key} {line}")
            boxes.append((int(cls), x, y, w, h))
        if len(set(boxes)) != len(boxes) or len(boxes) != int(row["boxes"]):
            raise ValueError(f"Проверьте число рамок {key}")
        yield row, boxes


def build(source, dest):
    """Имена внутри архива никогда не используются как пути назначения."""
    source = Path(source).resolve()
    dest = Path(dest).resolve()
    if not source.exists():
        raise FileNotFoundError(f"Нет архива или папки {source}")
    archive = ZipFile(source) if source.is_file() else None
    try:
        index = {}
        for file in archive.namelist() if archive else source.rglob("*"):
            name = Path(file).name
            if name.lower().endswith(".jpg"):
                if name in index:
                    raise ValueError(f"Повтор имени {name}")
                index[name] = file
        plan = list(annotations())
        missing = [row["filename"] for row, _ in plan if row["filename"] not in index]
        if missing:
            raise ValueError(
                f"Не найдено {len(missing)} изображений. Первое — {missing[0]}"
            )
        for split in SPLITS:
            for kind in ("labels", "images"):
                (dest / kind / split).mkdir(parents=True, exist_ok=True)
        for row, boxes in plan:
            obj = index[row["filename"]]
            if archive and archive.getinfo(obj).file_size > 50_000_000:
                raise ValueError("Слишком большой файл в архиве")
            raw = archive.read(obj) if archive else obj.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(
                    f"Контрольная сумма не совпадает для {row['filename']}"
                )
            with Image.open(BytesIO(raw)) as im:
                if im.size != (640, 640) or im.format != "JPEG":
                    raise ValueError(f"Ожидался JPEG 640×640 для {row['id']}")
                im.verify()
            key, split = row["id"], row["split"]
            (dest / "images" / split / (key + ".jpg")).write_bytes(raw)
            (dest / "labels" / split / (key + ".txt")).write_bytes(
                (ANNOT / "labels" / (key + ".txt")).read_bytes()
            )
        import json

        for split in SPLITS:
            ids = [r["id"] for r, _ in plan if r["split"] == split]
            # Списки исключают посторонние файлы в ранее созданных каталогах.
            (dest / f"{split}.txt").write_text(
                "".join(f"./images/{split}/{key}.jpg\n" for key in ids),
                encoding="utf-8",
            )
            print(
                f"{split}  {len(ids)} фото, {sum(len(b) for r, b in plan if r['split'] == split)} рамок"
            )
        (dest / "data.yaml").write_text(
            "path: "
            + json.dumps(dest.as_posix(), ensure_ascii=False)
            + "\n"
            + "".join(f"{s}: {s}.txt\n" for s in SPLITS)
            + "names: "
            + json.dumps(NAMES)
            + "\n",
            encoding="utf-8",
        )
    finally:
        if archive:
            archive.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="ZIP или распакованный CV_Dataset")
    parser.add_argument("--dest", default=ROOT / "data", type=Path)
    args = parser.parse_args()
    build(args.source, args.dest)
