"""Проверка разбиения по группам, хешей и корреляции между миниатюрами."""

import argparse
import hashlib
from collections import Counter
import json
from pathlib import Path
import numpy as np
from PIL import Image
from dataset import ROOT, annotations, SPLITS, NAMES


def audit(data):
    ids, splits, thumbnails, groups = [], [], [], set()
    counts = {s: Counter() for s in SPLITS}
    for row, labels in annotations():
        split = row["split"]
        key = row["id"]
        path = data / "images" / split / (key + ".jpg")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Контрольная сумма не совпадает — {key}")
        with Image.open(path) as im:
            thumbnails.append(np.asarray(im.convert("L").resize((32, 32))).ravel())
        splits.append(split)
        ids.append(key)
        groups.add(row["group"])
        counts[split].update(["images"])
        counts[split]["backgrounds"] += int(not labels)
        counts[split]["boxes"] += len(labels)
        counts[split].update(NAMES[b[0]] for b in labels)
    corr = np.corrcoef(np.asarray(thumbnails, dtype=np.float64))
    labels = np.asarray(splits)
    cross = np.triu(labels[:, None] != labels[None, :], k=1)
    if not np.isfinite(corr[cross]).all():
        raise ValueError("Невозможно определить корреляцию, есть одноцветная миниатюра")
    left, right = np.unravel_index(
        np.argmax(np.where(cross, corr, -np.inf)), corr.shape
    )
    return {
        "included_images": len(ids),
        "groups": len(groups),
        "splits": counts,
        "max_cross_split_pearson": round(float(corr[left, right]), 6),
        "nearest_pair": [ids[left], ids[right]],
        "cross_split_pairs_above_0.91": int(np.count_nonzero(cross & (corr > 0.91))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "audit.json")
    args = parser.parse_args()
    info = json.dumps(audit(args.data), indent=2)
    print(info)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(info + "\n", encoding="utf-8")
