"""Подготовка окружения и проверка данных для обучения."""

import os
import hashlib
from dataset import ROOT, annotations

INITIAL_HASH = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def check_dataset(folder):
    expected = {"train": set(), "val": set()}
    for row, _ in annotations():
        split = row["split"]
        if split not in expected:
            continue
        key = row["id"]
        expected[split].add(f"./images/{split}/{key}.jpg")
        image = folder / "images" / split / (key + ".jpg")
        label = folder / "labels" / split / (key + ".txt")
        original = ROOT / "annotations" / "labels" / label.name
        if hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Изображение {image.name} не соответствует манифесту")
        if label.read_text() != original.read_text():
            raise ValueError(f"Изменён файл {label}. Пересоберите выборки.")
    for split, names in expected.items():
        lines = (folder / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        if set(lines) != names or len(lines) != len(names):
            raise ValueError(f"Проверьте список {split}.txt")


def training_model(init, device):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))
    os.environ.update(
        YOLO_AUTOINSTALL="False",
        YOLO_OFFLINE="true",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    # Ultralytics ищет веса проверки AMP в текущем каталоге.
    os.chdir(ROOT / "weights")
    import torch
    from ultralytics import YOLO

    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Нужна CUDA или --device cpu")
    return YOLO(str(init))
