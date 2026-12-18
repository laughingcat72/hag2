"""Виды кадра и сбор прогнозов по одному классу. Координаты относятся к исходному фото."""

import numpy as np
from PIL import Image

from detector import MIN_SCORE, NAMES, fuse_views, nms, per_class, vote

VIEWS = ("direct", "mirror", "left", "right", "dim", "dim_flip")
GAMMA = [round(255 * (i / 255) ** 1.5) for i in range(256)] * 3


def restore_quarter(boxes, size, left):
    w, h = size
    result = boxes.copy()
    if left:
        result[:, [0, 2]] = w - boxes[:, [3, 1]]
        result[:, [1, 3]] = boxes[:, [0, 2]]
    else:
        result[:, [0, 2]] = boxes[:, [1, 3]]
        result[:, [1, 3]] = h - boxes[:, [2, 0]]
    return result


def detect_view(model, image, mode, minimum=MIN_SCORE):
    if mode in ("left", "right"):
        t = Image.Transpose.ROTATE_90 if mode == "left" else Image.Transpose.ROTATE_270
        pred = model.forward(image.transpose(t), minimum=minimum)
        pred = restore_quarter(pred, image.size, mode == "left")
    elif mode in ("direct", "mirror", "dim", "dim_flip"):
        if mode.startswith("dim"):
            image = image.point(GAMMA)
        pred = model.forward(image, mode in ("mirror", "dim_flip"), minimum)
    else:
        raise ValueError(f"Неизвестный вид {mode}")
    return nms(pred)


def sources(route):
    models = route["models"]
    views = route["views"]
    if (
        not models
        or not views
        or not set(models) <= {"base", "fine", "dense", "nano"}
        or not set(views) <= set(VIEWS)
    ):
        raise ValueError("Проверьте список моделей и видов кадра")
    if len(set(models)) != len(models) or len(set(views)) != len(views):
        raise ValueError("Одинаковые прогнозы нельзя учитывать дважды")
    return [(model, view) for model in models for view in views]


def required_views(routes):
    required = {}
    for name in NAMES:
        for model, view in sources(routes[name]):
            modes = required.setdefault(model, [])
            if view not in modes:
                modes.append(view)
    return required


def combine_views(predictions, route):
    """Массивы после NMS. Один источник вносит не более одного голоса на объект."""
    data = [predictions[key] for key in sources(route)]
    method = route["method"]
    if method == "pair" and len(data) == 4:
        return fuse_views(fuse_views(*data[:2]), fuse_views(*data[2:]))
    if method == "nms":
        return nms(np.concatenate(data))
    if method in ("vote", "soft", "peak"):
        return vote(
            data,
            min_iou=route.get("iou", 0.45),
            soften=method == "soft",
            peak=method == "peak",
        )
    raise ValueError(f"Неподдерживаемый метод объединения {method}")


def merge(predictions, routes):
    results = {name: combine_views(predictions, routes[name]) for name in NAMES}
    return per_class(results, NAMES)


def adjust(pred, size, settings):
    """Масштабирование относительно центра с ограничением по границам снимка."""
    data = pred.copy()
    for c, name in enumerate(NAMES):
        scale = settings[name]["scale"]
        if not 0.85 <= scale <= 1.15:
            raise ValueError("Проверьте масштаб рамки")
        if scale != 1:
            use = data[:, 5] == c
            offset = (data[use, 2:4] - data[use, :2]) * ((scale - 1) / 2)
            data[use, :2] = np.maximum(0, data[use, :2] - offset)
            data[use, 2:4] = np.minimum(size, data[use, 2:4] + offset)
    return data
