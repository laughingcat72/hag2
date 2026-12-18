"""CPU-инференс YOLO11 через ONNX Runtime. На выходе xyxy, score и индекс класса."""

import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from dataset import NAMES

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "weights" / "best.onnx"
CONFIG = ROOT / "weights" / "inference.json"
TITLES = ("Коррозия", "Повреждение поверхности", "Посторонний предмет")
PRIORITIES = {"low": "низкая", "medium": "средняя", "high": "высокая"}
MIN_SCORE = 0.001
MAX_DET = 100
NMS_IOU = 0.50


def read_image(path):
    with Image.open(path) as src:
        if src.width * src.height > 50_000_000:
            raise ValueError("Размер фото превышает 50 мегапикселей")
        image = ImageOps.exif_transpose(src)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        return image.convert("RGB")


def severity(cls, fraction):
    """Эвристика приоритета ручной проверки, отдельно от уверенности детектора."""
    if cls == 2:
        return "medium"
    if fraction >= 0.10:
        return "high"
    if cls == 0 and fraction < 0.01:
        return "low"
    return "medium"


def letterbox(image, size):
    w, h = image.size
    ratio = size / max(w, h)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    pixels = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)
    return np.ascontiguousarray(pixels[None] / 255.0), (left, top, nw / w, nh / h)


def iou(box, boxes):
    """IoU одной рамки с массивом рамок, координаты — границы пикселей."""
    tl = np.maximum(box[:2], boxes[:, :2])
    br = np.minimum(box[2:4], boxes[:, 2:4])
    wh = np.maximum(br - tl, 0)
    inter = wh[:, 0] * wh[:, 1]
    area = (box[2] - box[0]) * (box[3] - box[1])
    other = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + other - inter, 1e-8)


def nms(pred, threshold=NMS_IOU):
    order = np.argsort(-pred[:, 4], kind="stable")
    keep = []
    while len(order) and len(keep) < MAX_DET:
        index, rest = order[0], order[1:]
        keep.append(index)
        overlaps = iou(pred[index], pred[rest])
        order = rest[(pred[index, 5] != pred[rest, 5]) | (overlaps <= threshold)]
    return pred[keep]


def decode(raw, transform, size, minimum=MIN_SCORE):
    xpad, ypad, sx, sy = transform
    w, h = size
    data = raw[0].T
    scores = data[:, 4:]
    ids = scores.argmax(axis=1)
    conf = scores.max(axis=1)
    take = (conf >= minimum) & np.isfinite(data).all(axis=1)
    x, y, bw, bh = data[take, :4].T
    boxes = np.column_stack(
        (
            ((x - bw / 2 - xpad) / sx).clip(0, w),
            ((y - bh / 2 - ypad) / sy).clip(0, h),
            ((x + bw / 2 - xpad) / sx).clip(0, w),
            ((y + bh / 2 - ypad) / sy).clip(0, h),
            conf[take],
            ids[take],
        )
    ).astype(np.float32)
    return boxes[(boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)]


def select(boxes, thresholds):
    return boxes[
        boxes[:, 4] >= np.asarray(thresholds, dtype=np.float32)[boxes[:, 5].astype(int)]
    ]


def surface_review(predictions, thresholds, floor=0.05):
    """До одной подсказки для ручной проверки на снимке без принятых детекций."""
    if len(select(predictions, thresholds)):
        return predictions[:0]
    candidates = predictions[
        (predictions[:, 5] == 1) & (predictions[:, 4] >= np.float32(floor))
    ]
    if not len(candidates):
        return candidates
    return candidates[[int(candidates[:, 4].argmax())]]


def fuse_views(first, second, match_iou=0.45):
    """Объединить согласованные рамки двух проходов. Каждую пару используем один раз."""
    first, second = nms(first), nms(second)
    remaining = np.ones(len(second), dtype=bool)
    rows = []
    for box in first:
        indices = np.flatnonzero(remaining & (second[:, 5] == box[5]))
        if len(indices):
            scores = iou(box, second[indices])
            nearest = int(scores.argmax())
            if scores[nearest] >= match_iou:
                pos = indices[nearest]
                other = second[pos]
                remaining[pos] = False
                weights = box[4] + other[4]
                fused = box.copy()
                fused[:4] = (box[:4] * box[4] + other[:4] * other[4]) / max(
                    weights, 1e-8
                )
                fused[4] = weights * 0.5
                rows.append(fused)
                continue
        single = box.copy()
        single[4] *= 0.5
        rows.append(single)
    for box in second[remaining]:
        single = box.copy()
        single[4] *= 0.5
        rows.append(single)
    combined = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    return nms(combined[combined[:, 4] >= MIN_SCORE])


def vote(views, min_iou=0.45, soften=False, peak=False):
    """По одной рамке от прохода. Сначала берём самую уверенную во всём наборе."""
    data = np.concatenate(views)
    if not len(data):
        return data
    origin = np.repeat(np.arange(len(views)), [len(v) for v in views])
    order = np.argsort(-data[:, 4], kind="stable")
    used = np.zeros(len(data), dtype=bool)
    out = []
    for k in order:
        if used[k]:
            continue
        indices = [k]
        choices = np.flatnonzero(
            (~used) & (data[:, 5] == data[k, 5]) & (origin != origin[k])
        )
        if len(choices):
            scores = iou(data[k], data[choices])
            for view in range(len(views)):
                ids = np.flatnonzero((origin[choices] == view) & (scores >= min_iou))
                if len(ids):
                    indices.append(choices[ids[scores[ids].argmax()]])
        used[indices] = True
        matched = data[indices]
        weights = matched[:, 4]
        score = weights.sum() / len(views)
        if peak:
            score = weights.max()
        elif soften:
            score = np.sqrt(score * weights.max())
        if score >= MIN_SCORE:
            row = data[k].copy()
            row[:4] = np.average(matched[:, :4], axis=0, weights=weights)
            row[4] = score
            out.append(row)
    return nms(np.asarray(out, dtype=np.float32).reshape(-1, 6))


def per_class(results, routes):
    if len(routes) != len(NAMES):
        raise ValueError("Задайте способ объединения для каждого класса")
    parts = []
    for c, route in enumerate(routes):
        pred = results[route]
        parts.append(pred[pred[:, 5] == c])
    pred = np.concatenate(parts)
    return pred[np.argsort(-pred[:, 4], kind="stable")[:MAX_DET]]


class Network:
    def __init__(self, path, threads):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if not Path(path).is_file():
            raise FileNotFoundError(f"Файл модели не найден — {path}")
        try:
            self.session = ort.InferenceSession(
                str(path), options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise RuntimeError(
                f"Не удалось загрузить модель {path}. {error}"
            ) from error
        inp = self.session.get_inputs()[0]
        if (
            inp.shape[0:2] != [1, 3]
            or not isinstance(inp.shape[2], int)
            or inp.shape[2] != inp.shape[3]
            or self.session.get_outputs()[0].shape[1] != 4 + len(NAMES)
        ):
            raise ValueError(
                "Ожидается модель YOLO с фиксированным квадратным входом и 3 классами"
            )
        self.name, self.size = inp.name, inp.shape[2]

    def forward(self, image, reflected=False, minimum=MIN_SCORE):
        x, transform = letterbox(
            ImageOps.mirror(image) if reflected else image, self.size
        )
        outputs = self.session.run(None, {self.name: x})
        boxes = decode(outputs[0], transform, image.size, minimum)
        if reflected:
            boxes[:, [0, 2]] = image.width - boxes[:, [2, 0]]
        return boxes


def load_config(path=CONFIG):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    profiles = {}
    for key in ("thresholds", "precision_thresholds", "recall_thresholds"):
        cuts = [float(settings[key][name]) for name in NAMES]
        if not all(MIN_SCORE <= p <= 1 for p in cuts):
            raise ValueError(f"Недопустимый порог в {key}")
        profiles[key] = cuts
    for low, mid, high in zip(
        profiles["recall_thresholds"],
        profiles["thresholds"],
        profiles["precision_thresholds"],
    ):
        if not low <= mid <= high:
            raise ValueError("Нарушен порядок порогов")
    return settings, profiles


class Detector:
    """Ансамбль v4. Общие для нескольких классов проходы выполняются один раз."""

    def __init__(self, path, threads, settings):
        from multiview import required_views

        self.config = settings["secondary"]
        self.views = required_views(self.config["routes"])
        self.models = {}
        for name in self.views:
            info = {"base": settings, "fine": self.config}.get(name)
            if info is None:
                info = self.config[name]
            filename = {"base": "best", "fine": "secondary"}.get(name, name)
            model = (
                Path(path)
                if name == "base"
                else Path(path).with_name(filename + ".onnx")
            )
            if hashlib.sha256(model.read_bytes()).hexdigest() != info["sha256"]:
                raise ValueError(f"Неверная контрольная сумма {model.name}")
            net = Network(model, threads)
            if net.size != info["image_size"]:
                raise ValueError(f"Проверьте размер входа {model.name}")
            self.models[name] = net

    def predict(self, image):
        from multiview import detect_view, merge, adjust

        predictions = {
            (n, v): detect_view(self.models[n], image, v)
            for n, views in self.views.items()
            for v in views
        }
        return adjust(
            merge(predictions, self.config["routes"]),
            image.size,
            self.config["adjustments"],
        )


def describe(box, size):
    x, y, u, v, score, label = map(float, box)
    fraction = (u - x) * (v - y) / (size[0] * size[1])
    priority = severity(int(label), fraction)
    return {
        "class_id": int(label),
        "class": NAMES[int(label)],
        "label": TITLES[int(label)],
        "confidence": round(score, 6),
        "severity": priority,
        "severity_ru": PRIORITIES[priority],
        "bbox_xyxy": [round(a) for a in (x, y, u, v)],
        "area_fraction": round(fraction, 6),
    }
