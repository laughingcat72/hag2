"""Локальная проверка одного снимка в браузере."""

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from itertools import combinations
from math import ceil

import numpy as np
from PIL import Image

from detector import MODEL, ROOT, Detector, describe, iou, load_config, read_image, select
from multiview import adjust, combine_views, detect_view, sources

MAX_BYTES = 20 * 1024 * 1024
EXAMPLES = {"cv0350.jpg", "cv0540.jpg", "cv0235.jpg"}


def predict_corrosion(model, crop, fine_direct=None):
    """На фрагменте нужны только проходы для коррозии."""
    route = model.config["routes"]["corrosion"]
    views = {} if fine_direct is None else {("fine", "direct"): fine_direct}
    for name, view in sources(route):
        if (name, view) not in views:
            views[name, view] = detect_view(model.models[name], crop, view)
    boxes = combine_views(views, route)
    return adjust(boxes[boxes[:, 5] == 0], crop.size, model.config["adjustments"])


def review_seed(model, image, seed, thresholds):
    x1, y1, x2, y2 = map(float, seed[:4])
    side = round(1.25 * max(x2 - x1, y2 - y1))
    w, h = min(image.width, side), min(image.height, side)
    if (w, h) == image.size:
        return None
    x = max(0, min(image.width - w, round((x1 + x2 - w) / 2)))
    y = max(0, min(image.height - h, round((y1 + y2 - h) / 2)))

    local = predict_corrosion(model, image.crop((x, y, x + w, y + h)))
    local[:, :4] += (x, y, x, y)
    strong = select(local, thresholds)
    # При увеличении рамка может сузиться до кромки металла.
    same = strong[iou(seed, strong) >= 0.30]
    if not len(same):
        return None
    return same[same[:, 4].argmax()]


def tile_rects(size):
    """Перекрытие от 25%. На панорамах ограничиваем число проходов."""
    side = max(round(min(size) / 3), ceil(max(size) / 5))

    def starts(length):
        distance = max(0, length - side)
        steps = min(distance, ceil(distance / (0.75 * side)))
        return np.linspace(0, distance, steps + 1).round().astype(int).tolist()

    width, height = size
    for y in starts(height):
        for x in starts(width):
            yield x, y, min(width, x + side), min(height, y + side)


def tile_predictions(model, image, thresholds):
    """Быстрый проход одной сети по всей сетке. Ансамбль проверяет до 4 фрагментов."""
    ranked = []
    for rect in tile_rects(image.size):
        direct = detect_view(model.models["fine"], image.crop(rect), "direct")
        rust = direct[direct[:, 5] == 0]
        if len(rust) and rust[0, 4] >= thresholds[0]:
            ranked.append((rust[0, 4], rect, direct))

    if len(ranked) < 2:
        return
    for _, rect, direct in sorted(ranked, key=lambda row: -row[0])[:4]:
        boxes = predict_corrosion(model, image.crop(rect), direct)
        strong = select(boxes, thresholds)
        if len(strong):
            x, y = rect[:2]
            strong[:, :4] += (x, y, x, y)
            yield strong


def same_region(a, b):
    """Убираем и вложенные дубли, когда край фрагмента обрезает рамку."""
    overlap = np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2])
    area = min(np.prod(a[2:4] - a[:2]), np.prod(b[2:4] - b[:2]))
    return np.prod(overlap.clip(min=0)) >= 0.5 * area


def tile_reviews(groups, size, primary):
    """Совпадение должно быть на двух разных фрагментах."""
    pairs = []
    for group, other in combinations(groups, 2):
        for box in group:
            for match in other[iou(box, other) >= 0.50]:
                pairs.append(sorted((box, match), key=lambda row: -row[4]))
    kept = [] if primary is None else [primary]
    hints = []
    for best, second in sorted(pairs, key=lambda pair: (-pair[0][4], -pair[1][4])):
        if any(same_region(best, prev) for prev in kept):
            continue
        kept.append(best)
        hint = describe(best, size)
        hint["second_confidence"] = round(float(second[4]), 6)
        hints.append(hint)
    return hints


def inspect_boxes(model, image, raw, profiles):
    thresholds = profiles["thresholds"]
    accepted = select(raw, thresholds)
    if len(accepted):
        return accepted, None, []
    weak = select(raw, profiles["recall_thresholds"])
    candidates = weak[weak[:, 5] == 0]
    if not len(candidates):
        return accepted, None, []

    seed = candidates[candidates[:, 4].argmax()]
    primary = review_seed(model, image, seed, thresholds)
    hint = None
    if primary is not None:
        hint = describe(primary, image.size)
        hint["full_confidence"] = round(float(seed[4]), 6)
    groups = tile_predictions(model, image, thresholds)
    return accepted, hint, tile_reviews(groups, image.size, primary)


class Demo(ThreadingHTTPServer):
    def __init__(self, port=0):
        settings, self.profiles = load_config()
        self.model = Detector(MODEL, 4, settings)
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server_port}"

    def inspect_photo(self, data):
        with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as src:
            if src.width * src.height > 50_000_000:
                raise ValueError("Размер фото превышает 50 мегапикселей.")
            if getattr(src, "is_animated", False):
                raise ValueError("Выберите неподвижное изображение.")
        image = read_image(BytesIO(data))
        boxes, review, extra = inspect_boxes(
            self.model, image, self.model.predict(image), self.profiles
        )
        return {
            "width": image.width,
            "height": image.height,
            "detections": [describe(box, image.size) for box in boxes],
            "review": review,
            "tile_reviews": extra,
        }


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def send(self, code, body, mime="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send(200, (ROOT / "demo.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path.removeprefix("/examples/") in EXAMPLES:
            name = self.path.removeprefix("/examples/")
            self.send(200, (ROOT / "examples" / "original" / name).read_bytes(), "image/jpeg")
        else:
            self.send(404, {"error": "Файл не найден."})

    def do_POST(self):
        if self.path != "/inspect":
            return self.send(404, {"error": "Адрес не найден."})
        if self.headers.get("Origin") != self.server.url:
            return self.send(403, {"error": "Откройте демо через demo.cmd."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BYTES:
            return self.send(413, {"error": "Выберите непустой файл до 20 МБ."})
        if not self.server.lock.acquire(blocking=False):
            return self.send(409, {"error": "Проверка уже идёт. Повторите через секунду."})
        try:
            data = self.rfile.read(size)
            if len(data) != size:
                raise OSError("Incomplete upload")
            result = self.server.inspect_photo(data)
        except (OSError, SyntaxError, Image.DecompressionBombError):
            return self.send(400, {"error": "Не удалось прочитать фото. Выберите JPG, PNG или WebP."})
        except ValueError as exc:
            return self.send(400, {"error": str(exc)})
        except Exception as exc:
            print(f"Ошибка модели: {exc}", flush=True)
            return self.send(500, {"error": "Ошибка модели. Проверьте окно запуска."})
        finally:
            self.server.lock.release()
        self.send(200, result)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    with Demo(args.port) as demo:
        print(f"TeleInspect v4   {demo.url}\nДля остановки нажмите Ctrl+C.", flush=True)
        if not args.no_browser:
            webbrowser.open(demo.url)
        try:
            demo.serve_forever()
        except KeyboardInterrupt:
            pass
