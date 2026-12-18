"""Сравнение одиночных моделей ONNX и TeleInspect v4 на одних и тех же кадрах."""

import argparse
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from dataset import NAMES, ROOT, annotations
from detector import MODEL, Detector, load_config, read_image, select
from evaluate import infer, samples, save, targets
from metrics import evaluate
from multiview import detect_view
from robust import CONDITIONS, scores


class Single:
    def __init__(self, network):
        self.network = network

    def predict(self, image):
        return detect_view(self.network, image, "direct")


def calibrate(model, rows, groups):
    if {key for key, _, _ in rows} != set(groups):
        raise ValueError("Для подбора порогов нужна только выборка val")
    predictions = {mode: infer(model, rows, mode) for mode in CONDITIONS}
    chosen = scores(predictions, groups)
    return [chosen[name]["threshold"] for name in NAMES]


def benchmark(models, limits, rows):
    """Один прогрев, затем чередование порядка моделей для каждого кадра."""
    names = list(models)
    warmup = read_image(rows[0][1])
    for name in names:
        select(models[name].predict(warmup), limits[name])

    records = {name: [] for name in names}
    times = {name: [] for name in names}
    for i, (key, path, boxes) in enumerate(rows):
        image = read_image(path)
        gt = targets(boxes, image.size)
        k = i % len(names)
        for name in names[k:] + names[:k]:
            start = perf_counter_ns()
            candidates = models[name].predict(image)
            select(candidates, limits[name])
            times[name].append((perf_counter_ns() - start) / 1e6)
            # Для AP нужны все кандидаты до применения порогов по классам.
            records[name].append((key, gt, candidates))
        if (i + 1) % 16 == 0:
            print(f"test {i + 1}/{len(rows)}", flush=True)

    results = {}
    for name in names:
        p50, p90 = np.percentile(times[name], [50, 90])
        results[name] = {
            "thresholds": dict(zip(NAMES, limits[name], strict=True)),
            "p50_ms": round(float(p50), 2),
            "p90_ms": round(float(p90), 2),
            "metrics": evaluate(records[name], limits[name]),
        }
    return results


def run(data, threads, out):
    settings, profiles = load_config()
    ensemble = Detector(MODEL, threads, settings)
    models = {k: Single(net) for k, net in ensemble.models.items()}
    val = samples(data, "val")
    groups = {r["id"]: r["group"] for r, _ in annotations() if r["split"] == "val"}
    limits = {}
    for name, model in models.items():
        limits[name] = calibrate(model, val, groups)
        print(f"val {name}: {limits[name]}", flush=True)

    models["v4"] = ensemble
    limits["v4"] = profiles["thresholds"]
    results = benchmark(models, limits, samples(data, "test"))
    save(
        out,
        {
            "provider": "CPUExecutionProvider",
            "threads": threads,
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "val_images": len(val),
            "validation_weights": CONDITIONS,
            "input_px": {k: net.size for k, net in ensemble.models.items()},
            "v4_views": ensemble.views,
            "results": results,
        },
    )
    for name, row in results.items():
        m = row["metrics"]
        print(
            f"{name:6} mAP50 {m['map50']:.2%}  mAP50-95 {m['map50_95']:.2%}  "
            f"F1 {m['macro_f1_detection']:.2%}  p50 {row['p50_ms']:.2f} ms"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "comparison.json")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")
    run(args.data, args.threads, args.out)
