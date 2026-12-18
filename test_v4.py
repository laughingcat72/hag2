"""Тесты калибровки, отражений и совместимости профилей v4."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from detector import NAMES, ROOT, load_config, vote
from multiview import adjust, required_views, restore_quarter, sources
from predict import save_queue
from robust import pick_cut, routes, threshold_stats
from train_dense import reflect_grid


class EnsembleTests(unittest.TestCase):
    def test_reflections(self):
        image = Image.new("RGB", (320, 320))
        image.putpixel((50, 80), (255, 0, 0))
        result, labels = reflect_grid(image, [(0, 0.2, 0.3, 0.1, 0.2)])
        np.testing.assert_allclose(
            labels, [[0, x, y, 0.05, 0.1] for y in (0.15, 0.85) for x in (0.1, 0.9)]
        )
        for x in (50, 589):
            for y in (80, 559):
                self.assertEqual(result.getpixel((x, y)), (255, 0, 0))

    def test_inverse_rotations(self):
        expected = np.array([[10, 5, 50, 35, 0.6, 1]])
        left = np.array([[5, 30, 35, 70, 0.6, 1]])
        right = np.array([[5, 10, 35, 50, 0.6, 1]])
        np.testing.assert_allclose(restore_quarter(left, (80, 40), True), expected)
        np.testing.assert_allclose(restore_quarter(right, (80, 40), False), expected)

    def test_vote_support(self):
        data = np.array([[1, 1, 20, 20, 0.8, 0], [22, 2, 41, 20, 0.4, 0]], np.float32)
        views = [data, data[:1]]
        np.testing.assert_allclose(vote(views)[:, 4], [0.8, 0.2])
        np.testing.assert_allclose(vote(views, soften=True)[:, 4], [0.8, np.sqrt(0.08)])
        np.testing.assert_allclose(vote(views, peak=True)[:, 4], [0.8, 0.4])
        np.testing.assert_allclose(vote(views, peak=True)[:, :4], data[:, :4])
        self.assertEqual(vote([data[:0], data[:0]], soften=True).shape, (0, 6))

    def test_adjustment(self):
        pred = np.array([[10, 5, 80, 40, 0.8, 0], [1, 1, 25, 25, 0.4, 1]], np.float32)
        params = {n: {"scale": 1.05} for n in NAMES}
        boxes = adjust(pred, (80, 40), params)
        np.testing.assert_allclose(boxes[0, :4], [8.25, 4.125, 80, 40])
        self.assertEqual(float(pred[0, 0]), 10)
        params[NAMES[0]]["scale"] = 0
        with self.assertRaises(ValueError):
            adjust(pred, (80, 40), params)

    def test_routes(self):
        settings = json.loads((ROOT / "weights" / "inference.json").read_text())
        config = settings["secondary"]["routes"]
        all_routes = routes()
        for route in config.values():
            self.assertIn(route, all_routes.values())
        required = required_views(config)
        self.assertEqual(set(required), {"base", "fine", "dense", "nano"})
        self.assertEqual(sum(map(len, required.values())), 10)
        with self.assertRaises(ValueError):
            sources(dict(models=["fine", "fine"], views=["direct"]))
        with self.assertRaises(ValueError):
            sources(dict(models=["fine"], views=["invalid"]))
        _, profiles = load_config()
        for lo, main, hi in zip(
            profiles["recall_thresholds"],
            profiles["thresholds"],
            profiles["precision_thresholds"],
        ):
            self.assertTrue(lo <= main <= hi)

    def test_scenes_share_group(self):
        gt = np.array([[0, 0, 10, 10, 0]], np.float32)
        pred = np.array([[0, 0, 10, 10, 0.4, 0]], np.float32)
        scenes = {
            "clean": [("a", gt, pred), ("b", gt, pred)],
            "rotate": [("a", gt, pred[:0])],
        }
        values = threshold_stats(scenes, {"a": "same", "b": "same"})
        self.assertEqual(len(values), 1)
        np.testing.assert_array_equal(values[0, 0, 0], [6, 6, 7])
        np.testing.assert_array_equal(values[0, 0, -1], [0, 0, 7])
        self.assertLess(pick_cut(values[0, 0]), 20)
        with self.assertRaises(ValueError):
            pick_cut(values[0, 1])

    def test_selected_routes(self):
        report = json.loads((ROOT / "reports" / "selection.json").read_text())
        from robust import choose

        available = routes()
        self.assertEqual(set(report["scores"]), set(available))
        self.assertEqual(choose(report["scores"], available), report["picked"])

    def test_queue(self):
        dark = {"flags": ["too_dark"], "warnings_ru": ["Темно"]}
        clean = {"flags": [], "warnings_ru": []}
        queue = [
            ("", 0, 0, "a.jpg", "=a.jpg", "", dark),
            ("high", 0.7, 1, "b.jpg", "x/b.jpg", "corrosion", clean),
        ]
        with tempfile.TemporaryDirectory() as folder:
            save_queue(Path(folder), queue)
            with (Path(folder) / "review.csv").open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream, delimiter=";"))
        self.assertEqual(rows[0]["severity"], "high")
        self.assertEqual(rows[1]["quality_flags"], "too_dark")
        self.assertEqual(rows[1]["quality_warnings_ru"], "Темно")
        self.assertEqual(rows[1]["source_path"], "'=a.jpg")


if __name__ == "__main__":
    unittest.main()
