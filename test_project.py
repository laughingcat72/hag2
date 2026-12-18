"""python -m unittest -v test_project"""

import hashlib
import json
import random
import unittest
import numpy as np
from PIL import Image
from dataset import annotations
from augment import crop_rect, crop_labels, reviewed
from detector import (
    CONFIG,
    MODEL,
    Detector,
    decode,
    describe,
    iou,
    letterbox,
    nms,
    select,
    severity,
    load_config,
    fuse_views,
)
from evaluate import rotate, targets
from metrics import ap101, evaluate, match
from predict import render


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.gt = np.array(
            [[10, 10, 30, 30, 0], [50, 50, 60, 60, 1], [70, 70, 90, 90, 2]], dtype=float
        )
        self.pred = np.insert(self.gt, 4, [0.8, 0.7, 0.6], axis=1)
        self.thresholds = [0.25] * 3

    def test_manifest(self):
        rows = list(annotations())
        self.assertEqual(len(rows), 520)
        self.assertEqual(sum(len(b) for _, b in rows), 453)
        sets = [
            {r["group"] for r, _ in rows if r["split"] == s}
            for s in ("train", "val", "test")
        ]
        self.assertEqual(len(set.union(*sets)), sum(map(len, sets)))

    def test_iou(self):
        np.testing.assert_allclose(iou(self.gt[0], self.gt), [1, 0, 0])
        self.assertAlmostEqual(iou(self.gt[0], np.array([[10, 10, 30, 20]]))[0], 0.5)

    def test_perfect(self):
        metrics = evaluate([("id", self.gt, self.pred)], self.thresholds)
        for k in (
            "map50",
            "map50_95",
            "macro_f1_detection",
            "mean_iou_tp",
            "macro_f1_classification",
        ):
            self.assertAlmostEqual(metrics[k], 1)

    def test_duplicate_and_class(self):
        p = self.pred[[0, 0, 0]].copy()
        p[2, 5] = 2
        np.testing.assert_array_equal(match(p, self.gt)[0], [0, -1, -1])
        self.assertEqual(len(nms(p)), 2)
        self.assertAlmostEqual(ap101([0.9, 0.8], [False, True], 1), 0.5)

    def test_wrong_class(self):
        wrong = self.pred.copy()
        wrong[:, 5] = [1, 2, 0]
        m = evaluate([("a", self.gt, wrong)], self.thresholds)
        self.assertEqual(m["classification_pairs"], 3)
        self.assertEqual(m["macro_f1_classification"], 0)
        self.assertEqual(m["micro"]["fp"], 3)
        self.assertEqual(m["micro"]["fn"], 3)

    def test_background(self):
        empty = np.empty((0, 6))
        self.assertEqual(select(nms(empty), self.thresholds).shape, (0, 6))
        m = evaluate(
            [("a", self.gt, empty), ("b", np.empty((0, 5)), self.pred)], self.thresholds
        )
        self.assertEqual(m["map50"], 0)
        self.assertEqual(m["micro"]["fn"], 3)
        self.assertEqual(m["micro"]["fp"], 3)
        self.assertIsNone(m["mean_iou_tp"])

    def test_coordinates(self):
        im = Image.new("RGB", (640, 320))
        pixels, transform = letterbox(im, 320)
        self.assertEqual(pixels.shape, (1, 3, 320, 320))
        output = np.array([[[160], [160], [160], [80], [0.05], [0.7], [0.02]]])
        boxes = decode(output, transform, im.size)
        np.testing.assert_allclose(boxes[0], [160, 80, 480, 240, 0.7, 1])
        np.testing.assert_allclose(
            targets([(1, 0.5, 0.5, 0.5, 0.5)], im.size)[0], [160, 80, 480, 240, 1]
        )
        self.assertEqual(render(im, [describe(boxes[0], im.size)]).size, im.size)

    def test_rotation(self):
        _, rotated = rotate(Image.new("RGB", (100, 100)), self.gt, 90)
        np.testing.assert_allclose(rotated[0], [10, 70, 30, 90, 0], atol=1e-4)

    def test_severity(self):
        self.assertEqual(severity(0, 0.009), "low")
        self.assertEqual(severity(0, 0.01), "medium")
        self.assertEqual(severity(1, 0.1), "high")
        self.assertEqual(severity(2, 0.8), "medium")

    def test_mirrored_fusion(self):
        a = np.array([[10, 10, 30, 30, 0.8, 0], [0, 0, 9, 9, 0.6, 1]], dtype=np.float32)
        b = np.array([[13, 10, 33, 30, 0.4, 0], [0, 0, 9, 9, 0.5, 2]], dtype=np.float32)
        boxes = fuse_views(a, b)
        self.assertEqual(len(boxes), 3)
        np.testing.assert_allclose(boxes[0], [11, 10, 31, 30, 0.6, 0], atol=1e-5)
        np.testing.assert_allclose(boxes[1:, 4], [0.3, 0.25])
        self.assertEqual(fuse_views(a[:0], b[:0]).shape, (0, 6))

    def test_crop_geometry(self):
        items = [
            (2, 0.5, 0.5, 0.25, 0.25),
            (1, 0.05, 0.05, 0.02, 0.02),
            (0, 0.75, 0.5, 0.25, 0.25),
        ]
        clipped = crop_labels(items, (160, 160, 480, 480))
        np.testing.assert_allclose(
            clipped, [[2, 0.5, 0.5, 0.5, 0.5], [0, 0.875, 0.5, 0.25, 0.5]]
        )
        for box in items:
            rect = crop_rect(box, random.Random(137))
            self.assertTrue(all(0 <= z <= 640 for z in rect))
            self.assertEqual(rect[2] - rect[0], rect[3] - rect[1])
            self.assertEqual(len(crop_labels([box], rect)), 1)

    def test_label_review(self):
        from dataset import ANNOT

        review = json.loads((ANNOT / "train_review.json").read_text())
        ids = {int(r["id"][2:]) for r, _ in annotations() if r["split"] == "train"}
        changes = review["replace_xyxy_200"]
        self.assertTrue((set(map(int, changes)) | set(review["exclude"])) <= ids)
        self.assertFalse(set(map(int, changes)) & set(review["exclude"]))
        for key in changes:
            self.assertTrue(reviewed([], key, changes))
        with self.assertRaises(ValueError):
            reviewed([], "1", {"1": [[1, 10, 10, 250, 10]]})

    def test_config_weights(self):
        settings, _ = load_config()
        with self.assertRaisesRegex(ValueError, "контрольная сумма"):
            Detector(CONFIG, 1, settings)

    def test_profiles(self):
        _, profiles = load_config()
        low, main, high = [
            select(self.pred, profiles[k])
            for k in ("recall_thresholds", "thresholds", "precision_thresholds")
        ]
        self.assertTrue(len(low) >= len(main) >= len(high))

    def test_vote(self):
        from detector import vote

        x = self.pred.astype(np.float32)
        voted = vote((x[:1], x[:2], x, x[:0]))
        np.testing.assert_allclose(voted[:, 4], [0.6, 0.35, 0.15], atol=1e-6)
        np.testing.assert_allclose(voted[:, :4], self.gt[:, :4], atol=1e-5)

    def test_group_cutoff(self):
        from robust import scores

        rec = {"clean": [("a", self.gt, self.pred), ("b", self.gt, self.pred)]}
        result = scores(rec, {"a": "one", "b": "two"})
        self.assertTrue(all(info["oof_f1"] == 1 for info in result.values()))
        with self.assertRaises(ValueError):
            scores(rec, {"a": "one", "b": "one"})

    def test_train_turn(self):
        from augment import quarter_turn
        from dataset import ANNOT

        x = [(1, 0.1, 0.3, 0.2, 0.4)]
        np.testing.assert_allclose(quarter_turn(x), [(1, 0.3, 0.9, 0.4, 0.2)])
        y = x
        for _ in range(4):
            y = quarter_turn(y)
        np.testing.assert_allclose(x, y)
        changes = json.loads((ANNOT / "train_additions.json").read_text())
        ids = {int(r["id"][2:]) for r, _ in annotations() if r["split"] == "train"}
        self.assertTrue(set(map(int, changes)) <= ids)
        for key in changes:
            self.assertTrue(reviewed([], key, changes))

    def test_manual_review(self):
        from detector import surface_review

        boxes = np.array(
            [[0, 0, 20, 20, 0.05, 1], [0, 0, 20, 20, 0.09, 1], [0, 0, 20, 20, 0.14, 0]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(surface_review(boxes, self.thresholds), boxes[[1]])
        self.assertEqual(len(surface_review(boxes, [0.1] * 3)), 0)
        self.assertEqual(len(surface_review(boxes[2:], self.thresholds)), 0)

    def test_file_names(self):
        from predict import csv_text, source_label
        from pathlib import Path

        a, b = Path("root1"), Path("root2")
        self.assertEqual(source_label(a / "a" / "x.jpg", [a]), "a/x.jpg")
        self.assertNotEqual(
            source_label(a / "x.jpg", [a, b]), source_label(b / "x.jpg", [a, b])
        )
        self.assertEqual(csv_text("=image.jpg"), "'=image.jpg")

    def test_metrics_replay(self):
        from verify_metrics import verify
        from dataset import ROOT

        self.assertEqual(verify(ROOT / "reports"), 96)

    @unittest.skipUnless(MODEL.exists() and CONFIG.exists(), "Нужны обученные веса")
    def test_runtime(self):
        self.assertEqual(
            hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            json.loads(CONFIG.read_text())["sha256"],
        )
        settings, cuts = load_config()
        data = Detector(MODEL, 2, settings).predict(
            Image.new("RGB", (300, 100), "white")
        )
        self.assertEqual(select(data, cuts["thresholds"]).shape[1], 6)
        self.assertTrue(np.all(np.isfinite(data)))


if __name__ == "__main__":
    unittest.main()
