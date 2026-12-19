"""Проверка второго прохода в демо без загрузки весов."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from demo import inspect_boxes, tile_predictions, tile_rects, tile_reviews
from detector import load_config


class CorrosionReviewTests(unittest.TestCase):
    def setUp(self):
        _, self.profiles = load_config()
        self.image = Image.new("RGB", (480, 320))
        self.seed = [300, 180, 460, 260, 0.12, 0]

    def inspect(self, *rows):
        raw = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        boxes, hint, extra = inspect_boxes(None, self.image, raw, self.profiles)
        self.assertEqual(extra, [])
        return boxes, hint

    @patch("demo.tile_predictions")
    @patch("demo.predict_corrosion")
    def test_skip(self, predict, tiles):
        for rows in ([], [[0, 0, 80, 90, 0.02, 0]], [[0, 0, 80, 90, 0.14, 1]]):
            boxes, hint = self.inspect(*rows)
            self.assertEqual(len(boxes), 0)
            self.assertIsNone(hint)
        keep = [10, 5, 120, 70, 0.8, 2]
        boxes, hint = self.inspect(self.seed, keep)
        np.testing.assert_allclose(boxes, [keep])
        self.assertIsNone(hint)
        predict.assert_not_called()
        tiles.assert_not_called()

    @patch("demo.tile_predictions", new=lambda *args: [])
    @patch("demo.predict_corrosion")
    def test_original_coordinates_and_scores(self, predict):
        predict.return_value = np.array(
            [[1, 1, 18, 19, 0.9, 0], [30, 65, 170, 135, 0.32, 0]], np.float32
        )
        boxes, hint = self.inspect([10, 5, 120, 70, 0.06, 0], self.seed)
        predict.assert_called_once()
        self.assertEqual(predict.call_args.args[1].size, (200, 200))
        self.assertEqual(len(boxes), 0)
        self.assertEqual(hint["bbox_xyxy"], [310, 185, 450, 255])
        self.assertEqual(hint["confidence"], 0.32)
        self.assertEqual(hint["full_confidence"], 0.12)
        self.assertEqual(hint["severity"], "medium")

    @patch("demo.tile_predictions", new=lambda *args: [])
    @patch("demo.predict_corrosion")
    def test_no_repeat_or_wrong_location(self, predict):
        for rows in ([], [[30, 65, 170, 135, 0.18, 0]], [[0, 0, 18, 20, 0.8, 0]]):
            predict.return_value = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
            boxes, hint = self.inspect(self.seed)
            self.assertEqual(len(boxes), 0)
            self.assertIsNone(hint)


class TileReviewTests(unittest.TestCase):
    def setUp(self):
        self.size = (480, 320)
        self.a = np.array([[122, 210, 165, 236, 0.40, 0]], np.float32)
        self.b = np.array([[123, 209, 166, 237, 0.31, 0]], np.float32)
        self.c = np.array([[9, 245, 228, 294, 0.28, 0]], np.float32)

    def test_grid(self):
        for size in (self.size, (320, 480), (640, 640), (12000, 50), (1, 2)):
            w, h = size
            seen = np.zeros((h, w), bool)
            rects = list(tile_rects(size))
            self.assertEqual(len(rects), len(set(rects)))
            self.assertLessEqual(len(rects), 28)
            for x, y, u, v in rects:
                self.assertTrue(0 <= x < u <= w and 0 <= y < v <= h)
                seen[y:v, x:u] = True
            self.assertTrue(seen.all())

    def test_distinct_tiles_and_matching_boxes_required(self):
        for groups in ([], [np.vstack([self.a, self.b])], [self.a, self.c]):
            self.assertEqual(tile_reviews(groups, self.size, None), [])
        hints = tile_reviews([self.b, self.a, self.b], self.size, self.c[0])
        self.assertEqual(len(hints), 1)
        self.assertEqual(hints[0]["bbox_xyxy"], [122, 210, 165, 236])
        self.assertEqual(hints[0]["confidence"], 0.40)
        self.assertEqual(hints[0]["second_confidence"], 0.31)
        self.assertNotIn("full_confidence", hints[0])
        self.assertEqual(hints[0]["severity"], "low")

    def test_nested_duplicate_of_primary(self):
        part = np.array([[25, 250, 90, 280, 0.8, 0]], np.float32)
        groups = [np.vstack([self.a, part]), np.vstack([self.b, part])]
        self.assertEqual(len(tile_reviews(groups, self.size, None)), 2)
        self.assertEqual(len(tile_reviews(groups, self.size, self.c[0])), 1)

    @patch("demo.predict_corrosion")
    @patch("demo.detect_view")
    def test_screen_then_verify_in_original_coordinates(self, direct, predict):
        image = Image.new("RGB", self.size)
        local = np.array([[2, 3, 10, 11, 0.3, 0], [1, 1, 8, 8, 0.18, 0]], np.float32)
        direct.return_value = predict.return_value = local
        model = Mock(models={"fine": object()})
        _, profiles = load_config()
        groups = list(tile_predictions(model, image, profiles["thresholds"]))
        self.assertEqual(direct.call_count, len(list(tile_rects(image.size))))
        self.assertEqual(predict.call_count, 4)
        self.assertEqual(len(groups), 4)
        for boxes, (x, y, _, _) in zip(groups, tile_rects(image.size)):
            self.assertEqual(len(boxes), 1)
            np.testing.assert_array_equal(boxes[0, :4], [x + 2, y + 3, x + 10, y + 11])
