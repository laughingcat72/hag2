"""Проверка второго прохода в демо без загрузки весов."""

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from demo import inspect_boxes
from detector import load_config


class CorrosionReviewTests(unittest.TestCase):
    def setUp(self):
        _, self.profiles = load_config()
        self.image = Image.new("RGB", (480, 320))
        self.seed = [300, 180, 460, 260, 0.12, 0]

    def inspect(self, *rows):
        raw = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        return inspect_boxes(None, self.image, raw, self.profiles)

    @patch("demo.predict_corrosion")
    def test_skip(self, predict):
        for rows in ([], [[0, 0, 80, 90, 0.02, 0]], [[0, 0, 80, 90, 0.14, 1]]):
            boxes, hint = self.inspect(*rows)
            self.assertEqual(len(boxes), 0)
            self.assertIsNone(hint)
        keep = [10, 5, 120, 70, 0.8, 2]
        boxes, hint = self.inspect(self.seed, keep)
        np.testing.assert_allclose(boxes, [keep])
        self.assertIsNone(hint)
        predict.assert_not_called()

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

    @patch("demo.predict_corrosion")
    def test_no_repeat_or_wrong_location(self, predict):
        for rows in ([], [[30, 65, 170, 135, 0.18, 0]], [[0, 0, 18, 20, 0.8, 0]]):
            predict.return_value = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
            boxes, hint = self.inspect(self.seed)
            self.assertEqual(len(boxes), 0)
            self.assertIsNone(hint)
