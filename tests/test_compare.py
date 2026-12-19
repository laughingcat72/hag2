import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from compare import benchmark, calibrate
from dataset import ROOT
from verify_metrics import check


class ComparisonTests(unittest.TestCase):
    def test_test_id_rejected_before_calibration(self):
        with self.assertRaises(ValueError):
            calibrate(None, [("test", None, [])], {"val": "group"})

    @patch("compare.read_image", return_value=Image.new("RGB", (100, 100)))
    def test_ap_before_threshold_and_warmup_excluded(self, _read_image):
        rows = [("frame", None, [(0, 0.5, 0.5, 0.2, 0.2)])]
        net = Mock()
        net.predict.return_value = np.array([[40, 40, 60, 60, 0.2, 0]], np.float32)
        with patch("compare.perf_counter_ns", side_effect=[0, 5_000_000]):
            result = benchmark({"base": net}, {"base": [0.3] * 3}, rows)["base"]
        self.assertEqual(net.predict.call_count, 2)
        self.assertEqual(result["p50_ms"], 5)
        metrics = result["metrics"]
        self.assertEqual(metrics["n_images"], 1)
        self.assertEqual(metrics["classes"]["corrosion"]["ap50"], 1.0)
        self.assertEqual(metrics["micro"]["fn"], 1)

    def test_published_comparison(self):
        reports = ROOT / "reports"
        summary = json.loads((reports / "comparison.json").read_text(encoding="utf-8"))
        reference = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
        results = summary["results"]
        self.assertEqual(set(results), {"base", "fine", "dense", "nano", "v4"})
        check(results["v4"]["metrics"], reference["test"]["clean"])
        for row in results.values():
            self.assertEqual(row["metrics"]["n_images"], 96)
            self.assertEqual(row["metrics"]["n_gt"], 92)
            self.assertGreater(row["p50_ms"], 0)
            self.assertGreaterEqual(row["p90_ms"], row["p50_ms"])


if __name__ == "__main__":
    unittest.main()
