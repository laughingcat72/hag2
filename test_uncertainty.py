"""Проверка bootstrap на небольших искусственных сериях."""

import unittest
from unittest.mock import patch

import numpy as np
from metrics import evaluate
from uncertainty import bootstrap, draws, measure, interval


class UncertaintyTests(unittest.TestCase):
    def test_clusters_are_intact(self):
        groups = ["a", "b", "c", "a", "c", "a"]
        counts = draws(groups, 120, 27)
        np.testing.assert_array_equal(counts, draws(groups, 120, 27))
        np.testing.assert_array_equal(counts[0], np.ones(6))
        np.testing.assert_array_equal(counts[:, 0], counts[:, 3])
        np.testing.assert_array_equal(counts[:, 0], counts[:, 5])
        np.testing.assert_array_equal(counts[:, 2], counts[:, 4])
        self.assertTrue((counts[:, :3].sum(axis=1) == 3).all())
        self.assertTrue((counts.sum(axis=1) != 6).any())

    def test_reject_invalid_design(self):
        for groups, n in [(["a", "b"], 0), (["a", "a"], 50), (["", "b"], 50)]:
            with self.assertRaises(ValueError):
                draws(groups, n, 42)

    def test_cached_matches_reproduce_metrics(self):
        # Повтор кадра A с двумя одинаковыми score должен давать TP, FP,
        # TP, FP. Повтор каждой рамки по отдельности исказил бы AP.
        gt = np.array([[0, 0, 10, 10, 0], [20, 20, 30, 30, 1]], dtype=float)
        pred = np.array(
            [
                [0, 0, 10, 10, 0.8, 0],
                [0, 0, 10, 10, 0.8, 0],
                [21, 21, 30, 30, 0.4, 1],
                [1, 1, 10, 10, 0.9, 2],
            ]
        )
        records = [
            ("a", gt, pred),
            ("b", gt[:0], pred[:1]),
            ("c", np.array([[1, 1, 10, 11, 2]]), pred[-1:]),
            ("d", gt, pred[:0]),
        ]
        weights = np.array(
            [[1, 1, 1, 1], [2, 1, 1, 0], [0, 2, 0, 2], [0, 4, 0, 0], [0, 0, 0, 4]]
        )
        cutoffs = [0.6, 0.5, 0.7]
        result = measure(records, cutoffs, weights)
        for j, counts in enumerate(weights):
            expanded = [row for row, n in zip(records, counts) for _ in range(n)]
            reference = evaluate(expanded, cutoffs)
            for key, series in result.items():
                with self.subTest(draw=j, metric=key):
                    if key.startswith("micro_"):
                        metric = reference["micro"][key.removeprefix("micro_")]
                    else:
                        metric = reference[key]
                    if metric is None:
                        self.assertTrue(np.isnan(series[j]))
                    else:
                        self.assertAlmostEqual(series[j], metric, places=12)

    def test_intervals(self):
        result = interval(
            np.array([0.3, 0.0, 0.75, 0.2]), np.array([True, True, False])
        )
        self.assertEqual(result["valid_replicates"], 2)
        self.assertEqual(result["point"], 0.3)
        self.assertLess(result["ci95"][0], result["ci95"][1])

    def test_no_matches(self):
        result = interval(np.array([np.nan, np.nan]), np.ones(1, dtype=bool))
        self.assertIsNone(result["point"])
        self.assertIsNone(result["ci95"])

    def test_incomplete_draws_are_documented(self):
        labels = [
            (
                {"id": str(c), "group": str(c), "split": "test"},
                [(c, 0.5, 0.5, 0.4, 0.4)],
            )
            for c in range(3)
        ]

        def fake_scores(folder, annotations, weights):
            scores = (weights > 0).mean(axis=1)
            return dict.fromkeys(("map50", "map50_95", "macro_f1_detection"), scores)

        with (
            patch("uncertainty.annotations", return_value=labels),
            patch("uncertainty.read_scores", side_effect=fake_scores),
        ):
            result = bootstrap("test", replicates=100)
        primary = result["metrics"]["map50"]
        complete = result["macro_all_replicates"]["map50"]
        self.assertEqual(primary["ci95"], [1, 1])
        self.assertLess(primary["valid_replicates"], 100)
        self.assertEqual(complete["valid_replicates"], 100)
        self.assertLess(complete["ci95"][0], 1)


if __name__ == "__main__":
    unittest.main()
