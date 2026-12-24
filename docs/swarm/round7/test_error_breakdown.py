"""Simple query contrasts with known decompositions. No model or study imports."""

from __future__ import annotations

import math
import unittest

from docs.swarm.round7.error_breakdown import components


def case(pred_sd, centered, pearson):
    # True effects -1 and +1. Predicted effects centered on 2.
    # Each estimator's constant ATE in this example is 3.
    return {
        "true_sd": 1.0,
        "pred_sd": pred_sd,
        "query_mean_error": 2.0,
        "centered_pehe": centered,
        "pehe": math.hypot(2, centered),
        "pearson": pearson,
        "ate": 3.0,
        "query_ate_target": 0.0,
        "flat_pehe": math.sqrt(10),
    }


class ErrorIdentities(unittest.TestCase):
    def test_flat(self):
        answer = components(case(0.0, 1.0, ""))
        self.assertEqual(answer["sd_gap_squared"], 1.0)
        self.assertEqual(answer["misalignment"], 0.0)
        self.assertEqual(answer["mean_shift_squared"], 4.0)

    def test_undispersed(self):
        # Predictions 1.5 and 2.5 are ordered perfectly but too close.
        answer = components(case(0.5, 0.5, 1.0))
        self.assertEqual(answer["sd_gap_squared"], 0.25)
        self.assertEqual(answer["misalignment"], 0.0)

    def test_reversal(self):
        # Predictions 3 and 1 have the right spread and wrong order.
        answer = components(case(1.0, 2.0, -1.0))
        self.assertEqual(answer["sd_gap_squared"], 0.0)
        self.assertEqual(answer["misalignment"], 4.0)

    def test_inconsistent(self):
        row = case(0.5, 0.5, 1.0)
        for k in ("flat_pehe", "pehe", "centered_pehe", "pearson"):
            with self.subTest(column=k), self.assertRaises(ValueError):
                components({**row, k: 0.0})
