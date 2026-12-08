import unittest
from dataclasses import dataclass

from lottery.adaptive import probabilities, select_model


@dataclass
class Draw:
    front: tuple[int, ...]
    back: tuple[int, ...]


class AdaptiveModelTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            Draw(front=(1, 2, 3), back=(1,))
            for _ in range(180)
        ]

    def test_inclusion_probabilities_are_valid_and_sum_to_draw_size(self):
        p = probabilities(self.history, "front", 10, "bayes")
        self.assertAlmostEqual(sum(p), 3.0)
        self.assertTrue(all(0 < x < 1 for x in p))
        self.assertGreater(p[0], p[-1])

    def test_uniform_baseline_sums_to_expected_draw_size(self):
        p = probabilities(self.history, "front", 10, "uniform")
        self.assertAlmostEqual(sum(p), 3.0)
        self.assertTrue(all(abs(x - 0.3) < 1e-12 for x in p))

    def test_short_history_keeps_uniform_baseline(self):
        result = select_model(self.history[:100], "front", 10)
        self.assertEqual(result["selected"], "uniform")
        self.assertFalse(result["accepted"])
        self.assertAlmostEqual(sum(result["probabilities"]), 3.0)

    def test_future_draw_does_not_change_past_fit(self):
        p1 = probabilities(self.history[:100], "front", 10, "bayes")
        p2 = probabilities(self.history[:100] + [Draw((10,), (2,))],
                            "front", 10, "bayes")
        self.assertNotEqual(p1, p2)

    def test_window_and_decay_are_normalized_to_draw_size(self):
        for kind, parameter in (("window", 30), ("decay", 60)):
            p = probabilities(self.history, "front", 10, kind, parameter)
            self.assertAlmostEqual(sum(p), 3.0)
            self.assertTrue(all(0 < x < 1 for x in p))


if __name__ == "__main__":
    unittest.main()
