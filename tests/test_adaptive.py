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

    def test_probabilities_are_normalized_and_positive(self):
        p = probabilities(self.history, "front", 10, "bayes")
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertTrue(all(x > 0 for x in p))
        self.assertGreater(p[0], p[-1])

    def test_short_history_keeps_uniform_baseline(self):
        result = select_model(self.history[:100], "front", 10)
        self.assertEqual(result["selected"], "uniform")
        self.assertFalse(result["accepted"])
        self.assertAlmostEqual(sum(result["probabilities"]), 1.0)

    def test_no_future_data_is_required_for_probability_fit(self):
        p1 = probabilities(self.history[:100], "front", 10, "bayes")
        p2 = probabilities(self.history[:100] + [Draw((10,), (2,))],
                            "front", 10, "bayes")
        self.assertNotEqual(p1, p2)

    def test_unknown_numbers_do_not_break_normalization(self):
        p = probabilities(self.history, "front", 10, "window", 30)
        self.assertAlmostEqual(sum(p), 1.0)


if __name__ == "__main__":
    unittest.main()
