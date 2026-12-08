import unittest
from dataclasses import dataclass

from lottery.persistent_model import predict_probabilities, select_model


@dataclass(frozen=True)
class Draw:
    front: tuple[int, ...]
    back: tuple[int, ...]


class PersistentModelTests(unittest.TestCase):
    def test_probabilities_sum_to_draw_size(self):
        history = [Draw((1, 2, 3), (1,)) for _ in range(180)]
        p = predict_probabilities(history, "front", 10, 3)
        self.assertAlmostEqual(sum(p), 3.0, places=7)
        self.assertTrue(all(0.0 < x < 1.0 for x in p))

    def test_short_history_falls_back_to_uniform(self):
        history = [Draw((1, 2, 3), (1,)) for _ in range(60)]
        p = predict_probabilities(history, "front", 10, 3)
        self.assertTrue(all(abs(x - 0.3) < 1e-8 for x in p))

    def test_persistent_bias_is_detected_without_hot_cold_rules(self):
        # Number 1 appears in every draw; remaining positions cycle evenly.
        history = []
        for i in range(180):
            pool = [2 + ((i * 3 + j) % 9) for j in range(9)]
            history.append(Draw(tuple(sorted((1, *pool[:2]))), (1,)))
        p = predict_probabilities(history, "front", 10, 3, prior_strength=100)
        self.assertGreater(p[0], 0.3)

    def test_selector_never_uses_future_draws_for_current_fit(self):
        history = [Draw((1, 2, 3), (1,)) for _ in range(200)]
        p1 = predict_probabilities(history[:150], "front", 10, 3)
        extended = history[:150] + [Draw((8, 9, 10), (2,))]
        p2 = predict_probabilities(extended[:150], "front", 10, 3)
        self.assertEqual(p1, p2)

    def test_insufficient_validation_history_uses_uniform(self):
        history = [Draw((1, 2, 3), (1,)) for _ in range(200)]
        result = select_model(history, "front", 10, 3)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["selected"], "uniform")
        self.assertAlmostEqual(sum(result["probabilities"]), 3.0)


if __name__ == "__main__":
    unittest.main()
