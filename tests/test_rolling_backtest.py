import unittest

from lottery.data import load_history
from research.rolling_backtest import run_backtest


class StrictRollingBacktestTests(unittest.TestCase):
    def test_each_target_is_after_training_cutoff(self):
        draws = load_history("ssq")[-205:]
        result = run_backtest("ssq", draws, test_draws=2, max_training=200,
                              validation_size=30, seed=123)
        self.assertEqual(len(result["rows"]), 2)
        for row in result["rows"]:
            self.assertNotEqual(row["target_issue"], row["training_end_issue"])
            self.assertEqual(row["training_draws"], 200)
            self.assertGreaterEqual(row["candidates_tested"], 1)
            self.assertTrue(row["model_front"])
            self.assertTrue(row["random_front"])

    def test_reproducible(self):
        draws = load_history("dlt")[-205:]
        a = run_backtest("dlt", draws, test_draws=2, max_training=200,
                         validation_size=30, seed=456)
        b = run_backtest("dlt", draws, test_draws=2, max_training=200,
                         validation_size=30, seed=456)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
