import unittest

from lottery.data import load_history
from research.compare_methods import METHODS, compare_methods


class FixedMethodComparisonTests(unittest.TestCase):
    def test_all_methods_use_same_targets_and_are_reproducible(self):
        draws = load_history("ssq")[-205:]
        a = compare_methods("ssq", draws, test_draws=2, max_training=200, seed=123)
        b = compare_methods("ssq", draws, test_draws=2, max_training=200, seed=123)
        self.assertEqual(a, b)
        self.assertEqual(set(a["summary"]["methods"]), set(METHODS))
        self.assertEqual(len(a["rows"]), 2 * len(METHODS))

    def test_target_never_enters_its_training_history(self):
        draws = load_history("dlt")[-205:]
        result = compare_methods("dlt", draws, test_draws=2, max_training=200, seed=456)
        for row in result["rows"]:
            self.assertNotEqual(row["target_issue"], row["training_end_issue"])
            self.assertEqual(row["training_draws"], 200)
            self.assertIn(row["method"], METHODS)

    def test_only_three_predeclared_simple_methods(self):
        self.assertEqual(set(METHODS), {"uniform", "recent_hot", "recent_cold"})
        self.assertEqual(METHODS["uniform"]["alpha"], 0.0)


if __name__ == "__main__":
    unittest.main()
