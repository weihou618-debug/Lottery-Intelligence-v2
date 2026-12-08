import unittest
from lottery.engine import Draw, validate_draw, number_table, generate_ticket, walk_forward_backtest, tune_strategy
from lottery.data import load_history

class EngineTests(unittest.TestCase):
    def test_bundled_data_loaded(self):
        self.assertGreater(len(load_history("ssq")), 3500)
        self.assertGreater(len(load_history("dlt")), 2900)
    def test_latest_draws_are_current_snapshot(self):
        self.assertEqual(load_history("ssq")[-1].issue, "2026141")
        self.assertEqual(load_history("dlt")[-1].issue, "26140")
    def test_ticket_rules(self):
        for game in ("ssq", "dlt"):
            history = load_history(game)
            ticket = generate_ticket(game, history, seed=7)
            self.assertTrue(validate_draw(game, Draw("test", "", ticket["front"], ticket["back"])))
    def test_frequency_and_gap(self):
        rows = [Draw("1", "", (1, 2, 3, 4, 5, 6), (1,))]
        table = number_table(rows, 6)
        self.assertEqual(table[0]["count"], 1); self.assertEqual(table[0]["gap"], 0)
    def test_walk_forward(self):
        history = load_history("ssq")[-150:]
        result = walk_forward_backtest("ssq", history, window=100)
        self.assertEqual(result["draws"], 50)
        self.assertGreaterEqual(result["random_front_avg"], 0)
    def test_tuning_uses_only_supplied_history(self):
        history = load_history("dlt")[-220:]
        result = tune_strategy("dlt", history, min_history=160, validation_size=60)
        self.assertEqual(result["candidates_tested"], 7)
        self.assertEqual(result["validation_draws"], 60)
        self.assertIn(result["selected"]["window"], (30, 60, 100))
        self.assertIn(result["selected"]["alpha"], (-0.25, 0.0, 0.25))
        self.assertLessEqual(result["stable_candidates"], 6)
    def test_invalid_ticket_rejected(self):
        self.assertFalse(validate_draw("ssq", Draw("x", "", (1,1,2,3,4,5), (1,))))

if __name__ == "__main__": unittest.main()
