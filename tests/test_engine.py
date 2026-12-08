import unittest
from lottery.engine import Draw, validate_draw, number_table, generate_ticket, walk_forward_backtest
from lottery.data import load_history

class EngineTests(unittest.TestCase):
    def test_bundled_data_loaded(self):
        self.assertGreater(len(load_history("ssq")), 3000)
        self.assertGreater(len(load_history("dlt")), 2500)
    def test_ticket_rules(self):
        for game in ("ssq", "dlt"):
            history = load_history(game)
            ticket = generate_ticket(game, history, seed=7)
            self.assertTrue(validate_draw(game, Draw("test", "", ticket["front"], ticket["back"])))
    def test_frequency_and_gap(self):
        rows = [Draw("1", "", (1, 2, 3, 4, 5, 6), (1,))]
        table = number_table(rows, 6)
        self.assertEqual(table[0]["count"], 1)
        self.assertEqual(table[0]["gap"], 0)
    def test_walk_forward_uses_prior_history(self):
        history = load_history("ssq")[-150:]
        result = walk_forward_backtest("ssq", history, window=100)
        self.assertEqual(result["draws"], 50)
        self.assertGreaterEqual(result["random_front_avg"], 0)

if __name__ == "__main__": unittest.main()
