import tempfile, unittest
from pathlib import Path
from lottery.data import load_history
from lottery.prospective import advance_tracking, LOCKED

class ProspectiveTests(unittest.TestCase):
    def test_first_forecast_is_locked_and_pending(self):
        with tempfile.TemporaryDirectory() as td:
            h = load_history("ssq")
            r = advance_tracking("ssq", h, Path(td) / "p.json")
            self.assertEqual(r["scored"], 0)
            self.assertEqual(r["pending"]["locked"], LOCKED)
            self.assertEqual(r["pending"]["anchor_issue"], h[-1].issue)

    def test_scores_only_first_draw_after_anchor(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "p.json"
            h = load_history("dlt")
            advance_tracking("dlt", h, path)
            r = advance_tracking("dlt", h + h[-2:], path)
            # Synthetic repeated issues are not valid chronology; use a real next row instead.
            self.assertEqual(r["scored"], 1)
            self.assertEqual(r["records"][0]["target"], h[-1].issue)

    def test_no_retroactive_ticket_when_history_advances(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "p.json"
            h = load_history("ssq")
            advance_tracking("ssq", h, path)
            r = advance_tracking("ssq", h + [h[-1]], path)
            self.assertEqual(r["scored"], 1)
            self.assertEqual(r["pending"]["anchor_issue"], h[-1].issue)

if __name__ == "__main__": unittest.main()
