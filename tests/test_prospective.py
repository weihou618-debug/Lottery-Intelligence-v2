import tempfile, unittest
from pathlib import Path
from lottery.data import load_history
from lottery.engine import Draw
from lottery.prospective import advance_tracking, LOCKED

class ProspectiveTests(unittest.TestCase):
    def test_first_forecast_is_locked_and_pending(self):
        with tempfile.TemporaryDirectory() as td:
            h = load_history('ssq')
            r = advance_tracking('ssq', h, Path(td) / 'p.json')
            self.assertEqual(r['scored'], 0)
            self.assertEqual(r['pending']['locked'], LOCKED)
            self.assertEqual(r['pending']['anchor_issue'], h[-1].issue)

    def test_scores_first_new_draw_and_registers_next(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'p.json'
            h = load_history('dlt')
            advance_tracking('dlt', h, path)
            new = Draw('ZZZZZ', '2099-01-01', h[-1].front, h[-1].back)
            r = advance_tracking('dlt', h + [new], path)
            self.assertEqual(r['scored'], 1)
            self.assertEqual(r['records'][0]['target'], new.issue)
            self.assertEqual(r['pending']['anchor_issue'], new.issue)

    def test_does_not_rewrite_existing_pending_ticket(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'p.json'
            h = load_history('ssq')
            first = advance_tracking('ssq', h, path)['pending']['ticket']
            again = advance_tracking('ssq', h, path)['pending']['ticket']
            self.assertEqual(first, again)

if __name__ == '__main__': unittest.main()
