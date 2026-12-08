import tempfile, unittest
from pathlib import Path
from lottery.data import load_history
from lottery.engine import Draw
from lottery.prospective import advance_tracking, VERSION

class ProspectiveTests(unittest.TestCase):
    def test_first_forecast_locks_model_and_random_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            h = load_history('ssq')
            r = advance_tracking('ssq', h, Path(td) / 'p.json')
            self.assertEqual(r['scored'], 0)
            p = r['pending']
            self.assertEqual(p['version'], VERSION)
            self.assertIn('alpha', p['locked_parameters'])
            self.assertIn('window', p['locked_parameters'])
            self.assertEqual(set(p['model_ticket']), {'front', 'back'})
            self.assertEqual(set(p['random_ticket']), {'front', 'back'})
            self.assertEqual(p['ticket'], p['model_ticket'])

    def test_scores_both_tickets_on_first_new_draw_and_registers_next(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'p.json'
            h = load_history('dlt')
            advance_tracking('dlt', h, path)
            new = Draw('ZZZZZ', '2099-01-01', h[-1].front, h[-1].back)
            r = advance_tracking('dlt', h + [new], path)
            self.assertEqual(r['scored'], 1)
            self.assertEqual(r['records'][0]['target'], new.issue)
            self.assertIn('model_hits', r['records'][0])
            self.assertIn('random_hits', r['records'][0])
            self.assertEqual(r['pending']['anchor_issue'], new.issue)

    def test_does_not_rewrite_existing_pending_tickets(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'p.json'
            h = load_history('ssq')
            first = advance_tracking('ssq', h, path)['pending']
            again = advance_tracking('ssq', h, path)['pending']
            self.assertEqual(first['model_ticket'], again['model_ticket'])
            self.assertEqual(first['random_ticket'], again['random_ticket'])
            self.assertEqual(first['locked_parameters'], again['locked_parameters'])

if __name__ == '__main__':
    unittest.main()
