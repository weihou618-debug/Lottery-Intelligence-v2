import unittest
from dataclasses import dataclass

from lottery.calendar_features import extract_calendar_features
from lottery.calendar_model import select_calendar_model, predict_selected


@dataclass(frozen=True)
class Draw:
    issue: str
    date: str
    front: tuple[int, ...]
    back: tuple[int, ...]


class CalendarFeatureTests(unittest.TestCase):
    def test_lunar_and_ganzhi_fields_exist(self):
        f = extract_calendar_features("2024-02-10")
        self.assertEqual(f["lunar_month"], "1")
        self.assertEqual(f["lunar_day"], "1")
        self.assertTrue(f["year_ganzhi"])
        self.assertTrue(f["month_ganzhi"])
        self.assertTrue(f["day_ganzhi"])
        self.assertEqual(f["year_zodiac"], "龙")
        self.assertEqual(f["day_element"] in ("木", "火", "土", "金", "水"), True)

    def test_invalid_date_rejected(self):
        with self.assertRaises(ValueError):
            extract_calendar_features("not-a-date")

    def test_calendar_selector_falls_back_when_history_short(self):
        draws = [Draw(str(i), "2024-01-01", (1, 2, 3), (1,))
                 for i in range(100)]
        features = [extract_calendar_features(d.date) for d in draws]
        result = select_calendar_model(draws, features, "front", 10, 3)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["selected"], "uniform")

    def test_uniform_fallback_probabilities_sum_correctly(self):
        draws = [Draw(str(i), "2024-01-01", (1, 2, 3), (1,))
                 for i in range(100)]
        features = [extract_calendar_features(d.date) for d in draws]
        selection = {"accepted": False}
        q = predict_selected(draws, features, features[-1], selection,
                             "front", 10, 3)
        self.assertAlmostEqual(sum(q), 3.0, places=7)


if __name__ == "__main__":
    unittest.main()
