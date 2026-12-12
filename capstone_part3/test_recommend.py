"""Check departure constraints, fallback handling and historical evaluation."""
import unittest
import pandas as pd
import recommend as r


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history, cls.test = r.profiles()

    def test_split_and_ranking(self):
        self.assertLess(self.history.index.max(), self.test.index.min())
        scores, text = r.recommend(self.history, "weekday", 6, 12)
        self.assertEqual(set(scores.hour), set(range(6, 12)))
        self.assertTrue(scores.estimated.is_monotonic_increasing)
        self.assertIn("10:00 to 11:00", text)

    def test_weather_and_midnight(self):
        rows = r.select(self.history, "weekend", "rain", 23, 24)
        self.assertTrue(rows.weather.eq("Rain/drizzle").all())
        self.assertTrue(rows.is_weekend.eq(1).all())
        _, text = r.recommend(self.history, "weekend", 23, 24, "rain")
        self.assertIn("23:00 to 24:00", text)
        self.assertIn("Only one", text)

    def test_invalid(self):
        for args in [("weekday", 6, 6), ("weekday", 22, 2), ("weekend", -1, 24),
                     ("weekday", 6, 25), ("weekend", 6, 8, "unknown"), ("unknown", 1, 4)]:
            with self.assertRaises(ValueError):
                r.recommend(self.history, *args)

    def test_sparse_and_tie(self):
        data = pd.DataFrame(dict(hour=[8]*15+[7]*15+[9]*14, estimate=100,
                                 traffic_volume=110, day_type="Weekday"))
        with self.assertLogs(r.logger, level="WARNING"):
            ranked, _ = r.recommend(data, "weekday", 7, 10)
            self.assertEqual(ranked.hour.tolist(), [7, 8])
            with self.assertRaises(ValueError):
                r.recommend(data, "weekday", 9, 10)


if __name__ == "__main__":
    unittest.main()
