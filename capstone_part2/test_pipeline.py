"""Run with python -m unittest discover -s capstone_part2."""

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pipeline

logger = logging.getLogger(__name__)


class PipelineTests(unittest.TestCase):
    def test_course_data(self):
        with self.assertLogs(pipeline.logger, level="INFO"):
            df = pipeline.clean(pipeline.load_csv(pipeline.SOURCE))
        self.assertEqual(df.shape, (48187, 9))
        self.assertFalse(df.duplicated().any())
        self.assertFalse(df.isna().any().any())
        self.assertTrue(df.temp.gt(0).all())
        self.assertTrue(df.rain_1h.between(0, 9000).all())
        self.assertIn("None", df.holiday.values)
        hourly = df.groupby("date_time").traffic_volume.max()
        self.assertEqual(len(hourly), 40575)
        self.assertEqual(hourly.gt(5500).sum(), 6107)
        self.assertAlmostEqual(hourly.mean(), 3290.65047443)

    def test_cleaning_rules(self):
        rows = [
            ["None", 0, 9831, 0, 20, " RAIN ", "Light rain", "2014-01-01 00:00:00", 0],
            ["None", 260, 1, 0, 20, "Rain", "light rain", "2014-01-02 00:00:00", 200],
            ["None", 270, 3, 0, 20, "Rain", "light rain", "2014-01-03 00:00:00", 300],
            ["None", 300, 5, 0, 20, "Rain", "light rain", "2014-02-01 00:00:00", 400],
            ["None", 300, 5, 0, 20, "Rain", "light rain", "invalid", 500],
        ]
        with self.assertLogs(pipeline.logger, level="WARNING"):
            result = pipeline.clean(pd.DataFrame(rows, columns=pipeline.COLUMNS))
        self.assertEqual(len(result), 4)
        self.assertEqual(result.loc[0, ["temp", "rain_1h", "weather_main", "traffic_volume"]].tolist(),
                         [265, 2, "Rain", 0])

    def test_failures_are_logged_without_replacing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "bad.csv"
            dest = Path(folder) / "previous.csv"
            dest.write_text("previous", encoding="utf-8")
            log = Path(folder) / "test.log"
            for contents in (None, "wrong,columns\n1,2", 'a,b\n"unfinished,2'):
                if contents is not None:
                    src.write_text(contents, encoding="utf-8")
                args = ["pipeline.py", "--input", str(src), "--output", str(dest)]
                with patch.object(pipeline, "LOG", log), patch("sys.argv", args), patch("sys.stderr"):
                    self.assertEqual(pipeline.main(), 1)
                self.assertIn("ERROR", log.read_text(encoding="utf-8"))
                self.assertEqual(dest.read_text(encoding="utf-8"), "previous")


if __name__ == "__main__":
    unittest.main()
