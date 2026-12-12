import logging
import unittest
from unittest.mock import patch

import pandas as pd

import traffic_app

logger = logging.getLogger(__name__)


class AppTests(unittest.TestCase):
    def test_all_commands(self):
        df = pd.DataFrame({"date_time": pd.to_datetime(["2017-01-06 16:00", "2017-01-07 13:00"]),
                           "hour": [16, 13], "is_weekend": [0, 1], "traffic_volume": [6200, 4000],
                           "temp_c": [-3, -2], "congestion_category": ["Severe", "High"]})
        cases = [(["date", "2017-01-06"], "6,200.00"), (["compare"], "Weekend"),
                 (["peak", "weekend"], "13:00"), (["peak", "weekday"], "16:00")]
        with patch.object(traffic_app.pd, "read_csv", return_value=df), patch("builtins.print") as output:
            for args, expected in cases:
                self.assertEqual(traffic_app.main(args), 0)
                self.assertIn(expected, output.call_args.args[0])
            for args in (["date", "2017-02-30"], ["date", "2015-01-01"], ["peak", "other"], []):
                with self.assertLogs(traffic_app.logger, "ERROR"):
                    self.assertEqual(traffic_app.main(args), 2)
