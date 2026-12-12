import logging
import unittest

import numpy as np
import pandas as pd

from feature_engineering import build_features

logger = logging.getLogger(__name__)


class FeatureTests(unittest.TestCase):
    def test_hourly_aggregation_and_boundaries(self):
        data = pd.DataFrame({
            "date_time": pd.to_datetime(["2017-01-06 23:00"] * 2 +
                                        [f"2017-01-07 0{i}:00" for i in range(4)]),
            "weather_main": ["Fog", "Rain", "Clouds", "Clear", "Clear", "Clear"],
            "temp": [270, 272, 280, 285, 290, 299], "traffic_volume": [1, 1, 2, 3, 4, 5],
            "rain_1h": 0, "snow_1h": 0, "clouds_all": 20,
        })
        h = build_features(data)
        self.assertEqual(h.congestion_category.tolist(), ["Low", "Low", "Medium", "High", "Severe"])
        self.assertEqual(h.is_weekend.tolist(), [0, 1, 1, 1, 1])
        self.assertEqual(h.loc[0, ["temp", "weather_Fog", "weather_Rain", "is_low_visibility"]].tolist(),
                         [271, 1, 1, 1])
        np.testing.assert_allclose(h.hour_sin**2 + h.hour_cos**2, 1)
        self.assertTrue(h.clouds_all_z.eq(0).all())
        self.assertAlmostEqual(h.temp_c_z.std(ddof=0), 1)
