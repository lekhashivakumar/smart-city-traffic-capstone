"""Transform cleaned weather observations into one feature row per hour."""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
LEVELS = ["Low", "Medium", "High", "Severe"]


def build_features(clean):
    logger.info("Before feature engineering: %d rows, %d columns", *clean.shape)
    flags = pd.get_dummies(clean["weather_main"], prefix="weather", dtype="int8")
    flags["is_low_visibility"] = clean.weather_main.isin(["Mist", "Fog", "Haze", "Smoke"]).astype(int)
    flags["is_raining"] = ((clean.rain_1h > 0) | clean.weather_main.isin(["Rain", "Drizzle"])).astype(int)
    grouped = clean.groupby("date_time", sort=True)
    hourly = grouped.agg(traffic_volume=("traffic_volume", "max"), temp=("temp", "mean"),
                         clouds_all=("clouds_all", "mean"), rain_1h=("rain_1h", "max"),
                         snow_1h=("snow_1h", "max"))
    hourly = hourly.join(flags.groupby(clean.date_time).max()).reset_index()
    logger.info("Combined weather labels for %d distinct timestamps", len(hourly))
    dt = hourly.date_time.dt
    hourly["hour"] = dt.hour
    hourly["day_of_week"] = dt.dayofweek
    hourly["is_weekend"] = (dt.dayofweek >= 5).astype(int)
    angle = 2 * np.pi * dt.hour / 24
    hourly["hour_sin"] = np.sin(angle)
    hourly["hour_cos"] = np.cos(angle)
    hourly["temp_c"] = hourly.temp - 273.15
    for name in ("temp_c", "clouds_all"):
        series = hourly[name]
        mean, std = series.mean(), series.std(ddof=0)
        logger.debug("%s mean=%.6f population std=%.6f", name, mean, std)
        hourly[name + "_z"] = (series - mean) / std if std else 0.0
    v = hourly.traffic_volume
    q1, q2, q3 = v.quantile([.25, .50, .75])
    logger.debug("Volume quartiles: %g, %g, %g", q1, q2, q3)
    hourly["congestion_category"] = np.select(
        [v <= q1, v <= q2, v <= q3], LEVELS[:3], default=LEVELS[3])
    logger.info("After feature engineering: %d rows, %d columns", *hourly.shape)
    return hourly
