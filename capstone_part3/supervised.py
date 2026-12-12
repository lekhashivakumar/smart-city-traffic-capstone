"""Supervised traffic estimates using contemporaneous weather and calendar inputs."""
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, mean_absolute_error, r2_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "processed"
SEVERE = ["Thunderstorm", "Squall", "Snow"]


def prepare():
    df = pd.read_csv(DATA / "traffic_features.csv", parse_dates=["date_time"])
    df = df.sort_values("date_time").set_index("date_time")
    if not df.index.is_unique:
        raise ValueError("Expected one observation per hour")
    obs = pd.read_csv(DATA / "traffic_clean.csv", usecols=["date_time", "holiday"],
                      parse_dates=["date_time"], keep_default_na=False)
    holidays = obs.loc[~obs.holiday.isin(["None", ""]), "date_time"].dt.normalize()
    df["holiday_flag"] = df.index.normalize().isin(holidays).astype(int)
    angle = 2 * np.pi * df.day_of_week / 7
    df["weekday_sin"] = np.sin(angle)
    df["weekday_cos"] = np.cos(angle)
    weather = [c for c in df if c.startswith("weather_")]
    cols = ["hour", "day_of_week", "is_weekend", "holiday_flag", "hour_sin",
            "hour_cos", "weekday_sin", "weekday_cos", "is_low_visibility"] + weather
    train = df.index < "2018-01-01"
    cuts = df.loc[train, "traffic_volume"].quantile([.25, .50, .75]).tolist()
    df["congestion_category"] = pd.cut(df.traffic_volume, [-np.inf, *cuts, np.inf],
                                       labels=["Low", "Medium", "High", "Severe"])
    adverse = df[["weather_" + w for w in SEVERE]].any(axis=1) | df.is_low_visibility.eq(1)
    df["high_risk"] = (df.congestion_category.isin(["High", "Severe"]) & adverse).astype(int)
    logger.info("Loaded %d training and %d test hours", train.sum(), (~train).sum())
    return df, cols, train, cuts


def evaluate(df, cols, train, cuts):
    x = df[cols]
    models = {
        "ridge": ("traffic_volume", make_pipeline(StandardScaler(), Ridge())),
        "boost_volume": ("traffic_volume", HistGradientBoostingRegressor(random_state=42, early_stopping=False)),
        "logistic": ("high_risk", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        "boost_proxy": ("high_risk", HistGradientBoostingClassifier(random_state=42, early_stopping=False)),
    }
    folder = HERE / "models"
    folder.mkdir(exist_ok=True)
    scores = {}
    for name, (target, model) in models.items():
        model.fit(x.loc[train], df.loc[train, target])
        actual = df.loc[~train, target]
        test = x.loc[~train]
        pred = model.predict(test)
        if target == "traffic_volume":
            scores[name] = dict(MAE=mean_absolute_error(actual, pred), R2=r2_score(actual, pred))
        else:
            scores[name] = dict(accuracy=accuracy_score(actual, pred),
                                precision=precision_score(actual, pred, zero_division=0),
                                recall=recall_score(actual, pred), F1=f1_score(actual, pred),
                                ROC_AUC=roc_auc_score(actual, model.predict_proba(test)[:, 1]))
        joblib.dump(dict(model=model, features=cols, quartiles=cuts, target=target,
                         severe_weather=SEVERE, version="1.0"), folder / (name + ".joblib"), compress=3)
        logger.info("Saved %s", name)
    results = pd.DataFrame.from_dict(scores, orient="index")
    results.to_csv(HERE / "metrics.csv", index_label="model")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    evaluate(*prepare())
