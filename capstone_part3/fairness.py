"""Evaluate forecast reliability and proxy errors across observed conditions."""
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from demand import windows
from traffic_api import model, version
from unsupervised import conditions

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent


def evaluate():
    frame, train, _ = conditions()
    test = frame.loc[~train].copy()
    dates, inputs, counts, split = windows()
    mask = split == "test"
    np.testing.assert_array_equal(test.loc[dates[mask], "traffic_volume"], counts[mask])
    proxy = joblib.load(HERE / "models/boost_proxy.joblib")
    with threadpool_limits(limits=2):
        predicted = model.predict(inputs[mask]).clip(min=0)
        test["flag"] = proxy["model"].predict(test[proxy["features"]])
    test["error"] = pd.Series(predicted, index=dates[mask]) - test.traffic_volume
    logger.info("Auditing API %s and proxy classifier on %d observed hours", version, len(test))
    logger.warning("%d observed hours lack forecast history", test.error.isna().sum())
    return test


def summary(frame):
    err = frame.error.dropna()
    total = frame.loc[err.index, "traffic_volume"].sum()
    actual = frame.high_risk.eq(1)
    positive = frame.flag.eq(1)
    missed = (actual & ~positive).sum()
    false = (~actual & positive).sum()
    return dict(observed=len(frame), eligible=len(err), excluded=len(frame)-len(err),
                mae=err.abs().mean(), wape=err.abs().sum()/total if total else np.nan, signed_error=err.mean(), p90_abs=err.abs().quantile(.9),
                proxy_positives=actual.sum(), missed=missed, false_flags=false,
                miss_rate=missed/actual.sum() if actual.any() else np.nan,
                false_flag_rate=false/(~actual).sum() if (~actual).any() else np.nan)


def run():
    test = evaluate()
    rows = [dict(dimension="overall", group="All", **summary(test))]
    for key in ("day_type", "weather", "period", "holiday_flag"):
        for label, part in test.groupby(key, observed=True):
            rows.append(dict(dimension=key, group=str(label), **summary(part)))
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "fairness_metrics.csv", index=False, float_format="%.6f")
    logger.info("Saved %d audit rows", len(result))
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
