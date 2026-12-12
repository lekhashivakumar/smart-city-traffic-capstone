"""Train two deployment candidates and monitor the validation winner."""
import logging
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits

from demand import windows
from track_experiments import STORE, digest

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
OUT = HERE / "deployment"
EXPERIMENT = "Hourly API candidates"
LIMIT = 1.25


def assess(actual, predictions, reference):
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("Expected a positive validation MAE")
    error = float(mean_absolute_error(actual, predictions))
    status = "ALERT" if error > reference * LIMIT else "PASS"
    if status == "ALERT":
        logger.warning("MAE %.2f exceeds %.2f", error, reference * LIMIT)
    return dict(hours=len(actual), mae=error, limit=reference * LIMIT,
                change_pct=100 * (error / reference - 1), status=status)


def monitor(dates, actual, predictions, reference):
    rows = []
    months = dates.to_period("M")
    for month in months.unique():
        mask = months == month
        rows.append(dict(period=str(month), scenario="observed",
                         **assess(actual[mask], predictions[mask], reference)))
    # Simulate systematic overprediction on a copy of the final month's predictions.
    mask = months == months.max()
    rows.append(dict(period=str(months.max()), scenario="synthetic +1000",
                     **assess(actual[mask], predictions[mask] + 1000, reference)))
    return pd.DataFrame(rows)


def run():
    dt, x, y, split = windows()
    train, val, test = [split == name for name in ("train", "validation", "test")]
    OUT.mkdir(exist_ok=True)
    STORE.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (STORE / "runs.db").as_posix())
    if not mlflow.get_experiment_by_name(EXPERIMENT):
        mlflow.create_experiment(EXPERIMENT, artifact_location=(STORE / "artifacts/api").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    records = []
    for version, steps, leaves in [("v1", 40, 15), ("v2", 150, 31)]:
        params = dict(max_iter=steps, max_leaf_nodes=leaves, learning_rate=.1,
                      random_state=42, early_stopping=False)
        with mlflow.start_run(run_name="hourly-" + version, tags={"model_version": version}) as run:
            mlflow.log_params(dict(**params, algorithm="HistGradientBoostingRegressor",
                                   lookback=6, horizon=1, train_hours=int(train.sum()),
                                   validation_hours=int(val.sum()), validation_year=2017))
            with threadpool_limits(limits=2):
                model = HistGradientBoostingRegressor(**params).fit(x[train], y[train])
                pred = model.predict(x[val]).clip(min=0)
            metrics = dict(validation_mae=float(mean_absolute_error(y[val], pred)),
                           validation_r2=float(r2_score(y[val], pred)))
            mlflow.log_metrics(metrics)
            path = OUT / (version + ".joblib")
            joblib.dump(model, path, compress=3)
            mlflow.log_artifact(str(path))
            mlflow.log_artifact(__file__)
            records.append(dict(version=version, run_id=run.info.run_id, params=params,
                                sha256=digest(path), **metrics))
            logger.info("%s validation MAE %.2f", version, metrics["validation_mae"])
    winner = min(records, key=lambda row: row["validation_mae"])
    with threadpool_limits(limits=2):
        for row in records:
            model = joblib.load(OUT / (row["version"] + ".joblib"))
            pred = model.predict(x[test]).clip(min=0)
            metrics = dict(test_mae=float(mean_absolute_error(y[test], pred)),
                           test_r2=float(r2_score(y[test], pred)))
            row.update(metrics)
            with mlflow.start_run(run_id=row["run_id"]):
                mlflow.log_metrics(metrics)
                mlflow.set_tag("selected", str(row is winner))
                if row is winner:
                    report = monitor(dt[test], y[test], pred, row["validation_mae"])
                    report.to_csv(OUT / "monitor.csv", index=False)
                    mlflow.log_artifact(str(OUT / "monitor.csv"))
                    mlflow.log_metric("observed_alerts", int((report.query("scenario == 'observed'").status == "ALERT").sum()))
    for row in records:
        saved = mlflow.get_run(row["run_id"])
        if saved.info.status != "FINISHED" or saved.data.metrics["test_mae"] != row["test_mae"]:
            raise RuntimeError("Failed MLflow readback")
    manifest = dict(experiment=EXPERIMENT, selected=winner["version"], versions=records,
                    test_hours=int(test.sum()), threshold_multiplier=LIMIT)
    (OUT / "versions.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")
    logger.info("Selected %s for local API", winner["version"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
