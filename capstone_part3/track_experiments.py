"""Import completed experiments into a local MLflow store and export verified runs."""
import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from mlflow import MlflowClient

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
STORE = HERE.parent / "data/processed/mlflow"
EXPORT = HERE / "mlflow_runs.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experiments():
    metrics = pd.read_csv(HERE / "metrics.csv", index_col="model")
    for name, row in metrics.iterrows():
        proxy = name in ("logistic", "boost_proxy")
        group = "Proxy classification" if proxy else "Same-hour volume"
        params = dict(train_end=2017, test_year=2018, test_hours=6533,
                      target="weather_volume_proxy" if proxy else "vehicles",
                      algorithm=name, input_set="calendar_holiday_weather")
        if name.startswith("boost"):
            params.update(seed=42, early_stopping=False, max_iter=100)
        elif proxy:
            params.update(max_iter=1000, scaler="StandardScaler")
        else:
            params.update(alpha=1.0, scaler="StandardScaler")
        yield group, name, params, row.dropna().to_dict(), [
            f"models/{name}.joblib", "supervised.py", "metrics.csv"]

    selection = pd.read_csv(HERE / "cluster_selection.csv")
    best = selection.loc[selection.silhouette.idxmax()]
    yield "Traffic conditions", "kmeans", dict(k=int(best.k), seed=42, n_init=10,
        sample_hours=2500, train_end=2017), dict(silhouette=best.silhouette, inertia=best.inertia), [
        "models/traffic_clusters.joblib", "unsupervised.py", "cluster_selection.csv",
        "cluster_profiles.csv", "congestion_rules.csv"]

    history = pd.read_csv(HERE / "lstm_history.csv")
    for name, row in pd.read_csv(HERE / "lstm_metrics.csv", index_col="model").iterrows():
        files = ["demand.py", "lstm_metrics.csv", "lstm_predictions.csv"]
        params = dict(horizon_hours=1, test_hours=6461, test_year=2018, algorithm=name)
        if name == "lstm":
            params.update(train_end=2016, validation_year=2017, seed=42, lookback=6,
                          hidden_size=24, learning_rate=.006, batch_size=256,
                          selected_epoch=int(history.loc[history.validation_mae.idxmin(), "epoch"]))
            files.extend(["models/demand_lstm.pt", "lstm_history.csv", "lstm_shap.csv"])
        else:
            params.update(lookback=1)
        yield "Next-hour forecast", name, params, row.to_dict(), files


def track():
    STORE.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri="sqlite:///" + (STORE / "runs.db").as_posix())
    records = []
    for group, name, params, scores, files in experiments():
        exp = client.get_experiment_by_name(group)
        eid = exp.experiment_id if exp else client.create_experiment(
            group, artifact_location=(STORE / "artifacts" / group.replace(" ", "_")).as_uri())
        hashes = {f: digest(HERE / f) for f in files}
        key = hashlib.sha256(json.dumps([name, params, scores, hashes], sort_keys=True).encode()).hexdigest()
        runs = client.search_runs([eid], "tags.snapshot = '" + key + "' AND attributes.status = 'FINISHED'")
        if runs:
            run_id = runs[0].info.run_id
            logger.info("Reusing %s", name)
        else:
            run_id = client.create_run(eid, run_name=name, tags=dict(
                snapshot=key, origin="historical import", model_version="1.0")).info.run_id
            try:
                for param, value in params.items():
                    client.log_param(run_id, param, value)
                for metric, value in scores.items():
                    client.log_metric(run_id, metric, float(value))
                if name == "lstm":
                    for step, value in pd.read_csv(HERE / "lstm_history.csv").itertuples(index=False):
                        client.log_metric(run_id, "validation_mae", value, step=int(step))
                for f in files:
                    client.log_artifact(run_id, str(HERE / f))
                client.set_terminated(run_id)
            except Exception:
                client.set_terminated(run_id, status="FAILED")
                logger.exception("Import failed for %s", name)
                raise
        saved = client.get_run(run_id)
        if saved.info.status != "FINISHED" or any(saved.data.metrics[k] != v for k, v in scores.items()):
            raise ValueError("MLflow metric mismatch for " + name)
        with TemporaryDirectory(dir=STORE) as temp:
            for f, expected in hashes.items():
                copy = client.download_artifacts(run_id, Path(f).name, temp)
                if digest(Path(copy)) != expected:
                    raise ValueError("Artifact mismatch for " + f)
        records.append(dict(experiment=group, name=name, run_id=run_id, status=saved.info.status,
                            origin=saved.data.tags["origin"], version=saved.data.tags["model_version"],
                            params=saved.data.params, metrics=saved.data.metrics, sha256=hashes))
        logger.info("Verified %s in %s", name, group)
    EXPORT.write_text(json.dumps(records, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")
    logger.info("Exported %d records using MLflow %s", len(records), mlflow.__version__)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    track()
