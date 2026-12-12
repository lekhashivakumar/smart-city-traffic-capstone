"""Verify the saved submission and optionally export its nine MLflow run histories."""
import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
LOG = HERE / "mlflow_history.json"


def canonical(path):
    data = path.read_bytes()
    if path.suffix in (".csv", ".py"):
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def snapshots():
    runs = json.loads((HERE / "mlflow_runs.json").read_text(encoding="utf8"))
    versions = json.loads((HERE / "deployment/versions.json").read_text(encoding="utf8"))
    for row in versions["versions"]:
        runs.append(dict(run_id=row["run_id"], experiment=versions["experiment"],
                         version=row["version"], metrics={k:row[k] for k in
                         ("test_mae", "test_r2", "validation_mae", "validation_r2")},
                         sha256={"deployment/"+row["version"]+".joblib":row["sha256"]}))
    if len(runs) != 9 or len({r["run_id"] for r in runs}) != 9:
        raise ValueError("Expected nine distinct runs")
    return runs


def export(runs):
    from mlflow import MlflowClient
    store = HERE.parent / "data/processed/mlflow/runs.db"
    if not store.exists():
        raise FileNotFoundError("Run track_experiments.py and train_api.py first")
    client = MlflowClient(tracking_uri="sqlite:///" + store.as_posix())
    history = []
    for entry in runs:
        rid = entry["run_id"]
        run = client.get_run(rid)
        metrics = {key: [dict(step=m.step, value=m.value, timestamp_ms=m.timestamp)
                         for m in sorted(client.get_metric_history(rid, key), key=lambda m: m.step)]
                   for key in run.data.metrics}
        hashes = {}
        for name, expected in entry["sha256"].items():
            if sha256((HERE / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Artifact changed before export: {name}")
            hashes[name] = canonical(HERE / name)
        history.append(dict(canonical_sha256=hashes, experiment=client.get_experiment(run.info.experiment_id).name,
                            run_id=rid, name=run.info.run_name, status=run.info.status,
                            version=run.data.tags["model_version"], params=run.data.params,
                            start_ms=run.info.start_time, end_ms=run.info.end_time,
                            artifacts=[f.path for f in client.list_artifacts(rid)], metrics=metrics))
    verify(runs, history)
    LOG.write_text(json.dumps(history, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf8")


def verify(runs, history):
    index = {r["run_id"]:r for r in history}
    if len(index) != len(runs) or len(history) != len(runs):
        raise ValueError("History count mismatch")
    for row in runs:
        saved = index[row["run_id"]]
        if (saved["status"] != "FINISHED" or saved["version"] != row["version"]
                or saved["experiment"] != row["experiment"]):
            raise ValueError("Incomplete or mismatched run")
        for name in row["sha256"]:
            if canonical(HERE / name) != saved["canonical_sha256"][name]:
                raise ValueError(f"Artifact changed since tracking: {name}")
        for name, value in row["metrics"].items():
            if saved["metrics"][name][-1]["value"] != value:
                raise ValueError(f"Metric mismatch for {name}")
        if saved["name"] == "lstm" and len(saved["metrics"]["validation_mae"]) != 15:
            raise ValueError("Incomplete LSTM history")
    logger.info("Verified %d completed runs and their saved artifacts", len(runs))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Rebuild history from local MLflow")
    runs = snapshots()
    if parser.parse_args().export:
        export(runs)
    else:
        verify(runs, json.loads(LOG.read_text(encoding="utf8")))
