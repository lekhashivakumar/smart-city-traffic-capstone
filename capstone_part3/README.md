# Smart City Mobility Part 3

## Verify the saved results first

Read the [review and evidence](review.md). The [MLflow history](mlflow_history.json) includes all seven historical runs and two training runs, with parameters, version labels, metric steps and timestamps. From the repository root run this check before rerunning any training notebook. It needs only Python.

```powershell
python capstone_part3/verify_runs.py
```

This compares saved metrics and artifact checksums. The portable check normalises line endings for Python and CSV files only. The original MLflow checksums still describe the exact bytes logged during each run.

For an end-to-end rebuild use the Task 6 dependencies for Tasks 1, 2 and 4-7, and the separate Task 3 environment for the LSTM. Generate the Part 2 data first. Run the training notebooks for Tasks 1-3, the Task 4 import, then Tasks 4 and 5. Run the Task 6 training script before the last two notebooks. In the Task 6 environment refresh the log from the new local runs and run the checks.

```powershell
python capstone_part3/verify_runs.py --export
python capstone_part3/verify_runs.py
python -m unittest discover -s capstone_part3 -v
```

## Run Task 1

From the repository root in Python 3.13, run the following commands.

```powershell
python -m pip install -r capstone_part2/requirements.txt -r capstone_part3/requirements.txt
python capstone_part2/pipeline.py
python -m jupyterlab capstone_part3/01_supervised.ipynb
```

Skip the pipeline if both Part 2 processed CSVs are current. In Jupyter select Run All Cells. Alternatively run `python capstone_part3/supervised.py` to regenerate [metrics](metrics.csv) and the four version 1.0 bundles in models/. Load only trusted joblib files.

[Task 1 notebook](01_supervised.ipynb) explains the [shared training code](supervised.py). Training covers 34,042 observed hours before 2018. Testing uses 6,533 observed hours from January through September 2018 on a single corridor. Missing hours are excluded.

No accident data was supplied or sourced. The proxy requires volume above the training median of 3,408.5 and at least one of Thunderstorm, Squall, Snow, Mist, Fog, Haze or Smoke. These conditions also appear in the inputs. Scores measure agreement with this proxy only. The estimates use same-hour weather.

## Run Task 2

Use the same environment and processed CSVs. Open [the Task 2 notebook](02_unsupervised.ipynb) in Jupyter and run all cells, or run `python capstone_part3/unsupervised.py` from the repository root.

The [analysis script](unsupervised.py) fits K-means on pre-2018 data and saves the scaler and estimator in `models/traffic_clusters.joblib`. See the [cluster comparison](cluster_selection.csv), [profiles by period](cluster_profiles.csv) and [41 congestion rules](congestion_rules.csv). A blank condition means any value. Time intervals exclude the end hour. The test columns cover January through September 2018.

Seven groups scored highest among two through eight candidates. The strongest rule links adverse-weather weekend nights to low volume. On weekdays from 06:00 to 10:00, 646 of 777 test hours exceeded 4,952 vehicles. This threshold is the training upper quartile and differs from the Part 1 threshold of 5,500.

## Run Task 3

Start with the same Part 2 hourly file. The [LSTM notebook](03_lstm_shap.ipynb) uses [demand.py](demand.py). Use a separate Python 3.13 environment because the tested SHAP and Numba combination uses NumPy 2.4.6. From the repository root in PowerShell run the following once.

```powershell
python -m venv capstone_part3/.venv
.\capstone_part3\.venv\Scripts\python.exe -m pip install -r capstone_part3/requirements_task3.txt
.\capstone_part3\.venv\Scripts\python.exe -m jupyterlab capstone_part3/03_lstm_shap.ipynb
```

Select the environment's Python kernel and Run All Cells. For a script-only run use `.\capstone_part3\.venv\Scripts\python.exe capstone_part3/demand.py`. Both routes regenerate the checkpoint in `models/demand_lstm.pt`, [validation history](lstm_history.csv), [metrics](lstm_metrics.csv), [rolling forecasts](lstm_predictions.csv) and [SHAP contributions](lstm_shap.csv). The checkpoint includes the fitted scale, feature order, selected epoch and model weights.

Each forecast requires six consecutive observed counts. The training period ends in 2016, 2017 selects the epoch and 2018 supplies 6,461 eligible test hours. The one-hour LSTM achieved MAE 171.66 versus 586.07 for persistence. Exact grouped SHAP explains the LSTM on 64 sampled test hours against 32 training windows. Lag 1 is the most recent observed hour. Model results can vary slightly across platforms.

## Run Task 4

Open [the comparison notebook](04_mlflow.ipynb) to review seven runs without a server. The [portable MLflow export](mlflow_runs.json) contains run IDs, version tags, parameters, metrics and artifact checksums for the Tasks 1?3 checkpoint. The MLflow database and local artifact copies stay in the ignored data/processed/mlflow folder.

To recreate the store from existing models and tables, run these commands from the repository root in PowerShell with Python 3.13.

```powershell
python -m pip install -r capstone_part3/requirements_task4.txt
python capstone_part3/track_experiments.py
mlflow ui --backend-store-uri sqlite:///data/processed/mlflow/runs.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 and choose Next-hour forecast to compare the last-count baseline with the LSTM. Stop the server with Ctrl+C. A new store generates new run IDs and rewrites the export. The [import script](track_experiments.py) reuses identical finished runs within a store.

These are retrospective version 1.0 records. Keep the corresponding scripts, models and tables together. The importer assumes the documented settings and does not retrain models. See the notebook for comparison limits. Task 6 can reuse the local store for new training runs and deployment checks.

## Run Task 5

Open [the travel timing notebook](05_recommendations.ipynb) using the Task 1 environment. Run Part 2 first if the processed CSVs are missing. The [recommendation tool](recommend.py) uses the saved Task 1 volume model and Task 2 weather groups. It runs independently of MLflow. From the repository root try these commands.

```powershell
python capstone_part3/recommend.py weekday 6 12
python capstone_part3/recommend.py weekend 15 21 --weather rain
python -m unittest discover -s capstone_part3 -p test_recommend.py -v
```

Choose weekday or weekend and a start and exclusive end hour within 0 to 24 local time. Weather choices are any (default), rain, adverse and other. Each candidate needs 15 pre-2018 observations. The tool ranks hourly mean model estimates and breaks ties by earliest hour. It compares departure times on westbound I-94. It has no live speed, travel time or alternative route data.

The [2018 check](recommendation_checks.csv) covers 152 overlapping scenarios. Nine rainy weekend intervals lacked five observations for every candidate. In 135 of 143 evaluated scenarios the chosen hour had the lowest observed mean. A historical-mean rule agreed with the model in 142 cases. There is no clear advantage to model complexity in this comparison.

## Run Task 6

Open the [MLOps notebook](06_mlops.ipynb) to compare versions, call the API in memory and review the monthly error chart. From the repository root use a Python 3.13 environment separate from Task 3.

```powershell
python -m pip install -r capstone_part3/requirements_task6.txt
python -m jupyterlab capstone_part3/06_mlops.ipynb
```

### Serve the saved model

The [FastAPI simulation](traffic_api.py) loads the selected trusted local model from the [version manifest](deployment/versions.json). The SHA-256 check detects differences from the manifest. Only load trusted model files.

```powershell
python -m uvicorn traffic_api:app --app-dir capstone_part3 --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs and use Try it out on POST /predict. Paste the [example JSON](deployment/example.json) and execute. Six consecutive local readings, oldest first, yield the next hour, estimated vehicles per hour, version and MLflow run ID. Use whole hours without offsets, consistent with the source. The mock assumes an uninterrupted local clock and cannot resolve daylight saving ambiguities. GET /monitor returns the saved [monitoring results](deployment/monitor.csv) with simulated data separate. Stop the server with Ctrl+C.

### Reproduce training and monitoring

Generate the Part 2 processed data first. The [training script](train_api.py) reuses Task 3 windows and logs fresh runs in the Task 4 SQLite store. Each run of the script replaces both local candidates, their manifest and the alert table. MLflow retains historical copies. Stop the API before training and restart afterwards.

```powershell
python capstone_part3/train_api.py
python -m unittest discover -s capstone_part3 -p test_api.py -v
```

In the Task 4 MLflow UI choose **Hourly API candidates**. Both versions use six counts and target calendar features. The two settings below describe the number of boosting iterations and maximum leaves per tree.

| Version | Settings | 2017 validation MAE | 2018 MAE | 2018 R2 |
|---|---|---:|---:|---:|
| v1 | 40 iterations, 15 leaves | 199.93 | 191.81 | 0.981 |
| v2 | 150 iterations, 31 leaves | 168.41 | 163.48 | 0.984 |

The lower validation MAE selects v2 before test scoring. The illustrative alert limit is 125% of validation MAE, or 210.51 vehicles/hour. All nine observed months passed. Adding 1,000 vehicles to September predictions produced a synthetic alert. Investigate input quality and errors by time period before authorising any replacement. No live data collection or automated retraining occurs.

## Run Task 7

Read the bias and fairness report in [Word](bias_fairness_report.docx) or [PDF](bias_fairness_report.pdf). The [executed notebook](07_responsible_ai.ipynb) compares errors by day type, weather, local time and holiday status, then verifies group totals against the original results.

Use the Task 6 environment with the Part 2 processed files and saved Task 1 and Task 6 models. Run these commands from the repository root.

```powershell
python capstone_part3/fairness.py
python -m jupyterlab capstone_part3/07_responsible_ai.ipynb
```

The [audit script](fairness.py) regenerates [group metrics](fairness_metrics.csv). Blank rates have no eligible denominator. Each dimension independently partitions the same observed test hours. The forecast needs six prior counts and therefore covers fewer hours than classification. The analysis describes operational reliability and cannot establish demographic fairness or actual crash risk.

The Word and PDF reports describe the saved v2 forecast and the Task 1 proxy classifier. Review the findings again if the models change.

## Final submission

Read the consolidated report for Parts 1 to 3 in [PDF](final_capstone_report.pdf) or [Word](final_capstone_report.docx). It covers the findings, methods, operational recommendations and limitations. The evidence links refer to the reviewed project snapshot at commit 065c56a.
