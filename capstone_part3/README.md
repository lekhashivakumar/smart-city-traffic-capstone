# Smart City Mobility Part 3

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

## Remaining assignment tasks

4. Use MLflow to compare experiments and discuss limitations.
5. Recommend travel windows by day type and weather for this corridor.
6. Track versions, serve predictions through an API and simulate drift alerts.
7. Evaluate uneven errors, coverage, oversight and sustainability.

The final submission also needs MLflow logs, a consolidated report and a separate bias and fairness report.
