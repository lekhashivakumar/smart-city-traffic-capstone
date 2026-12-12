# Part 3 review and evidence

The seven technical tasks reproduced from the repository snapshot at ae70398. The consolidated report for Parts 1-3 and the Canvas submission are separate outstanding deliverables. The GitHub guide also calls for confirming grader access before submission.

## Evidence by task

| Task | Method and finding | Evidence |
|---|---|---|
| 1 | Two regressors and two classifiers share calendar and weather inputs. On 6,533 later hours, boosting achieved MAE 235.84 and proxy F1 0.944. The label is constructed from weather and volume. It cannot establish accident risk. | [Notebook](01_supervised.ipynb) and [metrics](metrics.csv) |
| 2 | Seven clusters gave the highest sampled silhouette among 2-8 candidates. Among 41 retained rules, adverse-weather weekend nights had lift 3.67 for low volume. This association does not establish safety. | [Profiles](cluster_profiles.csv) and [rules](congestion_rules.csv) |
| 3 | The LSTM used six consecutive observations to forecast the next hour. MAE was 171.66 against 586.07 for persistence. Grouped SHAP identified the latest count as the largest average contributor in 64 sampled forecasts. | [Notebook](03_lstm_shap.ipynb) and [contributions](lstm_shap.csv) |
| 4 | MLflow separates incompatible objectives and records parameters, metrics and artifacts. Seven retrospective imports cannot recover original training costs. Two later API runs were tracked during fitting. | [Comparison](04_mlflow.ipynb) and [nine run histories](mlflow_history.json) |
| 5 | The model ranks departure hours inside the requested interval. The historical-mean rule selected the same hour in 142 of 143 eligible comparisons. Nine rainy weekend scenarios lacked sufficient evidence. | [Checks](recommendation_checks.csv) |
| 6 | The 2017 validation score selected v2. Its 2018 MAE was 163.48. All nine observed months passed. The injected bias triggered an alert. Monitoring is a replay of past outcomes. | [Versions](deployment/versions.json), [API](traffic_api.py) and [alerts](deployment/monitor.csv) |
| 7 | Forecast error and proxy misses varied by operating condition. Weekend proxy misses were 16 of 117 versus 14 of 600 on weekdays. The records cannot establish demographic fairness. | [Audit](fairness_metrics.csv) and [report](bias_fairness_report.pdf) |

Task 1 uses concurrent weather. Tasks 3 and 6 forecast one hour ahead with 6,461 eligible test hours. Compare scores only within compatible targets and samples. Reuse of the 2018 period during development limits conclusions about future performance.

## Reproduction checks

1. Extracted committed code, models and raw data into a temporary folder. Regenerated the Part 2 inputs and ran the eight API and recommendation tests.
2. Executed all seven notebooks in order, regenerated the historical runs before Task 4 and trained the API candidates before Task 6. All eight tests passed again. The review used installed Python 3.13 packages with a separate NumPy and SHAP path for Task 3. It did not install every environment from scratch.
3. Compared all 11 CSV result tables, including the deployment monitor, with the saved outputs using relative and absolute tolerances of 0.00001. All matched.
4. Added the missing explicit plotting dependency and exported the nine MLflow histories. Verified a Git archive and the retrained copy. Deliberate changes to a temporary CSV and model both failed verification as expected.

## What to check before submission

Run the saved-artifact check before retraining. Follow the [README](README.md) to reproduce the experiments. A rerun creates different run IDs and timestamps. Refresh the export after retraining and recheck reported results. Inspect the final GitHub link as a grader and complete the programme template separately.
