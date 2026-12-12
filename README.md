# smart-city-traffic-capstone
End-to-end Smart City Traffic Intelligence project on I-94 westbound traffic (Minneapolis-St Paul): SQL &amp; Power BI analytics, a reproducible Python data pipeline with logging, and ML/DL models with SHAP, MLflow, FastAPI deployment and a travel-timing recommender.

## Part 1

[Run the SQLite analysis and review annual traffic and holiday temperatures](part1_data_analytics/sql/). The loader reads the original CSV in `data/`. Generated databases stay in `data/processed/`.

## Part 2

[Run the Python pipeline and traffic application](capstone_part2/README.md) or read the [two-page report](capstone_part2/traffic_report.pdf).

## Part 3

[Explore the machine learning notebooks and results](capstone_part3/README.md). The risk label is a weather and traffic proxy. No accident records were available.

## Prepare the input

The repository includes `data/Metro_Interstate_Traffic_Volume.csv`. Check the original file in PowerShell before importing it.

```powershell
(Get-FileHash .\data\Metro_Interstate_Traffic_Volume.csv -Algorithm SHA256).Hash
```

Expected SHA-256 on the original file is `749C90D720360A4215BB15345526073C079BA4CC95E3FA558796D083F85FCE9E`. Git may convert line endings on Windows.
