# Part 1 Task 2

Open [the Excel workbook](Task2.xlsx) in desktop Excel. Select B5 on Summary to inspect AVERAGE, B7 and B8 for population spread, and B15 for CORREL. The Hourly sheet contains one observation per timestamp across the full CSV, including 2018.

Traffic averages 3,291 vehicles per hour, but the average for 16:00 reaches 5,709. Plan around hourly demand because a single overall mean conceals busy periods. The weak positive correlation with temperature (r = 0.1392) could partly reflect warmer daytime hours coinciding with commuting. Compare like hours, weekdays and seasons before attributing changes to temperature.

## Reproduce the checks

Build the [Task 1 database](../sql/) first. From the project root run the following in PowerShell, adjusting the database filename if needed.

```powershell
sqlite3 -header -column data/processed/task1.sqlite ".read part1_data_analytics/statistics/verify.sql"
```

The query uses the full observed population for variance and standard deviation. It excludes invalid temperatures only from temperature calculations. The SQL results should match the Summary sheet before rounding.
