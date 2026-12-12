# Part 2. Python traffic analytics

Read the two-page findings report in [PDF](traffic_report.pdf) or [Word](traffic_report.docx). The default run performs cleaning, feature engineering and plotting in sequence. The CLI uses the saved hourly dataset.

## Task 1. Run the cleaning pipeline

The [pipeline](pipeline.py) reads the [original CSV](../data/Metro_Interstate_Traffic_Volume.csv) and writes `data/processed/traffic_clean.csv`. It locates files relative to the script. The original CSV stays unchanged. The output is generated locally and excluded from Git.

### Practice in a Python editor

1. Use the Python 3.13 environment with the packages in [requirements.txt](requirements.txt). This project was tested with Python 3.13.9.
2. Open the actual `pipeline.py` file in IDLE or Spyder. In IDLE choose Run > Run Module (F5). In Spyder choose Run File with no arguments. Run the entire file so the entry point configures the log.
3. Read the console from the first INFO line to the final Saved message. Open [pipeline.log](pipeline.log) to review the same run. Close the generated CSV in Excel before running again on Windows.
4. Compare the output counts with the checks below. To follow the code, start at the bottom with `main()`, then trace `run()`, `load_csv()`, `clean()`, `clean_categories()` and `impute_sensor()`.

### Reproduce from the repository root

Install dependencies once in your chosen environment. The final two commands are optional checks.

```text
python -m pip install -r capstone_part2/requirements.txt
python capstone_part2/pipeline.py
python capstone_part2/pipeline.py --debug
python -m unittest discover -s capstone_part2 -v
```

For practice, run `python capstone_part2/pipeline.py --input small.csv` from the repository root. Results and a diagnostic log go to `data/processed/practice/small/`. Use a different input stem for each experiment. Adding `--output trial.csv` instead creates `trial.csv`, `trial_features.csv`, `trial_figures/` and `trial.log` beside the selected output.

The pipeline prepares both CSVs and all three charts before replacing files. It attempts to restore previous files on a replacement error. The diagnostic log records failed runs too. The script exits with code 1 on a handled pipeline failure.

## Decisions and checks

| Stage | Result on the course CSV |
| --- | --- |
| Schema | 48,204 rows and nine columns. Missing or unexpected fields stop the run. |
| Labels | Standardised 1,730 weather descriptions. The holiday label None means no holiday. Blank labels become Unknown. |
| Time and target | No rows dropped. Reject invalid or non-hourly timestamps and missing, negative or fractional counts. Keep recorded zeros. Stop on conflicting counts for one timestamp. |
| Duplicates | Removed 17 identical rows. Different weather reports for one hour remain available. |
| Temperature | Replaced four zero-Kelvin readings in January 2014 with 261.29 K and six in February 2014 with 259.50 K. |
| Rain | Replaced one 9,831.3 mm reading with the July 2016 median of 0 mm. |
| Output | 48,187 rows, nine columns and 40,575 distinct timestamps. |

The imputation loop uses the median of valid observations in the same year and month after deduplication. Invalid readings include missing or non-finite values, nonpositive Kelvin temperatures, rainfall outside 0 to 9,000 mm, negative snowfall and cloud cover outside 0 to 100 percent. If an affected month has no valid readings for a field, the run stops. Part 1 omitted invalid temperatures from averages. Part 2 fills them for later feature engineering. The pipeline does not invent missing hours.

For traffic summaries, count each timestamp once. This gives 3,290.65 vehicles per observed hour and 6,107 hours above 5,500, matching Part 1. For future forecasting, fit imputation statistics on training data only to avoid using future observations.

## Task 2. Engineering hourly features

[Feature engineering](feature_engineering.py) writes one row per observed timestamp to `data/processed/traffic_features.csv` (40,575 rows, 28 columns). It averages temperature and cloud readings, keeps maximum hourly rain and snow, and retains one agreed vehicle count. Each weather label has a binary flag, so rain and drizzle can coexist. Fog, mist, haze or smoke indicate possible reduced visibility. Positive rainfall, rain or drizzle triggers the rain flag.

Monday is day 0. Saturday and Sunday are weekend days. A sine and cosine pair maps hour onto a 24-hour cycle, keeping 23:00 close to midnight. Temperature in Celsius and cloud cover use population z-scores. A constant column maps to zero.

Hourly vehicle quartiles define the target. Low includes counts up to 1,248.5, Medium ends at 3,427, High ends at 4,952 and Severe covers higher counts. These relative bands differ from the fixed Part 1 rule. For modelling, refit scalers and thresholds on training observations only. Exclude volume and its derived labels from predictors of that same volume.

## Task 3. Traffic patterns

The [plotting module](visualizations.py) regenerates these figures on each default run.

1. [Hourly demand](figures/hourly.png) peaks at 16:00 on weekdays (6,241 vehicles per hour) and 13:00 on weekends (4,408). A weekday schedule would miss the earlier weekend peak.
2. [Day of week](figures/weekly.png) shows the highest hourly mean on Fridays (3,675) and the lowest on Sundays (2,426).
3. [Weekday congestion](figures/congestion.png) shows that 91.15% of observed weekday 16:00 hours exceeded 5,500 vehicles. Orange bars indicate at least half the observed hours crossed the threshold. Volume alone cannot establish delays.

## Task 4. Query the hourly dataset

Run [the application](traffic_app.py) after the default pipeline. Use one command at a time from the repository root.

```text
python capstone_part2/traffic_app.py date 2017-09-04
python capstone_part2/traffic_app.py compare
python capstone_part2/traffic_app.py peak weekday
python capstone_part2/traffic_app.py peak weekend
```

The date command lists recorded hours, vehicles, Celsius and the quartile category. The comparison weights each observed hour equally. Peak selects the local hour with the highest mean and takes the earlier hour in a tie. Errors explain invalid or missing dates. Commands, arguments and errors go to the console and append to traffic_app.log beside the script. Only direct answers use standard output.

## Logging

The entry point configures a named logger with console and UTF-8 file handlers. Each run replaces the sample log. Every entry includes its timestamp, severity, module and message.

- **INFO** records the input shape, validation steps and saved output.
- **WARNING** identifies recoverable problems and gives the reason and number of affected rows.
- **DEBUG** shows the monthly medians and supporting observation counts only with `--debug`.
- **ERROR** records the exception details for failures such as unreadable files, malformed CSVs and schema errors.
