# Task 1 | Westbound I-94 traffic

## 1.1 Load and verify

Run these commands in PowerShell from the project root with SQLite CLI 3.37 or later. The first command reads the existing database and runs [the analysis](task1.sql) without changing the source table.

```powershell
sqlite3 -header -column data/processed/task1.sqlite ".read part1_data_analytics/sql/task1.sql"
```

For a fresh checkout, run the commands below first using the CSV already in data/. Use a fresh database filename for each import. [The loader](load.sqlite) expects a new database and runs the analysis automatically.

```powershell
New-Item -ItemType Directory -Force data/processed
sqlite3 data/processed/rebuild.sqlite ".read part1_data_analytics/sql/load.sqlite"
```

The import skips the header and preserves all nine columns. The 48,204 rows span 2 October 2012 at 09:00 through 30 September 2018 at 23:00. There are no unparseable timestamps or negative counts. The raw traffic sum is 157,136,284. The assignment limits annual comparisons to 2012-2017.

**Why group by timestamp?** The file has 40,575 unique timestamps and 7,629 additional rows. No timestamp has conflicting traffic counts. The hourly view takes one count per timestamp and averages temperature readings within that hour. It excludes zero Kelvin from temperature averages. Hourly means use only recorded hours, so gaps never become zero traffic.

## 1.2 Annual traffic

The raw sum includes repeated timestamps. The remaining traffic measures use one count per observed hour. SQL LAG retrieves the prior year's total for the change calculation.

| Year | Hours | Raw sum | Recorded vehicles | Change | Change % | Vehicles/hour |
|---|---:|---:|---:|---:|---:|---:|
| 2012 | 2,103 | 8,208,767 | 6,785,754 | - | - | 3,226.70 |
| 2013 | 7,294 | 28,177,412 | 24,139,878 | +17,354,124 | +255.74% | 3,309.55 |
| 2014 | 4,501 | 15,731,289 | 14,718,915 | -9,420,963 | -39.03% | 3,270.14 |
| 2015 | 3,593 | 14,181,206 | 11,706,145 | -3,012,770 | -20.47% | 3,258.04 |
| 2016 | 7,838 | 29,494,821 | 25,032,183 | +13,326,038 | +113.84% | 3,193.70 |
| 2017 | 8,713 | 35,428,156 | 29,420,221 | +4,388,038 | +17.53% | 3,376.59 |

- Recording starts in October 2012, so the 2013 increase compares very different periods. The gap from August 2014 to June 2015 also limits interpretation of both declines.
- In 2016 the total rose 113.84% as observed hours more than doubled. Mean hourly traffic actually fell about 2%. The data cannot support a claim that demand doubled.
- In 2017 both coverage and hourly volume increased. The hourly mean rose 5.73%. Compare matched months, weekdays and hours before using that increase to plan capacity.

## 1.3 Holiday temperatures and traffic

The holiday field marks midnight. Joining calendar dates captures the full day. Temperatures are hourly means converted from Kelvin by subtracting 273.15. Changes use unrounded values. The file labels 2 January 2017 as New Years Day, so that date is shown separately from 1 January.

| Date | Holiday | Hours | Mean Celsius | Annual change (C) | Vehicles/hour |
|---|---|---:|---:|---:|---:|
| 2015-01-01 | New Year's Day | 0 | unavailable | - | unavailable |
| 2016-01-01 | New Year's Day | 18 | -6.06 | - | 1,832.00 |
| 2017-01-01 | New Year's Day | 24 | -3.06 | +3.00 | 2,127.63 |
| 2017-01-02 | Observed holiday | 24 | -1.30 | - | 2,091.08 |
| 2015-09-07 | Labor Day | 24 | 22.17 | - | 2,430.29 |
| 2016-09-05 | Labor Day | 24 | 21.86 | -0.32 | 2,151.54 |
| 2017-09-04 | Labor Day | 24 | 18.14 | -3.72 | 2,395.17 |

New Year's Day was 3 C warmer in 2017 and recorded about 296 more vehicles per hour. Six missing hours in 2016 may affect this comparison. No January 2015 readings exist.

Labor Day traffic fell in 2016 and rebounded in 2017 even as the temperature decreased in both years. These few dates offer no consistent basis for changing traffic staffing based on temperature alone. Compare similar hours and travel schedules across more holidays before drawing operational conclusions.
