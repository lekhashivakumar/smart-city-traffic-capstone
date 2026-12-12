# Task 3. Probability and congestion on westbound I-94

Traffic exceeded 5,500 vehicles in **6,107 of 40,575 observed hours** from October 2012 through September 2018. The chance of congestion was lower during clear hours than during cloudy hours.

## 3.1 Basic probabilities

| Event | Favourable hours | Eligible hours | Probability |
|---|---:|---:|---:|
| Congestion | 6,107 | 40,575 | 15.0511% |
| Clear weather | 13,371 | 40,575 | 32.9538% |
| Both congestion and clear weather | 1,763 | 40,575 | 4.3450% |

## 3.2 Conditional probabilities

Among the 6,107 congested hours, 1,763 had clear weather (**28.8685%**) and 1,699 had a mean temperature above 292 K (**27.8205%**). Both calculations use congested hours as the denominator. All congested hours had valid temperature readings.

### Independence

If clear weather and congestion were independent, the probability of both would equal the product of the individual probabilities.

- Expected under independence = (6,107 / 40,575) x (13,371 / 40,575) = 4.9599%.
- Observed joint probability = 1,763 / 40,575 = 4.3450%.

The observed share is 0.6149 percentage points lower. The events therefore fail the independence equality in this dataset. This comparison describes the recorded hours and does not establish causation.

### Odds ratio

Seven timestamps carried both labels. Excluding them here gives two non-overlapping groups. Other weather categories alone are outside this comparison.

| Weather | Congested | Uncongested | Congestion probability | Odds |
|---|---:|---:|---:|---:|
| Clear | 1,762 | 11,602 | 13.1847% | 0.151870 |
| Clouds | 2,586 | 12,534 | 17.1032% | 0.206319 |

Clear-to-cloudy odds ratio = (1,762 / 11,602) / (2,586 / 12,534) = **0.7361**.

Congestion odds were **26.39% lower** in clear weather. The difference in congestion probability was **3.92 percentage points**. Time of day, weekday and season could influence both weather exposure and traffic. Compare similar travel periods before using cloud cover to trigger a traffic alert.

## Method and reproduction

Use the [Task 1 database](../sql/). Run this command from the repository root in PowerShell.

```powershell
sqlite3 -header -column data/processed/task1.sqlite ".read part1_data_analytics/probability/task3.sql"
```

[The query](task3.sql) counts each recorded timestamp once. A weather event occurs when any report for that hour has the exact weather_main label Clear or Clouds. For the first five probabilities, hours with both labels count once toward Clear. The temperature test uses the hourly mean after excluding zero Kelvin. Values equal to 292 K or 5,500 vehicles do not exceed their respective thresholds. Missing hours are omitted.
