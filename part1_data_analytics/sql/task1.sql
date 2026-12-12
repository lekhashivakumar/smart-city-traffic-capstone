-- 1.1 Verify the import and check whether repeated hours disagree.
SELECT COUNT(*) AS raw_rows, COUNT(DISTINCT date_time) AS hours,
       MIN(date_time) AS first_hour, MAX(date_time) AS last_hour,
       SUM(traffic_volume) AS raw_sum,
       SUM(datetime(date_time) IS NULL OR traffic_volume < 0) AS invalid_rows
FROM traffic;

SELECT COUNT(*) AS conflicting_hours FROM (
  SELECT date_time FROM traffic GROUP BY date_time
  HAVING MIN(traffic_volume) <> MAX(traffic_volume)
);

-- Repeated weather reports refer to the same hourly traffic count.
CREATE TEMP VIEW hourly AS
SELECT date_time, date(date_time) AS day, substr(date_time,1,4) AS yr,
       MAX(traffic_volume) AS vehicles, AVG(NULLIF(temp,0)) - 273.15 AS celsius,
       SUM(traffic_volume) AS raw_volume
FROM traffic GROUP BY date_time;

-- 1.2 Compare recorded totals and volumes per observed hour.
WITH annual AS (
  SELECT yr, COUNT(*) AS hours, SUM(raw_volume) AS raw_total,
         SUM(vehicles) AS total, AVG(vehicles) AS hourly_mean,
         MIN(day) AS first_day, MAX(day) AS last_day
  FROM hourly WHERE yr BETWEEN '2012' AND '2017' GROUP BY yr
), changes AS (
  SELECT *, LAG(total) OVER (ORDER BY yr) AS prev,
         LAG(raw_total) OVER (ORDER BY yr) AS prev_raw FROM annual
)
SELECT yr, first_day, last_day, hours, raw_total, raw_total-prev_raw AS raw_change,
       ROUND(100.0*(raw_total-prev_raw)/prev_raw,2) AS raw_pct,
       total, total-prev AS change, ROUND(100.0*(total-prev)/prev,2) AS pct,
       ROUND(hourly_mean,2) AS vehicles_per_hour FROM changes ORDER BY yr;

-- 1.3 Calendar dates keep the entire day, even when only midnight is labelled.
-- Use a left join to retain holidays without measurements.
WITH calendar(holiday,day) AS (VALUES
 ('New Year','2015-01-01'),('New Year','2016-01-01'),('New Year','2017-01-01'),
 ('Labor Day','2015-09-07'),('Labor Day','2016-09-05'),('Labor Day','2017-09-04'),
 ('New Year observed','2017-01-02')
), daily AS (
 SELECT c.holiday, c.day, COUNT(h.date_time) AS hours,
        AVG(h.celsius) AS mean_c, AVG(h.vehicles) AS hourly_mean,
        SUM(h.vehicles) AS total
 FROM calendar c LEFT JOIN hourly h ON h.day=c.day GROUP BY c.holiday,c.day
)
SELECT holiday,day,hours,ROUND(mean_c,2) AS avg_c,
       ROUND(mean_c-LAG(mean_c) OVER (PARTITION BY holiday ORDER BY day),2) AS change_c,
       total,ROUND(hourly_mean,2) AS vehicles_per_hour
FROM daily ORDER BY holiday,day;
