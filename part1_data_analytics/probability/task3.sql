-- Part 1 Task 3. Run against the Task 1 database in a fresh SQLite session.
-- Each observed timestamp has a single traffic count (verified in Task 1).
CREATE TEMP VIEW events AS
SELECT date_time,
       MAX(traffic_volume) > 5500 AS congested,
       MAX(weather_main = 'Clear') AS clear_sky,
       MAX(weather_main = 'Clouds') AS cloudy,
       AVG(NULLIF(temp, 0)) > 292 AS hot
FROM traffic
GROUP BY date_time;

-- 3.1 and 3.2. SQLite represents true as 1 and false as 0.
-- COUNT(hot) excludes missing temperatures, while COUNT(*) retains all hours.
WITH probabilities(event, hits, eligible) AS (
  SELECT 'Congestion', SUM(congested), COUNT(*) FROM events
  UNION ALL SELECT 'Clear', SUM(clear_sky), COUNT(*) FROM events
  UNION ALL SELECT 'Congestion AND Clear', SUM(congested AND clear_sky), COUNT(*) FROM events
  UNION ALL SELECT 'Clear given congestion', SUM(clear_sky), COUNT(*) FROM events WHERE congested
  UNION ALL SELECT 'Hot given congestion', SUM(hot), COUNT(hot) FROM events WHERE congested
)
SELECT event, hits, eligible, ROUND(100.0 * hits / eligible, 4) AS percent FROM probabilities;

-- Independence requires the joint probability to equal the product.
WITH test AS (
  SELECT AVG(congested AND clear_sky) AS joint,
         AVG(congested) * AVG(clear_sky) AS product FROM events
)
SELECT ROUND(100*joint,4) AS observed_pct, ROUND(100*product,4) AS independent_pct,
       ROUND(100*(joint-product),4) AS gap_points FROM test;

-- Keep groups mutually exclusive for the odds ratio.
SELECT COUNT(*) AS both_labels FROM events WHERE clear_sky AND cloudy;
CREATE TEMP VIEW comparison AS
SELECT CASE WHEN clear_sky THEN 'Clear' ELSE 'Clouds' END AS weather,
       SUM(congested) AS yes_count, SUM(1-congested) AS no_count
FROM events WHERE clear_sky <> cloudy GROUP BY 1;

SELECT *, ROUND(100.0*yes_count/(yes_count+no_count),4) AS congestion_pct,
       ROUND(1.0*yes_count/no_count,6) AS odds FROM comparison;
SELECT ROUND(1.0*a.yes_count*b.no_count / (a.no_count*b.yes_count),6) AS clear_to_clouds_or
FROM comparison a CROSS JOIN comparison b
WHERE a.weather='Clear' AND b.weather='Clouds';
