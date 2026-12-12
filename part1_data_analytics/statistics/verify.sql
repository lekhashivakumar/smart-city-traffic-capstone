-- Run against the Task 1 database. SQLite CLI builds may lack sqrt(),
-- so Newton iterations compute the two positive square roots.
CREATE TEMP VIEW observations AS
SELECT date_time, MAX(traffic_volume) AS v, AVG(NULLIF(temp,0))-273.15 AS t
FROM traffic GROUP BY date_time;

WITH RECURSIVE
ordered AS (SELECT v, ROW_NUMBER() OVER (ORDER BY v) AS pos, COUNT(*) OVER () AS n FROM observations),
stats AS (SELECT COUNT(*) AS hours, AVG(v) AS mean_v, AVG(v*v)-AVG(v)*AVG(v) AS variance,
  MIN(v) AS low, MAX(v) AS high FROM observations),
pairs AS (SELECT COUNT(*) AS valid, AVG(t*v)-AVG(t)*AVG(v) AS cov,
  (AVG(v*v)-AVG(v)*AVG(v))*(AVG(t*t)-AVG(t)*AVG(t)) AS product
  FROM observations WHERE t IS NOT NULL),
roots(i,sd,denom) AS (
  SELECT 0,1.0,1.0
  UNION ALL
  SELECT i+1,(sd+variance/sd)/2,(denom+product/denom)/2
  FROM roots,stats,pairs WHERE i<35
)
SELECT hours,mean_v,(SELECT AVG(v) FROM ordered WHERE pos IN ((n+1)/2,(n+2)/2)) AS median,
  sd,variance,low,high,high-low AS spread,valid,cov/denom AS pearson_r
FROM stats,pairs,roots WHERE i=35;

SELECT substr(date_time,12,2) AS local_hour, AVG(v) AS vehicles_per_hour
FROM observations GROUP BY local_hour ORDER BY local_hour;
