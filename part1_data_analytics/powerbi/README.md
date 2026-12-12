# Task 4. I-94 traffic intelligence

Open [I94-Traffic.pbix](I94-Traffic.pbix) in Power BI Desktop. The saved report contains the data. For a refresh on another computer, choose **Home > Transform data**, select **Traffic**, open **Advanced Editor** and change CsvPath to the full path of data/Metro_Interstate_Traffic_Volume.csv. Choose **Done > Close & Apply**.

## 4.1 Power Query preparation

The CSV has 48,204 rows and nine columns. No fields are blank. The holiday value None means no holiday label. Holiday, main weather and description are text. Temperature, rain and snow are decimal numbers. Cloud cover and vehicle counts are whole numbers. The timestamp uses Date/Time.

Group by timestamp to avoid counting the same vehicles twice. Repeated counts agree. Average valid Kelvin values per hour and subtract 273.15. Ten hours have only zero Kelvin readings, so their temperatures are blank while their traffic remains. Expand distinct weather labels within each timestamp so a weather filter includes each matching hour. DAX averages over distinct timestamps. Weather groups can overlap.

Extract Day and Hour from the timestamp. Low means fewer than 4,500 vehicles, Medium includes both 4,500 and 5,500, and High exceeds 5,500.

## 4.2 Reading the charts

- **Daily trend.** Each day averages available hourly counts. The 2015 series starts on 11 June because earlier observations are unavailable. Recurring dips appear throughout 2016 and 2017. Partial days can exaggerate peaks and troughs.
- **Hourly pattern.** In 2017 the busiest hour was 16:00 to 17:00, averaging 5,834.37 vehicles. Review afternoon staffing around that peak.
- **Weather.** Clouds averaged 3,616.95 vehicles per hour across 15,127 hours. Squall averaged 2,061.75 across just four hours. The gap was 1,555.20 vehicles per hour. Four observations provide little evidence for planning around squalls.
- **Temperature.** The broad scatter agrees with the weak positive correlation of 0.1392. From 25 to below 30 degrees Celsius, traffic averaged 4,416 vehicles per hour over 2,891 hours. From 30 to below 35 it averaged 4,773 across 403 hours. Only seven hours reached 35 degrees or more. Two zero traffic counts and the maximum of 7,280 merit review. Time of day could explain part of the association.

## 4.3 Filters and checks

With filters cleared, the full period covers 40,575 hours, 3,290.65 vehicles per hour and 8.24 degrees Celsius. The dates in the first two chart titles apply only to those charts.

1. Select High in Traffic category. Expect 6,107 hours and an average of 6,066.61 vehicles per hour.
2. Select Clear under Weather as well. Expect 1,763 hours and 6,044.28 vehicles per hour.
3. Set both Hour values to 16. Expect 304 hours and 6,415.54 vehicles per hour. Clear filters to restore the full period.
