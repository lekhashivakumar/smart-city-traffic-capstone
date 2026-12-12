"""Recommend one-hour travel windows on westbound I-94 using historical scenarios."""
import argparse
import logging
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from unsupervised import conditions, HERE

logger = logging.getLogger(__name__)
WEATHER = {"any": "all weather", "rain": "Rain/drizzle", "adverse": "Adverse", "other": "Other"}
MIN_OBS = 15


def profiles():
    df, train, _ = conditions()
    bundle = joblib.load(HERE / "models/boost_volume.joblib")
    history = df.loc[train].copy()
    with threadpool_limits(limits=2):
        history["estimate"] = bundle["model"].predict(history[bundle["features"]])
    logger.info("Built scenarios from %d pre-2018 hours", len(history))
    return history, df.loc[~train].copy()


def select(frame, day, weather, start, end):
    if day not in ("weekday", "weekend") or weather not in WEATHER:
        raise ValueError("Choose weekday or weekend and a supported weather group.")
    if not all(type(v) is int for v in (start, end)) or not 0 <= start < end <= 24:
        raise ValueError("Use whole hours with 0 <= start < end <= 24 on the same day.")
    mask = frame.day_type.eq(day.title()) & frame.hour.between(start, end - 1)
    if weather != "any":
        mask &= frame.weather.eq(WEATHER[weather])
    return frame.loc[mask]


def recommend(history, day, start, end, weather="any"):
    rows = select(history, day, weather, start, end)
    table = rows.groupby("hour").agg(estimated=("estimate", "mean"),
                                      observed=("traffic_volume", "mean"),
                                      observations=("traffic_volume", "size")).reset_index()
    table = table[table.observations >= MIN_OBS].sort_values(["estimated", "hour"]).reset_index(drop=True)
    excluded = end - start - len(table)
    if excluded:
        logger.warning("Excluded %d hours with fewer than %d examples", excluded, MIN_OBS)
    if table.empty:
        raise ValueError("Insufficient history. Try a wider interval or all weather.")
    best = table.iloc[0]
    h = int(best.hour)
    text = (f"For a {day} trip on westbound I-94 ({WEATHER[weather].lower()}), "
            f"consider {h:02}:00 to {h+1:02}:00 local time. "
            f"Estimated volume is {best.estimated:,.0f} vehicles/hour. "
            f"The observed mean was {best.observed:,.0f} across {int(best.observations)} matching hours.")
    if len(table) > 1:
        alternative = int(table.iloc[1].hour)
        text += (f" Another option is {alternative:02}:00 to {alternative+1:02}:00 "
                 f"({table.iloc[1].estimated:,.0f} vehicles/hour).")
    else:
        text += " Only one supported hour was available."
    if excluded:
        text += f" Omitted {excluded} hours with insufficient history."
    text += " Historical estimates only. Lower volume does not establish faster or safer travel."
    return table, text


def backtest(history, test):
    results = []
    for day in ("weekday", "weekend"):
        for weather in WEATHER:
            for start in range(19):
                end = start + 6
                ranked, _ = recommend(history, day, start, end, weather)
                actual = select(test, day, weather, start, end).groupby("hour").traffic_volume.agg(["mean", "size"])
                actual = actual.reindex(ranked.hour)
                chosen = int(ranked.hour.iloc[0])
                simple = int(ranked.sort_values(["observed", "hour"]).hour.iloc[0])
                if actual["size"].fillna(0).min() < 5:
                    logger.warning("Sparse test data for %s %s %d", day, weather, start)
                    results.append(dict(day=day, weather=weather, start=start, end=end, chosen=chosen, status="sparse"))
                    continue
                results.append(dict(day=day, weather=weather, start=start, end=end, chosen=chosen,
                                    status="evaluated", historical_choice=simple, historical_test_mean=actual.loc[simple, "mean"],
                                    predicted=ranked.estimated.iloc[0], test_hours=int(actual.loc[chosen, "size"]),
                                    test_mean=actual.loc[chosen, "mean"], uniform_mean=actual["mean"].mean(),
                                    excess_over_best=actual.loc[chosen, "mean"] - actual["mean"].min()))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", choices=["weekday", "weekend"])
    parser.add_argument("start", type=int, help="First possible departure hour")
    parser.add_argument("end", type=int, help="Exclusive end of interval")
    parser.add_argument("--weather", choices=WEATHER, default="any")
    args = parser.parse_args()
    try:
        history, _ = profiles()
        _, message = recommend(history, **vars(args))
        print(message)
    except (ValueError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
