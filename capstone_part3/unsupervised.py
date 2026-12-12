"""Explore recurring traffic conditions and mine congestion rules."""
from itertools import combinations
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from supervised import HERE, SEVERE, prepare

logger = logging.getLogger(__name__)
INPUTS = ["hour_sin", "hour_cos", "traffic_volume", "severity"]
FACTORS = ["period", "day_type", "weather"]
MIN_SUPPORT, MIN_CONFIDENCE = .01, .50


def conditions():
    df, _, train, cuts = prepare()
    severe = df[["weather_" + w for w in SEVERE]].any(axis=1)
    wet = df[["weather_Rain", "weather_Drizzle"]].any(axis=1)
    df["severity"] = np.select([severe | df.is_low_visibility.eq(1), wet], [2, 1], default=0)
    df["weather"] = df.severity.map({0: "Other", 1: "Rain/drizzle", 2: "Adverse"})
    df["period"] = pd.cut(df.hour, [0, 6, 10, 16, 19, 24], right=False,
                          labels=["00-06", "06-10", "10-16", "16-19", "19-24"])
    df["day_type"] = np.where(df.is_weekend == 1, "Weekend", "Weekday")
    return df, train, cuts


def cluster(df, train):
    x = df[INPUTS]
    sample = x.loc[train].sample(n=min(2500, train.sum()), random_state=42)
    scores, models = [], {}
    with threadpool_limits(limits=2):
        for k in range(2, 9):
            model = make_pipeline(StandardScaler(), KMeans(n_clusters=k, n_init=10, random_state=42))
            model.fit(x.loc[train])
            models[k] = model
            score = silhouette_score(model[0].transform(sample), model.predict(sample))
            scores.append(dict(k=k, silhouette=score, inertia=model[1].inertia_))
        best = max(scores, key=lambda row: row["silhouette"])["k"]
        logger.info("Selected k=%d using training silhouette", best)
        model = models[best]
        labels = model.predict(x)
    tagged = df.assign(cluster=labels, split=np.where(train, "train", "test"),
                       adverse=df.severity.eq(2), severe=df.congestion_category.eq("Severe"))
    profiles = tagged.groupby(["split", "cluster"]).agg(
        hours=("hour", "size"), mean_vehicles=("traffic_volume", "mean"),
        peak_period=("period", lambda s: s.value_counts().idxmax()),
        adverse_share=("adverse", "mean"), weekend_share=("is_weekend", "mean"),
        severe_share=("severe", "mean")).reset_index()
    profiles["share"] = profiles.hours / profiles.groupby("split").hours.transform("sum")
    return model, pd.DataFrame(scores), profiles


def frequencies(frame, keys):
    target = "congestion_category"
    counts = frame.groupby([*keys, target], observed=True).size().rename("matches").reset_index()
    counts["eligible"] = counts.groupby(keys, observed=True).matches.transform("sum")
    counts["support"] = counts.matches / len(frame)
    counts["confidence"] = counts.matches / counts.eligible
    rates = frame[target].value_counts(normalize=True)
    counts["lift"] = counts.confidence / counts[target].map(rates).astype(float)
    return counts


def mine(df, train):
    # Enumerate every nonempty subset of the three factors, with congestion as outcome.
    tables = []
    for size in range(1, len(FACTORS) + 1):
        for subset in combinations(FACTORS, size):
            keys = list(subset)
            counts = frequencies(df.loc[train], keys)
            keep = ((counts.support >= MIN_SUPPORT) & (counts.confidence >= MIN_CONFIDENCE)
                    & (counts.lift > 1))
            tables.append(counts.loc[keep])
    rules = pd.concat(tables, ignore_index=True).sort_values(
        ["lift", "support"], ascending=False).reset_index(drop=True)
    test = df.loc[~train]
    rows = []
    for _, rule in rules.iterrows():
        mask = np.ones(len(test), dtype=bool)
        for key in FACTORS:
            if pd.notna(rule[key]):
                mask &= test[key].eq(rule[key]).to_numpy()
        positive = test.congestion_category.eq(rule.congestion_category).to_numpy()
        hits = (mask & positive).sum()
        confidence = hits / mask.sum() if mask.any() else np.nan
        rows.append(dict(test_eligible=mask.sum(), test_matches=hits,
                         test_support=hits / len(test), test_confidence=confidence,
                         test_lift=confidence / positive.mean() if positive.any() else np.nan))
    logger.info("Retained %d rules ranked only by training lift", len(rules))
    return pd.concat([rules, pd.DataFrame(rows)], axis=1)


def run():
    df, train, cuts = conditions()
    model, scores, profiles = cluster(df, train)
    rules = mine(df, train)
    folder = HERE / "models"
    folder.mkdir(exist_ok=True)
    joblib.dump(dict(model=model, features=INPUTS, quartiles=cuts, version="1.0"),
                folder / "traffic_clusters.joblib", compress=3)
    for name, table in [("cluster_selection", scores), ("cluster_profiles", profiles),
                        ("congestion_rules", rules)]:
        table.to_csv(HERE / (name + ".csv"), index=False, float_format="%.8f")
    logger.info("Saved K-means and three result tables")
    return scores, profiles, rules


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
