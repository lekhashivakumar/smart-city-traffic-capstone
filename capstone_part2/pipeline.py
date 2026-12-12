"""Part 2 Task 1: validate and clean the Metro Interstate traffic observations."""

import argparse
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import feature_engineering
import visualizations

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
SOURCE = DATA / "Metro_Interstate_Traffic_Volume.csv"
OUTPUT = DATA / "processed" / "traffic_clean.csv"
FEATURES = OUTPUT.with_name("traffic_features.csv")
LOG = HERE / "pipeline.log"
COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main",
    "weather_description", "date_time", "traffic_volume",
]


def load_csv(path):
    # The literal holiday label "None" is meaningful, not missing.
    frame = pd.read_csv(path, keep_default_na=False, dtype=str, encoding="utf-8-sig")
    logger.info("Loaded %s: %d rows, %d columns", path.name, *frame.shape)
    missing = sorted(set(COLUMNS) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(COLUMNS))
    if missing or extra or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(f"Invalid CSV schema or row width. Missing: {missing}. Extra: {extra}")
    if frame.empty:
        raise ValueError("CSV has headers but no observations")
    logger.info("Validated all nine source columns")
    return frame[COLUMNS].copy()


def report_change(count, action):
    level = logging.WARNING if count else logging.INFO
    logger.log(level, "%s: %d %s", action, count, "row" if count == 1 else "rows")


def clean_categories(df):
    for name in ("holiday", "weather_main", "weather_description"):
        original = df[name]
        values = original.str.strip().str.replace(r"\s+", " ", regex=True)
        if name == "holiday":
            values = values.str.title().replace({"New Year's Day": "New Years Day"})
        elif name == "weather_main":
            values = values.str.capitalize()
        else:
            values = values.str.lower()
        values = values.replace("", "Unknown").fillna("Unknown")
        report_change(original.fillna("").ne(values).sum(), f"Standardised {name} or filled missing labels")
        df[name] = values


def impute_sensor(df, name, invalid, reason):
    """Use only valid readings in the same calendar year and month."""
    values = df[name].astype(float)
    invalid = invalid | ~np.isfinite(values)
    month = df["date_time"].dt.to_period("M")
    report_change(invalid.sum(), f"Detected missing or invalid {name} ({reason})")
    for period in sorted(month[invalid].unique()):
        in_month = month.eq(period)
        replace = in_month & invalid
        valid = values[in_month & ~invalid]
        if valid.empty:
            raise ValueError(f"No valid {name} readings for {period}")
        median = valid.median()
        logger.debug("%s %s median = %g from %d readings", period, name, median, len(valid))
        values.loc[replace] = median
        report_change(replace.sum(), f"Imputed {name} with {period} median due to {reason} or missing data")
    df[name] = values


def clean(frame):
    df = frame.copy()
    clean_categories(df)
    df["date_time"] = pd.to_datetime(
        df["date_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce"
    )
    bad_time = df["date_time"].isna() | df["date_time"].ne(df["date_time"].dt.floor("h"))
    report_change(bad_time.sum(), "Dropped invalid or non-hourly timestamps")
    df = df.loc[~bad_time].copy()
    for name in ("traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all"):
        df[name] = pd.to_numeric(df[name], errors="coerce")
    volume = df["traffic_volume"]
    bad_volume = ~np.isfinite(volume) | (volume < 0) | (volume % 1 != 0)
    report_change(bad_volume.sum(), "Dropped missing, negative or fractional traffic counts")
    df = df.loc[~bad_volume].copy()
    if df.empty:
        raise ValueError("No usable traffic observations remain")
    df["traffic_volume"] = df["traffic_volume"].astype("int64")
    report_change(df.duplicated().sum(), "Removed duplicate rows after standardisation")
    df = df.drop_duplicates().copy()
    if df.groupby("date_time")["traffic_volume"].nunique().gt(1).any():
        raise ValueError("Conflicting vehicle counts at one or more timestamps")

    impute_sensor(df, "temp", df.temp <= 0, "Kelvin <= 0")
    impute_sensor(df, "rain_1h", ~df.rain_1h.between(0, 9000), "rain outside 0-9000 mm")
    impute_sensor(df, "snow_1h", df.snow_1h < 0, "negative snow")
    impute_sensor(df, "clouds_all", ~df.clouds_all.between(0, 100), "cloud cover outside 0-100%")
    report_change(df.duplicated().sum(), "Removed rows made identical by imputation")
    df = df.drop_duplicates().sort_values("date_time", kind="stable").reset_index(drop=True)
    logger.info("Validated %d distinct hours; retained separate weather observations",
                df["date_time"].nunique())
    return df


def run(source=SOURCE, output=OUTPUT):
    if output.resolve() in {source.resolve(), SOURCE.resolve(), LOG.resolve()} or output.suffix.lower() != ".csv":
        raise ValueError("Choose a separate CSV output path")
    result = clean(load_csv(source))
    save_csv(result, output)
    return result


def save_csv(result, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    # Replace the previous result only after the complete CSV has been written.
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        result.to_csv(pending, index=False, date_format="%Y-%m-%d %H:%M:%S")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    logger.info("Saved %s: %d rows, %d columns", output.name, *result.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(module)s | %(message)s")
    loggers = [logger, feature_engineering.logger, visualizations.logger]
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    for target in loggers:
        target.setLevel(logging.DEBUG if args.debug else logging.INFO)
        target.propagate = False
        target.addHandler(console)
    handlers = [console]
    try:
        file_handler = logging.FileHandler(LOG, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
        for target in loggers:
            target.addHandler(file_handler)
        feature_path = args.output.with_name(args.output.stem + "_features.csv") if args.output != OUTPUT else FEATURES
        if feature_path.resolve() in {args.input.resolve(), SOURCE.resolve()}:
            raise ValueError("Feature output would overwrite the input")
        cleaned = run(args.input, args.output)
        hourly = feature_engineering.build_features(cleaned)
        save_csv(hourly, feature_path)
        figures = HERE / "figures" if args.output == OUTPUT else args.output.parent / "figures"
        visualizations.make_figures(hourly, figures)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, OverflowError):
        logger.error("Pipeline stopped. Check the CSV and file permissions.", exc_info=True)
        return 1
    finally:
        for handler in handlers:
            for target in loggers:
                target.removeHandler(handler)
            handler.close()
    return 0


if __name__ == "__main__":
    if main():
        raise SystemExit(1)
