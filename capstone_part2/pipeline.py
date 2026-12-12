"""Part 2 Task 1: validate and clean the Metro Interstate traffic observations."""

import argparse
import logging
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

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


CHARTS = ("hourly.png", "weekly.png", "congestion.png")


def destinations(source, output):
    if output is None and source == SOURCE:
        return OUTPUT, FEATURES, HERE / "figures", LOG
    if output is None:
        folder = OUTPUT.parent / "practice" / source.stem
        return folder / OUTPUT.name, folder / FEATURES.name, folder / "figures", folder / LOG.name
    if output.suffix.lower() != ".csv":
        raise ValueError("Choose a CSV output path")
    return (output, output.with_name(output.stem + "_features.csv"),
            output.with_name(output.stem + "_figures"), output.with_suffix(".log"))


def publish(files, stage):
    backups = {}
    for i, target in enumerate(files):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            backups[target] = copy2(target, stage / f"backup{i}")
    replaced = []
    try:
        for target, pending in files.items():
            pending.replace(target)
            replaced.append(target)
    except OSError:
        for target in reversed(replaced):
            if target in backups:
                backups[target].replace(target)
            else:
                target.unlink(missing_ok=True)
        raise


def run(source, output, features, figures):
    cleaned = clean(load_csv(source))
    hourly = feature_engineering.build_features(cleaned)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder)
        files = {output: stage / "clean.csv", features: stage / "features.csv"}
        for frame, target in [(cleaned, output), (hourly, features)]:
            frame.to_csv(files[target], index=False, date_format="%Y-%m-%d %H:%M:%S")
        visualizations.make_figures(hourly, stage / "figures")
        for name in CHARTS:
            files[figures / name] = stage / "figures" / name
        if any(path.stat().st_size == 0 for path in files.values()):
            raise ValueError("Empty output")
        publish(files, stage)
    for frame, target in [(cleaned, output), (hourly, features)]:
        logger.info("Saved %s: %d rows, %d columns", target.name, *frame.shape)
    logger.info("Published three charts to %s", figures.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path)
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
        output, features, figures, log = destinations(args.input, args.output)
        protected = {SOURCE.resolve(), args.input.resolve()}
        if args.output is not None or args.input != SOURCE:
            protected.update(path.resolve() for path in (OUTPUT, FEATURES, LOG))
            protected.update((HERE / "figures" / name).resolve() for name in CHARTS)
        targets = [output, features, log, *(figures / name for name in CHARTS)]
        if any(path.resolve() in protected for path in targets):
            raise ValueError("Choose separate paths for practice and source files")
        log.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
        for target in loggers:
            target.addHandler(file_handler)
        run(args.input, output, features, figures)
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
