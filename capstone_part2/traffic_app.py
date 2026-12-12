"""Query the hourly data produced by pipeline.py."""
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
FEATURES = HERE.parent / "data" / "processed" / "traffic_features.csv"


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def query(args, data):
    if args.command == "date":
        try:
            day = datetime.strptime(args.day, "%Y-%m-%d").date()
        except ValueError:
            raise ValueError("Enter a real calendar date in YYYY-MM-DD format.") from None
        if str(day) != args.day:
            raise ValueError("Use YYYY-MM-DD, including leading zeros.")
        rows = data[data.date_time.dt.date == day]
        if rows.empty:
            raise ValueError(f"No observations for {day}. Check the date or recording gaps.")
        return (f"{day}: {len(rows)} observed hours, mean {rows.traffic_volume.mean():,.2f} vehicles/hour.\n"
                + rows[["hour", "traffic_volume", "temp_c", "congestion_category"]]
                .round(2).to_string(index=False))
    if args.command == "compare":
        return "\n".join(
            f"{'Weekend' if flag else 'Weekday'}: {len(rows):,} hours, "
            f"{rows.traffic_volume.mean():,.2f} vehicles/hour"
            for flag, rows in data.groupby("is_weekend"))
    flag = int(args.period == "weekend")
    means = data[data.is_weekend == flag].groupby("hour").traffic_volume.mean()
    if means.empty:
        raise ValueError(f"No {args.period} observations.")
    return f"Peak {args.period} hour: {means.idxmax():02d}:00, {means.max():,.2f} vehicles/hour"


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    parser = Parser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("date", help="Hourly readings for one date").add_argument("day", metavar="YYYY-MM-DD")
    sub.add_parser("compare", help="Compare weekday and weekend averages")
    sub.add_parser("peak", help="Find the busiest average hour").add_argument(
        "period", choices=["weekday", "weekend"])
    logger.info("Command and arguments: %r", args)
    try:
        options = parser.parse_args(args)
        data = pd.read_csv(FEATURES, parse_dates=["date_time"])
        if data.empty or not pd.api.types.is_datetime64_any_dtype(data.date_time):
            raise ValueError("Invalid hourly data. Run pipeline.py again.")
        print(query(options, data))
    except FileNotFoundError:
        logger.error("Hourly dataset missing. Run pipeline.py first.")
        return 1
    except (OSError, ValueError, KeyError) as error:
        logger.error("%s", error)
        return 2
    return 0


def cli(argv=None, log_path=HERE / "traffic_app.log"):
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(module)s | %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    handlers = [console]
    try:
        try:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
        except OSError:
            logger.error("Cannot open the command log. Check file permissions.")
            return 1
        handlers.append(file_handler)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return main(argv)
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    raise SystemExit(cli())
