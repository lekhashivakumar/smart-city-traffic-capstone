"""Plots for the observed westbound I-94 hours."""
import logging

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

logger = logging.getLogger(__name__)
NAVY, TEAL, GOLD = "#143956", "#00786E", "#B45613"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def canvas(period, title, units):
    fig = Figure(figsize=(10, 4.25), dpi=160)
    ax = fig.subplots()
    fig.subplots_adjust(left=.09, right=.97, bottom=.16, top=.76)
    fig.text(.04, .925, title, fontsize=17, weight="bold", color=NAVY)
    fig.text(.04, .843, units, color="#456172", fontsize=11)
    fig.text(.04, .035, f"Westbound I-94    /    {period}    /    Observed hours only",
             fontsize=9, color="#456172")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=NAVY, pad=6)
    ax.grid(axis="y", color="#E2EAEF")
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    return fig, ax


def save(fig, folder, name):
    path = folder / name
    fig.savefig(path)
    logger.info("Prepared figure %s/%s", folder.name, name)


def make_figures(df, folder):
    start, end = df.date_time.min(), df.date_time.max()
    fmt = "%d %B %Y" if (end - start).days < 62 else "%B %Y"
    period = start.strftime(fmt) + " to " + end.strftime(fmt)
    folder.mkdir(parents=True, exist_ok=True)
    fig, ax = canvas(period, "Traffic by hour of day", "Mean vehicles per hour, local time")
    for flag, name, color in [(0, "Weekday", NAVY), (1, "Weekend", TEAL)]:
        series = df[df.is_weekend == flag].groupby("hour").traffic_volume.mean().reindex(range(24))
        ax.plot(series.index, series, color=color, label=name, lw=2.7,
                linestyle="--" if flag else "-", marker="o", ms=4)
    ax.set_xticks(range(0, 24, 2), [f"{h:02}:00" for h in range(0, 24, 2)])
    ax.set(xlim=(0, 23), ylim=(0, None))
    ax.legend(loc="upper left", frameon=False)
    save(fig, folder, "hourly.png")

    fig, ax = canvas(period, "Traffic by day of the week", "Mean vehicles per observed hour")
    means = df.groupby("day_of_week").traffic_volume.mean().reindex(range(7))
    bars = ax.bar(DAYS, means, color=[NAVY]*5 + [TEAL]*2, width=.65)
    ax.bar_label(bars, labels=[f"{v:,.0f}" if np.isfinite(v) else "" for v in means],
                 color=NAVY, padding=4, weight="bold")
    ax.margins(y=.18)
    save(fig, folder, "weekly.png")

    fig, ax = canvas(period, "Weekday hours above 5,500 vehicles",
                     "Percentage of observed weekdays exceeding the Part 1 threshold at each hour")
    weekdays = df[df.is_weekend == 0]
    rates = weekdays.traffic_volume.gt(5500).groupby(weekdays.hour).mean().reindex(range(24))
    ax.bar(rates.index, rates*100, color=[GOLD if v >= .5 else TEAL for v in rates])
    ax.set_xticks(range(24), [f"{h:02}" for h in range(24)])
    ax.set(xlim=(-.6, 23.6), ylim=(0, 100))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    save(fig, folder, "congestion.png")
