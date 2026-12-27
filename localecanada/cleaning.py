"""Repairs obviously bad numbers before the models see them. The downloaded files are never changed.

1. Weeks before a series was measured are blank, not zero (the hub shows 0 flu and RSV beds before December 3, 2022).
2. Numbers listed in known-errors.csv are treated as missing. Its source_value, used_instead, why and added are a record for people.
3. A missing week gets the previous week's number, for at most MAX_WEEKS weeks in a row.
"""
import pandas as pd

from .challenges import ROOT

FIRST_WEEK = {("beds", "flu"): "2022-12-03", ("beds", "rsv"): "2022-12-03",
              ("admissions", "flu"): "2022-12-03", ("admissions", "rsv"): "2022-12-03"}
MAX_WEEKS = 3


def known_errors(path=ROOT / "known-errors.csv"):
    return pd.read_csv(path, parse_dates=["week"])


def clean(table, series, virus, errors=None):
    """table: one row per week (Saturdays), one column per location. Returns the repaired table and where numbers were filled in."""
    errors = known_errors() if errors is None else errors
    t = table.astype(float).sort_index()
    t = t.reindex(pd.date_range(t.index[0], t.index[-1], freq="7D"))
    if (series, virus) in FIRST_WEEK:
        t = t[t.index >= FIRST_WEEK[series, virus]]
    for e in errors[(errors.series == series) & (errors.virus == virus)].itertuples():
        if e.week in t.index and e.location in t.columns:
            t.loc[e.week, e.location] = float("nan")
    filled = t.ffill(limit=MAX_WEEKS)
    return filled, t.isna() & filled.notna()
