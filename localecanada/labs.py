"""The inputs for Canada-wide lab positivity: percent of tests positive for flu, COVID and RSV in Canada, its provinces and territories.

The 10 US health regions are extra places to learn from (us-positivity.csv, from the CDC, public domain). They are never forecast,
so that file does not need to be kept up to date.
"""
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .challenges import ROOT
from .cleaning import clean
from .clues import level, week_weights
from .models.blend import PENALTY, ridge

RAW = "https://raw.githubusercontent.com/ai4castinghub/rvdss-forecast/"
ARCHIVE = RAW + "de414e8424d608beb6856471d34a5e99a89898b4/auxiliary-data/target-data-archive/"   # past seasons, always the same version
FILES = {"labs.csv": RAW + "main/auxiliary-data/concatenated_rvdss_data.csv"}   # August 2019 on
OLD = {f"labs-{y}.csv": f"{ARCHIVE}season_{y}_{y + 1}/target_rvdss_data.csv" for y in range(2013, 2019)}
# labs.csv lacks most provinces' flu and RSV in these two seasons; the counts of tests are there
COUNTS = {f"labs-counts-{y}.csv": f"{ARCHIVE}season_{y}_{y + 1}/respiratory_detections.csv" for y in (2023, 2024)}
COLUMNS = {"flu_pct_positive": "flu", "sarscov2_pct_positive": "sarscov2", "rsv_pct_positive": "rsv"}   # column in labs.csv: name in the counts
COVID = "sarscov2_pct_positive"
PLACES = ["ca", "ab", "bc", "mb", "nb", "nl", "ns", "nt", "nu", "on", "pe", "qc", "sk", "yt", "atlantic", "prairies", "territories"]
NATION, US = "ca", "US"
NAMES = ["growth", "growth, week before", "vs the last 4 weeks", "level", "national growth", "national growth, week before", "vs national level",
         "usual jump", "season 1", "season 2", "season 3", "season 4"]


@dataclass
class LabHistory:
    """One virus as known at a deadline. Weeks in rows, places in columns, Canadian and US."""
    main: pd.DataFrame
    seasonal: bool = True
    recent: bool = False   # see clues.History
    abroad: str = "US"     # the total that places outside Canada are compared with

    def table(self, place):
        """(weeks, log level, clues) with one row per week; unknown clues are nan."""
        weeks = self.main.index
        s, nation = np.log1p(self.main[place]), np.log1p(self.main[NATION if place in PLACES else self.abroad])
        growth, year = s.diff(), 2 * np.pi * np.asarray(weeks.day_of_year) / 365.25
        season = [f(k * year) if self.seasonal else np.zeros(len(weeks)) for k in (1, 2) for f in (np.sin, np.cos)]
        columns = [growth, growth.shift(), s - s.rolling(4, min_periods=3).mean(), level(s, self.recent), nation.diff(), nation.diff().shift(), s - nation,
                   growth.abs().rolling(20, min_periods=5).mean(), *season]
        X = np.column_stack([np.asarray(c, float) for c in columns])
        if self.seasonal:   # flu and RSV had no season in the first pandemic winter
            X[(weeks > "2020-03-14") & (weeks < "2021-09-01")] = np.nan
        return weeks, s.to_numpy().copy(), X


def update(folder=ROOT / "data"):
    """Download the latest file, and past seasons if they are not there yet. A file is only replaced by a complete download."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in {**FILES, **OLD, **COUNTS}.items():
        path = folder / name
        if name not in FILES and path.exists():
            continue
        with urllib.request.urlopen(url, timeout=90) as reply:
            content = reply.read()
        part = path.with_suffix(".part")
        part.write_bytes(content)
        part.replace(path)


def canada(folder):
    """{column: percent positive by week and place} as in the files."""
    folder = Path(folder)
    newest = pd.read_csv(folder / "labs.csv").sort_values("Season", kind="stable")   # a week in two seasons: the newer one counts
    t = pd.concat([pd.read_csv(folder / name) for name in OLD] + [newest])
    t["place"], t["week"] = t.geo_value.replace("yk", "yt"), pd.to_datetime(t.time_value)
    counts = pd.concat([pd.read_csv(folder / name, encoding="latin-1", low_memory=False) for name in COUNTS])
    counts = counts[counts.geo_value.isin(PLACES)].sort_values("issue", kind="stable")
    counts["week"] = pd.to_datetime(counts.time_value)
    out = {}
    for column, name in COLUMNS.items():
        x = t.dropna(subset=[column]).drop_duplicates(["week", "place"], keep="last").pivot(index="week", columns="place", values=column)
        c = counts.dropna(subset=[f"{name}_tests", f"{name}_positive_tests"]).drop_duplicates(["week", "geo_value"], keep="last")
        c = c[c[f"{name}_tests"] > 0].set_index(["week", "geo_value"])
        out[column] = x.combine_first((100 * c[f"{name}_positive_tests"] / c[f"{name}_tests"]).unstack())[PLACES]
    return out


def newest(folder=ROOT / "data"):
    """The newest week with a number for Canada, for the virus that is furthest behind."""
    t = pd.read_csv(Path(folder) / "labs.csv")
    t = t[t.geo_value == NATION]
    return {"labs": min(pd.to_datetime(t.time_value[t[c].notna()]).max() for c in COLUMNS)}


def fill(h):
    """Our own projection for Canadian places without a number in the newest weeks, from Canada's growth and the place's past."""
    main = h.main.copy()
    ends = main[PLACES].apply(pd.Series.last_valid_index)
    for week in main.index[main.index > ends.min()]:
        before = LabHistory(main[main.index < week], h.seasonal)
        nation = np.log1p(main[NATION])
        now, X, y, w = nation.diff()[week], [], [], []
        for place in PLACES[1:]:
            weeks, s, clues = before.table(place)
            x, g = np.c_[np.ones(len(s) - 1), nation.diff()[weeks[1:]], clues[:-1]], np.diff(s)
            ok = np.isfinite(x).all(axis=1) & np.isfinite(g)
            X.append(x[ok]); y.append(g[ok]); w.append(week_weights(h, weeks)[:-1][ok])
        b = ridge(np.concatenate(X), np.concatenate(y), np.concatenate(w), PENALTY)
        for place in ends.index[ends < week]:
            _, s, clues = before.table(place)
            main.loc[week, place] = np.clip(np.expm1(s[-1] + np.r_[1.0, now, clues[-1]] @ b), 0, 100)
    return LabHistory(main, h.seasonal)


def load(folder=ROOT / "data"):
    """{column: LabHistory}, cleaned, up to the newest week with a number for Canada."""
    last, out = newest(folder)["labs"], {}
    us = pd.read_csv(ROOT / "us-positivity.csv", parse_dates=["week"])
    for column, percent in canada(folder).items():
        percent = percent[(percent.index >= ("2022-09-01" if column == COVID else "2013-08-31")) & (percent.index <= last)]
        other = us[us.series == column].set_index("week").drop(columns="series")
        other = other[(other.index >= ("2021-09-01" if column == COVID else "2010-10-01")) & (other.index <= last)]
        cleaned, filled = clean(percent.join(other, how="outer"), "labs", COLUMNS[column])
        h = LabHistory(cleaned.mask(filled[::-1].cummin()[::-1]), seasonal=column != COVID)
        missing = h.main.columns[h.main.iloc[-1].isna() & h.main.columns.isin(PLACES)]
        if len(missing):
            print(f"CHECK: {column} {last.date()} not out, projected: {', '.join(missing)}")
        out[column] = fill(h)
    return out
