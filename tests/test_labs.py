from datetime import date

import numpy as np
import pandas as pd
import pytest

from localecanada import __main__ as main
from localecanada import challenges, cleaning, labs, weekly

LABS = challenges.load()["canada-labs"]


def history(seasonal=True, seed=0, weeks=200, last="2026-12-12"):
    rng, index = np.random.default_rng(seed), pd.date_range(end=last, periods=weeks, freq="7D")
    wave = 15 * np.exp(1.5 * np.cos(2 * np.pi * (np.asarray(index.day_of_year) - 10) / 365) - 1)
    return labs.LabHistory(pd.DataFrame({p: np.minimum(wave * np.exp(rng.normal(0, 0.1, weeks)), 100) for p in labs.PLACES + ["US", "R1"]}, index), seasonal)


def test_a_place_without_the_newest_number_is_projected_with_canada():
    h = history()
    h.main.loc[h.main.index[-1], "ab"] = np.nan
    same = labs.fill(h).main
    assert same.drop(columns="ab").equals(h.main.drop(columns="ab")) and 0.5 < same.ab.iloc[-1] / same.ab.iloc[-2] < 2
    h.main.loc[h.main.index[-1], "ca"] *= 1.5
    assert labs.fill(h).main.ab.iloc[-1] > same.ab.iloc[-1]


def test_clues_match_their_names_and_the_lost_winter_is_left_out():
    h = history(weeks=400)
    weeks, _, X = h.table("ab")
    assert X.shape[1] == len(labs.NAMES)
    assert np.isnan(X[(weeks > "2020-04-01") & (weeks < "2021-08-01")]).all() and np.isfinite(X[-1]).all()


def test_forecast_file_for_the_labs():
    t = weekly.build(LABS, {c: history(c != labs.COVID, i) for i, c in enumerate(labs.COLUMNS)}, date(2026, 12, 26))
    assert len(t) == 3 * 14 * 4 * 7 and t.value.between(0, 100).all() and set(t.location) == set(LABS["locations"])


def test_us_file():
    us = pd.read_csv("us-positivity.csv", parse_dates=["week"])
    assert set(us.series) == set(labs.COLUMNS) and (us.week.dt.day_of_week == 5).all()
    assert us.drop(columns=["series", "week"]).stack().between(0, 100).all()


@pytest.mark.parametrize("bad", ["first", "second"])
def test_trouble_with_one_challenge_does_not_stop_the_other(bad, capsys):
    done = []

    def job(c):
        if c["name"] == bad:
            raise OSError("no connection")
        done.append(c["name"])
    assert main.each({n: {"name": n} for n in ("first", "second")}, job) == 1 and len(done) == 1


def test_past_seasons_fill_in_but_the_latest_file_goes_first(tmp_path):
    old = pd.read_csv("past-labs.csv", parse_dates=["week"])
    assert set(old.series) == set(labs.COLUMNS) and (old.week.dt.day_of_week == 5).all() and not old.duplicated(["series", "week"]).any()
    values = old.set_index(["series", "week"])[labs.PLACES].stack().dropna()
    assert (values >= 0).all() and list(values.index[values > 100]) == [("flu_pct_positive", pd.Timestamp("2018-01-06"), "nl")]   # 112.5 in the source
    week = old[old.series == "flu_pct_positive"].dropna(subset=["ca", "on"]).week.iloc[-1]
    pd.DataFrame({"time_value": [f"{week.date()}"], "geo_value": "ca", "Season": "2024-2025", **dict.fromkeys(labs.COLUMNS, 77.0)}).to_csv(tmp_path / "labs.csv")
    now = labs.canada(tmp_path)["flu_pct_positive"]
    assert now.ca[week] == 77 and now.on[week] == old[(old.series == "flu_pct_positive") & (old.week == week)].on.item()


def test_the_record_of_corrections_is_complete_and_true():
    errors = cleaning.known_errors()
    assert errors.notna().all().all() and (errors.source_value != errors.used_instead).all()
    old = pd.read_csv("past-labs.csv", parse_dates=["week"])
    for e in errors[errors.series == "labs"].itertuples():
        t = old[old.series == next(c for c, name in labs.COLUMNS.items() if name == e.virus)].set_index("week")[labs.PLACES]
        assert t.loc[e.week, e.location] == e.source_value and cleaning.clean(t, "labs", e.virus)[0].loc[e.week, e.location] == e.used_instead
