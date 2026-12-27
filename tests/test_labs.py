from datetime import date

import numpy as np
import pandas as pd
import pytest

from localecanada import __main__ as main
from localecanada import challenges, labs, weekly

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
