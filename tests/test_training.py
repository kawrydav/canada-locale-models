from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from localecanada import clues, europe, labs, training
from localecanada.models.blend import Blend

LEVELS = [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975]
MIX = {"qtrees": 0.75, "trees": 0.25}
WEEKS = pd.date_range("2022-09-03", periods=150, freq="7D")


def lab_histories():
    out = {}
    for k, virus in enumerate(("flu", "covid")):
        rng = np.random.default_rng(k)
        wave = 10 * np.exp(np.cos(2 * np.pi * (np.asarray(WEEKS.day_of_year) - 10) / 365) - 0.01 * np.arange(150) * k)
        main = pd.DataFrame({p: wave * np.exp(rng.normal(0, 0.1, 150)) for p in ("ca", "on", "qc", "US", "R1")}, index=WEEKS)
        out[virus] = labs.LabHistory(main, seasonal=virus != "covid")
    return out


def test_recent_level_uses_only_the_past_year():
    s = pd.Series(np.r_[np.full(60, 9.0), np.full(60, 1.0)])
    assert clues.level(s, False).iloc[-1] == -4 and clues.level(s, True).iloc[-1] == 0
    assert clues.level(s, True).isna().sum() == 25


def test_recent_changes_only_the_level_clues():
    h = lab_histories()["covid"]
    a, b = h.table("on")[2], replace(h, recent=True).table("on")[2]
    differs = [n for i, n in enumerate(labs.NAMES) if not np.array_equal(a[60:, i], b[60:, i])]
    assert differs == ["level"]
    beds = pd.DataFrame({"Ontario": h.main["on"], "East": h.main["qc"]})
    h = clues.History(beds, beds, h.main["ca"], seasonal=False)
    a, b = h.table("East")[2], replace(h, recent=True).table("East")[2]
    assert [n for i, n in enumerate(clues.NAMES) if not np.allclose(a[60:, i], b[60:, i])] == ["beds level", "lab level", "lab vs beds"]


def test_europe_is_complete_enough():
    places = europe.load()
    assert len(places) == 23 and "EU" in places
    for h in places.values():
        assert (h.main.index.day_of_week == 5).all() and h.main.max().max() <= 100
    assert all(np.isfinite(replace(h, recent=True).table(p)[2]).all(axis=1).sum() >= 60 for p, h in places.items())
    nation = np.log1p(places["Poland"].main["EU"]).diff()
    assert np.allclose(places["Poland"].table("Poland")[2][50:60, 4], nation[50:60])   # compared with Europe, not the US


@pytest.fixture(scope="module")
def forecasters():
    h, base = lab_histories(), {"quantiles": LEVELS, "mix": MIX}
    return h, training.Forecaster(base, h, [2]), training.Forecaster({**base, "average_covid_levels": True, "learn_from_europe": True}, h, [2])


def test_flu_keeps_its_model_and_covid_is_an_average(forecasters):
    h, plain, both = forecasters
    alone = Blend(LEVELS, MIX).train(h, steps=[2])
    for virus in h:
        assert np.array_equal(plain.forecast(virus, "on", 2), alone.forecast(virus, h[virus], "on", 2))
    assert np.array_equal(both.forecast("flu", "on", 2), plain.forecast("flu", "on", 2))
    q = both.forecast("covid", "on", 2)
    assert (np.diff(q) >= 0).all() and not np.array_equal(q, plain.forecast("covid", "on", 2))
    (old, a), (new, b) = both.parts["covid"]
    assert not a.recent and b.recent
    assert np.allclose(q, (old.forecast("covid", a, "on", 2) + new.forecast("covid", b, "on", 2)) / 2)
