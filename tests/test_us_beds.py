import numpy as np
import pandas as pd
import pytest

from localecanada import clues, us_beds
from localecanada.challenges import load
from localecanada.models.blend import Blend

LEVELS = [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975]


@pytest.fixture(scope="module")
def states():
    return us_beds.load()


def test_every_state_has_all_three_viruses(states):
    assert {v: len(s) for v, s in states.items()} == {"flu": 52, "covid": 52, "rsv": 52}
    ny = states["flu"]["NY"]
    assert (ny.beds.index.day_of_week == 5).all() and ny.beds.NY.max() > 1000
    assert ny.beds.NY[us_beds.VOLUNTARY].isna().all()                       # weeks of voluntary reporting are left out
    assert states["flu"]["NY"].seasonal and not states["covid"]["NY"].seasonal


def test_only_the_beds_challenge_learns_from_them():
    assert [name for name, c in load().items() if c.get("learn_from_us_beds")] == ["ontario-beds"]


def test_extra_places_change_the_forecast_but_are_not_forecast(states):
    weeks = pd.date_range("2022-12-03", periods=150, freq="7D")
    wave = 200 * np.exp(1.5 * np.cos(2 * np.pi * (np.asarray(weeks.day_of_year) - 10) / 365))
    beds = pd.DataFrame({p: wave * s * np.exp(np.random.default_rng(i).normal(0, 0.1, 150)) for i, (p, s) in enumerate((("Ontario", 1), ("East", 0.3)))}, index=weeks)
    h = {"flu": clues.History(beds, beds * 0.9, pd.Series(wave / 100, weeks))}
    some = {"flu": {k: states["flu"][k] for k in ("NY", "OH", "MI")}}
    alone, none, more = (Blend(LEVELS).train(h, steps=(2,), extra=e) for e in (None, {}, some))
    q = [m.forecast("flu", h["flu"], "East", 2, parts=True) for m in (alone, none, more)]
    assert all((q[0][k] == q[1][k]).all() for k in q[0])
    assert (q[0]["qtrees"] != q[2]["qtrees"]).any() and (np.diff(q[2]["blend"]) >= 0).all()
    assert (q[0]["own_past"] == q[2]["own_past"]).all()                     # each place's own past is untouched
    assert list(h["flu"].main) == ["Ontario", "East"]
