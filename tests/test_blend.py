import numpy as np
import pandas as pd
import pytest

from localecanada import cleaning, clues
from localecanada.models.blend import Blend

NONE = pd.DataFrame({"series": [], "virus": [], "location": [], "week": []})


def weekly(values, start="2023-01-07"):
    return pd.DataFrame({"Ontario": values}, index=pd.date_range(start, periods=len(values), freq="7D"))


def test_a_missing_week_gets_the_previous_number():
    t = weekly([10, 20, np.nan, 40])
    fixed, filled = cleaning.clean(t.drop(t.index[1]), "beds", "covid", NONE)   # one row absent, one empty
    assert fixed.Ontario.tolist() == [10, 10, 10, 40]
    assert filled.Ontario.tolist() == [False, True, True, False]


def test_long_gaps_are_not_filled_forever():
    fixed, _ = cleaning.clean(weekly([10] + [np.nan] * 5 + [9]), "beds", "covid", NONE)
    assert fixed.Ontario.isna().sum() == 2


def test_false_zeros_before_measurement_are_dropped():
    fixed, _ = cleaning.clean(weekly([0, 0, 540, 492], "2022-11-19"), "beds", "flu", NONE)
    assert fixed.Ontario.tolist() == [540, 492]


def test_known_errors_are_replaced():
    t = weekly([129, 225, 138], "2024-07-20").rename(columns={"Ontario": "East"})
    assert cleaning.clean(t, "beds", "covid")[0].East.tolist() == [129, 129, 138]
    assert (cleaning.known_errors().week.dt.day_of_week == 5).all()


def history(seasonal, seed):
    rng, weeks = np.random.default_rng(seed), pd.date_range("2022-12-03", periods=150, freq="7D")
    wave = 200 * np.exp(1.5 * np.cos(2 * np.pi * (np.asarray(weeks.day_of_year) - 10) / 365))
    beds = pd.DataFrame({p: wave * s * np.exp(rng.normal(0, 0.1, 150)) for p, s in (("Ontario", 1), ("East", 0.3), ("West", 0.2))}, index=weeks)
    return clues.History(beds, beds * 0.9, pd.Series(wave / 100, weeks), seasonal)


@pytest.fixture(scope="module")
def trained():
    h = {"flu": history(True, 1), "covid": history(False, 2)}
    return h, Blend([0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975]).train(h, steps=(1, 4))


def test_forecasts_are_ordered_and_sensible(trained):
    h, model = trained
    for virus in h:
        for step in (1, 4):
            q = model.forecast(virus, h[virus], "East", step)
            assert (np.diff(q) >= 0).all() and (q >= 0).all()
            assert 0.2 < q[3] / h[virus].beds.East.iloc[-1] < 5


def test_clues_match_their_names_and_use_no_later_week(trained):
    h = trained[0]["flu"]
    early = clues.History(h.beds[:100], h.admissions[:100], h.lab[:100])
    a, b = clues.table(h, "East")[2][99], clues.table(early, "East")[2][99]
    assert len(a) == len(clues.NAMES)
    levels = [i for i, n in enumerate(clues.NAMES) if "level" in n or n == "lab vs beds"]   # these use the mean of the known past
    assert np.allclose(np.delete(a, levels), np.delete(b, levels))


def test_missing_newest_week_is_refused(trained):
    h, model = trained
    bad = clues.History(h["flu"].beds.copy(), h["flu"].admissions, h["flu"].lab)
    bad.beds.iloc[-1, 1] = np.nan
    with pytest.raises(ValueError, match="missing data"):
        model.forecast("flu", bad, "East", 1)
