import numpy as np
import pandas as pd
import pytest

from localecanada import challenges, data, scoring, submission

BOTH = challenges.load()


def forecast(challenge):
    rows = [(t, g, h) for t in challenge["targets"] for g in challenge["locations"] for h in challenge["horizons"]]
    f = pd.DataFrame(rows, columns=["target", "location", "horizon"])
    for i, q in enumerate(challenge["quantiles"]):
        f[q] = 10.4 + i
    return f


@pytest.mark.parametrize("name", BOTH)
def test_a_full_forecast_passes(name):
    t = submission.table(forecast(BOTH[name]), "2027-01-02", BOTH[name])
    assert list(t.columns) == submission.COLUMNS
    assert len(t) == 3 * len(BOTH[name]["locations"]) * 4 * 7
    assert set(t[t.horizon == 3].target_end_date) == {"2027-01-23"}


def test_beds_are_rounded_outwards_from_the_median():
    t = submission.table(forecast(BOTH["ontario-beds"]), "2027-01-02", BOTH["ontario-beds"])
    assert t.value.head(7).tolist() == [10, 11, 12, 13, 15, 16, 17]


@pytest.mark.parametrize("change, message", [
    (lambda t: t.iloc[1:], "missing"),
    (lambda t: pd.concat([t, t.head(1)]), "twice"),
    (lambda t: t.assign(value=-1), "out of range"),
    (lambda t: t.assign(value=t.value.to_numpy()[::-1]), "order"),
    (lambda t: t.assign(reference_date="2027-01-01"), "Saturday"),
    (lambda t: t.assign(reference_date="2027-06-05"), "season"),
])
def test_bad_files_are_refused(change, message):
    c = BOTH["canada-labs"]
    with pytest.raises(ValueError, match=message):
        submission.check(change(submission.table(forecast(c), "2027-01-02", c)), c)


def raw(**extra):
    return pd.DataFrame({"time": ["2026-12-05", "2026-12-12"], "geo_value": "Ontario", "covid": [246, 325], "flu": [272, 358], "rsv": [25, np.nan], "Season": "2026-2027", **extra})


def test_tidy_drops_empty_weeks():
    t = data.tidy(raw(), BOTH["ontario-beds"])
    assert len(t) == 5 and t[t.target == "wk inc flu hosp"].value.tolist() == [272, 358]


def test_tidy_joins_split_weeks_but_refuses_conflicts():
    c = BOTH["ontario-beds"]
    assert len(data.tidy(pd.concat([raw(), raw(flu=[np.nan, 358])]), c)) == 5
    with pytest.raises(ValueError, match="two different"):
        data.tidy(pd.concat([raw(), raw(flu=[272, 1])]), c)


def test_tidy_prefers_the_newer_season():
    t = data.tidy(pd.concat([raw(), raw(flu=[1, 2], Season="2025-2026")]), BOTH["ontario-beds"])
    assert len(t) == 5 and t[t.target == "wk inc flu hosp"].value.tolist() == [272, 358]


def test_wis_equals_the_hubs_formula():
    q, v, y = BOTH["ontario-beds"]["quantiles"], [1, 2, 3, 5, 8, 9, 12], 10
    expected = abs(y - 5) / 2 + sum(a * (hi - lo) + max(lo - y, 0) + max(y - hi, 0) for a, lo, hi in ((0.025, 1, 12), (0.1, 2, 9), (0.25, 3, 8)))
    assert scoring.wis(q, [v], [y])[0] == pytest.approx(expected / 3.5)
