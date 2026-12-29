from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from localecanada import challenges, network, training
from localecanada.clues import History

BEDS = challenges.load()["ontario-beds"]
Q = BEDS["quantiles"]
WEEKS = pd.date_range("2023-01-07", periods=130, freq="7D")


def history(seed, seasonal=True, places=("Ontario", "East", "West")):
    rng = np.random.default_rng(seed)
    wave = 200 * np.exp(1.5 * np.cos(2 * np.pi * (np.asarray(WEEKS.day_of_year) - 10) / 365))
    beds = pd.DataFrame({p: wave / (i + 1) * np.exp(rng.normal(0, 0.1, len(WEEKS))) for i, p in enumerate(places)}, index=WEEKS)
    return History(beds, beds * 0.9, pd.Series(wave / 100, WEEKS), seasonal)


HISTORIES = {"flu": history(1), "covid": history(2, False), "rsv": history(3)}
STATES = {v: {s: history(10 * i + j, v != "covid", ("Ontario", s)) for j, s in enumerate(("NY", "CA"))} for i, v in enumerate(HISTORIES, 1)}
STATES = {v: {s: replace(h, beds=h.beds, admissions=h.admissions[[s]]) for s, h in x.items()} for v, x in STATES.items()}
US = {v: pd.DataFrame({"36": h.beds["East"], "06": h.beds["West"], "US": h.beds["Ontario"] * 10}) for v, h in HISTORIES.items()}


def test_file_of_us_admissions():
    us = network.admissions()
    assert set(us) == {"flu", "covid", "rsv"}
    for virus, t in us.items():
        assert t.index[-1] == pd.Timestamp("2026-12-12") and (t.index.day_of_week == 5).all() and t.shape[1] == 53
        assert (t.min() >= 0).all()
    assert us["rsv"].index[0] == pd.Timestamp("2024-11-09")


def test_inputs_use_no_later_week():
    h = HISTORIES["flu"]
    cut = replace(h, beds=h.beds.iloc[:-5], admissions=h.admissions.iloc[:-5], lab=h.lab.iloc[:-5])
    a, b = network.place_rows(h, "East")[2][:-5], network.place_rows(cut, "East")[2]
    same = [c for c in range(a.shape[1]) if c != 3 * network.BACK + 1]   # the level against all known weeks shifts as a whole
    assert np.allclose(a[:, same], b[:, same], equal_nan=True)


def test_forecasts_are_ordered_sensible_and_repeatable():
    pytest.importorskip("torch")
    make = lambda: network.Network(seeds=1, passes_all=2, passes_own=1).train(HISTORIES, STATES, US)
    one, two = make(), make()
    for virus, h in HISTORIES.items():
        for step in (1, 6):
            q = one.forecast(virus, h, "East", step, Q)
            assert len(q) == len(Q) and (np.diff(q) >= 0).all() and (q >= 0).all()
            assert 0.1 < q[3] / h.beds.East.iloc[-1] < 10
            assert np.array_equal(q, two.forecast(virus, h, "East", step, Q))


class Fixed:
    def train(self, *a):
        return self

    def forecast(self, *a):
        return np.full(len(Q), 7.0)


def forecaster(monkeypatch, net):
    monkeypatch.setattr(training.us_beds, "load", lambda: STATES)
    monkeypatch.setattr(training.network, "Network", net)
    monkeypatch.setattr(training.Blend, "train", lambda self, *a, **k: self)
    monkeypatch.setattr(training.Blend, "forecast", lambda self, *a: np.full(len(Q), 3.0))
    return training.Forecaster(BEDS, HISTORIES, [1])


def test_the_network_has_half_of_the_beds_forecast_only(monkeypatch):
    assert BEDS["network_share"] == 0.5 and "network_share" not in challenges.load()["canada-labs"]
    f = forecaster(monkeypatch, lambda **k: Fixed())
    assert np.allclose(f.forecast("covid", "East", 1), 5.0)


def test_the_blend_goes_on_without_the_network(monkeypatch, capsys):
    class Missing(Fixed):
        def train(self, *a):
            raise network.Unavailable("PyTorch is not installed")
    f = forecaster(monkeypatch, lambda **k: Missing())
    assert np.allclose(f.forecast("flu", "East", 1), 3.0)
    assert "without the neural network" in capsys.readouterr().out
