import numpy as np
import pandas as pd

from localecanada import ontario
from localecanada.clues import History
from localecanada.projection import fill
from test_blend import history


def test_known_numbers_stay_and_gaps_are_projected():
    h = history(True, 1)
    beds, adm, lab = h.beds.copy(), h.admissions.copy(), h.lab.copy()
    beds.iloc[-1, 1] = adm.iloc[-1, 1] = lab.iloc[-1] = np.nan
    f = fill(History(beds, adm, lab))
    for name in ("beds", "admissions"):
        new, old = getattr(f, name), getattr(h, name)
        assert new.notna().all().all() and np.allclose(new[["Ontario", "West"]], old[["Ontario", "West"]])
        assert 0.6 < new.iloc[-1, 1] / old.iloc[-1, 1] < 1.6
    assert np.allclose(f.lab[:-1], h.lab[:-1]) and 0.6 < f.lab.iloc[-1] / h.lab.iloc[-1] < 1.6


def test_the_projection_uses_what_is_known_for_that_week():
    h = history(True, 1)
    beds = h.beds.copy()
    beds.iloc[-1, 1] = np.nan
    low = fill(History(beds, h.admissions, h.lab)).beds.iloc[-1, 1]
    beds.iloc[-1, 0] *= 1.8   # Ontario jumps
    assert fill(History(beds, h.admissions, h.lab)).beds.iloc[-1, 1] > low


def test_complete_data_is_unchanged():
    h = history(False, 2)
    assert np.allclose(fill(h).beds, h.beds)


def test_only_the_open_end_is_blanked():
    weeks = pd.date_range("2026-01-03", periods=5, freq="7D")
    cleaned = pd.DataFrame({"West": [1.0, 1, 2, 2, 2]}, weeks)
    filled = pd.DataFrame({"West": [False, True, False, True, True]}, weeks)
    assert ontario.open_end(cleaned, filled).West.isna().tolist() == [False, False, False, True, True]
