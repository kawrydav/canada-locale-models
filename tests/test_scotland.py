import numpy as np
import pandas as pd

from localecanada import network, scotland
from localecanada.challenges import load
from localecanada.clues import PROVINCE
from localecanada.models.blend import MIN_WEEKS


def test_every_board_has_enough_weeks_of_all_three_viruses():
    boards = scotland.load()
    assert {v: len(b) for v, b in boards.items()} == {"flu": 11, "covid": 11, "rsv": 11}
    for virus, places in boards.items():
        for board, h in places.items():
            assert (h.beds.index.day_of_week == 5).all() and h.beds.index[-1] == pd.Timestamp("2026-12-19")
            assert (h.beds[board].dropna() <= h.beds[PROVINCE].dropna()).all() and h.beds.loc[scotland.FAULT].isna().all().all()
            assert np.isfinite(h.table(board)[2]).all(axis=1).sum() > MIN_WEEKS + 6 and h.seasonal == (virus != "covid")


def test_known_numbers():
    h = scotland.load()["flu"]["Greater Glasgow and Clyde"]
    week = "2026-12-19"   # the source calls it December 20
    assert (h.beds.loc[week, "Greater Glasgow and Clyde"], h.beds.loc[week, PROVINCE], h.admissions.loc[week].item()) == (246, 904, 180)


def test_admissions_go_back_further_than_beds():
    for table in scotland.admissions().values():
        assert table.index[0] == pd.Timestamp("2020-10-03") and table.shape[1] == 12 and scotland.WHOLE in table and scotland.WHOLE in network.WHOLE


def test_only_the_beds_challenge_learns_from_them():
    assert [name for name, c in load().items() if c.get("learn_from_scotland")] == ["ontario-beds"]
