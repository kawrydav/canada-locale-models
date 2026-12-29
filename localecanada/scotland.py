"""Scotland's health boards as extra places for the Ontario beds model to learn from. They are never forecast.

scotland.csv: patients in hospital beds (average of the week), hospital admissions and, for the whole country, percent of tests that were positive, by
week and health board for flu, COVID and RSV. A fixed copy up to December 19, 2026: only past weeks are learned from.
Source: Public Health Scotland, "Viral Respiratory Diseases (Including Influenza and COVID-19) Data in Scotland" (opendata.nhs.scot), used under the
Open Government Licence. Changes: one file instead of three, weeks named by their Saturday instead of their Sunday, and only the 11 larger boards.

Tested with models retrained on 8 dates, 58 rounds: error 1.003 (year from December 2024) and 0.956 (from December 2025) of that without Scotland.
Nearly all of the gain came in the fast fall after the flu peak of December 2025; before that Scotland had only one or two winters of beds.
"""
import numpy as np
import pandas as pd

from .challenges import ROOT
from .clues import PROVINCE, History

WHOLE = "Scotland"
FAULT = slice("2026-06-27", "2026-07-25")   # a technical fault was reported in July 2026: these weeks are left out


def read(path=ROOT / "scotland.csv"):
    """{virus: {"beds", "admissions", "positive": weeks x places}}"""
    t = pd.read_csv(path, parse_dates=["week"])
    out = {}
    for virus, rows in t.groupby("virus"):
        out[virus] = {k: rows.pivot(index="week", columns="place", values=k).astype(float).asfreq("7D") for k in ("beds", "admissions", "positive")}
        for table in out[virus].values():
            table.loc[FAULT] = np.nan
    return out


def load(path=ROOT / "scotland.csv"):
    """{virus: {board: History}}"""
    out = {}
    for virus, t in read(path).items():
        beds = t["beds"].loc[t["beds"][WHOLE].first_valid_index():]
        out[virus] = {board: History(pd.DataFrame({board: beds[board], PROVINCE: beds[WHOLE]}), t["admissions"][[board]], t["positive"][WHOLE].reindex(beds.index),
                                     seasonal=virus != "covid") for board in beds.columns.drop(WHOLE)}
    return out


def admissions(path=ROOT / "scotland.csv"):
    """{virus: weeks x boards}, with the whole country as Scotland. They go back further than the beds."""
    return {virus: t["admissions"] for virus, t in read(path).items()}
