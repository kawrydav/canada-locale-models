"""What the models see for each week and place. Everything is on a log scale, so changes are growth rates."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

PROVINCE = "Ontario"
NAMES = ["beds growth", "beds growth, week before", "beds level", "Ontario beds growth",
         "admissions growth", "admissions growth, week before", "admissions vs beds",
         "lab growth", "lab growth, week before", "lab level", "lab vs beds",
         "season 1", "season 2", "season 3", "season 4"]


@dataclass
class History:
    """One virus as known at a deadline, already cleaned. Weeks in rows, places in columns; lab: Ontario's percent of positive tests."""
    beds: pd.DataFrame
    admissions: pd.DataFrame
    lab: pd.Series
    seasonal: bool = True   # COVID keeps to no season: no time of year, and summer counts like the rest
    recent: bool = False    # levels are compared with the past 52 weeks instead of all past years

    @property
    def main(self):
        """What is forecast."""
        return self.beds

    def table(self, place):
        return table(self, place)


def level(s, recent):
    """High or low compared with the average of all known weeks, or of the past 52 (at least 26 known)."""
    return s - (s.rolling(52, min_periods=26).mean() if recent else s.mean())


def table(h, place):
    """(weeks, log beds, clues) with one row per week; unknown clues are nan."""
    weeks = h.beds.index
    beds, province = np.log1p(h.beds[place]), np.log1p(h.beds[PROVINCE])
    adm = np.log1p(h.admissions[place].reindex(weeks))
    lab = np.log(h.lab.reindex(weeks) + 0.5)
    beds_level, lab_level = level(beds, h.recent), level(lab, h.recent)
    year = 2 * np.pi * np.asarray(weeks.day_of_year) / 365.25
    season = [f(k * year) if h.seasonal else np.zeros(len(weeks)) for k in (1, 2) for f in (np.sin, np.cos)]
    columns = [beds.diff(), beds.diff().shift(), beds_level, province.diff(), adm.diff(), adm.diff().shift(), adm - beds,
               lab.diff(), lab.diff().shift(), lab_level, lab_level - beds_level, *season]
    return weeks, beds.to_numpy(), np.column_stack([np.asarray(c, float) for c in columns])


def week_weights(h, weeks):
    """How much each week counts in training: June to August little for flu and RSV."""
    month = np.asarray(weeks.month)
    return np.where((month >= 9) | (month <= 5) | (not h.seasonal), 1.0, 0.1)
