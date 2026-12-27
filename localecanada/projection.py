"""Our own projection for numbers that are not out yet, instead of repeating the last one.

Week by week, each missing number (beds, admissions, lab positivity) is estimated from the weeks before and from whatever is
already known for that week, such as Ontario's beds when one region is missing. One ridge regression per case, learned on all places.
"""
import numpy as np
import pandas as pd

from .clues import PROVINCE, History, table, week_weights
from .models.blend import PENALTY, ridge

SERIES = ("beds", "admissions", "lab")


def _logs(h, place):
    weeks = h.beds.index
    return {"beds": np.log1p(h.beds[place]).to_numpy(), "admissions": np.log1p(h.admissions[place].reindex(weeks)).to_numpy(),
            "lab": np.log(h.lab.reindex(weeks) + 0.5).to_numpy(), "province": np.log1p(h.beds[PROVINCE]).to_numpy()}


def _growth(h, name, place, past, now, known):
    """Expected log growth of one series into the newest week, given the growth already `known` for that week."""
    X, y, w = [], [], []
    places = [PROVINCE] if name == "lab" or place == PROVINCE else [p for p in h.beds if p != PROVINCE]
    for p in places:
        clues, logs = past[p][0], past[p][1]
        extra = np.column_stack([np.ones(len(clues) - 1)] + [np.diff(logs[k]) for k in known])
        x, g = np.c_[extra, clues[:-1]], np.diff(logs[name])
        ok = np.isfinite(x).all(axis=1) & np.isfinite(g)
        X.append(x[ok]); y.append(g[ok]); w.append(week_weights(h, h.beds.index)[:-1][ok])
    b = ridge(np.concatenate(X), np.concatenate(y), np.concatenate(w), PENALTY)
    return np.r_[1.0, [now[k] for k in known], past[place][0][-1]] @ b


def fill(h, until=None):
    """h: History in which numbers that are not out are missing (nan, or weeks absent at the end). Returns it complete up to week `until`."""
    last = pd.Timestamp(until or h.beds.index[-1])
    weeks = pd.date_range(h.beds.index[0], last, freq="7D")
    beds, adm, lab = h.beds.reindex(weeks), h.admissions.reindex(weeks), h.lab.reindex(weeks)
    holes = beds.isna().any(axis=1) | adm.isna().any(axis=1) | lab.isna()
    for week in weeks[holes & (weeks > weeks[8])]:
        i = weeks.get_loc(week)
        before = History(beds.iloc[:i], adm.iloc[:i], lab.iloc[:i], h.seasonal)
        past = {p: (table(before, p)[2], _logs(before, p)) for p in beds}
        new = {}
        for place in beds:
            now = {}
            for name, value in (("beds", beds[place].iloc[i]), ("admissions", adm[place].iloc[i]), ("lab", lab.iloc[i]), ("province", beds[PROVINCE].iloc[i])):
                if np.isfinite(value) and not (name == "province" and place == PROVINCE):
                    now[name] = (np.log(value + 0.5) if name == "lab" else np.log1p(value)) - past[place][1][name][-1]
            for name, value in (("beds", beds[place].iloc[i]), ("admissions", adm[place].iloc[i]), ("lab", lab.iloc[i])):
                if np.isfinite(value) or (name == "lab" and place != PROVINCE):
                    continue
                g = past[place][1][name][-1] + _growth(before, name, place, past, now, list(now))
                new[name, place] = max(np.exp(g) - 0.5, 0) if name == "lab" else max(np.expm1(g), 0)
        for (name, place), value in new.items():
            if name == "lab":
                lab.iloc[i] = value
            else:
                (beds if name == "beds" else adm).loc[week, place] = value
    return History(beds, adm, lab, h.seasonal)
