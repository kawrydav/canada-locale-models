"""US states as extra places for the Ontario beds model to learn from. They are never forecast.

us-beds.csv: weekly beds occupied and admissions by state for flu, COVID and RSV, from the CDC (NHSN, data.cdc.gov/d/mpgq-jmmr), public domain.
A fixed copy up to December 12, 2026: only past weeks are learned from, so it does not need to be kept up to date.
Lab positivity is that of the state's health region (us-positivity.csv).

Tested on two years, trained once before each: error 0.81 (from December 2025) and 0.94 (from December 2024) of that without the states. Most of
the gain came in flu waves larger than any that Ontario's own numbers had shown.
"""
import numpy as np
import pandas as pd

from .challenges import ROOT
from .clues import PROVINCE, History

LABS = {"flu": "flu_pct_positive", "covid": "sarscov2_pct_positive", "rsv": "rsv_pct_positive"}
REGIONS = {"R1": "CT ME MA NH RI VT", "R2": "NJ NY PR", "R3": "DE DC MD PA VA WV", "R4": "AL FL GA KY MS NC SC TN", "R5": "IL IN MI MN OH WI",
           "R6": "AR LA NM OK TX", "R7": "IA KS MO NE", "R8": "CO MT ND SD UT WY", "R9": "AZ CA HI NV", "R10": "AK ID OR WA"}
REGION = {state: region for region, states in REGIONS.items() for state in states.split()}
VOLUNTARY = slice("2024-05-04", "2024-11-09")   # hospitals did not have to report: many stopped, so these weeks are left out
MIN_WEEKS = 50


def load(beds=ROOT / "us-beds.csv", labs=ROOT / "us-positivity.csv"):
    """{virus: {state: History}}, for states with enough weeks."""
    numbers, positive = pd.read_csv(beds, parse_dates=["week"]), pd.read_csv(labs, parse_dates=["week"])
    out = {}
    for virus, column in LABS.items():
        b, a = (numbers.pivot(index="week", columns="state", values=f"{virus}_{k}").asfreq("7D") for k in ("beds", "admissions"))
        b.loc[VOLUNTARY] = a.loc[VOLUNTARY] = np.nan
        lab = positive[positive.series == column].set_index("week")
        nation = b.sum(axis=1, min_count=40)   # takes the role that the whole province has for Ontario's regions
        out[virus] = {}
        for state in b:
            h = History(pd.DataFrame({state: b[state], PROVINCE: nation}), a[[state]], lab[REGION[state]].reindex(b.index), seasonal=virus != "covid")
            if np.isfinite(h.table(state)[2]).all(axis=1).sum() >= MIN_WEEKS:
                out[virus][state] = h
    return out
