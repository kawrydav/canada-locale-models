"""European countries as extra places for the COVID part of the labs model to learn from. They are never forecast.

europe-covid-positivity.csv: percent of COVID tests that were positive, by week (Saturdays) and country, up to December 12, 2026. A fixed copy: only
past weeks are learned from. "EU" is the middle one of the countries with a number that week.
Dataset provided by ECDC based on data provided by public health authorities, scientific institutes or health care providers in the relevant reporting
countries and/or by WHO (github.com/EU-ECDC/Respiratory_viruses_weekly_data, non-sentinel tests and detections). Changes: positives divided by tests;
weeks with under 50 tests, sudden jumps, and countries with under 100 weeks or typically under 300 tests a week left out.
"""
import pandas as pd

from .challenges import ROOT
from .cleaning import clean
from .labs import LabHistory

EU = "EU"


def load(path=ROOT / "europe-covid-positivity.csv"):
    """{country: LabHistory}"""
    percent = pd.read_csv(path, index_col="week", parse_dates=True)
    h = LabHistory(clean(percent, "labs", "sarscov2")[0], seasonal=False, abroad=EU)
    return {country: h for country in percent}
