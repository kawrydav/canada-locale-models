"""The inputs for Ontario beds: beds, admissions and lab positivity for flu, COVID and RSV, from files the AI4Casting Hub keeps.

Regional admissions are sums over local health units. Four units are left out everywhere, because the older file lacks them
(all or part): a region's series must mean the same thing over time.
"""
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

from .challenges import ROOT
from .download import fetch, fetch_with_friday
from .cleaning import MAX_WEEKS, clean
from .clues import History
from .projection import fill

RAW = "https://raw.githubusercontent.com/ai4castinghub/"
FILES = {
    "beds.csv": RAW + "hospitalization-forecast/main/auxiliary-data/concatenated_hospitalization_data.csv",
    "outcomes.csv": RAW + "hospitalization-forecast/main/auxiliary-data/pho-outcomes.csv",
    "labs.csv": RAW + "rvdss-forecast/main/auxiliary-data/concatenated_rvdss_data.csv",
    # admissions before September 2025: a one-time export, so always the same version
    "outcomes-old.xlsx": RAW + "hospitalization-forecast/{old}/auxiliary-data/data.xlsx",
}
FRIDAY = {   # this season's target data, with the newest week from Friday on
    "beds.csv": RAW + "hospitalization-forecast/main/target-data/{season}/hospitalization-data.csv",
    "labs.csv": RAW + "rvdss-forecast/main/target-data/{season}/target_rvdss_data.csv",
}
OLD_VERSION = "7e6062f03dde16450cf26fe41eb8a141bb9b42bd"
NAMES = {"flu": "Influenza", "covid": "COVID-19", "rsv": "RSV"}
LABS = {"flu": "flu_pct_positive", "covid": "sarscov2_pct_positive", "rsv": "rsv_pct_positive"}
LATE = {"flu": 0.011, "covid": 0.009}   # Ontario's total rises by this share after its first Friday (middle of all weeks since October 2024)
FRESH = 10   # days: the newest week is that old at most while its number is still the first one
FIRST = "2022-09-03"     # the first week with a COVID lab number
CURRENT = "2025-08-30"   # the first week of outcomes.csv
REGIONS = {
    "Ontario": ["Ontario"],
    "Toronto": ["Toronto Public Health"],
    "Central": ["Halton Region Public Health", "Peel Public Health", "Simcoe Muskoka District Health Unit",
                "Wellington-Dufferin-Guelph Public Health", "York Region Public Health"],
    "East": ["Durham Region Health Department", "Eastern Ontario Health Unit", "Lakelands Public Health", "Ottawa Public Health",
             "South East Public Health"],
    "West": ["City of Hamilton Public Health Services", "Grand Erie Public Health", "Grey Bruce Public Health", "Huron Perth Public Health",
             "Middlesex-London Health Unit", "Niagara Region Public Health", "Region of Waterloo Public Health and Paramedic Services",
             "Southwestern Public Health", "Windsor-Essex County Health Unit"],
    "North East": ["Algoma Public Health", "North Bay Parry Sound District Health Unit", "Northeastern Public Health",
                   "Public Health Sudbury & Districts"],
    "North West": ["Thunder Bay District Health Unit"],
}
RENAMED = {"Region of Waterloo Public Health and Emergency Services": "Region of Waterloo Public Health and Paramedic Services",
           "Grey Bruce Health Unit": "Grey Bruce Public Health"}


def update(folder=ROOT / "data"):
    """Download the latest files. An existing file is only replaced by a complete download."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = folder / name
        if name == "outcomes-old.xlsx" and path.exists():
            continue
        content = fetch_with_friday(url, FRIDAY[name]) if name in FRIDAY else fetch(url.format(old=OLD_VERSION))
        part = path.with_suffix(".part")
        part.write_bytes(content)
        part.replace(path)


def read_old(path):
    """The rows of the one sheet, read with the standard library (65 MB of XML, a few seconds)."""
    local, rows = (lambda e: e.tag.rsplit("}", 1)[-1]), []
    with zipfile.ZipFile(path) as z, z.open("xl/worksheets/sheet1.xml") as sheet:
        for _, e in ElementTree.iterparse(sheet):
            if local(e) == "row":
                rows.append(["".join(t.text or "" for t in c.iter() if local(t) in ("v", "t")) for c in e])
                e.clear()
    t = pd.DataFrame([r for r in rows[1:] if len(r) == len(rows[0])], columns=rows[0])
    t["week"] = pd.Timestamp("1899-12-30") + pd.to_timedelta(pd.to_numeric(t["Week end date"]), unit="D")
    return t


def admissions(old, current, virus):
    """Weekly admissions by region. A unit without a number for a week keeps its previous one."""
    parts = []
    for t in (old[old.week < CURRENT], current[current.week >= CURRENT]):
        t = t[t.Outcome == f"{NAMES[virus]} hospital admissions"]
        parts.append(pd.DataFrame({"unit": t["Public health unit"].replace(RENAMED), "week": t.week, "n": pd.to_numeric(t.Number, errors="coerce")}))
    units = pd.concat(parts).pivot_table(index="week", columns="unit", values="n", aggfunc="last")
    units = units.reindex(pd.date_range(units.index.min(), units.index.max(), freq="7D")).ffill(limit=MAX_WEEKS)
    absent = [u for us in REGIONS.values() for u in us if u not in units]
    if absent:
        raise ValueError(f"no admissions for {absent}: did a health unit change its name?")
    return pd.DataFrame({region: units[us].sum(axis=1, min_count=len(us)) for region, us in REGIONS.items()})


def newest(folder=ROOT / "data"):
    """The newest week in each file."""
    folder = Path(folder)
    beds, labs = pd.read_csv(folder / "beds.csv"), pd.read_csv(folder / "labs.csv")
    outcomes = pd.read_csv(folder / "outcomes.csv")
    return {"beds": pd.to_datetime(beds.time).max(), "admissions": pd.to_datetime(outcomes["Week end date"], format="mixed").max(),
            "labs": pd.to_datetime(labs[labs.geo_value == "on"].time_value).max()}


def open_end(cleaned, filled):
    """Blank again the numbers at the very end that only repeat an older one: these we project ourselves."""
    return cleaned.mask(filled[::-1].cummin()[::-1])


def late_reports(beds, virus, today):
    """The newest week with the late reports usually still to come. The regions, RSV and the lab tests show no steady change."""
    beds, week = beds.copy(), beds.index[-1]
    if (today - week).days <= FRESH:
        beds.loc[week, "Ontario"] *= 1 + LATE.get(virus, 0)
    return beds


def load(folder=ROOT / "data", today=None):
    """{virus: History}, cleaned. The newest week is that of the beds; numbers not out yet are our own projections."""
    folder, today = Path(folder), today or pd.Timestamp.now()
    beds, labs = pd.read_csv(folder / "beds.csv", parse_dates=["time"]), pd.read_csv(folder / "labs.csv", parse_dates=["time_value"])
    current, old = pd.read_csv(folder / "outcomes.csv"), read_old(folder / "outcomes-old.xlsx")
    current["week"] = pd.to_datetime(current["Week end date"], format="mixed")
    labs = labs[labs.geo_value == "on"].sort_values("Season", kind="stable")
    out = {}
    for virus in NAMES:
        b = beds.pivot_table(index="time", columns="geo_value", values=virus, aggfunc="last")[list(REGIONS)]
        b = open_end(*clean(b[b.index >= FIRST], "beds", virus))
        b = late_reports(b.astype(float), virus, today)
        a = clean(admissions(old, current, virus), "admissions", virus)[0].reindex(b.index)
        lab = labs.dropna(subset=[LABS[virus]]).drop_duplicates("time_value", keep="last").set_index("time_value")[LABS[virus]].sort_index()
        h = History(b, a, lab.reindex(b.index), seasonal=virus != "covid")
        late = {"beds": b, "admissions": a, "lab": h.lab.to_frame("Ontario")}
        for name, series in late.items():
            for week, row in series[series.isna().any(axis=1)].iterrows():
                print(f"CHECK: {virus} {name} {week.date()} not out, projected: {', '.join(row.index[row.isna()])}")
        out[virus] = fill(h)
    return out
