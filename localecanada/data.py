"""Downloads the hubs' target data and reads it as one tidy table."""
import urllib.request
from pathlib import Path

import pandas as pd

from .challenges import ROOT

URL = "https://raw.githubusercontent.com/{hub}/main/{data}"


def update(challenge, folder=ROOT / "data"):
    """Download the latest target data. An existing file is only replaced by a complete download."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL.format(**challenge), timeout=60) as reply:
        content = reply.read()
    path = folder / f"{challenge['name']}.csv"
    part = path.with_suffix(".part")
    part.write_bytes(content)
    tidy(pd.read_csv(part), challenge)
    part.replace(path)
    return path


def tidy(raw, challenge):
    """Columns date, location, target, value. Weeks without a number are left out."""
    columns = {column: target for target, column in challenge["targets"].items()}
    t = raw.rename(columns={challenge["date_column"]: "date", "geo_value": "location", **columns})
    t["date"] = pd.to_datetime(t["date"])
    t = t.melt(["date", "location", "Season"], list(columns.values()), "target", "value").dropna(subset=["value"])
    t = t[t.location.isin(challenge["locations"] + challenge.get("optional_locations", []))]
    if t.empty or (t.date.dt.day_of_week != 5).any():
        raise ValueError(f"{challenge['name']}: the target data has changed its format")
    # some weeks are split over two rows, each holding part of the columns
    if (t.groupby(["date", "location", "target", "Season"]).value.nunique() > 1).any():
        raise ValueError(f"{challenge['name']}: two different numbers for the same week")
    # a new season's file can overlap the old one, which is no longer updated: keep the new season's number
    t = t.sort_values("Season", kind="stable").drop_duplicates(["date", "location", "target"], keep="last").drop(columns="Season")
    return t.sort_values(["target", "location", "date"], ignore_index=True)


def load(challenge, folder=ROOT / "data"):
    return tidy(pd.read_csv(Path(folder) / f"{challenge['name']}.csv"), challenge)
