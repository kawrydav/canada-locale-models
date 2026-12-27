"""The unattended weekly job, for both challenges: wait for Friday's data, check it, and save one forecast before the deadline.

Meant to be run many times on Friday and Saturday. Runs before the data is out do nothing; once a forecast is saved it is never changed.
If Friday's update does not come (holidays), the forecast is made on Saturday evening from the newest numbers there are.
"""
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import labs, ontario, submission, us_beds
from .challenges import ROOT
from .models.blend import Blend

TORONTO = ZoneInfo("America/Toronto")
DEADLINE = time(23, 30)      # Saturday, Toronto time; the hub accepts files from Friday 00:00
LAST_CALL = time(16, 0)      # from here on Saturday, forecast with what there is
MAX_STEP = 8                 # the furthest a forecast may reach beyond the newest week
WEEK = pd.Timedelta(days=7)
INPUTS = {"ontario-beds": ontario, "canada-labs": labs}   # each with update, newest and load


def model_id(challenge):
    return f"{challenge['submission']['team']}-{challenge['submission']['model']}"


def file_name(challenge, saturday):
    return f"{saturday:%Y-%m-%d}-{model_id(challenge)}.csv"


def current_round(now):
    """The Saturday now being forecast: today or the next one."""
    day = now.astimezone(TORONTO).date()
    return day + timedelta(days=(5 - day.weekday()) % 7)


def closed(challenge, now):
    """Why nothing can be sent now, or None if the hub's window is open."""
    now = now.astimezone(TORONTO)
    saturday = current_round(now)
    if not challenge["first_round"] <= saturday <= challenge["last_round"]:
        return f"no round on {saturday}: outside the season"
    if now.date() < saturday - timedelta(days=1):
        return f"too early: the round of {saturday} opens on Friday"
    if now >= datetime.combine(saturday, DEADLINE, TORONTO):
        return f"the deadline for {saturday} has passed"
    return None


def build(challenge, histories, saturday):
    """The hub's table for the round of `saturday`."""
    rows, last = [], next(iter(histories.values())).main.index[-1]
    steps = {h: (pd.Timestamp(saturday) + h * WEEK - last).days // 7 for h in challenge["horizons"]}
    if min(steps.values()) < 1 or max(steps.values()) > MAX_STEP:
        raise ValueError(f"the newest numbers are from {last.date()}, which does not fit the round of {saturday}")
    model = Blend(challenge["quantiles"], challenge["mix"]).train(
        histories, steps=sorted(set(steps.values())), extra=us_beds.load() if challenge.get("learn_from_us_beds") else None)
    for target, virus in challenge["targets"].items():
        for place in challenge["locations"]:
            for horizon, step in steps.items():
                rows.append([target, place, horizon, *model.forecast(virus, histories[virus], place, step)])
    forecast = pd.DataFrame(rows, columns=["target", "location", "horizon", *challenge["quantiles"]])
    return submission.table(forecast, saturday, challenge)


def problems(challenge, histories, table):
    """Things worth a look, which should not stop the forecast."""
    out = []
    middle = table[(table.output_type_id == 0.5) & (table.horizon == 0)].set_index(["target", "location"]).value
    for (target, place), value in middle.items():
        last = histories[challenge["targets"][target]].main[place].iloc[-1]
        if last >= challenge["check_from"] and not last / 3 <= value <= last * 3:
            out.append(f"{target}, {place}: forecast of {value:g} is far from the latest {last:g}")
    return out


def run(challenge, now=None, folder=None, data=ROOT / "data", practice=False):
    """Returns 0 if all is well (including 'nothing to do yet') and 1 if someone should look."""
    now = (now or datetime.now(TORONTO)).astimezone(TORONTO)
    saturday = current_round(now)
    inputs = INPUTS[challenge["name"]]
    folder = Path(folder or ROOT / "forecasts") / challenge["name"]
    path = folder / file_name(challenge, saturday)
    if path.exists():
        print(f"{path.name} is already saved")
        return 0
    if not practice and closed(challenge, now):
        print(f"Nothing to do: {closed(challenge, now)}")
        return int("deadline" in closed(challenge, now))
    newest, needed = inputs.newest(data), pd.Timestamp(saturday) - WEEK
    late = [f"{name} ({week.date()})" for name, week in newest.items() if week < needed]
    if late:
        if not practice and not (now.date() == saturday and now.time() >= LAST_CALL):
            print(f"Waiting for the week ending {needed.date()}: {', '.join(late)}")
            return 0
        print(f"CHECK: going ahead without the week ending {needed.date()}: {', '.join(late)}")
    histories = inputs.load(data)
    table = build(challenge, histories, saturday)
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"Saved {path.name}: {len(table)} rows, from data to {next(iter(histories.values())).main.index[-1].date()}")
    for p in problems(challenge, histories, table):
        print("CHECK", p)
    return 0
