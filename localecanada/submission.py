"""Writes and checks a file in the hubs' format."""
import numpy as np
import pandas as pd

COLUMNS = ["reference_date", "target", "horizon", "target_end_date", "location", "output_type", "output_type_id", "value"]


def table(forecast, reference, challenge):
    """The hub's table from forecast: columns target, location, horizon and one column per quantile."""
    reference = pd.Timestamp(reference)
    q = challenge["quantiles"]
    values = np.clip(np.sort(forecast[q].to_numpy(float), axis=1), 0, challenge.get("maximum", np.inf))
    if challenge["whole_numbers"]:  # the hub's rule: down below the median, up above it
        q_ = np.array(q)
        values = np.where(q_ < 0.5, np.floor(values), np.where(q_ > 0.5, np.ceil(values), np.floor(values + 0.5)))
    else:
        values = np.round(values, 2)
    wide = pd.concat([forecast[["target", "location", "horizon"]].reset_index(drop=True), pd.DataFrame(values, columns=q)], axis=1)
    t = wide.melt(["target", "location", "horizon"], q, "output_type_id", "value")
    t["reference_date"] = reference.date().isoformat()
    t["target_end_date"] = (reference + pd.to_timedelta(7 * t.horizon.astype(int), unit="D")).dt.date.astype(str)
    t["output_type"] = "quantile"
    t = t.sort_values(["target", "location", "horizon", "output_type_id"], ignore_index=True)[COLUMNS]
    if challenge["whole_numbers"]:
        t["value"] = t["value"].astype(int)
    check(t, challenge)
    return t


def check(t, challenge):
    """Raise if the hub would refuse the file or if a required part is missing."""
    problems = []
    dates = pd.to_datetime(t.reference_date).unique()
    if len(dates) != 1 or dates[0].day_of_week != 5:
        problems.append("the reference date must be one Saturday")
    elif not pd.Timestamp(challenge["first_round"]) <= dates[0] <= pd.Timestamp(challenge["last_round"]):
        problems.append("the reference date is outside the season")
    key = ["target", "location", "horizon", "output_type_id"]
    have = set(t[key].itertuples(index=False, name=None))
    need = {(a, b, h, q) for a in challenge["targets"] for b in challenge["locations"] for h in challenge["horizons"] for q in challenge["quantiles"]}
    if need - have:
        problems.append(f"{len(need - have)} required rows are missing")
    if t.duplicated(key).any():
        problems.append("some rows appear twice")
    if set(t.location) - set(challenge["locations"]) - set(challenge.get("optional_locations", [])):
        problems.append("unknown location")
    if not np.isfinite(t.value).all() or (t.value < 0).any() or (t.value > challenge.get("maximum", np.inf)).any():
        problems.append("a value is missing or out of range")
    if (t.sort_values(key).groupby(key[:3]).value.diff() < 0).any():
        problems.append("quantiles are not in order")
    if problems:
        raise ValueError("; ".join(problems))
