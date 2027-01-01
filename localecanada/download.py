"""Downloads a file, trying again after short network trouble. The same file is downloaded once per run."""
import functools
import http.client
import io
import time
import urllib.error
import urllib.request

import pandas as pd

SEASON = "2026-2027"           # the hub keeps one folder of target data per season
WAITS = (5, 20, 60)   # seconds before the second, third and fourth try


@functools.lru_cache(maxsize=None)
def fetch(url, timeout=90):
    for wait in (*WAITS, None):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as reply:
                return reply.read()
        except (OSError, http.client.HTTPException) as e:   # includes HTTP errors, broken connections and timeouts
            missing = isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410)   # trying again does not help
            if missing or wait is None:
                raise
            print(f"{url}: {e}; trying again in {wait} seconds")
            time.sleep(wait)


def fetch_with_friday(url, friday):
    """The hub's file with all seasons, plus this season's numbers from its target data. On Fridays the hub updates only the target data;
    the file with all seasons follows on Monday, after the deadline."""
    everything = fetch(url)
    try:
        new = pd.read_csv(io.BytesIO(fetch(friday.format(season="season_" + SEASON.replace("-", "_")))))
    except OSError as e:
        print(f"CHECK: no target data ({e}), so the newest week may be missing")
        return everything
    old, keys = pd.read_csv(io.BytesIO(everything)), [new.columns[0], "geo_value"]
    replaced = (old.Season == SEASON) & pd.MultiIndex.from_frame(old[keys]).isin(pd.MultiIndex.from_frame(new[keys]))
    return pd.concat([old[~replaced], new.assign(Season=SEASON)])[old.columns].to_csv(index=False).encode()
