"""Downloads a file, trying again after short network trouble. The same file is downloaded once per run."""
import functools
import http.client
import time
import urllib.error
import urllib.request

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
