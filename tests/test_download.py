import io
import urllib.error

import pandas as pd
import pytest

from localecanada import download


def replies(monkeypatch, *answers):
    download.fetch.cache_clear()
    left, waited = list(answers), []

    def urlopen(url, timeout):
        a = left.pop(0)
        if isinstance(a, Exception):
            raise a
        return io.BytesIO(a)
    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", waited.append)
    return left, waited


def http(code):
    return urllib.error.HTTPError("x", code, "trouble", {}, None)


def test_tries_again_after_short_trouble(monkeypatch):
    left, waited = replies(monkeypatch, http(503), TimeoutError(), b"numbers")
    assert download.fetch("x") == b"numbers" and waited == [5, 20] and not left


def test_downloads_the_same_file_once(monkeypatch):
    replies(monkeypatch, b"numbers")
    assert download.fetch("x") == download.fetch("x") == b"numbers"


def test_gives_up_in_the_end(monkeypatch):
    left, waited = replies(monkeypatch, *[http(429)] * 4)
    with pytest.raises(urllib.error.HTTPError):
        download.fetch("x")
    assert waited == [5, 20, 60] and not left


def test_a_missing_file_fails_at_once(monkeypatch):
    left, waited = replies(monkeypatch, http(404), b"never")
    with pytest.raises(urllib.error.HTTPError):
        download.fetch("x")
    assert waited == [] and len(left) == 1


def test_friday_numbers_are_added(monkeypatch):
    files = {"all": b"time,geo_value,flu,Season\n2026-12-05,on,5,2026-2027\n2026-12-05,on,4,2025-2026\n2026-11-28,on,3,2026-2027\n",
             "season_2026_2027": b"time,geo_value,flu\n2026-12-12,on,7\n2026-12-05,on,6\n"}
    monkeypatch.setattr(download, "fetch", lambda url: files[url])
    t = pd.read_csv(io.BytesIO(download.fetch_with_friday("all", "{season}")))
    now = t[t.Season == "2026-2027"].set_index("time").flu.to_dict()
    assert now == {"2026-11-28": 3, "2026-12-05": 6, "2026-12-12": 7}   # the newest week is added, a changed number replaced
    assert t[t.Season == "2025-2026"].flu.tolist() == [4] and list(t.columns) == ["time", "geo_value", "flu", "Season"]


def test_without_friday_numbers_the_job_goes_on(monkeypatch, capsys):
    def fetch(url):
        if url != "all":
            raise OSError("404")
        return b"numbers"
    monkeypatch.setattr(download, "fetch", fetch)
    assert download.fetch_with_friday("all", "{season}") == b"numbers" and "CHECK" in capsys.readouterr().out
